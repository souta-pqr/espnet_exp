#!/bin/bash
# 2026-12-11 14:45（ユーザ「silver13 に何も流れていません．行うことはある？」）：音声認識の学習（run_si_asr_all_1210.sh）がダウンロードの終わり（12/12 の朝ごろ）を待つ間に流す．
#   Whisper-medium のエンコーダ（24 層）で学び直す．Whisper-small（12 層）で AUC 0.738 → 0.782，前の 6 層だけでは 0.740 だったので，大きくして伸びるかを見る．
#   ほかは run_si_chain5_wsmall_1210.sh と同じ（si_train12_gs・lr 5e-5・3 エポック・CTCW=1）．
# 起動（silver13）：cd ~/2026/work/si_eval && setsid nohup bash /autofs/diamond5/share/users/kobori/seamless_check/run_si_chain7_wmed_1211.sh > run_si_chain7_wmed_1211.log 2>&1 < /dev/null &
set -u
W=~/2026/work/si_eval; L=~/2026/work/libri_eval; R=~/2026/work/rt_eval_20261102; P=~/2026/work/exp-realtime-epd-pool
EPD=~/anaconda3/envs/epd/bin/python; ESP=~/anaconda3/envs/espnet/bin/python
E=/autofs/diamond5/share/users/kobori/seamless_eval
A=~/2025/espnet/egs2/libri_epd/asr1; EA=$A/exp/asr_20261201-libri100-cbc-blk42-sp
HFP=$HOME/2026/work/encac_libri/pylib_hf:$HOME/2026/work/easy_turn/pylib_tf446
export HF_HUB_OFFLINE=1 HF_HOME=/autofs/diamond5/share/cache/huggingface
cd $W
dump_eval() {  # 名前 重み 計算時間の表
  local N=$1 Wt=$2 C=$3 s o S
  for s in dev test; do
    o=$W/dump_nat_${s}_$N; S=$E/nat_$s/wav.scp
    [ -e $o.done ] && continue
    echo "=== $(date) 書き出し $N $s"
    (cd $P; for i in 0 1 2 3; do PYTHONPATH=$HFP PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 $ESP $R/rt_dump.py --wav_scp $S --out $o --shard $i --nshard 4 --model encac --device cuda --encac $Wt --encac_cost $C --encac_ctx p0 > $W/log_dump_nat_${s}_${N}_$i.txt 2>&1 & done; wait)
    [ $(ls $o | grep -c "\.npz$") -eq $(wc -l < $S) ] && touch $o.done || { echo "書き出しが足りない $N $s"; return 1; }
  done
  echo "=== $(date) 評価 $N"
  (cd $L; nice $EPD $R/paper_metrics.py $W/nat_dev_data $W/dump_nat_dev_$N $W/nat_test_data $W/dump_nat_test_$N > $W/paper_metrics_nat_$N.txt 2>&1)
  tail -n 1 $W/paper_metrics_nat_$N.txt
  (cd $L; MISS=1 KINDS=only1 nice $EPD rt_pct_en_1206.py 提案手法 /dev/null $W/nat_dev_data $W/vad_nat_dev $W/dump_nat_dev_$N $W/nat_test_data $W/vad_nat_test $W/dump_nat_test_$N $W/pct_nat_$N.npz > $W/pct_nat_$N.txt 2> $W/pct_nat_$N.err)
  grep only1 $W/pct_nat_$N.txt
}
O=$A/exp/encac_wmed_si12gs_20261211; N=wmedsi12gs; Wt=weights/encac_$N.pt
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; do sleep 300; done
echo "=== $(date) 学び直し（Whisper-medium）"
export ENC=whisper:openai/whisper-medium NCLS=2 WLAYERS=0 ESP_ASR1=$A ASR1=$A GTCONF=$EA/config.yaml TEXT_LANG=en
if [ ! -e $O.done ]; then
  (cd ~/2026/work/encac_libri; PYTHONPATH=$HFP:$HOME/2025/espnet PYTORCH_ALLOC_CONF=expandable_segments:True CLIP=1 MAXSEC=12 CTCW=1.0 $ESP train_ac.py $O --epochs 3 --lr 5e-5 \
    --train si_train12_gs --valid si_dev_gs --bpe $A/data/en_token_list/bpe_unigram500/bpe.model --bs 4 --acc 16 > $O.log 2>&1) && echo 終わり $(date) > $O.done || { echo "$(date) 学習に失敗"; exit 1; }
fi
grep "検証の損失" $O.log | tail -n 3
(cd ~/2026/work/encac_libri; PYTHONPATH=$HFP:$HOME/2025/espnet OMP_NUM_THREADS=2 $ESP export_encac_whisper.py $O/best.pt $P/$Wt 2>&1 | grep -v Warn) || exit 1
(cd $P; sed "s/P(継続)・P(完了)・P(相槌) の差の最大 {d\[0\]:.2e}・{d\[1\]:.2e}・{d\[2\]:.2e}/クラスごとの差の最大 {d}/" tools/check_encac.py > tools/kobori_check_2cls_wm.py; \
  PYTHONPATH=$HFP OMP_NUM_THREADS=2 $ESP tools/kobori_check_2cls_wm.py $Wt --device cuda 2>&1 | grep -v Warn | tail -n 2; rm -f tools/kobori_check_2cls_wm.py)
C=$(cd $P; PYTHONPATH=$HFP OMP_NUM_THREADS=2 $ESP tools/measure_encac_cost.py $Wt 2>/dev/null | tail -n 1)
echo "Whisper-medium：$C"; [ -n "$C" ] || exit 1
dump_eval $N $Wt "$C" || exit 1
echo "=== $(date) すべて終わり"; touch run_si_chain7_wmed_1211.done
