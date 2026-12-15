#!/bin/bash
# 2026-12-10（ユーザ「それで行っていきましょう」）：Seamless の提案手法のエンコーダを Whisper-small に替えて学び直す（エンコーダを替える確認）．
#   学習データ・設定は run_si_chain3_gs_1209.sh（espmk1si12gs）と同じ：si_train12_gs・si_dev_gs，CLIP=1・MAXSEC=12・CTCW=1.0（補助タスクの CTC は
#   Whisper の最後の層の出力，BPE 500）・3 エポック．エンコーダの学習率だけ 5e-5（11/04 の CEJC の Whisper と同じ．事前学習の重みを壊さないため）．
#   run_si_chain4_6e_1210.sh（6 エポック）が終わるのを待ってから始める．
#   → 逐次の重み（export_encac_whisper.py）→ 計算時間の表を測る（measure_encac_cost.py．GPU が空いているときに）→ dev・test の書き出し → 評価
# 起動（silver13）：cd ~/2026/work/si_eval && setsid nohup bash /autofs/diamond5/share/users/kobori/seamless_check/run_si_chain5_wsmall_1210.sh > run_si_chain5_wsmall_1210.log 2>&1 < /dev/null &
set -u
W=~/2026/work/si_eval; L=~/2026/work/libri_eval; R=~/2026/work/rt_eval_20261102; P=~/2026/work/exp-realtime-epd-pool
EPD=~/anaconda3/envs/epd/bin/python; ESP=~/anaconda3/envs/espnet/bin/python
E=/autofs/diamond5/share/users/kobori/seamless_eval
A=~/2025/espnet/egs2/libri_epd/asr1; EA=$A/exp/asr_20261201-libri100-cbc-blk42-sp
O=$A/exp/encac_wsmall_si12gs_20261210; N=wsmallsi12gs; Wt=weights/encac_$N.pt
HFP=$HOME/2026/work/encac_libri/pylib_hf:$HOME/2026/work/easy_turn/pylib_tf446
export HF_HUB_OFFLINE=1 HF_HOME=/autofs/diamond5/share/cache/huggingface
cd $W
until [ -e $W/run_si_chain4_6e_1210.done ]; do
  pgrep -f run_si_chain4_6e_1210.sh > /dev/null || { echo "$(date) 6 エポックの方が止まった"; exit 1; }
  sleep 300
done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; do sleep 300; done
echo "=== $(date) 学び直し（Whisper-small）"
export ENC=whisper:openai/whisper-small NCLS=2 ESP_ASR1=$A ASR1=$A GTCONF=$EA/config.yaml TEXT_LANG=en
if [ ! -e $O.done ]; then
  (cd ~/2026/work/encac_libri; PYTHONPATH=$HFP:$HOME/2025/espnet PYTORCH_ALLOC_CONF=expandable_segments:True CLIP=1 MAXSEC=12 CTCW=1.0 $ESP train_ac.py $O --epochs 3 --lr 5e-5 \
    --train si_train12_gs --valid si_dev_gs --bpe $A/data/en_token_list/bpe_unigram500/bpe.model --bs 4 --acc 16 > $O.log 2>&1) && echo 終わり $(date) > $O.done || { echo "$(date) 学習に失敗"; exit 1; }
fi
grep "検証の損失" $O.log | tail -n 3
(cd ~/2026/work/encac_libri; PYTHONPATH=$HFP:$HOME/2025/espnet OMP_NUM_THREADS=2 $ESP export_encac_whisper.py $O/best.pt $P/$Wt 2>&1 | grep -v Warn) || exit 1
(cd $P; sed "s/P(継続)・P(完了)・P(相槌) の差の最大 {d\[0\]:.2e}・{d\[1\]:.2e}・{d\[2\]:.2e}/クラスごとの差の最大 {d}/" tools/check_encac.py > tools/kobori_check_2cls_w.py; \
  PYTHONPATH=$HFP OMP_NUM_THREADS=2 $ESP tools/kobori_check_2cls_w.py $Wt --device cuda 2>&1 | grep -v Warn | tail -n 2; rm -f tools/kobori_check_2cls_w.py)
echo "（bf16 で計算するので，差は 0.01 程度まで出る．12/10 に同じ GPU・bf16 どうしで 0.0006 まで一致することを確かめた）"
echo "=== $(date) 計算時間を測る"
C=$(cd $P; PYTHONPATH=$HFP OMP_NUM_THREADS=2 $ESP tools/measure_encac_cost.py $Wt 2>/dev/null | tail -n 1)
C0=$(cd $P; OMP_NUM_THREADS=2 $ESP tools/measure_encac_cost.py weights/encac_espmk1si12gs.pt 2>/dev/null | tail -n 1)
echo "Whisper-small：$C"; echo "今のエンコーダ（同じ測り方）：$C0"
echo "今のエンコーダの書き出しで使った表：1:0.01,2:0.011,5:0.0134,10:0.0259,20:0.0529,30:0.0785,45:0.1179,60:0.1549,90:0.2328"
[ -n "$C" ] || { echo "計算時間が測れなかった"; exit 1; }
for s in dev test; do
  o=$W/dump_nat_${s}_$N; S=$E/nat_$s/wav.scp
  [ -e $o.done ] && continue
  echo "=== $(date) 書き出し $s"
  (cd $P; for i in 0 1 2 3; do PYTHONPATH=$HFP PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 $ESP $R/rt_dump.py --wav_scp $S --out $o --shard $i --nshard 4 --model encac --device cuda --encac $Wt --encac_cost $C --encac_ctx p0 > $W/log_dump_nat_${s}_${N}_$i.txt 2>&1 & done; wait)
  [ $(ls $o | grep -c "\.npz$") -eq $(wc -l < $S) ] && touch $o.done || { echo "書き出しが足りない $s"; exit 1; }
done
echo "=== $(date) 評価 $N"
(cd $L; nice $EPD rt_pick_x.py $W/nat_dev_data $W/vad_nat_dev $W/dump_nat_dev_$N $W/nat_test_data $W/vad_nat_test $W/dump_nat_test_$N > $W/pickx_nat_$N.txt 2>&1)
(cd $L; nice $EPD $R/paper_metrics.py $W/nat_dev_data $W/dump_nat_dev_$N $W/nat_test_data $W/dump_nat_test_$N > $W/paper_metrics_nat_$N.txt 2>&1)
tail -n 2 paper_metrics_nat_$N.txt
echo "=== $(date) 規則 1 だけの評価"
(cd $L; MISS=1 KINDS=only1 nice $EPD rt_pct_en_1206.py 提案手法 /dev/null $W/nat_dev_data $W/vad_nat_dev $W/dump_nat_dev_$N $W/nat_test_data $W/vad_nat_test $W/dump_nat_test_$N $W/pct_nat_$N.npz > $W/pct_nat_$N.txt 2> $W/pct_nat_$N.err)
grep only1 pct_nat_$N.txt
echo "=== $(date) すべて終わり"; touch run_si_chain5_wsmall_1210.done
