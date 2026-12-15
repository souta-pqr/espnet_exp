#!/bin/bash
# 2026-12-09（ユーザ「明らかに silero vad でラベル付けしなおした方がいい」）：Seamless の学習データを，実時間と同じ silero の音声区間で作り直して学び直す．
#   CEJC の train_gs（11/19．make_train_gs.py）と同じ規則（make_train_gs_si.py）：0.4 秒以上の無音ごとに 1 つ．書き起こしの区間の中の無音は継続．
#   それ以外は無音の前で最後に終わった区間のラベル（LLM のラベルを使い回す．新しいラベル付けはしない）．
#   train data（si_train＋si_train2）の silero → data/si_train12_gs，dev data → data/si_dev_gs（検証用）
#   → 学習（espmk1si と同じ設定：LibriSpeech の英語の音声認識のエンコーダから，CLIP=1・MAXSEC=12・CTCW=1.0・3 エポック）
#   → 逐次の重み → dev・test の書き出し → 選び直し・評価（rt_pick_x・paper_metrics）→ 規則 1 だけの評価（rt_pct_en_1206.py）
#   run_si_chain2_1208.sh（書き起こしの区間のまま train を 2 倍）は止めてこれに替えた．
# 起動（silver13）：cd ~/2026/work/si_eval && setsid nohup bash /autofs/diamond5/share/users/kobori/seamless_check/run_si_chain3_gs_1209.sh > run_si_chain3_gs_1209.log 2>&1 < /dev/null &
set -u
W=~/2026/work/si_eval; L=~/2026/work/libri_eval; R=~/2026/work/rt_eval_20261102; P=~/2026/work/exp-realtime-epd-pool
EPD=~/anaconda3/envs/epd/bin/python; ESP=~/anaconda3/envs/espnet/bin/python
E=/autofs/diamond5/share/users/kobori/seamless_eval; MK=/autofs/diamond5/share/users/kobori/seamless_check/make_train_gs_si.py
A=~/2025/espnet/egs2/libri_epd/asr1; EA=$A/exp/asr_20261201-libri100-cbc-blk42-sp
O=$A/exp/encac_espmk1_si12gs_20261209; N=espmk1si12gs; Wt=weights/encac_$N.pt
C=1:0.01,2:0.011,5:0.0134,10:0.0259,20:0.0529,30:0.0785,45:0.1179,60:0.1549,90:0.2328
cd $W
S=$A/data/si_train12/wav.scp; V=$W/vad_nat_train12
if [ ! -e $V.done ]; then
  echo "=== $(date) silero train"
  (cd $P; for i in 0 1 2 3; do PYTHONPATH=. OMP_NUM_THREADS=1 $EPD $R/train_vad.py $S $V $i 4 > $W/log_vad_nat_train12_$i.txt 2>&1 & done; wait)
  [ $(ls $V | grep -c "\.npy$") -eq $(wc -l < $S) ] && touch $V.done || { echo "silero が足りない train"; exit 1; }
fi
echo "=== $(date) 学習データを作る"
cat $E/nat_train/segments $E/nat_train2/segments > $W/segments_nat_train12_all
$EPD -I $MK $W/segments_nat_train12_all $A/data/si_train12/tag $A/data/si_train12/text $S $V $A/data/si_train12_gs || exit 1
$EPD -I $MK $E/nat_dev/segments $A/data/si_dev/tag $A/data/si_dev/text $A/data/si_dev/wav.scp $W/vad_nat_dev $A/data/si_dev_gs || exit 1
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; do sleep 300; done
echo "=== $(date) 学び直し"
export ENC=espnet:$EA/valid.loss.ave.pth ESP_ASR1=$A ASR1=$A GTCONF=$EA/config.yaml NCLS=2 TEXT_LANG=en
if [ ! -e $O.done ]; then
  (cd ~/2026/work/encac_libri; PYTHONPATH=$HOME/2025/espnet PYTORCH_ALLOC_CONF=expandable_segments:True CLIP=1 MAXSEC=12 CTCW=1.0 $ESP train_ac.py $O --epochs 3 --lr 5e-4 \
    --train si_train12_gs --valid si_dev_gs --bpe $A/data/en_token_list/bpe_unigram500/bpe.model --bs 4 --acc 16 > $O.log 2>&1) && echo 終わり $(date) > $O.done || { echo "$(date) 学習に失敗"; exit 1; }
fi
tail -n 2 $O.log
(cd ~/2026/work/encac_libri; PYTHONPATH=$HOME/2025/espnet OMP_NUM_THREADS=2 $ESP export_encac_libri.py $O/best.pt $P/$Wt 2>&1 | grep -v Flash) || exit 1
(cd $P; sed "s/P(継続)・P(完了)・P(相槌) の差の最大 {d\[0\]:.2e}・{d\[1\]:.2e}・{d\[2\]:.2e}/クラスごとの差の最大 {d}/" tools/check_encac.py > tools/kobori_check_2cls_gs.py; \
  OMP_NUM_THREADS=2 $EPD tools/kobori_check_2cls_gs.py $Wt 2>&1 | grep -v Flash | tail -n 2; rm -f tools/kobori_check_2cls_gs.py)
for s in dev test; do
  o=$W/dump_nat_${s}_$N; S=$E/nat_$s/wav.scp
  [ -e $o.done ] && continue
  echo "=== $(date) 書き出し $s"
  (cd $P; for i in 0 1 2 3; do PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 $ESP $R/rt_dump.py --wav_scp $S --out $o --shard $i --nshard 4 --model encac --device cuda --encac $Wt --encac_cost $C --encac_ctx p0 > $W/log_dump_nat_${s}_${N}_$i.txt 2>&1 & done; wait)
  [ $(ls $o | grep -c "\.npz$") -eq $(wc -l < $S) ] && touch $o.done || { echo "書き出しが足りない $s"; exit 1; }
done
echo "=== $(date) 評価 $N"
(cd $L; nice $EPD rt_pick_x.py $W/nat_dev_data $W/vad_nat_dev $W/dump_nat_dev_$N $W/nat_test_data $W/vad_nat_test $W/dump_nat_test_$N > $W/pickx_nat_$N.txt 2>&1)
(cd $L; nice $EPD $R/paper_metrics.py $W/nat_dev_data $W/dump_nat_dev_$N $W/nat_test_data $W/dump_nat_test_$N > $W/paper_metrics_nat_$N.txt 2>&1)
tail -n 2 paper_metrics_nat_$N.txt
echo "=== $(date) 規則 1 だけの評価"
(cd $L; MISS=1 KINDS=only1 nice $EPD rt_pct_en_1206.py 提案手法 /dev/null $W/nat_dev_data $W/vad_nat_dev $W/dump_nat_dev_$N $W/nat_test_data $W/vad_nat_test $W/dump_nat_test_$N $W/pct_nat_$N.npz > $W/pct_nat_$N.txt 2> $W/pct_nat_$N.err)
grep only1 pct_nat_$N.txt
echo "=== $(date) すべて終わり"; touch run_si_chain3_gs_1209.done
