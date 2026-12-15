#!/bin/bash
# 2026-12-03 夜：提案手法を espmk1gsclip（学習の入力を次の区間の頭の手前で切った版）に替える（ユーザ了承）．
# 報告書 1204 の提案手法の値を同じスクリプト・同じ条件で作り直す．書き終えたものは飛ばす．
#   1. 2 人の会話の録音（recs_*_g2.txt）の dump へのリンク
#   2. Smart Turn の日本語のテストデータの書き出し（GPU）
#   3. 比較の曲線（rt_curve_x.py）・2 人の会話の選び直し（NOBC=1）・論文の評価項目（共通の区間・2 人の会話・maai の条件・フィラー）・cut-in の分布
# 起動：setsid nohup bash kobori_clip_report_1203.sh > kobori_clip_report_1203.out 2>&1 < /dev/null &
set -u
A=/home/kobori/2025/espnet/egs2/cejc/asr1; V=$A/tt_analysis/vad_silero
D=/home/kobori/2026/work/rt_eval_20261102; X=/home/kobori/2026/work/from_silver10_1120/2026/work/rt_eval_20261102
P=/home/kobori/2026/work/exp-realtime-epd-pool; T=/home/kobori/2026/work/smartturn_test
EPD=/home/kobori/anaconda3/envs/epd/bin/python; ESP=/home/kobori/anaconda3/envs/espnet/bin/python
C=1:0.01,2:0.011,5:0.0134,10:0.0259,20:0.0529,30:0.0785,45:0.1179,60:0.1549,90:0.2328
N=espmk1gsclip

echo "=== $(date) 1. 2 人の会話のリンク"
for d in dev eval; do
  mkdir -p $D/dump_${d}_g2_$N
  while read r; do ln -sf $D/dump_${d}_g_$N/$r.npz $D/dump_${d}_g2_$N/$r.npz; done < $D/recs_${d}_g2.txt
  echo "$d：$(ls $D/dump_${d}_g2_$N | wc -l) 本（$(ls $D/dump_${d}_g2_espmk1gs | wc -l) 本と同じはず）"
done

echo "=== $(date) 2. Smart Turn のテストデータ（GPU）"
if [ ! -e $T/dump_$N.done ]; then
  (cd $P; for i in 0 1 2 3; do PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 $ESP $D/rt_dump.py --wav_scp $T/ja_wav.scp --out $T/dump_$N \
     --shard $i --nshard 4 --model encac --device cuda --encac weights/encac_$N.pt --encac_cost $C --encac_ctx p0 > $T/log_dump_${N}_$i.txt 2>&1 & done; wait)
  n=$(ls $T/dump_$N | grep -c npz$); echo "$n / 834"; [ $n -eq 834 ] && touch $T/dump_$N.done
fi
(cd $T; nice $EPD st_ja_metrics.py ja.tsv 提案手法=dump_$N 提案手法_切る前=dump_espmk1gs > st_ja_metrics_$N.txt 2>&1)

echo "=== $(date) 3. CPU の評価（並列）"
(cd $X; nice $EPD rt_curve_x.py $A/data/dev_g $V/dev_g $D/dump_dev_g_$N $A/data/eval_g $V/eval_g $D/dump_eval_g_$N > $D/curvex_$N.txt 2> $D/curvex_$N.txt.err) &
(cd $X; NOBC=1 nice $EPD rt_pick_x.py $A/data/dev_g $V/dev_g $D/dump_dev_g2_$N $A/data/eval_g $V/eval_g $D/dump_eval_g2_$N > $D/pickxnobc_g2_$N.txt 2>&1) &
(cd $D; for m in $N espmk1gs; do nice $EPD paper_metrics.py $A/data/dev_g $D/dump_dev_g2_$m $A/data/eval_g $D/dump_eval_g2_$m --pairs > $D/paper_metrics_g2_$m.txt 2>&1; done) &
(cd $D; nice $EPD sh_maai.py $A/data/eval_g 提案手法=$D/dump_eval_g2_$N 提案手法_切る前=$D/dump_eval_g2_espmk1gs > $D/sh_maai_$N.txt 2>&1) &
(cd $D; nice $EPD paper_metrics_common.py $A/data/eval_g 提案手法=$D/dump_eval_g_$N SmartTurn=$D/dump_eval_g_stgs EasyTurn=$D/dump_eval_g_etgs > $D/paper_metrics_common_$N.txt 2>&1) &
(cd $D; nice $EPD filler_cejc.py $A/data/eval_g 提案手法=$D/dump_eval_g_$N > $D/filler_cejc_$N.txt 2>&1) &
(cd ~/2026/work/rt_cut1202; nice $EPD cutin_dist2.py $A/data/eval_g $V/eval_g cutin_eval_cap7_$N.npz "提案手法=$D/dump_eval_g_$N|0.4,0.66,2.5,0.5,None,None" > cutin_$N.txt 2>&1) &
wait
echo "=== $(date) すべて終わり"; touch $D/kobori_clip_report_1203.done
