#!/bin/bash
# 2026-11-30：修論の表 7.1 と 7.2 の分析を，今の提案手法と学び直した比較手法で数え直す（CPU だけ．学習しない）．
# 決め方は表 6.2 と同じ curvex_*.txt の上限 7% の行．rt_rule.py は rt_curve_x.py と同じもの（from_silver10_1120）．
A=/home/kobori/2025/espnet/egs2/cejc/asr1; S=/home/kobori/2026/work/from_silver10_1120/2026/work/rt_eval_20261102; R=/home/kobori/2026/work/rt_eval_20261102
PY=/home/kobori/anaconda3/envs/epd/bin/python
cd /home/kobori/2026/work/recount_1130
export OMP_NUM_THREADS=2
for x in "prop $S/dump_eval_g_espmk1gs 0.4,0.76,2.5,0.4,-,- 提案手法" "st $R/dump_eval_g_stgs 0.5,0.82,2.5,0.4,-,- Smart_Turn" "et $R/dump_eval_g_etgs 0.4,0.68,-,-,3.0,0.1 Easy_Turn"; do set -- $x
  nice $PY cutin_dist.py $A/data/eval_g $A/tt_analysis/vad_silero/eval_g $2 cutin_$1.npz "$4=rule:$3" > cutin_$1.txt 2>&1
  nice $PY ev2tsv.py $A/data/eval_g $A/tt_analysis/vad_silero/eval_g $2 $3 ev_$1 > ev_$1.log 2>&1
  nice $PY miss_breakdown.py $A/data/eval_g ev_$1 $A/tt_analysis/vad_silero/eval_g > miss_$1.txt 2>&1
done
echo done > run.done
