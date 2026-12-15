#!/bin/bash
# 規則 1 だけ・応答しなかった割合の上限なし（MISS=1 KINDS=only1）．pct2_<方式>
cd ~/2026/work/rt_cut1202
A=/home/kobori/2025/espnet/egs2/cejc/asr1; V=$A/tt_analysis/vad_silero; D=/home/kobori/2026/work/rt_eval_20261102
PY=/home/kobori/anaconda3/envs/epd/bin/python
run() { MISS=1 KINDS=only1 nice $PY rt_pct_1204.py "$1" $D/curvex_$2.txt $A/data/dev_g $V/dev_g $D/dump_dev_g_$2 $A/data/eval_g $V/eval_g $D/dump_eval_g_$2 pct2_$2.npz > pct2_$2.txt 2> pct2_$2.err; }
run 提案手法 espmk1gsclip & run "Smart Turn" stgs & wait
run "Easy Turn" etgs; touch run_pct2_1204.done
