#!/bin/bash
# 2026-12-04 教授の指摘（パーセンタイル・5 秒を超える無音・閾値を下げない決め方・cut-in の累積）．rt_pct_1204.py．CPU で 2 本ずつ
# 起動：setsid nohup bash run_pct_1204.sh > run_pct_1204.out 2>&1 < /dev/null &
set -u
cd ~/2026/work/rt_cut1202
A=/home/kobori/2025/espnet/egs2/cejc/asr1; V=$A/tt_analysis/vad_silero; D=/home/kobori/2026/work/rt_eval_20261102
PY=/home/kobori/anaconda3/envs/epd/bin/python
run() { nice $PY rt_pct_1204.py "$1" $D/curvex_$2.txt $A/data/dev_g $V/dev_g $D/dump_dev_g_$3 $A/data/eval_g $V/eval_g $D/dump_eval_g_$3 pct_$2.npz > pct_$2.txt 2> pct_$2.err; }
echo "=== $(date)"
run 提案手法 espmk1gsclip espmk1gsclip & CONST=1 run "silero-vad のみ" silero espmk1gsclip & wait
echo "=== $(date)"
run "Smart Turn" stgs stgs & run "Easy Turn" etgs etgs & wait
echo "=== $(date) 終わり"; touch run_pct_1204.done
