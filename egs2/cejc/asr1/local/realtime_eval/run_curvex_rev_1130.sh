#!/bin/bash
# 2026-11-30：修論 5.5 節の数字を表 6.2 と同じ選び方（rt_curve_x.py）でそろえる．学習はしない．CPU だけ．
#   espmk1    ：書き起こしの発話で切った学習データ（train_gx）．ほかは提案手法と同じ
#   espmk1gsl6：入力を発話区間末の前 6 秒に縮めた版
A=/home/kobori/2025/espnet/egs2/cejc/asr1; V=$A/tt_analysis/vad_silero; Y=/home/kobori/2026/work/rt_eval_20261102; X=/home/kobori/2026/work/from_silver10_1120/2026/work/rt_eval_20261102
cd $X
for n in espmk1:$Y espmk1gsl6:$X; do
  m=${n%%:*}; d=${n#*:}; o=$Y/curvex_$m.txt
  nice ~/anaconda3/envs/epd/bin/python rt_curve_x.py $A/data/dev_g $V/dev_g $d/dump_dev_g_$m $A/data/eval_g $V/eval_g $d/dump_eval_g_$m > $o 2> $o.err
done
echo done > $Y/run_curvex_rev_1130.done
