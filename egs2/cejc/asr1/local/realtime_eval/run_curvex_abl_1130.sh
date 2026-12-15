#!/bin/bash
# 2026-11-30：アブレーションを表 6.2 と同じ選び方（rt_curve_x.py）で当て直す．学習はしない．CPU だけ．
# 先に提案手法を作り直して既存の curvex_espmk1gs.txt と一致するかを確かめる（_check）．
cd /home/kobori/2026/work/from_silver10_1120/2026/work/rt_eval_20261102
for n in espmk1gs:/home/kobori/2026/work/from_silver10_1120/2026/work/rt_eval_20261102 espmk1gsnoaux:/home/kobori/2026/work/rt_eval_20261102 espmk1gsfz:/home/kobori/2026/work/rt_eval_20261102; do
  m=${n%%:*}; d=${n#*:}; o=/home/kobori/2026/work/rt_eval_20261102/curvex_$m.txt; [ $m = espmk1gs ] && o=/home/kobori/2026/work/rt_eval_20261102/curvex_espmk1gs_check1130.txt
  nice /home/kobori/anaconda3/envs/epd/bin/python rt_curve_x.py /home/kobori/2025/espnet/egs2/cejc/asr1/data/dev_g /home/kobori/2025/espnet/egs2/cejc/asr1/tt_analysis/vad_silero/dev_g $d/dump_dev_g_$m /home/kobori/2025/espnet/egs2/cejc/asr1/data/eval_g /home/kobori/2025/espnet/egs2/cejc/asr1/tt_analysis/vad_silero/eval_g $d/dump_eval_g_$m > $o 2> $o.err
done
echo done > /home/kobori/2026/work/rt_eval_20261102/run_curvex_abl_1130.done
