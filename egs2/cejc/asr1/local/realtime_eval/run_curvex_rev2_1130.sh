#!/bin/bash
# 2026-11-30：修論 5.5 節・7.1 節の「エンコーダを固定した実験」の数字を，表 6.2 と同じ選び方（rt_curve_x.py）でそろえる．学習はしない．CPU だけ．
#   どれも書き起こしの発話で切った学習データ（train_gx）で学習したもの（espmk1 と同じ条件）
#   proposed_new：エンコーダ固定＋Transformer 2 層（11/12 までの提案手法．--no_past）
#   espmfz      ：エンコーダ固定＋フレームの平均＋線形層
A=/home/kobori/2025/espnet/egs2/cejc/asr1; V=$A/tt_analysis/vad_silero; Y=/home/kobori/2026/work/rt_eval_20261102; X=/home/kobori/2026/work/from_silver10_1120/2026/work/rt_eval_20261102
cd $X
for m in proposed_new espmfz; do
  o=$Y/curvex_$m.txt
  nice ~/anaconda3/envs/epd/bin/python rt_curve_x.py $A/data/dev_g $V/dev_g $Y/dump_dev_g_$m $A/data/eval_g $V/eval_g $Y/dump_eval_g_$m > $o 2> $o.err
done
echo done > $Y/run_curvex_rev2_1130.done
