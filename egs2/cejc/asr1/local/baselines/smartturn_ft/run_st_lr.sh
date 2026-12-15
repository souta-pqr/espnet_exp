#!/bin/bash
# 2026-12-01 silver13：Smart Turn を学習率 1e-4・2e-5 で学び直す（元は 5e-5．exp/smartturn_gs_20261128，開発の F1 0.8238）．ほかは同じ（train_gs・区間末の 0〜+2 秒・4 エポック・余弦で減衰）．
# Easy Turn 4 エポックは検証の損失が 2 エポックより悪かった（0.6291 と 0.6183）ので，その書き出しは止めた（ユーザ 12/1）．
A=~/2025/espnet/egs2/cejc/asr1
cd ~/2026/work/smartturn_gs13
for lr in 1e-4 2e-5; do
  O=$A/exp/smartturn_gs13_lr${lr}_20261201; mkdir -p $O
  echo "=== $(date) lr $lr"
  OMP_NUM_THREADS=2 ~/anaconda3/envs/llm/bin/python train_st_gs13.py $O --lr $lr --workers 10 > $O/train.log 2>&1 || echo "=== $(date) lr $lr 止まった"
done
echo 終わり $(date) > run_st_lr.done; echo "=== $(date) 終わり"
