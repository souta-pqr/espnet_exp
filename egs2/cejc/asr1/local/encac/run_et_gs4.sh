#!/bin/bash
# 2026-11-30 silver13：Easy Turn の学び直しでエポックを 2 → 4 に増やす（2 エポックでは最後が最良だったため）．ほかは run_et_gs.sh と同じ（train_gs・12 秒まで・バッチ 8 × 蓄積 8・lr 5e-5・線形に減衰）．
A=~/2025/espnet/egs2/cejc/asr1; O=$A/exp/easyturn_gs4_20261130
cd ~/2026/work/easy_turn/cejc
echo "=== $(date) 始める．GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ~/anaconda3/envs/easyturn/bin/python train_et.py $O --train train_gs --maxsec 12 --bs 8 --acc 8 --epochs 4 > $O.log 2>&1 || { echo "=== $(date) 止まった"; exit 1; }
echo 終わり $(date) > $O.done; echo "=== $(date) 終わり"
