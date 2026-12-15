#!/bin/bash
# 2026-11-28 silver13：（バッチ 16 では長い区間でメモリ不足 → 8 × 蓄積 8 で同じ実効バッチ 64）Easy Turn を提案手法と同じ train_gs・同じ入力の長さ（12 秒まで）で学び直す．ほかの設定は easyturn_ft_20261101 と同じ．
A=~/2025/espnet/egs2/cejc/asr1; O=$A/exp/easyturn_gs_20261128
cd ~/2026/work/easy_turn/cejc
echo "=== $(date) 始める．GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ~/anaconda3/envs/easyturn/bin/python train_et.py $O --train train_gs --maxsec 12 --bs 8 --acc 8 > $O.log 2>&1 || { echo "=== $(date) 止まった"; exit 1; }
echo 終わり $(date) > $O.done; echo "=== $(date) 終わり"
