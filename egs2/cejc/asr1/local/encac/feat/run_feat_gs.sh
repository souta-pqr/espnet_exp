#!/bin/bash
# 2026-12-04：新習志野で提案手法を学習するため，train_gs の fbank を作る（CPU 1 本．nice）
cd ~/2026/work/encac_feat
export PYTHONPATH=$HOME/2025/espnet
O=/autofs/diamond5/share/users/kobori/citgpu/feat_gs
nice -n 10 ~/anaconda3/envs/espnet/bin/python feat_dump.py train_gs $O/train_gs > feat_train_gs.log 2>&1 && touch $O/train_gs.done
