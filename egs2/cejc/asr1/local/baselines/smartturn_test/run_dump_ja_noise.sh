#!/bin/bash
# 末尾の無音が値 0 のままだと提案手法に不利かを確かめる：全体に約 −60 dB の雑音を足した 200 件（2026-11-30）
cd ~/2026/work/exp-realtime-epd-pool
D=~/2026/work/rt_eval_20261102; T=~/2026/work/smartturn_test; S=$T/ja_wav_n200.scp
C=1:0.01,2:0.011,5:0.0134,10:0.0259,20:0.0529,30:0.0785,45:0.1179,60:0.1549,90:0.2328
for i in 0 1 2 3 4 5; do OMP_NUM_THREADS=2 ~/anaconda3/envs/espnet/bin/python $D/rt_dump.py --wav_scp $S --out $T/dump_n200_espmk1gs --shard $i --nshard 6 --threads 2 --model encac --device cpu --encac ~/2026/work/from_silver10_1120/2026/work/exp-realtime-epd/weights/encac_espmk1gs.pt --encac_cost $C --encac_ctx p0 >> $T/log_dump_n200_$i.txt 2>&1 & done
for i in 0 1; do OMP_NUM_THREADS=1 ~/anaconda3/envs/epd/bin/python $D/rt_dump.py --wav_scp $S --out $T/dump_n200_stgs --shard $i --nshard 2 --threads 1 --model smart_turn_ft --smart_ft weights/smartturn_gs.pth --smart_ctx p0 >> $T/log_dump_n200st_$i.txt 2>&1 & done
wait; touch $T/dump_n200.done
