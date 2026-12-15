#!/bin/bash
# run_dump_ja.sh を並列 4 から増やした版（2026-11-30 6:00）．提案手法 6 並列と Smart Turn 2 種類を同時に流す．書き終えた録音は飛ばす．
cd ~/2026/work/exp-realtime-epd-pool
D=~/2026/work/rt_eval_20261102; T=~/2026/work/smartturn_test; S=$T/ja_wav.scp
C=1:0.01,2:0.011,5:0.0134,10:0.0259,20:0.0529,30:0.0785,45:0.1179,60:0.1549,90:0.2328
PY=~/anaconda3/envs/espnet/bin/python
run() { O=$1; K=$2; TH=$3; shift 3
  [ -e $T/dump_$O.done ] && return
  for i in $(seq 0 $((K - 1))); do OMP_NUM_THREADS=$TH $PY $D/rt_dump.py --wav_scp $S --out $T/dump_$O --shard $i --nshard $K --threads $TH "$@" >> $T/log_dump_${O}_$i.txt 2>&1 & done
  wait; n=$(ls $T/dump_$O | grep -c npz$); echo "$(date) $O $n" >> $T/run_dump_ja.log; [ $n -eq 834 ] && touch $T/dump_$O.done; }
run espmk1gs 6 2 --model encac --device cpu --encac ~/2026/work/from_silver10_1120/2026/work/exp-realtime-epd/weights/encac_espmk1gs.pt --encac_cost $C --encac_ctx p0 &
run stgs 2 1 --model smart_turn_ft --smart_ft weights/smartturn_gs.pth --smart_ctx p0 &
run stpub 2 1 --model smart_turn --smart_ctx p0 &
wait
echo 終わり >> $T/run_dump_ja.log
