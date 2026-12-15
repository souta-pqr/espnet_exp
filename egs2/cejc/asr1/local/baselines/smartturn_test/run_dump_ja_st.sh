#!/bin/bash
# run_dump_ja2.sh の Smart Turn は espnet の環境に transformers が無く失敗した → CEJC のときと同じ epd の環境で流す（2026-11-30）
cd ~/2026/work/exp-realtime-epd-pool
D=~/2026/work/rt_eval_20261102; T=~/2026/work/smartturn_test; S=$T/ja_wav.scp
PY=~/anaconda3/envs/epd/bin/python
run() { O=$1; K=$2; shift 2
  [ -e $T/dump_$O.done ] && return
  for i in $(seq 0 $((K - 1))); do OMP_NUM_THREADS=1 $PY $D/rt_dump.py --wav_scp $S --out $T/dump_$O --shard $i --nshard $K --threads 1 "$@" >> $T/log_dump_${O}_$i.txt 2>&1 & done
  wait; n=$(ls $T/dump_$O | grep -c npz$); echo "$(date) $O $n" >> $T/run_dump_ja.log; [ $n -eq 834 ] && touch $T/dump_$O.done; }
run stgs 2 --model smart_turn_ft --smart_ft weights/smartturn_gs.pth --smart_ctx p0 &
run stpub 2 --model smart_turn --smart_ctx p0 &
wait
