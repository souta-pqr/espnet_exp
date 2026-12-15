#!/bin/bash
# Smart Turn の日本語のテストデータ（834 件，末尾に 1 秒の無音）を，CEJC と同じ実時間の枠組みで流してスコアを書き出す（2026-11-30）．
# GPU は gemma が使っているので CPU で流す（計算時間は表 C から取るので，スコアは GPU のときと同じ）．
cd ~/2026/work/exp-realtime-epd-pool
D=~/2026/work/rt_eval_20261102; T=~/2026/work/smartturn_test; S=$T/ja_wav.scp
C=1:0.01,2:0.011,5:0.0134,10:0.0259,20:0.0529,30:0.0785,45:0.1179,60:0.1549,90:0.2328
PY=~/anaconda3/envs/espnet/bin/python
run() { O=$1; shift
  [ -e $T/dump_$O.done ] && return
  for i in 0 1 2 3; do OMP_NUM_THREADS=2 $PY $D/rt_dump.py --wav_scp $S --out $T/dump_$O --shard $i --nshard 4 "$@" >> $T/log_dump_${O}_$i.txt 2>&1 & done
  wait; echo "$(date) $O $(ls $T/dump_$O | grep -c npz$)" | tee -a $T/run_dump_ja.log; touch $T/dump_$O.done; }
run espmk1gs --model encac --device cpu --encac ~/2026/work/from_silver10_1120/2026/work/exp-realtime-epd/weights/encac_espmk1gs.pt --encac_cost $C --encac_ctx p0
run stgs --model smart_turn_ft --smart_ft weights/smartturn_gs.pth --smart_ctx p0
run stpub --model smart_turn --smart_ctx p0
echo 終わり | tee -a $T/run_dump_ja.log
