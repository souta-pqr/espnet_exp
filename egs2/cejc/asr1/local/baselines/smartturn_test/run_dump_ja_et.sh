#!/bin/bash
# Smart Turn の日本語のテストデータ（834 件，末尾に 1 秒の無音）を，学び直した Easy Turn で流す（2026-11-30．kobori_chain36.sh と同じ設定：--et_ctx p0 --et_maxs 12）
T=~/2026/work/smartturn_test; D=~/2026/work/rt_eval_20261102; R=~/2026/work/exp-realtime-epd-pool; A=~/2025/espnet/egs2/cejc/asr1
S=$T/ja_wav.scp; O=etgs; K=4; PORTS="8791 8792 8793 8794"
cd $R
P=""
for p in $PORTS; do
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 setsid nohup ~/anaconda3/envs/easyturn/bin/python tools/et_server.py --ckpt $A/exp/easyturn_gs_20261128/best.pt --port $p > $T/log_etsrv_$p.txt 2>&1 < /dev/null &
  P="$P $!"
done
for p in $PORTS; do until curl -s -o /dev/null -X POST --data-binary "" http://127.0.0.1:$p/transcribe; do sleep 10; done; done
echo "$(date) サーバが立った" >> $T/run_dump_ja.log
Q=""
for i in $(seq 0 $((K - 1))); do
  OMP_NUM_THREADS=2 ~/anaconda3/envs/epd/bin/python $D/rt_dump.py --wav_scp $S --out $T/dump_$O --shard $i --nshard $K --model easy_turn_ft --et_url http://127.0.0.1:879$((i + 1)) --et_ctx p0 --et_maxs 12 >> $T/log_dump_${O}_$i.txt 2>&1 &
  Q="$Q $!"
done
wait $Q
n=$(ls $T/dump_$O | grep -c npz$); echo "$(date) $O $n" >> $T/run_dump_ja.log; [ $n -eq 834 ] && touch $T/dump_$O.done
kill $P
