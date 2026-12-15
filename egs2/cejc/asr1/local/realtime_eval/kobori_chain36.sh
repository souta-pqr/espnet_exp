#!/bin/bash
# 2026-11-28 silver13：chain35 の立て直し．サーバ 4 つが 1 つあたり CPU 5〜7 コアを取り合い（ロード 52／20 コア），書き出しが実時間の 0.75 倍（4 並列で約 25 時間）だった．
# サーバのスレッドを 2 に絞り，サーバ・書き出しを 5 並列にする．中身は chain35 と同じ（--et_ctx p0 --et_maxs 12）．書けた録音は rt_dump.py が飛ばす．
D=~/2026/work/rt_eval_20261102; R=~/2026/work/exp-realtime-epd-pool; A=~/2025/espnet/egs2/cejc/asr1
K=5; PORTS="8791 8792 8793 8794 8795"
cd $R
P=""
for p in $PORTS; do
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 setsid nohup ~/anaconda3/envs/easyturn/bin/python tools/et_server.py --ckpt $A/exp/easyturn_gs_20261128/best.pt --port $p > $D/log_etsrv_$p.txt 2>&1 < /dev/null &
  P="$P $!"
done
for p in $PORTS; do until curl -s -o /dev/null -X POST --data-binary "" http://127.0.0.1:$p/transcribe; do sleep 10; done; done
echo "=== $(date) サーバが立った（$P）"
for d in dev_g eval_g; do
  O=${d}_etgs; S=$A/data/$d/wav.scp
  [ -e $D/dump_$O.done ] && continue
  echo "=== $(date) $O"
  Q=""
  for i in $(seq 0 $((K - 1))); do
    OMP_NUM_THREADS=2 ~/anaconda3/envs/epd/bin/python $D/rt_dump.py --wav_scp $S --out $D/dump_$O --shard $i --nshard $K --model easy_turn_ft --et_url http://127.0.0.1:879$((i + 1)) --et_ctx p0 --et_maxs 12 >> $D/log_dump_${O}_$i.txt 2>&1 &
    Q="$Q $!"
  done
  wait $Q   # サーバも子なので，書き出しだけを待つ
  n=$(ls $D/dump_$O | grep -c "^[^.]*\.npz$")
  if [ "$n" -eq "$(wc -l < $S)" ]; then echo 終わり $(date) > $D/dump_$O.done; else echo "書けたのは $n 録音"; fi
done
kill $P
echo 終わり $(date) > $D/chain36.done
