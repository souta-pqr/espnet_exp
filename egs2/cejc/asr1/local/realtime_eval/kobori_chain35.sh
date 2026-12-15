#!/bin/bash
# 2026-11-28 silver13：train_gs で学び直した Easy Turn（exp/easyturn_gs_20261128）のスコアを，提案手法と同じ入力の範囲（今の声のかたまりだけ・
# 最後の 12 秒まで．--et_ctx p0 --et_maxs 12）で開発・評価データの全部に書き出す（rt_dump．応答はさせない）．GPU のサーバ 4 つ・4 並列．
D=~/2026/work/rt_eval_20261102; R=~/2026/work/exp-realtime-epd-pool; A=~/2025/espnet/egs2/cejc/asr1
until [ -e $A/exp/easyturn_gs_20261128.done ]; do sleep 120; done
cd $R
P=""
for p in 8791 8792 8793 8794; do
  setsid nohup ~/anaconda3/envs/easyturn/bin/python tools/et_server.py --ckpt $A/exp/easyturn_gs_20261128/best.pt --port $p > $D/log_etsrv_$p.txt 2>&1 < /dev/null &
  P="$P $!"
done
for p in 8791 8792 8793 8794; do until curl -s -o /dev/null -X POST --data-binary "" http://127.0.0.1:$p/transcribe; do sleep 10; done; done
echo "=== $(date) サーバが立った（$P）"
for d in dev_g eval_g; do
  O=${d}_etgs; S=$A/data/$d/wav.scp
  [ -e $D/dump_$O.done ] && continue
  echo "=== $(date) $O"
  Q=""
  for i in 0 1 2 3; do
    OMP_NUM_THREADS=2 ~/anaconda3/envs/epd/bin/python $D/rt_dump.py --wav_scp $S --out $D/dump_$O --shard $i --nshard 4 --model easy_turn_ft --et_url http://127.0.0.1:879$((i + 1)) --et_ctx p0 --et_maxs 12 >> $D/log_dump_${O}_$i.txt 2>&1 &
    Q="$Q $!"
  done
  wait $Q   # サーバも子なので，書き出しだけを待つ
  n=$(ls $D/dump_$O | grep -c "^[^.]*\.npz$")
  if [ "$n" -eq "$(wc -l < $S)" ]; then echo 終わり $(date) > $D/dump_$O.done; else echo "書けたのは $n 録音"; fi
done
kill $P
echo 終わり $(date) > $D/chain35.done
