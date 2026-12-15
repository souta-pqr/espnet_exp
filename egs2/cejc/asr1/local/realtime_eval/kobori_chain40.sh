#!/bin/bash
# 2026-11-30 silver13：比較手法の学習の設定を変えて選ぶ（ユーザの許可 11/30）．GPU を取り合わないよう順に流す．
# 1. Easy Turn 4 エポック（run_et_gs4.sh．先に起動済み）が終わるのを待つ
# 2. その重みで開発・評価データを逐次入力して書き出す（kobori_chain36.sh と同じ形．dump_{dev,eval}_g_etgs4）
# 3. 比較手法と同じ選び方（rt_curve_x.py）→ curvex_etgs4.txt
# 4. Smart Turn を学習率 1e-4・2e-5 で学び直す（元は 5e-5．smartturn_gs13/train_st_gs13.py）
D=~/2026/work/rt_eval_20261102; R=~/2026/work/exp-realtime-epd-pool; A=~/2025/espnet/egs2/cejc/asr1
X=~/2026/work/from_silver10_1120/2026/work/rt_eval_20261102; V=$A/tt_analysis/vad_silero
CK=$A/exp/easyturn_gs4_20261130
echo "=== $(date) Easy Turn の学習を待つ"
until [ -e $CK.done ]; do pgrep -f "[t]rain_et.py $CK" > /dev/null || { [ -e $CK.done ] || { echo "=== $(date) Easy Turn の学習が止まった"; exit 1; }; }; sleep 300; done
echo "=== $(date) Easy Turn の学習が終わった"
K=5; PORTS="8791 8792 8793 8794 8795"
cd $R
P=""
for p in $PORTS; do
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 setsid nohup ~/anaconda3/envs/easyturn/bin/python tools/et_server.py --ckpt $CK/best.pt --port $p > $D/log_etsrv4_$p.txt 2>&1 < /dev/null &
  P="$P $!"
done
for p in $PORTS; do until curl -s -o /dev/null -X POST --data-binary "" http://127.0.0.1:$p/transcribe; do sleep 10; done; done
echo "=== $(date) サーバが立った（$P）"
for d in dev_g eval_g; do
  O=${d}_etgs4; S=$A/data/$d/wav.scp
  [ -e $D/dump_$O.done ] && continue
  echo "=== $(date) $O"
  Q=""
  for i in $(seq 0 $((K - 1))); do
    OMP_NUM_THREADS=2 ~/anaconda3/envs/epd/bin/python $D/rt_dump.py --wav_scp $S --out $D/dump_$O --shard $i --nshard $K --model easy_turn_ft --et_url http://127.0.0.1:879$((i + 1)) --et_ctx p0 --et_maxs 12 >> $D/log_dump_${O}_$i.txt 2>&1 &
    Q="$Q $!"
  done
  wait $Q
  n=$(ls $D/dump_$O | grep -c "^[^.]*\.npz$")
  if [ "$n" -eq "$(wc -l < $S)" ]; then echo 終わり $(date) > $D/dump_$O.done; else echo "書けたのは $n 録音"; fi
done
kill $P
echo "=== $(date) 書き出しが終わった．選び方を当てる"
cd $X
nice ~/anaconda3/envs/epd/bin/python rt_curve_x.py $A/data/dev_g $V/dev_g $D/dump_dev_g_etgs4 $A/data/eval_g $V/eval_g $D/dump_eval_g_etgs4 > $D/curvex_etgs4.txt 2> $D/curvex_etgs4.txt.err
echo "=== $(date) Smart Turn"
cd ~/2026/work/smartturn_gs13
for lr in 1e-4 2e-5; do
  O=$A/exp/smartturn_gs13_lr${lr}_20261130; mkdir -p $O
  echo "=== $(date) Smart Turn lr $lr"
  OMP_NUM_THREADS=2 ~/anaconda3/envs/llm/bin/python train_st_gs13.py $O --lr $lr --workers 10 > $O/train.log 2>&1 || echo "=== $(date) lr $lr 止まった"
done
echo 終わり $(date) > $D/chain40.done
echo "=== $(date) 終わり"
