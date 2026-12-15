#!/bin/bash
# 2026-12-12（ユーザ「藤江先生が使っているので，影響ない範囲で使って」）：silver13 の GPU にほかの人のプロセスがある間，自分の学習（espnet2.bin.asr_train）を
#   一時停止（SIGSTOP）し，いなくなったら再開（SIGCONT）する．ほかの人のプロセスは読むだけで，何もしない．
#   run_si_asr_all_1212.sh から起動される．止めるときは自分のこのスクリプトの PID を kill する（学習は再開してから終わる）．
others() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user= -p $p; done | grep -v -x kobori | head -1; }
mine() { pgrep -u kobori -f "espnet2.bin.asr_train" ; }
paused=0
trap '[ $paused = 1 ] && for p in $(mine); do kill -CONT $p; done; exit 0' TERM INT
while :; do
  o=$(others)
  if [ -n "$o" ] && [ $paused = 0 ] && [ -n "$(mine)" ]; then
    for p in $(mine); do kill -STOP $p; done; paused=1
    echo "$(date) $o の GPU のプロセスがあるので学習を止めた（GPU メモリ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)）"
  elif [ -z "$o" ] && [ $paused = 1 ]; then
    for p in $(mine); do kill -CONT $p; done; paused=0
    echo "$(date) ほかの人の GPU のプロセスがなくなったので再開した"
  fi
  sleep 20
done
