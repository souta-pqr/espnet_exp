#!/bin/bash
# 2026-12-11（ユーザ「優先的に」）：正解の書き起こしでのテキストの上限と，過去の文脈の長さ・入れ方（文字のまま／圧縮）で検出精度がどう変わるか．
#   text_ctx.py（llm-jp-modernbert-base・train_gx を 1 エポック）を条件ごとに 1 本ずつ．Whisper-medium の学習（run_si_chain7）と同じ GPU で並べて流す．
#   名前：r<K>＝過去 K 区間を文字のまま，c<M>g<G>＝さらに古い M 区間を G 区間ずつ 1 つのベクトルに圧縮
# 起動（silver13）：cd ~/2026/work/text_ctx && setsid nohup bash run_text_ctx_1211.sh > run_text_ctx_1211.log 2>&1 < /dev/null &
cd ~/2026/work/text_ctx
export HF_HOME=/autofs/diamond5/share/cache/huggingface HF_HUB_OFFLINE=1
PY=~/anaconda3/envs/llm/bin/python
run() {  # 名前 引数…
  local n=$1; shift
  [ -e $n/result.json ] && return
  echo "=== $(date) $n $*"
  $PY text_ctx.py $n "$@" > $n.log 2>&1 || { echo "$n に失敗"; tail -n 5 $n.log; return; }
  grep -E "^(dev|eval)：" $n.log
}
run r0  --raw 0
run r1  --raw 1
run r2  --raw 2
run r4  --raw 4
run r8  --raw 8
run r16 --raw 16
run r32 --raw 32
run c32g1 --raw 0 --cmp 32 --group 1
run r2c30g1 --raw 2 --cmp 30 --group 1
run r2c30g5 --raw 2 --cmp 30 --group 5
run r4c60g10 --raw 4 --cmp 60 --group 10
echo "=== $(date) すべて終わり"; touch run_text_ctx_1211.done
