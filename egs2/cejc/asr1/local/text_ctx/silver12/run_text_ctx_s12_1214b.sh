#!/bin/bash
# 2026-12-14：silver12（予約 12/14 〜20:00）．「自分:」「相手:」の印を外す版（--nospk 1）．比べる元は r32（88.9%）・r2（89.0%）．乱数は同じ 0
#   run_text_ctx_s12_1214.sh が終わってから始める（GPU 16 GB に 2 本は載らない）．20:00 までに終わらない見込みのものは始めない
# 起動（silver12）：cd $W && setsid nohup bash run_text_ctx_s12_1214b.sh > run_text_ctx_s12_1214b.log 2>&1 < /dev/null &
W=/autofs/diamond5/share/users/kobori/text_ctx_s12
cd $W
export HF_HOME=/autofs/diamond5/share/cache/huggingface HF_HUB_OFFLINE=1
PY=~/anaconda3/envs/llm/bin/python
END=$(date -d "2026-12-14 20:00" +%s)
until [ -e run_text_ctx_s12_1214.done ]; do sleep 60; done
run() {  # 名前 見込みの秒数 引数…
  local n=$1 est=$2; shift 2
  [ -e $n/result.json ] && return
  [ $(( $(date +%s) + est )) -le $END ] || { echo "=== $(date) $n は 20 時までに終わらないので始めない"; return; }
  echo "=== $(date) $n $*"
  timeout $(( END - $(date +%s) )) $PY text_ctx.py $n --data $W/data "$@" > $n.log 2>&1 || { echo "$n に失敗"; tail -n 5 $n.log | grep -v "入力の例"; return; }
  grep -E "^(dev|eval)：|^完了" $n.log
}
run r32nospk 4500 --raw 32 --acc 2 --nospk 1
run r2nospk  2700 --raw 2 --nospk 1
echo "=== $(date) すべて終わり"; touch run_text_ctx_s12_1214b.done
