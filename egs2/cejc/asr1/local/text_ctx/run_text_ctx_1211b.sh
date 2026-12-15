#!/bin/bash
# 2026-12-11 22:10：run_text_ctx_1211.sh で c32g1・r2c30g1 が GPU のメモリ不足で落ちた（Whisper-medium の評価の書き出しと同じ GPU に並べたため．書き出しも同じ理由で 1298 中 277 件が落ちた）．
#   並べずに 1 本ずつ流す：①Whisper-medium の書き出しと評価の続き（run_si_chain7_wmed_1211.sh をもう一度．学習は済んでいるので飛ばす．書き出し済みの区間も飛ばす）
#   ②c32g1・r2c30g1 を --acc 4（8 区間ずつ 4 回に分けて勾配をためる．1 回の更新の区間数は 32 のまま）で流し直す
# 起動（silver13）：cd ~/2026/work/text_ctx && setsid nohup bash run_text_ctx_1211b.sh > run_text_ctx_1211b.log 2>&1 < /dev/null &
echo "=== $(date) Whisper-medium の評価の続き"
(cd ~/2026/work/si_eval && bash /autofs/diamond5/share/users/kobori/seamless_check/run_si_chain7_wmed_1211.sh >> run_si_chain7_wmed_1211.log 2>&1 < /dev/null)
tail -n 4 ~/2026/work/si_eval/run_si_chain7_wmed_1211.log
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
run c32g1 --raw 0 --cmp 32 --group 1 --acc 4
run r2c30g1 --raw 2 --cmp 30 --group 1 --acc 4
echo "=== $(date) すべて終わり"; touch run_text_ctx_1211b.done
