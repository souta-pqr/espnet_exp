#!/bin/bash
# 2026-12-13：run_text_ctx_s12_1213.sh の続き．ユーザ「silver12 は少し過ぎてしまっても大丈夫」で，24 時の打ち切りを外した版．
#   今の c32memGpre（前のキューが起動した timeout つきの python）が終わるのを待ち，r32pre・c32memG を打ち切りなしで流す．
W=/autofs/diamond5/share/users/kobori/text_ctx_s12
cd $W
export HF_HOME=/autofs/diamond5/share/cache/huggingface HF_HUB_OFFLINE=1
PY=~/anaconda3/envs/llm/bin/python
while pgrep -u kobori -f "text_ctx.py c32memGpre" > /dev/null; do sleep 60; done
echo "=== $(date) c32memGpre が終わった"; grep -E "^(dev|eval)：|^完了" c32memGpre.log
run() {  # 名前 引数…
  local n=$1; shift
  [ -e $n/result.json ] && return
  echo "=== $(date) $n $*"
  $PY text_ctx.py $n --data $W/data "$@" > $n.log 2>&1 || { echo "$n に失敗"; tail -n 5 $n.log | grep -v "入力の例"; return; }
  grep -E "から始める" $n.log | tail -n 1
  grep -E "^(dev|eval)：|^完了" $n.log
}
run r32pre  --raw 32 --acc 2 --init pre_m4/comp.pt
run c32memG --raw 0 --cmp 32 --group 1 --gate 1 --acc 4 --pool mem --nmem 4
echo "=== $(date) すべて終わり"; touch run_text_ctx_s12_1213b.done
