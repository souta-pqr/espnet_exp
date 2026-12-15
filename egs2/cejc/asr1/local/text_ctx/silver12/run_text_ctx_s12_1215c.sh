#!/bin/bash
# 2026-12-15 8:40：silver12．音声認識の誤りに強い文字のモデルの準備（数時間）の間に GPU を空けないための短い実験．
#   話し言葉に慣らす事前学習（dapt_cs）が，判定する発話だけ（r0．元 88.2%・音声認識の結果で 79.5%）でも効くかと，直前 2 区間の乱数違い
W=/autofs/diamond5/share/users/kobori/text_ctx_s12
cd $W
export HF_HOME=/autofs/diamond5/share/cache/huggingface HF_HUB_OFFLINE=1
PY=~/anaconda3/envs/llm/bin/python
run() {
  local n=$1; shift
  [ -e $n/result.json ] && return
  echo "=== $(date) $n $*"
  $PY text_ctx.py $n --data $W/data "$@" > $n.log 2>&1 || { echo "$n に失敗"; tail -n 5 $n.log | grep -v "入力の例"; return; }
  grep -E "^(dev|eval)：|^完了" $n.log
}
A=$W/data/asr_eval_g/text
run r0dcs    --raw 0 --init dapt_cs/enc.pt
run r0dcsasr --raw 0 --init dapt_cs/enc.pt --eval_text $A
run r2dcss1  --raw 2 --init dapt_cs/enc.pt --seed 1
run r2s1     --raw 2 --seed 1
echo "=== $(date) すべて終わり"; touch run_text_ctx_s12_1215c.done
