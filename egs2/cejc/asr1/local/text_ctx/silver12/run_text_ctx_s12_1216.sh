#!/bin/bash
# 2026-12-14：silver12（ユーザ「誰も使っていないので，数日かかるものでもいい．途中で開けるかもしれない」）．run_text_ctx_s12_1215.sh の後に流す．
#   話し言葉に慣らす事前学習（text_ctx_dapt.py）：r32pre（89.4%）が r32（88.9%）を上回った理由が「話し言葉に慣れたこと」かを確かめ，
#   CSJ の書き起こし（90.9 万区間）を足してさらに伸びるかを見る．比べる元：r32 88.9・r32pre 89.4・r2 89.0・r2asr 80.0（eval の BA）．
#   1. dapt_c ：CEJC の学習データだけで 3 エポック（r32pre と同じデータ．目的だけ違う）
#   2. dapt_cs：CEJC ×2 ＋ CSJ で 2 エポック
#   3. それぞれから r32（文字のまま 32 区間）・r2，音声認識の結果で測る r2（--eval_text），乱数違い
# 起動（silver12）：cd $W && setsid nohup bash run_text_ctx_s12_1216.sh > run_text_ctx_s12_1216.log 2>&1 < /dev/null &
W=/autofs/diamond5/share/users/kobori/text_ctx_s12
cd $W
export HF_HOME=/autofs/diamond5/share/cache/huggingface HF_HUB_OFFLINE=1
PY=~/anaconda3/envs/llm/bin/python
until [ -e run_text_ctx_s12_1215.done ]; do sleep 60; done
pre() {  # 名前 引数…
  local n=$1; shift
  [ -e $n/enc.pt ] && return
  echo "=== $(date) $n $*"
  $PY text_ctx_dapt.py $n "$@" > $n.log 2>&1 || { echo "$n に失敗"; tail -n 5 $n.log; return 1; }
  grep -E "^学習前|^\[更新|^完了" $n.log | tail -n 3
}
run() {  # 名前 引数…
  local n=$1; shift
  [ -e $n/result.json ] && return
  echo "=== $(date) $n $*"
  $PY text_ctx.py $n --data $W/data "$@" > $n.log 2>&1 || { echo "$n に失敗"; tail -n 5 $n.log | grep -v "入力の例"; return; }
  grep -E "^(dev|eval)：|^完了" $n.log
}
A=$W/data/asr_eval_g/text
pre dapt_c  --src train_gx:1 --epochs 3
pre dapt_cs --src train_gx:2,csj_train:1 --epochs 2
[ -e dapt_c/enc.pt ]  && run r32dc     --raw 32 --acc 2 --init dapt_c/enc.pt
[ -e dapt_cs/enc.pt ] && run r32dcs    --raw 32 --acc 2 --init dapt_cs/enc.pt
[ -e dapt_cs/enc.pt ] && run r2dcs     --raw 2 --init dapt_cs/enc.pt
[ -e dapt_cs/enc.pt ] && run r2dcsasr  --raw 2 --init dapt_cs/enc.pt --eval_text $A
[ -e dapt_c/enc.pt ]  && run r2dcasr   --raw 2 --init dapt_c/enc.pt --eval_text $A
[ -e dapt_cs/enc.pt ] && run r32dcss1  --raw 32 --acc 2 --init dapt_cs/enc.pt --seed 1
[ -e dapt_c/enc.pt ]  && run r32dcs1   --raw 32 --acc 2 --init dapt_c/enc.pt --seed 1
echo "=== $(date) すべて終わり"; touch run_text_ctx_s12_1216.done
