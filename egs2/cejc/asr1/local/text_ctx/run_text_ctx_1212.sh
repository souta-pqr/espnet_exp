#!/bin/bash
# 2026-12-12 4:30（ユーザ「silver13 完了してます」）：音声認識の学習（run_si_asr_all_1211.sh）は Seamless のダウンロードの終わり（12/12 の夜の見込み）を待つので，その間に文字の実験の続きを 1 本ずつ流す．
#   なぜ：1 区間ずつ圧縮すると，学習の始めの損失が 0.96（文字だけは 0.34）と大きく，1 エポックで文字だけの版より悪かった（直前 2 区間＋30 区間で eval BA 0.861．直前 2 区間だけは 0.890）．
#     圧縮の中身が役に立たないのか，学びにくいだけなのかを分けたい．そこで --gate 1（圧縮したベクトルに 0 から学ぶ重み tanh(g) を掛け，始めは圧縮なしと同じ入力にする）で流し直す．
#   c2g1G：直前 2 区間を文字のままでなく 1 区間ずつ圧縮したら，文字のまま（r2）からどれだけ下がるか（圧縮で失う量）．
#   e3：1 エポックで足りているかを 3 エポックで確かめる（検証の損失は 1 エポックの終わりでもまだ下がっていた）．
#   名前の G＝ゲートつき．ダウンロードが終わって音声認識の学習が始まりそうなら，新しい条件は始めない．
# 起動（silver13）：cd ~/2026/work/text_ctx && setsid nohup bash run_text_ctx_1212.sh > run_text_ctx_1212.log 2>&1 < /dev/null &
cd ~/2026/work/text_ctx
export HF_HOME=/autofs/diamond5/share/cache/huggingface HF_HUB_OFFLINE=1
PY=~/anaconda3/envs/llm/bin/python
run() {  # 名前 引数…
  local n=$1; shift
  [ -e $n/result.json ] && return
  [ -e /autofs/diamond5/share/users/kobori/seamless_check/prep_nat_train13.done ] && { echo "$(date) ダウンロードが終わったので $n は始めない"; return; }
  echo "=== $(date) $n $*"
  $PY text_ctx.py $n "$@" > $n.log 2>&1 || { echo "$n に失敗"; tail -n 5 $n.log; return; }
  grep -E "ゲート" $n.log | tail -n 1
  grep -E "^(dev|eval)：" $n.log
}
run r2c30g1G --raw 2 --cmp 30 --group 1 --gate 1 --acc 4
run c2g1G    --raw 0 --cmp 2  --group 1 --gate 1
run c32g1G   --raw 0 --cmp 32 --group 1 --gate 1 --acc 4
run r2c30g5G --raw 2 --cmp 30 --group 5 --gate 1
run r0e3     --raw 0 --epochs 3
run r2e3     --raw 2 --epochs 3
run r2c30g1Ge3 --raw 2 --cmp 30 --group 1 --gate 1 --acc 4 --epochs 3
echo "=== $(date) すべて終わり"; touch run_text_ctx_1212.done
