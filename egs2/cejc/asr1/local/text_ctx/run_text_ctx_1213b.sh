#!/bin/bash
# 2026-12-13（ユーザ「元の文を復元する事前学習」と「音声のモデルで過去を圧縮」の両方をやりたい）：文字のモデルの方．
#   run_text_ctx_1213.sh（取り出し方 3 通り＋乱数を変えた 2 本）が終わってから，1 本ずつ流す．
#   pre_m4      ：圧縮器（記憶トークン 4 つ）を，固定した ModernBERT が圧縮したベクトルと 7 割を隠した文から元の文を当てる形で事前学習する（ICAE・RetroMAE）
#   c32memGpre  ：その圧縮器から c32memG と同じ条件で学ぶ．c32memG（事前学習なし）と比べる
#   r32pre      ：同じ事前学習の重みから，文字のまま 32 区間（圧縮なし）で学ぶ．事前学習で CEJC の文に慣れただけの効果かを分ける対照
# 起動（silver13）：cd ~/2026/work/text_ctx && setsid nohup bash run_text_ctx_1213b.sh > run_text_ctx_1213b.log 2>&1 < /dev/null &
cd ~/2026/work/text_ctx
export HF_HOME=/autofs/diamond5/share/cache/huggingface HF_HUB_OFFLINE=1
PY=~/anaconda3/envs/llm/bin/python
until [ -e run_text_ctx_1213.done ]; do sleep 300; done
if [ ! -e pre_m4/comp.pt ]; then
  echo "=== $(date) pre_m4"
  $PY text_ctx_pre.py pre_m4 --nmem 4 --mask 0.7 > pre_m4.log 2>&1 || { echo "pre_m4 に失敗"; tail -n 5 pre_m4.log; exit 1; }
  grep -E "学習前|学習後|完了" pre_m4.log
fi
run() {  # 名前 引数…
  local n=$1; shift
  [ -e $n/result.json ] && return
  echo "=== $(date) $n $*"
  $PY text_ctx.py $n "$@" > $n.log 2>&1 || { echo "$n に失敗"; tail -n 5 $n.log | grep -v "入力の例"; return; }
  grep -E "から始める|ゲート" $n.log | tail -n 2
  grep -E "^(dev|eval)：" $n.log
}
run c32memGpre --raw 0 --cmp 32 --group 1 --gate 1 --acc 4 --pool mem --nmem 4 --init pre_m4/comp.pt
run r32pre     --raw 32 --init pre_m4/comp.pt
$PY split_uo.py > split_uo_eval_1213b.txt 2>&1 && tail -n 30 split_uo_eval_1213b.txt | grep -v "^ "
echo "=== $(date) すべて終わり"; touch run_text_ctx_1213b.done
