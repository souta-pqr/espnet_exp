#!/bin/bash
# 2026-12-14：silver12（予約 12/14 〜20:00）．乱数を変えた 2 本（文字のまま 32 区間の事前学習なし・あり）と，圧縮の取り出し方を替えた 2 本．
#   20:00 までに終わらない見込みのものは始めず，20:00 には必ず止める．見込みは 12/13 の実績（文字のまま 32 区間 65 分，1 区間ずつの圧縮 3.4 時間）
#   ここで済んだものは silver13 の run_text_ctx_1213.sh で飛ばされる（結果は copy_s12_1214.sh が silver13 に写す）
# 起動（silver12）：cd $W && setsid nohup bash run_text_ctx_s12_1214.sh > run_text_ctx_s12_1214.log 2>&1 < /dev/null &
W=/autofs/diamond5/share/users/kobori/text_ctx_s12
cd $W
export HF_HOME=/autofs/diamond5/share/cache/huggingface HF_HUB_OFFLINE=1
PY=~/anaconda3/envs/llm/bin/python
END=$(date -d "2026-12-14 20:00" +%s)
run() {  # 名前 見込みの秒数 引数…
  local n=$1 est=$2; shift 2
  [ -e $n/result.json ] && return
  [ $(( $(date +%s) + est )) -le $END ] || { echo "=== $(date) $n は 20 時までに終わらないので始めない"; return; }
  echo "=== $(date) $n $*"
  timeout $(( END - $(date +%s) )) $PY text_ctx.py $n --data $W/data "$@" > $n.log 2>&1 || { echo "$n に失敗"; tail -n 5 $n.log | grep -v "入力の例"; return; }
  grep -E "から始める" $n.log | tail -n 1
  grep -E "^(dev|eval)：|^完了" $n.log
}
run r32s1     4500 --raw 32 --acc 2 --seed 1
run r32pres1  4500 --raw 32 --acc 2 --seed 1 --init pre_m4/comp.pt
run c32meanG 12600 --raw 0 --cmp 32 --group 1 --gate 1 --acc 4 --pool mean
run c32ctxG  12600 --raw 0 --cmp 32 --group 1 --gate 1 --acc 4 --ctx_layers 2
run c32g1Gs1 12600 --raw 0 --cmp 32 --group 1 --gate 1 --acc 4 --seed 1
echo "=== $(date) すべて終わり"; touch run_text_ctx_s12_1214.done
