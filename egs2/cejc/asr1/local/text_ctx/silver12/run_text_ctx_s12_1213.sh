#!/bin/bash
# 2026-12-13：silver12（予約 12/13 15:00〜24:00）で，元の文を復元する事前学習の 3 本（silver13 の run_text_ctx_1213b.sh の分）を流す．
#   24 時の予約を超えないよう，見込みの時間で終わらないものは始めず，23:55 には必ず止める．
#   GPU は 16 GB なので，文字のまま 32 区間（silver13 で最大 14.6 GB）は --acc 2 にする（1 回の更新の量は同じ）．
#   置き場所：/autofs/diamond5/share/users/kobori/text_ctx_s12（データは CEJC の train_gx・dev_g・eval_g の tag・text・segments だけ）
# 起動（silver12）：cd $W && setsid nohup bash run_text_ctx_s12_1213.sh > run_text_ctx_s12_1213.log 2>&1 < /dev/null &
W=/autofs/diamond5/share/users/kobori/text_ctx_s12
cd $W
export HF_HOME=/autofs/diamond5/share/cache/huggingface HF_HUB_OFFLINE=1
PY=~/anaconda3/envs/llm/bin/python
END=$(date -d "2026-12-13 23:55" +%s)
fits() {  # 見込みの秒数 → 23:50 までに終わるか
  [ $(( $(date +%s) + $1 )) -le $(( END - 300 )) ]
}
if [ ! -e pre_m4/comp.pt ]; then
  if fits 3600; then
    echo "=== $(date) pre_m4"
    timeout $(( END - $(date +%s) )) $PY text_ctx_pre.py pre_m4 --data $W/data --nmem 4 --mask 0.7 > pre_m4.log 2>&1 || { echo "pre_m4 に失敗"; tail -n 5 pre_m4.log; exit 1; }
    grep -E "学習前|学習後|完了" pre_m4.log
  else echo "pre_m4 は 24 時までに終わらないので始めない"; exit 0; fi
fi
run() {  # 名前 見込みの秒数 引数…
  local n=$1 est=$2; shift 2
  [ -e $n/result.json ] && return
  fits $est || { echo "=== $(date) $n は 24 時までに終わらないので始めない"; return; }
  echo "=== $(date) $n $*"
  timeout $(( END - $(date +%s) )) $PY text_ctx.py $n --data $W/data "$@" > $n.log 2>&1 || { echo "$n に失敗"; tail -n 5 $n.log | grep -v "入力の例"; return; }
  grep -E "から始める|ゲート" $n.log | tail -n 2
  grep -E "^(dev|eval)：|^完了" $n.log
}
run c32memGpre 11000 --raw 0 --cmp 32 --group 1 --gate 1 --acc 4 --pool mem --nmem 4 --init pre_m4/comp.pt
run r32pre      8000 --raw 32 --acc 2 --init pre_m4/comp.pt
run c32memG    11000 --raw 0 --cmp 32 --group 1 --gate 1 --acc 4 --pool mem --nmem 4
echo "=== $(date) すべて終わり"; touch run_text_ctx_s12_1213.done
