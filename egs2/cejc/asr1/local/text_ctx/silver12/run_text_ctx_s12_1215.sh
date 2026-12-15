#!/bin/bash
# 2026-12-15：silver12（予約 12/15 の 0:00〜24:00）．過去の区間を片方の話者だけにする版（--only self/other）と，印を外す版の乱数違い
#   比べる元：r2（89.0%）・r32（88.9%）・r32nospk・r2nospk（12/14）．12/15 0:00 になり，run_text_ctx_s12_1214b.sh が終わってから始める
#   24:00 までに終わらない見込みのものは始めない．結果は silver13 の copy_s12_1215.sh が写す
# 起動（silver12）：cd $W && setsid nohup bash run_text_ctx_s12_1215.sh > run_text_ctx_s12_1215.log 2>&1 < /dev/null &
W=/autofs/diamond5/share/users/kobori/text_ctx_s12
cd $W
export HF_HOME=/autofs/diamond5/share/cache/huggingface HF_HUB_OFFLINE=1
PY=~/anaconda3/envs/llm/bin/python
END=$(date -d "2026-12-16 00:00" +%s)   # 12/14 20:15 ユーザ「0:00 からじゃなくていい．すぐ流して」
run() {  # 名前 見込みの秒数 引数…
  local n=$1 est=$2; shift 2
  [ -e $n/result.json ] && return
  [ $(( $(date +%s) + est )) -le $END ] || { echo "=== $(date) $n は 24 時までに終わらないので始めない"; return; }
  echo "=== $(date) $n $*"
  timeout $(( END - $(date +%s) )) $PY text_ctx.py $n --data $W/data "$@" > $n.log 2>&1 || { echo "$n に失敗"; tail -n 5 $n.log | grep -v "入力の例"; return; }
  grep -E "^(dev|eval)：|^完了" $n.log
}
run r2nospk     2700 --raw 2 --nospk 1    # 12/14 に 20 時までに終わらず始めなかった分（12/14 20:10 に足した）
run r2self      2700 --raw 2 --only self
run r2other     2700 --raw 2 --only other
run r32self     4500 --raw 32 --acc 2 --only self
run r32other    4500 --raw 32 --acc 2 --only other
run r2nospks1   2700 --raw 2 --nospk 1 --seed 1
run r32nospks1  4500 --raw 32 --acc 2 --nospk 1 --seed 1
echo "=== $(date) すべて終わり"; touch run_text_ctx_s12_1215.done
