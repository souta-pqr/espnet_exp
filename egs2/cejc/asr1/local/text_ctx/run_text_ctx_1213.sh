#!/bin/bash
# 2026-12-13（ユーザ「圧縮の方法は何か参考にしたものがあるの？従来研究なども参考にして，上手くいきそうなものを行ってほしい」）：
#   今の圧縮（まとまりを同じエンコーダに通して先頭の位置の出力 1 つ）を，従来研究の取り出し方に替えて比べる．どれも過去 32 区間を 1 区間ずつ圧縮（c32g1G と同じ）．
#   c32memG ：まとまりに学習する記憶トークンを 4 つ入れ，その位置の出力 4 つを使う（gist tokens [Mu+ 2023]・ICAE [Ge+ 2024] の複数の記憶スロット）
#   c32meanG：全トークンの出力の平均を使う（Sentence-BERT・DeCLUTR で先頭の位置より良いことがある）
#   c32ctxG ：区間ごとのベクトルの並びに 2 層の Transformer をかけてから入れる（DialogBERT・HDR-BERT の階層の符号化）
#   r32s1・c32g1Gs1：乱数を変えた版．差が乱数のばらつきより大きいかを見る
#   比べる値：評価データ全体と「発話だけでは決められない」区間の balanced accuracy・AUC（split_uo.py）．文字のまま 32 区間（r32）が上限の目安．
#   silver13 の GPU は 1 本ずつ：音声認識の学習（run_si_asr_all_1212d.sh）が終わり，GPU が空いてから始める．
# 起動（silver13）：cd ~/2026/work/text_ctx && setsid nohup bash run_text_ctx_1213.sh > run_text_ctx_1213.log 2>&1 < /dev/null &
cd ~/2026/work/text_ctx
export HF_HOME=/autofs/diamond5/share/cache/huggingface HF_HUB_OFFLINE=1
PY=~/anaconda3/envs/llm/bin/python
others() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user= -p $p; done | grep -v -x kobori | head -1; }
while pgrep -u kobori -f "bash run_si_asr_all_1212[d]" > /dev/null || [ -n "$(others)" ] || [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -ge 2000 ]; do sleep 300; done
run() {  # 名前 引数…
  local n=$1; shift
  [ -e $n/result.json ] && return
  echo "=== $(date) $n $*"
  $PY text_ctx.py $n "$@" > $n.log 2>&1 || { echo "$n に失敗"; tail -n 5 $n.log | grep -v "入力の例"; return; }
  grep -E "ゲート" $n.log | tail -n 1
  grep -E "^(dev|eval)：" $n.log
}
run c32memG  --raw 0 --cmp 32 --group 1 --gate 1 --acc 4 --pool mem --nmem 4
run c32meanG --raw 0 --cmp 32 --group 1 --gate 1 --acc 4 --pool mean
run c32ctxG  --raw 0 --cmp 32 --group 1 --gate 1 --acc 4 --ctx_layers 2
run r32s1    --raw 32 --seed 1
run c32g1Gs1 --raw 0 --cmp 32 --group 1 --gate 1 --acc 4 --seed 1
$PY split_uo.py > split_uo_eval_1213.txt 2>&1 && tail -n 30 split_uo_eval_1213.txt | grep -v "^ "
echo "=== $(date) すべて終わり"; touch run_text_ctx_1213.done
