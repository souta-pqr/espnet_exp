#!/bin/bash
# 2026-12-12 12:40（ユーザ「実行完了してます」）：音声認識の学習（run_si_asr_all_1211.sh）が Seamless のダウンロードの終わりを待つ間に，1 本ずつ流す．
#   なぜ：発話だけで答えられる区間（eval の 80%）でも，文字のモデル（判定する発話だけ）は balanced accuracy 96.1%，音声の提案手法は 77.9% と差が大きい（split_uo_eval_1212.txt）．
#     差のうち，音声認識の誤りで説明できる分を知るため，学習は正解の書き起こしのまま，eval の文字だけを音声認識の結果（CER 21.1%．
#     exp/asr_20261204-fujiecsj-g-blk42-sp の eval_g）に置き換えて測る．判定する発話だけ（r0asr）と直前 2 区間（r2asr）．
#   ダウンロードが終わって音声認識の学習が始まりそうなら，新しい条件は始めない（GPU の学習とデータの書き出しを並べないため）．
# 起動（silver13）：cd ~/2026/work/text_ctx && setsid nohup bash run_text_ctx_1212b.sh > run_text_ctx_1212b.log 2>&1 < /dev/null &
cd ~/2026/work/text_ctx
export HF_HOME=/autofs/diamond5/share/cache/huggingface HF_HUB_OFFLINE=1
PY=~/anaconda3/envs/llm/bin/python
H=~/2025/espnet/egs2/cejc/asr1/exp/asr_20261204-fujiecsj-g-blk42-sp/decode_cbs_transducer_bounded_asr_model_valid.loss.ave/eval_g/text
run() {  # 名前 引数…
  local n=$1; shift
  [ -e $n/result.json ] && return
  [ -e /autofs/diamond5/share/users/kobori/seamless_check/prep_nat_train13.done ] && { echo "$(date) ダウンロードが終わったので $n は始めない"; return; }
  echo "=== $(date) $n $*"
  $PY text_ctx.py $n "$@" > $n.log 2>&1 || { echo "$n に失敗"; tail -n 5 $n.log; return; }
  grep -E "^(dev|eval)：" $n.log
}
run r0asr --raw 0 --eval_text $H
run r2asr --raw 2 --eval_text $H
echo "=== $(date) すべて終わり"; touch run_text_ctx_1212b.done
