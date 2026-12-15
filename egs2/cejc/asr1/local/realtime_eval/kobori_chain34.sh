#!/bin/bash
# 2026-11-28 1:40 準備．chain33 と LibriSpeech の判定の試し（libri_label/run_libri_trial2.sh．GPU を全部使う）が終わってから流す．上から 1 本ずつ．
#  1. 新しいフレームほど重い平均（EMA＝重みが半分になるまでのフレーム数）で学習したモデル 2 本（silver9 で学習．silver11 から写す）を，
#     重みに書き出して元のモデルとの一致を確かめ，開発・評価データを逐次入力したスコアを書き出し，設定を選ぶ（rt_pick．CPU だけなので並べる）．
#  2. 補助タスクなしのアブレーション（CTCW=0．ほかは提案手法と同じ．silver9 で学習）を，同じく評価する．
# 止まっても，もう一度流せば済んだものは飛ばして続きから．
D=~/2026/work/rt_eval_20261102; W=~/2026/work/encac_pool; R=~/2026/work/exp-realtime-epd-pool
A=~/2025/espnet/egs2/cejc/asr1; PY=~/anaconda3/envs/espnet/bin/python
until [ -e $D/chain33.done ]; do sleep 120; done
sleep 300   # 判定の試しが GPU の空きを見て始めるのを待つ
until [ -e ~/2026/work/libri_label/libri_trial.done ] || ! pgrep -f libri_llm.py > /dev/null; do sleep 120; done
until [ -e ~/2026/work/libri_label/libri_trial.done ] || [ ! -e ~/2026/work/libri_label/g31_nothink.out ]; do sleep 120; done
echo "=== $(date) 始める．GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
export ENC=espnet:$A/exp/asr_20261006-pureasr-g-blk42-sp/valid.loss.ave.pth PYTHONPATH=$HOME/2025/espnet PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ASR1=$A

evalx() {   # <名前（encac_<名前>_<日付>）> <日付> <EMA>
  local X=$1 T=$2 H=$3
  until [ -e $A/exp/encac_${X}_$T.done ]; do sleep 120; done
  if [ ! -e $R/weights/encac_$X.pt ]; then
    (cd $W && POOL=0 EMA=$H $PY export_encac.py $A/exp/encac_${X}_$T/best.pt $R/weights/encac_$X.pt) || { echo "=== $(date) 書き出しの重みが作れない $X"; exit 1; }
    (cd $R && $PY tools/check_encac.py weights/encac_$X.pt)
  fi
  for d in dev_g eval_g; do
    [ -e $D/dump_${d}_$X.done ] && continue
    echo "=== $(date) スコアの書き出し $d $X"
    bash $D/kobori_rt_dump_pool.sh $d 6 $X weights/encac_$X.pt || { echo "=== $(date) 書き出しが止まった $X"; exit 1; }
  done
  if [ ! -e $D/pick_$X.done ]; then
    (cd ~/2026/work/from_silver10_1120/2026/work/rt_eval_20261102 && $PY rt_pick.py $A/data/dev_g $A/tt_analysis/vad_silero/dev_g $D/dump_dev_g_$X $A/data/eval_g $A/tt_analysis/vad_silero/eval_g $D/dump_eval_g_$X > $D/pick_$X.txt 2>&1 && echo 終わり > $D/pick_$X.done) &
  fi
}

# 1
evalx espmk1gsema90 20261127 90
evalx espmk1gsema45 20261127 45

# 2（学習は silver9 の run_noaux9.sh．silver11 から写すと .done が置かれる）
evalx espmk1gsnoaux 20261128 0
wait
echo "終わり $(date)" > $D/chain34.done
