#!/bin/bash
# 2026-12-03：提案手法（espmk1gs）を，学習の入力を「区間末の後，同じチャネルの次の区間の頭の手前まで」に切って学び直す（CLIP=1）．
# 理由：train_gs では学習の入力（区間末＋0〜2 秒）の 34%（継続 51%・完了 28%）に次の声が入るが，逐次入力では無音の間しか判定しない．
# 11/15 に前の学習データ（train_gxac・補助タスクなし．espmc）で試したときは悪くなった（latency 8/7/6%：0.56/0.66/0.79 → 0.62/0.73/0.90）．
# 今の設定（train_gs・CTC の補助タスク）でも同じかを確かめる（ユーザ：価値があるなら）．CLIP=1 のほかは chain33 の 1 と同じ（bs 2・acc 32）．
# 英語の作業（~/2026/work/libri_eval/run_libri_eval.sh）が終わってから始める．学習と書き出しは並行させない．
# 起動：setsid nohup bash kobori_chain_clip.sh > kobori_chain_clip.out 2>&1 < /dev/null &
set -u
D=~/2026/work/rt_eval_20261102; W=~/2026/work/encac_pool; R=~/2026/work/exp-realtime-epd-pool
X=~/2026/work/from_silver10_1120/2026/work/rt_eval_20261102
A=~/2025/espnet/egs2/cejc/asr1; V=$A/tt_analysis/vad_silero
PY=~/anaconda3/envs/espnet/bin/python; EPD=~/anaconda3/envs/epd/bin/python
N=espmk1gsclip; O=$A/exp/encac_${N}_20261203

echo "=== $(date) 英語の作業を待つ"
while pgrep -u kobori -f "run_libri_eval.sh|run_libri_evalsets.sh|libri_llm.py|train_ac.py|rt_dump.py" > /dev/null; do sleep 600; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; do echo "$(date) GPU が空かない"; sleep 600; done
echo "=== $(date) 始める．英語の作業の終わり：$(ls ~/2026/work/libri_eval/run_libri_eval.done 2>&1)"

export ENC=espnet:$A/exp/asr_20261006-pureasr-g-blk42-sp/valid.loss.ave.pth PYTHONPATH=$HOME/2025/espnet PYTORCH_ALLOC_CONF=expandable_segments:True ASR1=$A
if [ ! -e $O.done ]; then
  echo "=== $(date) 学習"
  (cd $W && CLIP=1 POOL=0 MAXSEC=12 CTCW=1.0 $PY train_ac.py $O --lr 5e-4 --train train_gs --bs 2 --acc 32 > $O.log 2>&1) || { echo "=== $(date) 学習が止まった"; exit 1; }
  echo 終わり $(date) > $O.done
fi
tail -n 2 $O.log
if [ ! -e $R/weights/encac_$N.pt ]; then
  (cd $W && POOL=0 $PY export_encac.py $O/best.pt $R/weights/encac_$N.pt) || { echo "=== $(date) 書き出しの重みが作れない"; exit 1; }
  (cd $R && $PY tools/check_encac.py weights/encac_$N.pt) | tail -n 2
fi
for d in dev_g eval_g; do
  [ -e $D/dump_${d}_$N.done ] && continue
  echo "=== $(date) スコアの書き出し $d"
  bash $D/kobori_rt_dump_pool.sh $d 6 $N weights/encac_$N.pt || { echo "=== $(date) 書き出しが止まった"; exit 1; }
done
echo "=== $(date) 選び直し・論文の評価項目"
(cd $X && nice $EPD rt_pick_x.py $A/data/dev_g $V/dev_g $D/dump_dev_g_$N $A/data/eval_g $V/eval_g $D/dump_eval_g_$N > $D/pickx_$N.txt 2>&1)
(cd $D && nice $EPD paper_metrics.py $A/data/dev_g $D/dump_dev_g_$N $A/data/eval_g $D/dump_eval_g_$N > $D/paper_metrics_$N.txt 2>&1)
echo "=== $(date) すべて終わり"; echo 終わり $(date) > $D/kobori_chain_clip.done
