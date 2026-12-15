#!/bin/bash
# 2026-12-05：提案手法（espmk1gsclip）を，新しい音声認識のエンコーダ（藤江先生の CSJ のモデルのエンコーダから CEJC で学び直した
# exp/asr_20261204-fujiecsj-g-blk42-sp．評価の CER 27.83／26.87%．元は 28.83／27.94%）を初期値にして学び直す（ユーザ承認）．
# ほかは kobori_chain_clip.sh と同じ（CLIP=1・POOL=0・MAXSEC=12・CTCW=1.0・bs 2・acc 32）．新習志野のジョブ 21895 と同じ学習で，先に終わった方を使う．
# 起動：setsid nohup bash kobori_chain_fc_1205.sh > kobori_chain_fc_1205.out 2>&1 < /dev/null &
set -u
D=~/2026/work/rt_eval_20261102; W=~/2026/work/encac_pool; R=~/2026/work/exp-realtime-epd-pool
X=~/2026/work/from_silver10_1120/2026/work/rt_eval_20261102
A=~/2025/espnet/egs2/cejc/asr1; V=$A/tt_analysis/vad_silero
PY=~/anaconda3/envs/espnet/bin/python; EPD=~/anaconda3/envs/epd/bin/python
N=espmk1gsclipfc; O=$A/exp/encac_${N}_20261205

until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; do echo "$(date) GPU が空かない"; sleep 600; done
export ENC=espnet:$A/exp/asr_20261204-fujiecsj-g-blk42-sp/valid.loss.ave.pth PYTHONPATH=$HOME/2025/espnet PYTORCH_ALLOC_CONF=expandable_segments:True ASR1=$A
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
echo "=== $(date) すべて終わり"; echo 終わり $(date) > $D/kobori_chain_fc_1205.done
