#!/bin/bash
# 2026-12-05：Seamless Interaction（naturalistic dev0000 の 216 組・10,858 区間）で英語の提案手法を測る準備（ユーザ了承）．
#   CEJC の学び直し（kobori_chain_fc_1205.sh）が終わってから：silero の確率 → 逐次入力の書き出し（英語の提案手法 espmk1libripad5e6．LibriSpeech と同じ設定）
#   ラベル（LLM の完了・継続）は津田沼で別に作る．応答の決め方の選び直しと評価はラベルができてから．
# 起動：setsid nohup bash run_si_dump_1205.sh > run_si_dump_1205.log 2>&1 < /dev/null &
set -u
W=~/2026/work/si_eval; R=~/2026/work/rt_eval_20261102; P=~/2026/work/exp-realtime-epd-pool
EPD=~/anaconda3/envs/epd/bin/python; ESP=~/anaconda3/envs/espnet/bin/python
C=1:0.01,2:0.011,5:0.0134,10:0.0259,20:0.0529,30:0.0785,45:0.1179,60:0.1549,90:0.2328
N=espmk1libripad5e6; Wt=weights/encac_$N.pt; d=/autofs/diamond5/share/users/kobori/seamless_eval/dev0000; n=si_dev0000
cd $W
echo "=== $(date) CEJC の学び直しを待つ"
until [ -e $R/kobori_chain_fc_1205.done ] || ! pgrep -f kobori_chain_fc_1205.sh > /dev/null; do sleep 300; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; do sleep 300; done
if [ ! -e vad_$n.done ]; then
  echo "=== $(date) silero"
  (cd $P; for i in 0 1 2 3; do PYTHONPATH=. OMP_NUM_THREADS=1 $EPD $R/train_vad.py $d/wav.scp $W/vad_$n $i 4 > $W/log_vad_${n}_$i.txt 2>&1 & done; wait)
  [ $(ls vad_$n | grep -c "\.npy$") -eq $(wc -l < $d/wav.scp) ] && touch vad_$n.done || { echo "silero が足りない"; exit 1; }
fi
if [ ! -e dump_${n}_$N.done ]; then
  echo "=== $(date) 書き出し"
  (cd $P; for i in 0 1 2 3; do PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 $ESP $R/rt_dump.py --wav_scp $d/wav.scp --out $W/dump_${n}_$N \
    --shard $i --nshard 4 --model encac --device cuda --encac $Wt --encac_cost $C --encac_ctx p0 > $W/log_dump_${n}_$i.txt 2>&1 & done; wait)
  [ $(ls dump_${n}_$N | grep -c "\.npz$") -eq $(wc -l < $d/wav.scp) ] && touch dump_${n}_$N.done || { echo "書き出しが足りない"; exit 1; }
fi
echo "=== $(date) 終わり"; touch run_si_dump_1205.done
