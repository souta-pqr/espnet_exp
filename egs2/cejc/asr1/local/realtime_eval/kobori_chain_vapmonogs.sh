#!/bin/bash
# 2026-12-02：1 チャネルの VAP（maai の vap_mono）を，提案手法と同じ学習データ（train_gs・dev_gs）で学び直して比べ直す．
# silver13 の今の学習（英語の音声認識 → 英語の提案手法 run_espmk1_libri.sh）が終わってから始める（ユーザの指示．silver12 は使わない）．
#   1. 学習（tt_analysis/vap_mono_ft_gs_20261202/train_vap_mono.py → exp/vap_mono_ft_gs_20261202）
#   2. 重みを exp-realtime-epd-pool/weights/vap_mono_gs.pth に置く
#   3. 2 人の会話の開発・評価データ（dump_*_g2_vapmono と同じ録音）を逐次入力で書き出す（dump_{dev,eval}_g2_vapmonogs）
#   4. 応答の決め方の選び直し（相槌の後の上限なし．pickxnobc_g2_vapmonogs.txt）・論文の評価項目（paper_metrics_g2_vapmonogs.txt・sh_maai_vapmonogs.txt）
# 起動：setsid nohup bash kobori_chain_vapmonogs.sh > kobori_chain_vapmonogs.out 2>&1 < /dev/null &
set -u
A=/home/kobori/2025/espnet/egs2/cejc/asr1
D=/home/kobori/2026/work/rt_eval_20261102
X=/home/kobori/2026/work/from_silver10_1120/2026/work/rt_eval_20261102
P=/home/kobori/2026/work/exp-realtime-epd-pool
V=$A/tt_analysis/vad_silero
LLM=/home/kobori/anaconda3/envs/llm/bin/python
EPD=/home/kobori/anaconda3/envs/epd/bin/python
T=$A/tt_analysis/vap_mono_ft_gs_20261202
O=$A/exp/vap_mono_ft_gs_20261202
N=vapmonogs

# ---- 0. 今の学習が終わるのを待つ ----
echo "=== $(date) 待つ（run_libri_asr.sh・run_espmk1_libri.sh・学習の python）"
while pgrep -u kobori -f "run_libri_asr.sh|run_espmk1_libri.sh|espnet2.bin.asr_train|train_ac.py" > /dev/null; do sleep 600; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 20000 ]; do
  echo "$(date) GPU のメモリが空かない"; sleep 600; done
echo "=== $(date) 始める．GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1)"

# ---- 1. 学習 ----
cd $A
[ -s $O/last.pth ] || $LLM $T/train_vap_mono.py $O > $O.log 2>&1 || { echo "$(date) 学習に失敗"; exit 1; }
tail -n 2 $O.log
cp $O/best.pth $P/weights/vap_mono_gs.pth

# ---- 2. 2 人の会話の録音の一覧（前の dump_*_g2_vapmono と同じ録音） ----
for d in dev eval; do
  ls $D/dump_${d}_g2_vapmono | sed -n 's/\.npz$//p' | sort > $D/recs_${d}_g2.txt
  awk 'NR==FNR{k[$1]=1; next} ($1 in k)' $D/recs_${d}_g2.txt $A/data/${d}_g/wav.scp > $D/wav_${d}_g2.scp
  echo "$d：$(wc -l < $D/wav_${d}_g2.scp) 本"
done

# ---- 3. 逐次入力の書き出し ----
cd $P
for d in dev eval; do
  [ -e $D/dump_${d}_g2_$N.done ] && continue
  echo "=== $(date) 書き出し $d"
  for i in 0 1 2 3; do
    OMP_NUM_THREADS=2 $LLM $D/rt_dump.py --wav_scp $D/wav_${d}_g2.scp --out $D/dump_${d}_g2_$N --shard $i --nshard 4 \
      --model vap_mono_ft --vap_mono_ft weights/vap_mono_gs.pth --device cuda > $D/log_dump_${d}_g2_${N}_$i.txt 2>&1 &
  done
  wait
  n=$(ls $D/dump_${d}_g2_$N | grep -c '\.npz$'); m=$(wc -l < $D/wav_${d}_g2.scp)
  [ "$n" -eq "$m" ] || { echo "$(date) 書き出しが足りない $d：$n / $m"; exit 1; }
  echo 終わり $(date) > $D/dump_${d}_g2_$N.done
done

# ---- 4. 選び直し・論文の評価項目（CPU） ----
echo "=== $(date) 選び直し"
cd $X
NOBC=1 nice $EPD rt_pick_x.py $A/data/dev_g $V/dev_g $D/dump_dev_g2_$N $A/data/eval_g $V/eval_g $D/dump_eval_g2_$N > $D/pickxnobc_g2_$N.txt 2>&1
cd $D
nice $EPD paper_metrics.py $A/data/dev_g $D/dump_dev_g2_$N $A/data/eval_g $D/dump_eval_g2_$N --pairs > $D/paper_metrics_g2_$N.txt 2>&1
nice $EPD sh_maai.py $A/data/eval_g "VAP（maai，1 チャネル，train_gs）=$D/dump_eval_g2_$N" "VAP（maai，1 チャネル，前の学習データ）=$D/dump_eval_g2_vapmono" > $D/sh_maai_$N.txt 2>&1
echo "=== $(date) すべて終わり"
echo 終わり $(date) > $D/kobori_chain_vapmonogs.done
