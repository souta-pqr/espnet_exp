#!/bin/bash
# 2026-12-06：Seamless の dev・test 全体（nat_dev 649 組・nat_test 697 組）で，silero の確率と，提案手法（英語 espmk1libripad5e6）・比較手法 3 つの逐次の書き出し（ユーザ了承 12/6）．
#   ラベル（tag.llm）は津田沼で別に作っている．選び直し（dev で選び test で測る）はラベルができてから．
set -u
W=~/2026/work/si_eval; R=~/2026/work/rt_eval_20261102; P=~/2026/work/exp-realtime-epd-pool
EPD=~/anaconda3/envs/epd/bin/python; ESP=~/anaconda3/envs/espnet/bin/python; LLM=~/anaconda3/envs/llm/bin/python
C=1:0.01,2:0.011,5:0.0134,10:0.0259,20:0.0529,30:0.0785,45:0.1179,60:0.1549,90:0.2328
E=/autofs/diamond5/share/users/kobori/seamless_eval
cd $P
chk() { [ $(ls $1 | grep -c "\.$2$") -eq $(wc -l < $3) ]; }
dump() {  # 区切り 名前 python 本数 引数...
  s=$1; n=$2; py=$3; k=$4; shift 4; S=$E/nat_$s/wav.scp; o=$W/dump_nat_${s}_$n
  [ -e $o.done ] && return 0
  for i in $(seq 0 $((k-1))); do VAP_LANG=en PYTHONPATH=. OMP_NUM_THREADS=2 $py $R/rt_dump.py --wav_scp $S --out $o --shard $i --nshard $k "$@" > $W/log_dump_nat_${s}_${n}_$i.txt 2>&1 & done; wait
  chk $o npz $S && touch $o.done || { echo "$(date) 書き出しが足りない $s $n"; return 1; }
}
for s in dev test; do
  S=$E/nat_$s/wav.scp
  if [ ! -e $W/vad_nat_$s.done ]; then
    echo "=== $(date) silero $s"
    for i in 0 1 2 3; do PYTHONPATH=. OMP_NUM_THREADS=1 $EPD $R/train_vad.py $S $W/vad_nat_$s $i 4 > $W/log_vad_nat_${s}_$i.txt 2>&1 & done; wait
    chk $W/vad_nat_$s npy $S && touch $W/vad_nat_$s.done || { echo "silero が足りない $s"; exit 1; }
  fi
done
for s in dev test; do
  echo "=== $(date) 提案手法 $s"
  dump $s espmk1libripad5e6 $ESP 4 --model encac --device cuda --encac weights/encac_espmk1libripad5e6.pt --encac_cost $C --encac_ctx p0
done
for s in dev test; do
  echo "=== $(date) VAP 2 チャネル・Smart Turn $s"
  dump $s vapst $LLM 4 --model vap_stereo --partner --device cuda &
  dump $s stpub $EPD 4 --model smart_turn --smart_ctx p0 &
  wait
  echo "=== $(date) VAP 1 チャネル $s"
  dump $s vapmono $LLM 4 --model vap_mono --device cuda
done
echo "=== $(date) 終わり"; touch $W/run_si_nat_dump_1206.done
