#!/bin/bash
# 2026-12-06：Seamless dev0000 で英語の比較手法を測る（ユーザ了承 12/6）．提案手法と同じ書き出し（rt_dump）→ split_a で応答の決め方を選び split_b で測る．
#   vapst：VAP 2 チャネル（公開の重み．相手のマイクを ch2 に．maai の vap_en と vap_jp の 2 チャネルの重みは中身が同じ）
#   vapmono：VAP 1 チャネル（公開の英語の重み vap_mono_state_dict_en）
#   stpub：Smart Turn v3.2（公開の重み．今の声の区間だけ・無音の間だけ）
set -u
W=~/2026/work/si_eval; L=~/2026/work/libri_eval; R=~/2026/work/rt_eval_20261102; P=~/2026/work/exp-realtime-epd-pool
LLM=~/anaconda3/envs/llm/bin/python; EPD=~/anaconda3/envs/epd/bin/python
S=/autofs/diamond5/share/users/kobori/seamless_eval/dev0000/wav.scp; V=$W/vad_si_dev0000
cd $P
dump() {  # 名前 python シャード数 引数...
  n=$1; py=$2; k=$3; shift 3
  [ -e $W/dump_si_$n.done ] && return 0
  for i in $(seq 0 $((k-1))); do VAP_LANG=en PYTHONPATH=. OMP_NUM_THREADS=2 $py $R/rt_dump.py --wav_scp $S --out $W/dump_si_$n --shard $i --nshard $k "$@" > $W/log_dump_si_${n}_$i.txt 2>&1 & done; wait
  [ $(ls $W/dump_si_$n | grep -c "\.npz$") -eq $(wc -l < $S) ] && touch $W/dump_si_$n.done || { echo "$(date) 書き出しが足りない $n"; return 1; }
}
echo "=== $(date) 書き出し"
dump vapst $LLM 4 --model vap_stereo --partner --device cuda &
dump stpub $EPD 4 --model smart_turn --smart_ctx p0 &
wait
dump vapmono $LLM 4 --model vap_mono --device cuda
for n in vapst vapmono stpub; do
  [ -e $W/dump_si_$n.done ] || continue
  for x in a b; do mkdir -p $W/split_$x/dump_$n; for r in $(cut -d" " -f1 $W/split_$x/data/wav.scp); do ln -sf $W/dump_si_$n/$r.npz $W/split_$x/dump_$n/$r.npz; done; done
  echo "=== $(date) 選び直し・評価 $n"
  (cd $L; nice $EPD rt_pick_x.py $W/split_a/data $V $W/split_a/dump_$n $W/split_b/data $V $W/split_b/dump_$n > $W/pickx_si_$n.txt 2>&1)
  (cd $L; nice $EPD $R/paper_metrics.py $W/split_a/data $W/split_a/dump_$n $W/split_b/data $W/split_b/dump_$n > $W/paper_metrics_si_$n.txt 2>&1)
done
echo "=== $(date) 終わり"; touch $W/run_si_base_1206.done
