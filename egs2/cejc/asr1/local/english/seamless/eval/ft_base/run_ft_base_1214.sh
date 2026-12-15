#!/bin/bash
# 2026-12-14（ユーザ「ファインチューニングしていいですよ．良くならなかったらそれを書いて，理由も」）：
#   Seamless Interaction の比較手法（VAP 2 チャネル・VAP 1 チャネル・Smart Turn）を，提案手法と同じ学習データ（si_train12_gs・si_dev_gs）で学び直し，
#   提案手法と同じ書き出し・選び方（dev で選び test で測る）で測り直す．今の表の比較手法は公開の重みのまま．
#   1. VAP 2 チャネル（train_vap_si.py --stereo 1．ch2＝相手のマイク）→ weights/vap_stereo_si.pth → dump_nat_*_vapstsi
#   2. VAP 1 チャネル（--stereo 0）→ weights/vap_mono_si.pth → dump_nat_*_vapmonosi
#   3. Smart Turn（train_st_si.py．CEJC と同じ設定）→ weights/smartturn_si.pth → dump_nat_*_stsi（CPU）
#   4. 各方式の pickx_nat_*・paper_metrics_nat_*・pct_nat_*（規則 1 だけ）
#   silver13 の GPU は 1 本ずつ：音声認識の学習（run_si_asr_all_1212d.sh）と文字のモデルの実験（run_text_ctx_1213.sh）が終わってから始める．
# 起動（silver13）：cd ~/2026/work/si_eval/ft_base && setsid nohup bash run_ft_base_1214.sh > run_ft_base_1214.log 2>&1 < /dev/null &
set -u
F=~/2026/work/si_eval/ft_base; W=~/2026/work/si_eval; R=~/2026/work/rt_eval_20261102; P=~/2026/work/exp-realtime-epd-pool; L=~/2026/work/libri_eval
A=~/2025/espnet/egs2/libri_epd/asr1/exp; E=/autofs/diamond5/share/users/kobori/seamless_eval
LLM=~/anaconda3/envs/llm/bin/python; EPD=~/anaconda3/envs/epd/bin/python
others() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user= -p $p; done | grep -v -x kobori | head -1; }
echo "=== $(date) 待つ"
while pgrep -u kobori -f "bash run_si_asr_all_1212[d]|bash run_text_ctx_121[3]" > /dev/null || [ -n "$(others)" ] \
      || [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -ge 2000 ]; do sleep 300; done
echo "=== $(date) 始める"

train() {  # 名前 python スクリプト 引数...
  local n=$1 py=$2 sc=$3; shift 3; local O=$A/$n
  [ -e $O.done ] && return 0
  mkdir -p $O; echo "=== $(date) 学習 $n $*"
  (cd $F; OMP_NUM_THREADS=4 $py $sc $O "$@" > $O.log 2>&1) || { echo "$(date) 学習に失敗 $n"; tail -n 5 $O.log; return 1; }
  grep -E "学習前|最良|完了" $O.log | tail -n 4; echo 終わり $(date) > $O.done
}
train vap_st_si_20261214   $LLM train_vap_si.py --stereo 1 && cp $A/vap_st_si_20261214/best.pth $P/weights/vap_stereo_si.pth
train vap_mono_si_20261214 $LLM train_vap_si.py --stereo 0 && cp $A/vap_mono_si_20261214/best.pth $P/weights/vap_mono_si.pth
train smartturn_si_20261214 $LLM train_st_si.py && cp $A/smartturn_si_20261214/best.pth $P/weights/smartturn_si.pth

chk() { [ $(ls $1 | grep -c "\.npz$") -eq $(wc -l < $2) ]; }
dump() {  # 区切り 名前 python 本数 引数...
  local s=$1 n=$2 py=$3 k=$4; shift 4; local S=$E/nat_$s/wav.scp o=$W/dump_nat_${s}_$n
  [ -e $o.done ] && return 0
  (cd $P; for i in $(seq 0 $((k-1))); do VAP_LANG=en PYTHONPATH=. OMP_NUM_THREADS=2 $py $R/rt_dump.py --wav_scp $S --out $o --shard $i --nshard $k "$@" > $W/log_dump_nat_${s}_${n}_$i.txt 2>&1 & done; wait)
  chk $o $S && touch $o.done || { echo "$(date) 書き出しが足りない $s $n"; return 1; }
}
evalit() {  # 名前 表示名
  local N=$1
  echo "=== $(date) 評価 $N"
  (cd $L; nice $EPD rt_pick_x.py $W/nat_dev_data $W/vad_nat_dev $W/dump_nat_dev_$N $W/nat_test_data $W/vad_nat_test $W/dump_nat_test_$N > $W/pickx_nat_$N.txt 2>&1)
  (cd $L; nice $EPD $R/paper_metrics.py $W/nat_dev_data $W/dump_nat_dev_$N $W/nat_test_data $W/dump_nat_test_$N > $W/paper_metrics_nat_$N.txt 2>&1)
  (cd $L; MISS=1 KINDS=only1 nice $EPD rt_pct_en_1206.py "$2" /dev/null $W/nat_dev_data $W/vad_nat_dev $W/dump_nat_dev_$N $W/nat_test_data $W/vad_nat_test $W/dump_nat_test_$N $W/pct_nat_$N.npz > $W/pct_nat_$N.txt 2> $W/pct_nat_$N.err)
  tail -n 2 $W/paper_metrics_nat_$N.txt; grep only1 $W/pct_nat_$N.txt
}
for s in dev test; do
  [ -e $P/weights/smartturn_si.pth ] && dump $s stsi $EPD 4 --model smart_turn_ft --smart_ft weights/smartturn_si.pth --smart_ctx p0 &
  [ -e $P/weights/vap_stereo_si.pth ] && dump $s vapstsi $LLM 4 --model vap_stereo --partner --vap_stereo_ft weights/vap_stereo_si.pth --device cuda
  [ -e $P/weights/vap_mono_si.pth ] && dump $s vapmonosi $LLM 4 --model vap_mono_ft --vap_mono_ft weights/vap_mono_si.pth --device cuda
  wait
done
[ -e $W/dump_nat_test_vapstsi.done ] && evalit vapstsi "VAP 2 チャネル（学び直し）"
[ -e $W/dump_nat_test_vapmonosi.done ] && evalit vapmonosi "VAP 1 チャネル（学び直し）"
[ -e $W/dump_nat_test_stsi.done ] && evalit stsi "Smart Turn（学び直し）"
echo "=== $(date) すべて終わり"; touch $F/run_ft_base_1214.done
