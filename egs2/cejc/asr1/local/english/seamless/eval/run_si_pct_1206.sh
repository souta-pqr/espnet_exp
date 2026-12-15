#!/bin/bash
# 2026-12-06：Seamless の途中評価（natpart）を規則 1 だけ（無音 g1 秒以上・完了の確率 ≥ 閾値）で選び直す（12/4 の決め方．応答しなかった割合の上限なし）．pct_natpart_<方式>
#   使い方：bash run_si_pct_1206.sh <natpart か nat>
P=${1:-natpart}; W=~/2026/work/si_eval; PY=~/anaconda3/envs/epd/bin/python
cd ~/2026/work/libri_eval
run() { MISS=1 KINDS=only1 nice $PY rt_pct_en_1206.py "$1" /dev/null $W/${P}_dev_data $W/vad_nat_dev $W/dump_nat_dev_$2 $W/${P}_test_data $W/vad_nat_test $W/dump_nat_test_$2 $W/pct_${P}_$2.npz > $W/pct_${P}_$2.txt 2> $W/pct_${P}_$2.err; }
run 提案手法 espmk1libripad5e6 & run "VAP 2 チャネル" vapst & wait
run "VAP 1 チャネル" vapmono & run "Smart Turn" stpub & wait
touch $W/run_si_pct_${P}.done
