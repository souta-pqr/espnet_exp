#!/bin/bash
# 2026-12-06（ユーザ了承）：津田沼の混雑で test2 のラベルが遅れているので，そろった分だけで先に評価する（名前は natpart）．
#   dev は全部（dev0000 の使い回し＋si_dev0・1），test は si_test0・1 の分（約 2.7 万区間）．segments は全体のまま，ラベルのない区間は評価から外れる．
#   全部そろったら run_si_chain_1206.sh が nat_ で測り直す．
# 起動：setsid nohup bash run_si_interim_1206.sh > run_si_interim_1206.log 2>&1 < /dev/null &
set -u
W=~/2026/work/si_eval; L=~/2026/work/libri_eval; R=~/2026/work/rt_eval_20261102
EPD=~/anaconda3/envs/epd/bin/python
E=/autofs/diamond5/share/users/kobori/seamless_eval; LB=$E/label; O=$LB/out
cd $W
until [ -e run_si_nat_dump_1206.done ]; do
  pgrep -f run_si_nat_dump_1206.sh > /dev/null || { echo "$(date) 書き出しが止まった"; exit 1; }
  sleep 300
done
echo "=== $(date) ラベルをまとめる"
for s in dev test; do mkdir -p natpart_${s}_data; ln -sf $E/nat_$s/segments natpart_${s}_data/segments; done
python3 -I $LB/merge_si.py $W/natpart_dev_data $E/dev0000/tag.llm $LB/items_nat_dev_new.jsonl:$O/g31_si_dev0.jsonl,$O/g31_si_dev1.jsonl || exit 1
python3 -I $LB/merge_si.py $W/natpart_test_data - $LB/items_nat_test.jsonl:$O/g31_si_test0.jsonl,$O/g31_si_test1.jsonl || exit 1
for s in dev test; do ln -sf tag.llm natpart_${s}_data/tag; done
for n in espmk1libripad5e6 vapst vapmono stpub; do
  (cd $L; nice $EPD rt_pick_x.py $W/natpart_dev_data $W/vad_nat_dev $W/dump_nat_dev_$n $W/natpart_test_data $W/vad_nat_test $W/dump_nat_test_$n > $W/pickx_natpart_$n.txt 2>&1)
  (cd $L; nice $EPD $R/paper_metrics.py $W/natpart_dev_data $W/dump_nat_dev_$n $W/natpart_test_data $W/dump_nat_test_$n > $W/paper_metrics_natpart_$n.txt 2>&1)
  echo "$(date) 評価 $n"; tail -n 2 paper_metrics_natpart_$n.txt
done
echo "=== $(date) 終わり"; touch run_si_interim_1206.done
