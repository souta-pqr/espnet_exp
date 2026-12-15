#!/bin/bash
# 2026-12-06：Seamless dev0000 で英語の提案手法（espmk1libripad5e6）を，LibriSpeech と同じ手順で評価する（ユーザ了承 12/5）．
#   split_a（10 セッション）で応答の決め方を選び，split_b（9 セッション）で測る．ラベルは gemma の 2 値（tag.llm）．
#   rt_pick_x.py・rt_rule.py は英語用の写し（相槌の区間が無いとき「相槌の後」を 0 とする）．
W=~/2026/work/si_eval; L=~/2026/work/libri_eval; R=~/2026/work/rt_eval_20261102; EPD=~/anaconda3/envs/epd/bin/python
N=espmk1libripad5e6; V=$W/vad_si_dev0000
cd $L
nice $EPD rt_pick_x.py $W/split_a/data $V $W/split_a/dump $W/split_b/data $V $W/split_b/dump > $W/pickx_si_$N.txt 2>&1
nice $EPD $R/paper_metrics.py $W/split_a/data $W/split_a/dump $W/split_b/data $W/split_b/dump > $W/paper_metrics_si_$N.txt 2>&1
echo "=== $(date) 終わり"; touch $W/run_si_eval_1206.done
