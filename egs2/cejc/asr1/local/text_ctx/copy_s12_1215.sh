#!/bin/bash
# 2026-12-15：silver13 で動かす．silver12 の 12/15 の結果（片方の話者だけ・印を外す版の乱数違い）を写し，済んだら split_uo を流す．GPU は使わない
S=/autofs/diamond5/share/users/kobori/text_ctx_s12; T=~/2026/work/text_ctx; cd $T
L="r2self r2other r32self r32other r2nospks1 r32nospks1"
until [ -e $S/run_text_ctx_s12_1215.done ] || [ $(date +%s) -gt $(date -d "2026-12-16 00:30" +%s) ]; do
  for n in $L; do
    [ -e $S/$n/result.json ] && [ ! -e $T/$n/result.json ] && { mkdir -p $T/$n; cp $S/$n/pred_*.npz $T/$n/; cp $S/$n.log $T/; cp $S/$n/result.json $T/$n/; echo "$(date) $n を写した"; }
  done
  sleep 120
done
for n in $L; do
  [ -e $S/$n/result.json ] && [ ! -e $T/$n/result.json ] && { mkdir -p $T/$n; cp $S/$n/pred_*.npz $T/$n/; cp $S/$n.log $T/; cp $S/$n/result.json $T/$n/; echo "$(date) $n を写した"; }
done
~/anaconda3/envs/epd/bin/python split_uo.py > split_uo_eval_1215.txt 2>&1
echo "$(date) 終わり"
