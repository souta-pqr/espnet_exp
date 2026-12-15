#!/bin/bash
# 2026-12-14：silver13 で動かす．silver12 の印を外す版（r32nospk・r2nospk）が済んだら ~/2026/work/text_ctx に写し，split_uo を流す．GPU は使わない
S=/autofs/diamond5/share/users/kobori/text_ctx_s12; T=~/2026/work/text_ctx; cd $T
until [ -e $S/run_text_ctx_s12_1214b.done ] || [ $(date +%s) -gt $(date -d "2026-12-14 20:30" +%s) ]; do sleep 120; done
for n in r32s1 r32pres1 c32meanG c32ctxG c32g1Gs1 r32nospk r2nospk; do
  [ -e $S/$n/result.json ] && [ ! -e $T/$n/result.json ] && { mkdir -p $T/$n; cp $S/$n/pred_*.npz $T/$n/; cp $S/$n.log $T/; cp $S/$n/result.json $T/$n/; echo "$(date) $n を写した"; }
done
~/anaconda3/envs/epd/bin/python split_uo.py > split_uo_eval_1214b.txt 2>&1
echo "$(date) 終わり"
