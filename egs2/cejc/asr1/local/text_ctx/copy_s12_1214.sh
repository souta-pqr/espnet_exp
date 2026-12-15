#!/bin/bash
# 2026-12-14：silver13 で動かす．silver12 の結果（result.json・pred_*.npz・log）が出るたびに ~/2026/work/text_ctx に写す．
#   run_text_ctx_1213.sh（ASR 学習の後に流れる）が，済んだ条件を飛ばせるようにするため．GPU は使わない
S=/autofs/diamond5/share/users/kobori/text_ctx_s12; T=~/2026/work/text_ctx
until [ -e $S/run_text_ctx_s12_1214.done ] || [ $(date +%s) -gt $(date -d "2026-12-14 20:30" +%s) ]; do
  for n in r32s1 r32pres1 c32meanG c32ctxG c32g1Gs1; do
    if [ -e $S/$n/result.json ] && [ ! -e $T/$n/result.json ]; then
      mkdir -p $T/$n; cp $S/$n/pred_*.npz $T/$n/; cp $S/$n.log $T/; cp $S/$n/result.json $T/$n/; echo "$(date) $n を写した"
    fi
  done
  sleep 120
done
for n in r32s1 r32pres1 c32meanG c32ctxG c32g1Gs1; do
  [ -e $S/$n/result.json ] && [ ! -e $T/$n/result.json ] && { mkdir -p $T/$n; cp $S/$n/pred_*.npz $T/$n/; cp $S/$n.log $T/; cp $S/$n/result.json $T/$n/; echo "$(date) $n を写した"; }
done
echo "$(date) 終わり"
