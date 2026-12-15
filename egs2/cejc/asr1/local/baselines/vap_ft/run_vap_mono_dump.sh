#!/bin/bash
# 1 チャネルの VAP（公開の重み）で開発・評価データの出力を作る（2026-10-30，silver13）
cd ~/2025/espnet/egs2/cejc/asr1
export OMP_NUM_THREADS=4
for ds in dev_g eval_g; do
  ~/anaconda3/envs/llm/bin/python tt_analysis/vap_mono_20261030/vap_mono_dump.py data/$ds tt_preds/vap_mono_${ds}_post5.0.tsv || { echo "失敗 $ds"; exit 1; }
done
echo "すべて完了"
