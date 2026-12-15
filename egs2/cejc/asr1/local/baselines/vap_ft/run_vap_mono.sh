#!/bin/bash
# 1 チャネルの VAP を CEJC で学習し直し，開発・評価データの出力を作る（2026-10-30，silver13）。
# 起動：setsid nohup bash tt_analysis/vap_mono_ft_20261030/run.sh >> tt_analysis/vap_mono_ft_20261030/run.log 2>&1 < /dev/null &
set -u
cd /home/kobori/2025/espnet/egs2/cejc/asr1
PY=/home/kobori/anaconda3/envs/llm/bin/python
D=tt_analysis/vap_mono_ft_20261030
O=exp/vap_mono_ft_20261030
echo "===== $(date "+%m-%d %H:%M") 学習 開始"
[ -s $O/last.pth ] || $PY $D/train_vap_mono.py $O > $O.log 2>&1 || { echo "学習に失敗"; exit 1; }
for ds in dev_g eval_g; do
  echo "===== $(date "+%m-%d %H:%M") 出力 $ds"
  $PY tt_analysis/vap_mono_20261030/vap_mono_dump.py data/$ds tt_preds/vap_mono_ft_${ds}_post5.0.tsv $O/best.pth || { echo "出力に失敗 $ds"; exit 1; }
done
echo "===== $(date "+%m-%d %H:%M") すべて完了"
