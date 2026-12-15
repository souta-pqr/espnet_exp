#!/bin/bash
# Smart Turn v3.2 のテストデータ（pipecat-ai/smart-turn-data-v3.2-test，CC BY 4.0）を落とす（2026-11-30）
cd ~/2026/work/smartturn_test
for i in 0 1 2 3 4 5 6 7 8 9; do
  f=train-0000$i-of-00010.parquet
  [ -e $f.done ] && continue
  curl -sSL -o $f https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test/resolve/main/data/$f && touch $f.done
  echo "$(date) $f"
done
echo 終わり
