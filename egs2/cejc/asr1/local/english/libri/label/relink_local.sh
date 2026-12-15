#!/bin/bash
# 2026-12-02：dump/raw の wav.scp で NAS（/autofs/diamond2）の元のファイルを直接指している行（速度 1.0 倍・開発・評価）を，
# 手元にコピーした downloads/LibriSpeech に向け直す（6:48 に NAS の読み出しが一時的に失敗して学習が止まったため）．元は wav.scp.nas_1202
set -e
cd ~/2025/espnet/egs2/libri_epd/asr1
D=$PWD/downloads/LibriSpeech
for d in train_clean_100_sp dev_clean test_clean test_other; do
  f=dump/raw/$d/wav.scp
  [ -e $f.nas_1202 ] || cp $f $f.nas_1202
  sed "s|/autofs/diamond2/share/corpus/LibriSpeech/|$D/|" $f.nas_1202 > $f
  n=$(awk '{print $2}' $f | grep -c "^$D/" || true)
  miss=$(awk '{print $2}' $f | grep "^$D/" | while read p; do [ -s "$p" ] || echo "$p"; done | wc -l)
  echo "$d：手元を指す $n 行，見つからない $miss 個，NAS を指す $(grep -c autofs $f || true) 行"
done
