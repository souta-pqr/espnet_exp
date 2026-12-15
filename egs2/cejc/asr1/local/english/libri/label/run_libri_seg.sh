#!/bin/bash
# 2026-12-02 silver13：train-clean-100 のラベルを提案手法の学習データの形にする（CPU だけ．英語の音声認識の学習と同時に流す）．
# 1. libri_seg.py：発話区間末の時刻を作り直し，章ごとに音声をつないだ wav を書く（4 つに分けて並べる）
# （12/2：続きから再開できる．止まったら同じスクリプトを流し直す）
# 2. libri_build_data.py：libri_epd/asr1/data/train_tc100_epd（wav.scp・segments・text・tag）
cd ~/2026/work/libri_label
PY=~/anaconda3/envs/llm/bin/python
L=/home/kobori/2025/espnet/egs2/libri_epd/asr1/downloads/LibriSpeech   # 12/2：NAS の一時的な失敗で止まったので，手元にコピーしたものを読む
W=/home/kobori/2026/work/libri_label/wav_tc100
echo "=== $(date) 発話区間末の時刻と章ごとの wav"
for i in 0 1 2 3; do
  [ -e seg_tc100_$i.done ] && continue
  (SHARD=$i NSHARD=4 THREADS=4 OMP_NUM_THREADS=4 nice $PY libri_seg.py $L train-clean-100 $W seg_tc100_$i.jsonl > seg_tc100_$i.log 2>&1 && touch seg_tc100_$i.done) &
done
wait
for i in 0 1 2 3; do [ -e seg_tc100_$i.done ] || { echo "seg_tc100_$i が終わっていない"; exit 1; }; done
echo "=== $(date) 学習データ"
$PY libri_build_data.py seg_tc100_[0-3].jsonl g31_think_tc100_merged_and.jsonl $W ~/2025/espnet/egs2/libri_epd/asr1/data/train_tc100_epd && touch libri_seg.done
echo "=== $(date) 終わり"
