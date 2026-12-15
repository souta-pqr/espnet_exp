#!/bin/bash
# 2026-12-02：NAS の一時的な失敗（6:48）で止まった英語の音声認識の学習とデータ作りを，手元のコピーから再開する．
D=~/2025/espnet/egs2/libri_epd/asr1/downloads/LibriSpeech
until [ -e $D/copy.done ]; do sleep 30; done
mkdir -p $D/manifests && cp /autofs/diamond2/share/corpus/LibriSpeech/manifests/*.tsv $D/manifests/ || exit 1
echo "=== $(date) コピー終わり $(du -sh $D | cut -f1)"
~/2026/work/libri_label/relink_local.sh || exit 1
cd ~/2025/espnet/egs2/libri_epd/asr1
mv exp/asr_20261201-libri100-cbc-blk42-sp/train.log exp/asr_20261201-libri100-cbc-blk42-sp/train.log.stop_1202
echo "=== $(date) 学習を再開（5 エポック目の終わりの checkpoint.pth から）"
stage=11 setsid nohup ./run_libri_asr.sh > run_libri_asr_resume1202.log 2>&1 < /dev/null &
cd ~/2026/work/libri_label
for i in 0 1 2 3; do [ -e seg_tc100_$i.log ] && mv seg_tc100_$i.log seg_tc100_$i.log.stop_1202; done
echo "=== $(date) データ作りを再開"
setsid nohup ./run_libri_seg.sh > run_libri_seg.log 2>&1 < /dev/null &
