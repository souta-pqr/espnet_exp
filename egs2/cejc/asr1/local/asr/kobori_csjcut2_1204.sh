#!/bin/bash
# 2026-12-04 12:15 kobori_csjcut_1204.sh の作り直し：区間ごとに flac を 1 つずつ書くと HDD の書き込みが律速（13 区間/秒・約 15 時間）なので，
# 1 つの flac.ark にまとめて書く（試しで 1 本 約 870 区間/秒）．asr.sh は dump の audio_format が flac.ark なら kaldi_ark で読む．
# 元の説明：CSJ の区間ごとの切り出し（kobori_csj_1204.sh の 1 をやり直す）．
# NFS の上の録音を区間ごとに開くと遅い（16 並列で約 23 区間/秒・I/O 待ち 29% → 約 11 時間）ので，
# 使う録音（約 75 GB）を silver13 の HDD（~/2026/work/csj_wav．NVMe ではない）にまとめて写してから切り出す．切り出した後に消す．
# 終わると dump/raw/csj_{train,valid}/.done ができ，kobori_csj2_1204.sh が続きを始める．
set -u
cd ~/2025/espnet/egs2/cejc/asr1
export PATH=$HOME/anaconda3/envs/espnet/bin:$PATH
export PYTHONPATH=$HOME/2025/espnet
LW=$HOME/2026/work/csj_wav
mkdir -p $LW
echo "=== $(date) 録音を写す"
cat data/csj_train/wav.scp data/csj_valid/wav.scp | grep -o "/autofs/diamond/share/corpus/CSJ/WAV/[^ ]*\.wav" | sort -u > $LW/files.txt
wc -l < $LW/files.txt
rsync -a --files-from=$LW/files.txt / $LW/ || exit 1
echo "=== $(date) 写した $(du -sh $LW | cut -f1)"
for d in csj_train csj_valid; do
  [ -e dump/raw/$d/.done ] && continue
  [ -e data/$d/wav.scp.nfs ] || cp data/$d/wav.scp data/$d/wav.scp.nfs
  sed "s#/autofs/diamond/share/corpus/CSJ/WAV/#$LW/autofs/diamond/share/corpus/CSJ/WAV/#" data/$d/wav.scp.nfs > data/$d/wav.scp
  echo "=== $(date) 切り出し $d"
  utils/fix_data_dir.sh data/$d > /dev/null || exit 1
  awk '{print $1, 1}' data/$d/text > data/$d/tag
  rm -rf dump/raw/org/$d dump/raw/$d
  utils/copy_data_dir.sh --validate_opts --non-print data/$d dump/raw/org/$d || exit 1
  rm -f dump/raw/org/$d/{segments,wav.scp}; cp data/$d/tag dump/raw/org/$d/
  scripts/audio/format_wav_scp.sh --nj 16 --cmd run.pl --audio-format flac.ark --fs 16k --segments data/$d/segments data/$d/wav.scp dump/raw/org/$d || exit 1
  echo raw > dump/raw/org/$d/feats_type; echo flac.ark > dump/raw/org/$d/audio_format
  utils/copy_data_dir.sh --validate_opts --non-print dump/raw/org/$d dump/raw/$d || exit 1
  cp dump/raw/org/$d/{wav.scp,utt2num_samples,tag,feats_type,audio_format} dump/raw/$d/
  [ $(wc -l < dump/raw/$d/wav.scp) -eq $(wc -l < data/$d/text) ] || { echo "切り出しが足りない $d"; exit 1; }
  touch dump/raw/$d/.done
done
rm -rf $LW
echo "=== $(date) すべて終わり（写した録音は消した）"; touch kobori_csjcut2_1204.done
