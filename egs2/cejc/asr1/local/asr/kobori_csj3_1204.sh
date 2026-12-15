#!/bin/bash
# 2026-12-04 12:30 silver13：kobori_csjcut*_1204.sh・kobori_csj2_1204.sh の置き換え．
# 区間ごとに小さい flac を /home の HDD に書くと書き込みが律速（13 個/秒）だった．/home には大きなデータを置かない（ユーザ）．
# → 録音は diamond から直接読み，切り出した音声は flac.ark にまとめて diamond5（$OUT）に書く（試しで 1 本 約 430 区間/秒）．
#   0. CSJ の切り出し（csj_train・csj_valid．dump/raw/org/<d>/data は $OUT/<d> へのリンク）
#   1. CEJC の train_g_sp（速度 0.9・1.0・1.1）と dev_g を ark に（make_g_ark_1204.py．検証は dev_gark）
#   2. CEJC の統計 → 3. CSJ の統計（正規化は 2 に置き換える）→ 4. CSJ で事前学習 → 5. CEJC で学び直して評価データを認識
# 起動：setsid nohup bash kobori_csj3_1204.sh > kobori_csj3_1204.log 2>&1 < /dev/null &
set -u
cd ~/2025/espnet/egs2/cejc/asr1
export PATH=$HOME/anaconda3/envs/espnet/bin:$PATH
export PYTHONPATH=$HOME/2025/espnet
OUT=/autofs/diamond5/share/users/kobori/asr_dump_1204
COMMON="--ngpu 1 --use_streaming false --use_disfluency_detection false --use_turntaking_detection true --use_multitask_transducer false --use_context_inputs false --nj 16 --inference_nj 16 --gpu_inference false --lang jp_g --feats_type raw --token_type word --use_lm false --use_word_lm false"

for d in csj_train csj_valid; do
  [ -e dump/raw/$d/.done ] && continue
  echo "=== $(date) 0. CSJ の切り出し $d"
  utils/fix_data_dir.sh data/$d > /dev/null || exit 1
  awk '{print $1, 1}' data/$d/text > data/$d/tag
  rm -rf dump/raw/org/$d dump/raw/$d $OUT/$d
  mkdir -p $OUT/$d
  utils/copy_data_dir.sh --validate_opts --non-print data/$d dump/raw/org/$d || exit 1
  rm -f dump/raw/org/$d/{segments,wav.scp}; cp data/$d/tag dump/raw/org/$d/
  ln -s $OUT/$d dump/raw/org/$d/data
  scripts/audio/format_wav_scp.sh --nj 8 --cmd run.pl --audio-format flac.ark --fs 16k --segments data/$d/segments data/$d/wav.scp dump/raw/org/$d || exit 1
  echo raw > dump/raw/org/$d/feats_type; echo flac.ark > dump/raw/org/$d/audio_format
  utils/copy_data_dir.sh --validate_opts --non-print dump/raw/org/$d dump/raw/$d || exit 1
  cp dump/raw/org/$d/{wav.scp,utt2num_samples,tag,feats_type,audio_format} dump/raw/$d/
  [ $(wc -l < dump/raw/$d/wav.scp) -eq $(wc -l < data/$d/text) ] || { echo "切り出しが足りない $d"; exit 1; }
  touch dump/raw/$d/.done
done

if [ ! -e dump/raw/train_g_sp/.done ]; then
  echo "=== $(date) 1. CEJC の train_g_sp と dev_g を ark に"
  nice python make_g_ark_1204.py 8 || exit 1
  touch dump/raw/train_g_sp/.done
fi

ST0=exp/asr_stats_raw_jp_g_word_sp
if [ ! -e $ST0/.done ]; then
  echo "=== $(date) 2. CEJC の統計"
  ./asr.sh --stage 10 --stop_stage 10 $COMMON --speed_perturb_factors '0.9 1.0 1.1' --train_set train_g --valid_set dev_gark --test_sets eval_g \
    --asr_stats_dir $ST0 --asr_config myconf/train_asr_pureasr_conformer_blk42_csjft_g.yaml || exit 1
  touch $ST0/.done
fi

ST=exp/asr_stats_raw_jp_g_word_csj
if [ ! -e $ST/.done ]; then
  echo "=== $(date) 3. CSJ の統計"
  ./asr.sh --stage 10 --stop_stage 10 $COMMON --train_set csj_train --valid_set csj_valid --test_sets csj_valid \
    --asr_stats_dir $ST --asr_config myconf/train_asr_pureasr_conformer_blk42_csjpre.yaml || exit 1
  cp $ST/train/feats_stats.npz $ST/train/feats_stats_csj.npz
  cp $ST0/train/feats_stats.npz $ST/train/feats_stats.npz
  touch $ST/.done
fi

P=exp/asr_20261204-csjpre-blk42
if [ ! -s $P/valid.loss.ave.pth ]; then
  echo "=== $(date) 4. CSJ で事前学習"
  ./asr.sh --stage 11 --stop_stage 11 $COMMON --train_set csj_train --valid_set csj_valid --test_sets csj_valid \
    --asr_stats_dir $ST --asr_config myconf/train_asr_pureasr_conformer_blk42_csjpre.yaml --asr_tag 20261204-csjpre-blk42 || exit 1
  [ -s $P/valid.loss.ave.pth ] || { echo "事前学習の平均の重みがない"; exit 1; }
fi

F=exp/asr_20261204-csjft-g-blk42-sp
echo "=== $(date) 5. CEJC で学び直して評価データを認識"
./asr.sh --stage 11 --stop_stage 13 $COMMON --speed_perturb_factors '0.9 1.0 1.1' --train_set train_g --valid_set dev_gark --test_sets eval_g \
  --asr_stats_dir $ST0 --asr_config myconf/train_asr_pureasr_conformer_blk42_csjft_g.yaml --asr_tag 20261204-csjft-g-blk42-sp \
  --inference_config myconf/decode_cbs_transducer_bounded.yaml --inference_asr_model valid.loss.ave.pth || exit 1
grep -A4 "### WER" $F/RESULTS.md | tail -1
echo "=== $(date) すべて終わり"; touch kobori_csj3_1204.done
