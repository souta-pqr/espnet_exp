#!/bin/bash
# 2026-12-04 silver13：CEJC の音声認識の誤りを減らす 2 つ目．CSJ（484 時間）で事前学習 → CEJC（train_g，速度 3 通り）で学び直す．
# 構成は今の音声認識（exp/asr_20261006-pureasr-g-blk42-sp．評価の score_wer 28.8%）と同じ．出力層も CEJC の文字一覧のまま．
#   1. CSJ を区間ごとの flac に切り出す（data/csj_{train,valid} は silver11 で csj_prep.py が作った）
#   2. 統計（区間の長さ）．特徴量の正規化は CEJC の統計に置き換える（今のコードにそのまま差し替えられるように）
#   3. CSJ で事前学習（myconf/train_asr_pureasr_conformer_blk42_csjpre.yaml → exp/asr_20261204-csjpre-blk42）
#   4. CEJC で学び直す（myconf/train_asr_pureasr_conformer_blk42_csjft_g.yaml → exp/asr_20261204-csjft-g-blk42-sp）
#   5. 評価データを認識（CPU 16 並列．decode_cbs_transducer_bounded）
# 起動：setsid nohup bash kobori_csj_1204.sh > kobori_csj_1204.log 2>&1 < /dev/null &
# 止まったら同じスクリプトを流し直せば続きから（学習は asr.sh の --resume）．
set -u
cd ~/2025/espnet/egs2/cejc/asr1
export PATH=$HOME/anaconda3/envs/espnet/bin:$PATH
export PYTHONPATH=$HOME/2025/espnet
COMMON="--ngpu 1 --use_streaming false --use_disfluency_detection false --use_turntaking_detection true --use_multitask_transducer false --use_context_inputs false --nj 16 --inference_nj 16 --gpu_inference false --lang jp_g --feats_type raw --token_type word --use_lm false --use_word_lm false"

for d in csj_train csj_valid; do
  [ -e dump/raw/$d/.done ] && continue
  echo "=== $(date) 1. 切り出し $d"
  utils/fix_data_dir.sh data/$d > /dev/null || exit 1
  awk '{print $1, 1}' data/$d/text > data/$d/tag
  rm -rf dump/raw/org/$d dump/raw/$d
  utils/copy_data_dir.sh --validate_opts --non-print data/$d dump/raw/org/$d || exit 1
  rm -f dump/raw/org/$d/{segments,wav.scp}; cp data/$d/tag dump/raw/org/$d/
  scripts/audio/format_wav_scp.sh --nj 16 --cmd run.pl --audio-format flac --fs 16k --segments data/$d/segments data/$d/wav.scp dump/raw/org/$d || exit 1
  echo raw > dump/raw/org/$d/feats_type; echo flac > dump/raw/org/$d/audio_format
  utils/copy_data_dir.sh --validate_opts --non-print dump/raw/org/$d dump/raw/$d || exit 1
  cp dump/raw/org/$d/{wav.scp,utt2num_samples,tag,feats_type,audio_format} dump/raw/$d/
  [ $(wc -l < dump/raw/$d/wav.scp) -eq $(wc -l < data/$d/text) ] || { echo "切り出しが足りない $d"; exit 1; }
  touch dump/raw/$d/.done
done

echo "=== $(date) CEJC の統計が写されるのを待つ"
until [ -s exp/asr_stats_raw_jp_g_word_sp/train/feats_stats.npz ] && [ -s exp/asr_20261006-pureasr-g-blk42-sp/config.yaml ]; do sleep 300; done

ST=exp/asr_stats_raw_jp_g_word_csj
if [ ! -e $ST/.done ]; then
  echo "=== $(date) 2. 統計"
  ./asr.sh --stage 10 --stop_stage 10 $COMMON --train_set csj_train --valid_set csj_valid --test_sets csj_valid \
    --asr_stats_dir $ST --asr_config myconf/train_asr_pureasr_conformer_blk42_csjpre.yaml || exit 1
  cp $ST/train/feats_stats.npz $ST/train/feats_stats_csj.npz
  cp exp/asr_stats_raw_jp_g_word_sp/train/feats_stats.npz $ST/train/feats_stats.npz
  touch $ST/.done
fi

P=exp/asr_20261204-csjpre-blk42
if [ ! -s $P/valid.loss.ave.pth ]; then
  echo "=== $(date) 3. CSJ で事前学習"
  ./asr.sh --stage 11 --stop_stage 11 $COMMON --train_set csj_train --valid_set csj_valid --test_sets csj_valid \
    --asr_stats_dir $ST --asr_config myconf/train_asr_pureasr_conformer_blk42_csjpre.yaml --asr_tag 20261204-csjpre-blk42 || exit 1
  [ -s $P/valid.loss.ave.pth ] || { echo "事前学習の平均の重みがない"; exit 1; }
fi

F=exp/asr_20261204-csjft-g-blk42-sp
echo "=== $(date) 4〜5. CEJC で学び直して評価データを認識"
./asr.sh --stage 11 --stop_stage 13 $COMMON --speed_perturb_factors '0.9 1.0 1.1' --train_set train_g --valid_set dev_g --test_sets eval_g \
  --asr_stats_dir exp/asr_stats_raw_jp_g_word_sp --asr_config myconf/train_asr_pureasr_conformer_blk42_csjft_g.yaml --asr_tag 20261204-csjft-g-blk42-sp \
  --inference_config myconf/decode_cbs_transducer_bounded.yaml --inference_asr_model valid.loss.ave.pth || exit 1
grep -A4 "### WER" $F/RESULTS.md | tail -1
echo "=== $(date) すべて終わり"; touch kobori_csj_1204.done
