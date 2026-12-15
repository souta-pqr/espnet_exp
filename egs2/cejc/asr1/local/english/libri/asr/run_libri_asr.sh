#!/usr/bin/env bash
# 2026-12-01 silver13：英語（LibriSpeech train-clean-100）の純粋な音声認識モデルを学習する（提案手法の英語版のエンコーダ）．
# 構成は日本語の Stage1 と同じ（myconf/train_asr_libri_cbc_blk42.yaml）．速度変更 0.9・1.0・1.1，BPE 500．
# 段階 1：data/ を作る．2〜5：速度変更・dump・BPE（CPU）．10・11：統計と学習（GPU）．
set -e; set -u; set -o pipefail
cd ~/2025/espnet/egs2/libri_epd/asr1
export PATH=~/anaconda3/envs/espnet/bin:$PATH
L=/autofs/diamond2/share/corpus/LibriSpeech
stage=${stage:-1}
if [ $stage -le 1 ]; then
  python local/data_prep.py $L train-clean-100 data/train_clean_100
  python local/data_prep.py $L dev-clean data/dev_clean
  python local/data_prep.py $L test-clean data/test_clean
  python local/data_prep.py $L test-other data/test_other
  for d in train_clean_100 dev_clean test_clean test_other; do utils/utt2spk_to_spk2utt.pl data/$d/utt2spk > data/$d/spk2utt; utils/fix_data_dir.sh data/$d; done
  stage=2
fi
./asr.sh --stage $stage --stop_stage 11 --ngpu 1 \
    --use_streaming false --use_disfluency_detection false \
    --use_turntaking_detection false --use_multitask_transducer false \
    --nj 8 --inference_nj 8 --lang en --feats_type raw --audio_format flac \
    --token_type bpe --nbpe 500 --bpe_train_text data/train_clean_100/text \
    --max_wav_duration 30 --speed_perturb_factors "0.9 1.0 1.1" \
    --asr_config myconf/train_asr_libri_cbc_blk42.yaml --asr_tag 20261201-libri100-cbc-blk42-sp \
    --train_set train_clean_100 --valid_set dev_clean --test_sets "test_clean test_other" \
    --lm_train_text data/train_clean_100/text --use_lm false --use_word_lm false "$@"
echo 終わり $(date) > run_libri_asr.done
