#!/usr/bin/env bash
# 2026-12-04：英語の純粋な音声認識（asr_20261201-libri100-cbc-blk42-sp，valid.loss.ave）の WER を test-clean で測る．CPU（GPU は提案手法の学習に使う）．
cd ~/2025/espnet/egs2/libri_epd/asr1
export PATH=~/anaconda3/envs/espnet/bin:$PATH
./asr.sh --stage 12 --stop_stage 13 --ngpu 0 --gpu_inference false \
    --use_streaming false --use_disfluency_detection false \
    --use_turntaking_detection false --use_multitask_transducer false \
    --nj 8 --inference_nj 8 --lang en --feats_type raw --audio_format flac \
    --token_type bpe --nbpe 500 --bpe_train_text data/train_clean_100/text \
    --max_wav_duration 30 --speed_perturb_factors "0.9 1.0 1.1" \
    --asr_config myconf/train_asr_libri_cbc_blk42.yaml --asr_tag 20261201-libri100-cbc-blk42-sp \
    --inference_config myconf/decode_transducer_b4.yaml --inference_asr_model valid.loss.ave.pth \
    --train_set train_clean_100 --valid_set dev_clean --test_sets "test_clean" \
    --lm_train_text data/train_clean_100/text --use_lm false --use_word_lm false
echo 終わり $(date) > run_libri_wer_1204.done
