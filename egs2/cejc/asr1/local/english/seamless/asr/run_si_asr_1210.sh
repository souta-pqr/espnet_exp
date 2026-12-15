#!/bin/bash
# 2026-12-10（ユーザ「LibriSpeech 100 時間のエンコーダにこだわる理由は？Seamless の方がいいのでは」「それで行っていきましょう」）：
#   英語の音声認識（提案手法のエンコーダ）を Seamless Interaction の演技なしの会話で学習し直す．構成は LibriSpeech・日本語と同じ
#   （contextual block conformer＋transducer．myconf/train_asr_libri_cbc_blk42.yaml）．BPE 500 は Seamless の書き起こしで作り直す．
#   train：nat_train・nat_train2・nat_train3（ラベル付けを待たない．書き起こしだけ使う）．valid：nat_dev から 4,000 区間．
#   速度変更はしない（データが LibriSpeech の約 4 倍あるため）．最大 30 エポック（1 エポック約 1.5 時間の見込み）．
#   run_si_chain5_wsmall_1210.sh（Whisper-small の確認）が終わってから始める（dump と GPU の学習を並べない）．
#   dump・exp は diamond5 の share に置く（レシピの dump・exp はそこへのリンク）．
# 起動（silver13）：cd ~/2025/espnet/egs2/si_asr/asr1 && setsid nohup bash run_si_asr_1210.sh > run_si_asr_1210.log 2>&1 < /dev/null &
set -e; set -u; set -o pipefail
cd ~/2025/espnet/egs2/si_asr/asr1
export PATH=~/anaconda3/envs/espnet/bin:$PATH
E=/autofs/diamond5/share/users/kobori/seamless_eval; C=/autofs/diamond5/share/users/kobori/seamless_check
stage=${stage:-1}
if [ $stage -le 1 ]; then
  python -I $C/prep_si_asr.py data/si_train $E/nat_train $E/nat_train2 $E/nat_train3
  python -I $C/prep_si_asr.py data/si_dev_all $E/nat_dev
  python -I $C/prep_si_asr.py data/si_test $E/nat_test
  utils/subset_data_dir.sh data/si_dev_all 4000 data/si_dev
  for d in si_train si_dev si_test; do utils/fix_data_dir.sh data/$d; done
  stage=2
fi
until [ -e ~/2026/work/si_eval/run_si_chain5_wsmall_1210.done ]; do
  pgrep -f run_si_chain5_wsmall_1210.sh > /dev/null || { echo "$(date) Whisper-small の方が止まった"; exit 1; }
  sleep 300
done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; do sleep 300; done
echo "=== $(date) asr.sh"
./asr.sh --stage $stage --stop_stage 11 --ngpu 1 \
    --use_streaming false --use_disfluency_detection false \
    --use_turntaking_detection false --use_multitask_transducer false \
    --nj 8 --inference_nj 8 --lang en --feats_type raw --audio_format flac \
    --token_type bpe --nbpe 500 --bpe_train_text data/si_train/text \
    --max_wav_duration 30 \
    --asr_config myconf/train_asr_libri_cbc_blk42.yaml --asr_tag 20261210-si-cbc-blk42 \
    --train_set si_train --valid_set si_dev --test_sets "si_test" \
    --asr_args "--max_epoch 30" \
    --lm_train_text data/si_train/text --use_lm false --use_word_lm false "$@"
echo 終わり $(date) > run_si_asr_1210.done
