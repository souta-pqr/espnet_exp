#!/bin/bash
# 2026-12-12 12:50（ユーザ「プロセス止まりました．いや予約消えているので，そのまま使用していいよ」）：藤江先生の予約がなくなったので，
#   run_si_asr_all_1212.sh（GPU メモリを抑え，先生のプロセスがある間は止める版）をやめ，元の設定（batch_bins 700000・accum_grad 8・nj 8）に戻した．
#   中身は run_si_asr_all_1211.sh と同じ（contextual block conformer＋transducer，myconf/train_asr_libri_cbc_blk42.yaml，最大 10 エポック，演技なしの会話の train すべて）．
# 起動（silver13）：cd ~/2025/espnet/egs2/si_asr/asr1 && setsid nohup bash run_si_asr_all_1212b.sh > run_si_asr_all_1212b.log 2>&1 < /dev/null &
set -e; set -u; set -o pipefail
cd ~/2025/espnet/egs2/si_asr/asr1
export PATH=~/anaconda3/envs/espnet/bin:$PATH
E=/autofs/diamond5/share/users/kobori/seamless_eval; C=/autofs/diamond5/share/users/kobori/seamless_check
stage=${stage:-1}
until [ -e $C/prep_nat_train13.done ]; do sleep 600; done
if [ $stage -le 1 ]; then
  echo "=== $(date) 学習データ"
  python -I $C/prep_si_asr.py data/si_train_all $E/nat_train $E/nat_train2 $(for b in $(seq 3 13); do echo $E/nat_train$b; done)
  utils/fix_data_dir.sh data/si_train_all
  stage=2
fi
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; do sleep 300; done
echo "=== $(date) asr.sh"
./asr.sh --stage $stage --stop_stage 11 --ngpu 1 \
    --use_streaming false --use_disfluency_detection false \
    --use_turntaking_detection false --use_multitask_transducer false --use_context_inputs false \
    --nj 8 --inference_nj 8 --lang en --feats_type raw --audio_format flac \
    --token_type bpe --nbpe 500 --bpe_train_text data/si_train_all/text \
    --max_wav_duration 30 \
    --asr_config myconf/train_asr_libri_cbc_blk42.yaml --asr_tag 20261210-siall-cbc-blk42 \
    --train_set si_train_all --valid_set si_dev --test_sets "si_test" \
    --asr_args "--max_epoch 10" \
    --lm_train_text data/si_train_all/text --use_lm false --use_word_lm false "$@"
echo 終わり $(date) > run_si_asr_all_1210.done; touch run_si_asr_all_1211.done
