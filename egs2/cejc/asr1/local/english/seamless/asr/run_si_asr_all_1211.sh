#!/bin/bash
# 2026-12-11：テキストの上限の実験（~/2026/work/text_ctx/run_text_ctx_1211.sh．ユーザ「優先的に」）と Whisper-medium が終わるのも待つ版（元 run_si_asr_all_1210.sh）．
# 2026-12-10 23:00（ユーザ「時間かかってもいいので，それでやろう」）：run_si_asr_1210.sh（nat_train1〜3 の 336.7 時間）を止めて，
#   演技なしの会話の train をすべて（nat_train・nat_train2・nat_train3・nat_train4〜13．約 2,000 時間）使う版にした．構成は同じ
#   （contextual block conformer＋transducer．myconf/train_asr_libri_cbc_blk42.yaml．BPE 500 は書き起こしで作り直す．速度変更なし）．
#   データが約 6 倍なので最大 10 エポック．valid・test は run_si_asr_1210.sh の stage 1 で作った si_dev（4,000 区間）・si_test をそのまま使う．
#   Whisper-small の確認（run_si_chain5_wsmall_1210.sh）と，silver3 の prep_nat_all_1210.sh（ダウンロード）がどちらも終わってから始める．
# 起動（silver13）：cd ~/2025/espnet/egs2/si_asr/asr1 && setsid nohup bash run_si_asr_all_1211.sh > run_si_asr_all_1211.log 2>&1 < /dev/null &
set -e; set -u; set -o pipefail
cd ~/2025/espnet/egs2/si_asr/asr1
export PATH=~/anaconda3/envs/espnet/bin:$PATH
E=/autofs/diamond5/share/users/kobori/seamless_eval; C=/autofs/diamond5/share/users/kobori/seamless_check
stage=${stage:-1}
until [ -e $C/prep_nat_train13.done ] && [ -e ~/2026/work/text_ctx/run_text_ctx_1211.done ] && [ -e ~/2026/work/si_eval/run_si_chain7_wmed_1211.done ]; do sleep 600; done
until [ -e ~/2026/work/si_eval/run_si_chain5_wsmall_1210.done ]; do
  pgrep -f run_si_chain5_wsmall_1210.sh > /dev/null || { echo "$(date) Whisper-small の方が止まった"; exit 1; }
  sleep 300
done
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
