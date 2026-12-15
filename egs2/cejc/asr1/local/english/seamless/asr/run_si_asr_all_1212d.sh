#!/bin/bash
# 2026-12-12 23:25（ユーザ「silver13 使っていいことになったので使ってください」）：run_si_asr_all_1214.sh（火曜日 0:00 を待つ版）を止め，すぐ学習を始める版．
#   準備（ステージ 2〜10）は run_si_asr_all_1214.sh が 20:04 に済ませた（run_si_asr_all_1214.prep.done）．以下は 1214 版の説明（日付の待ちだけ外した）．
#   - 週末は GPU を使わない．学習に入る前の準備（asr.sh のステージ 2〜10．CPU）だけを nice 19 で進める．
#   - 火曜日（12/15）0:00 になったら，GPU の学習（ステージ 11）を元の設定（batch_bins 700000・accum_grad 8，メモリ最大約 31 GB）で始める．
#     火曜日は GPU をフルに使うので，一時停止の見張り（gpu_yield_1212.sh）は使わない．
#   - 0:00 にほかの人の GPU のプロセスがあれば，なくなるまで待つ（ほかの人のプロセスには何もしない）．
#   中身（contextual block conformer＋transducer，myconf/train_asr_libri_cbc_blk42.yaml，最大 10 エポック，演技なしの会話の train すべて）は 1211 版と同じ．
# 起動（silver13）：cd ~/2025/espnet/egs2/si_asr/asr1 && setsid nohup bash run_si_asr_all_1212d.sh > run_si_asr_all_1212d.log 2>&1 < /dev/null &
set -e; set -u; set -o pipefail
cd ~/2025/espnet/egs2/si_asr/asr1
export PATH=~/anaconda3/envs/espnet/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
others() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user= -p $p; done | grep -v -x kobori | head -1; }
common() {
  ./asr.sh --ngpu 1 \
    --use_streaming false --use_disfluency_detection false \
    --use_turntaking_detection false --use_multitask_transducer false --use_context_inputs false \
    --nj 8 --inference_nj 8 --lang en --feats_type raw --audio_format flac \
    --token_type bpe --nbpe 500 --bpe_train_text data/si_train_all/text \
    --max_wav_duration 30 \
    --asr_config myconf/train_asr_libri_cbc_blk42.yaml --asr_tag 20261210-siall-cbc-blk42 \
    --train_set si_train_all --valid_set si_dev --test_sets "si_test" \
    --asr_args "--max_epoch 10" \
    --lm_train_text data/si_train_all/text --use_lm false --use_word_lm false "$@"
}
if [ ! -e run_si_asr_all_1214.prep.done ]; then
  echo "=== $(date) 準備（ステージ 2〜10，CPU）"
  nice -n 19 bash -c "$(declare -f common); common --stage 2 --stop_stage 10"
  touch run_si_asr_all_1214.prep.done
fi
while [ -n "$(others)" ] || [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -ge 2000 ]; do sleep 300; done
echo "=== $(date) 学習（ステージ 11，GPU）"
common --stage 11 --stop_stage 11
echo 終わり $(date) > run_si_asr_all_1210.done; touch run_si_asr_all_1211.done
