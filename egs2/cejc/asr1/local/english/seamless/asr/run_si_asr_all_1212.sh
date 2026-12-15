#!/bin/bash
# 2026-12-12 13:00（ユーザ「藤江先生が使っているので，影響ない範囲で使って」）：run_si_asr_all_1211.sh を止めて，silver13 の GPU を先生と分けて使う版にした．
#   - 先生の vLLM は GPU メモリを約 18 GB 使う（32 GB のうち）．同じ設定（batch_bins 700000）の学習は最大 30.7 GB 使ったので，
#     batch_bins を 1/3（233000）にし，accum_grad を 3 倍（24）にする（1 回の更新に使うデータの量は同じ）．メモリは約 10 GB の見込み．
#   - 学習を始める前に，ほかの人の GPU のプロセスがなくなるのを待つ．学習中にほかの人の GPU のプロセスが現れたら，gpu_yield_1212.sh が
#     学習を一時停止（SIGSTOP）し，いなくなったら再開（SIGCONT）する．
#   - データの準備（CPU）は nice 19・nj 4 にする．
#   中身（contextual block conformer＋transducer，myconf/train_asr_libri_cbc_blk42.yaml，最大 10 エポック，演技なしの会話の train すべて）は 1211 版と同じ．
# 起動（silver13）：cd ~/2025/espnet/egs2/si_asr/asr1 && setsid nohup bash run_si_asr_all_1212.sh > run_si_asr_all_1212.log 2>&1 < /dev/null &
set -e; set -u; set -o pipefail
cd ~/2025/espnet/egs2/si_asr/asr1
export PATH=~/anaconda3/envs/espnet/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
E=/autofs/diamond5/share/users/kobori/seamless_eval; C=/autofs/diamond5/share/users/kobori/seamless_check
stage=${stage:-1}
others() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user= -p $p; done | grep -v -x kobori | head -1; }
until [ -e $C/prep_nat_train13.done ]; do sleep 600; done
if [ $stage -le 1 ]; then
  echo "=== $(date) 学習データ"
  nice -n 19 python -I $C/prep_si_asr.py data/si_train_all $E/nat_train $E/nat_train2 $(for b in $(seq 3 13); do echo $E/nat_train$b; done)
  nice -n 19 utils/fix_data_dir.sh data/si_train_all
  stage=2
fi
while [ -n "$(others)" ] || [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -ge 2000 ]; do sleep 300; done
pgrep -u kobori -f gpu_yield_1212.sh > /dev/null || { setsid nohup bash gpu_yield_1212.sh > gpu_yield_1212.log 2>&1 < /dev/null & }
echo "=== $(date) asr.sh"
nice -n 19 ./asr.sh --stage $stage --stop_stage 11 --ngpu 1 \
    --use_streaming false --use_disfluency_detection false \
    --use_turntaking_detection false --use_multitask_transducer false --use_context_inputs false \
    --nj 4 --inference_nj 4 --lang en --feats_type raw --audio_format flac \
    --token_type bpe --nbpe 500 --bpe_train_text data/si_train_all/text \
    --max_wav_duration 30 \
    --asr_config myconf/train_asr_libri_cbc_blk42.yaml --asr_tag 20261210-siall-cbc-blk42 \
    --train_set si_train_all --valid_set si_dev --test_sets "si_test" \
    --asr_args "--max_epoch 10 --batch_bins 233000 --accum_grad 24" \
    --lm_train_text data/si_train_all/text --use_lm false --use_word_lm false "$@"
echo 終わり $(date) > run_si_asr_all_1210.done; touch run_si_asr_all_1211.done
pkill -u kobori -f gpu_yield_1212.sh || true
