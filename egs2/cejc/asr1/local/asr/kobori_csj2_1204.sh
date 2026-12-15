#!/bin/bash
# 2026-12-04 silver13：kobori_csj_1204.sh の続き（置き換え）．silver11 は他の人が予約しているので，
# CEJC の速度を変えた学習データと統計を silver11 から写すのをやめ，silver13 の中で作る．
#   0. kobori_csj_1204.sh（PID 2772462）の CSJ の切り出しが終わるのを待って止める（その後は統計を待つだけなので）
#   1. CEJC の train_g_sp を作る（make_train_g_sp_s13.py．速度 0.9・1.1 の足りない分は sox）
#   2. CEJC の統計（exp/asr_stats_raw_jp_g_word_sp．silver11 の今のモデルの統計と同じデータから作る）
#   3. CSJ の統計（区間の長さ）．正規化は 2 の CEJC の統計に置き換える
#   4. CSJ で事前学習 → 5. CEJC で学び直して評価データを認識（kobori_csj_1204.sh と同じ）
# 起動：setsid nohup bash kobori_csj2_1204.sh > kobori_csj2_1204.log 2>&1 < /dev/null &
set -u
cd ~/2025/espnet/egs2/cejc/asr1
export PATH=$HOME/anaconda3/envs/espnet/bin:$PATH
export PYTHONPATH=$HOME/2025/espnet
COMMON="--ngpu 1 --use_streaming false --use_disfluency_detection false --use_turntaking_detection true --use_multitask_transducer false --use_context_inputs false --nj 16 --inference_nj 16 --gpu_inference false --lang jp_g --feats_type raw --token_type word --use_lm false --use_word_lm false"

echo "=== $(date) 0. CSJ の切り出しを待つ"
until [ -e dump/raw/csj_valid/.done ]; do sleep 120; done
ps -p 2772462 -o args= | grep -q "bash kobori_csj_1204.sh" && kill 2772462 && echo "kobori_csj_1204.sh を止めた"

if [ ! -e dump/raw/train_g_sp/.done ]; then
  echo "=== $(date) 1. CEJC の train_g_sp"
  nice python make_train_g_sp_s13.py 12 || exit 1
  touch dump/raw/train_g_sp/.done
fi

ST0=exp/asr_stats_raw_jp_g_word_sp
if [ ! -e $ST0/.done ]; then
  echo "=== $(date) 2. CEJC の統計"
  ./asr.sh --stage 10 --stop_stage 10 $COMMON --speed_perturb_factors '0.9 1.0 1.1' --train_set train_g --valid_set dev_g --test_sets eval_g \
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
./asr.sh --stage 11 --stop_stage 13 $COMMON --speed_perturb_factors '0.9 1.0 1.1' --train_set train_g --valid_set dev_g --test_sets eval_g \
  --asr_stats_dir $ST0 --asr_config myconf/train_asr_pureasr_conformer_blk42_csjft_g.yaml --asr_tag 20261204-csjft-g-blk42-sp \
  --inference_config myconf/decode_cbs_transducer_bounded.yaml --inference_asr_model valid.loss.ave.pth || exit 1
grep -A4 "### WER" $F/RESULTS.md | tail -1
echo "=== $(date) すべて終わり"; touch kobori_csj2_1204.done
