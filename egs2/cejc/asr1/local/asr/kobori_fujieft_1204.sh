#!/bin/bash
# 2026-12-04 12:40 silver13：藤江先生の CSJ だけのモデルのエンコーダから CEJC で学び直す（ユーザが 1 を選んだ．CSJ での事前学習はやめる）．
#   先生の CSJ＋CEJC＋Reazon の icefall のモデルは，私たちの eval_g 218 録音のうち 206 を学習に使っているので使わない．
#   0. kobori_csj3_1204.sh（PGID 2921760）が CEJC の統計（exp/asr_stats_raw_jp_g_word_sp/.done）を作り終えるのを待ち，その先（CSJ の統計・事前学習）を止める
#   1. myconf/train_asr_pureasr_conformer_blk42_fujiecsj_g.yaml（init_param で先生のエンコーダ）で学習 → 評価データ eval_g を認識
# 起動：setsid nohup bash kobori_fujieft_1204.sh > kobori_fujieft_1204.log 2>&1 < /dev/null &
set -u
cd ~/2025/espnet/egs2/cejc/asr1
export PATH=$HOME/anaconda3/envs/espnet/bin:$PATH
export PYTHONPATH=$HOME/2025/espnet
COMMON="--ngpu 1 --use_streaming false --use_disfluency_detection false --use_turntaking_detection true --use_multitask_transducer false --use_context_inputs false --nj 16 --inference_nj 16 --gpu_inference false --lang jp_g --feats_type raw --token_type word --use_lm false --use_word_lm false"
ST0=exp/asr_stats_raw_jp_g_word_sp

echo "=== $(date) 0. CEJC の統計を待つ"
until [ -e $ST0/.done ] || ! ps -p 2921760 > /dev/null; do sleep 60; done
if ps -p 2921760 -o args= | grep -q "bash kobori_csj3_1204.sh"; then
  kill -- -2921760; sleep 5; echo "kobori_csj3_1204.sh を止めた（CSJ の統計・事前学習はしない）"
fi
[ -e $ST0/.done ] || { echo "CEJC の統計ができていない"; exit 1; }

F=exp/asr_20261204-fujiecsj-g-blk42-sp
echo "=== $(date) 1. 先生のエンコーダから CEJC で学び直して評価データを認識"
./asr.sh --stage 11 --stop_stage 13 $COMMON --speed_perturb_factors '0.9 1.0 1.1' --train_set train_g --valid_set dev_gark --test_sets eval_g \
  --asr_stats_dir $ST0 --asr_config myconf/train_asr_pureasr_conformer_blk42_fujiecsj_g.yaml --asr_tag 20261204-fujiecsj-g-blk42-sp \
  --inference_config myconf/decode_cbs_transducer_bounded.yaml --inference_asr_model valid.loss.ave.pth || exit 1
grep -A4 "### WER" $F/RESULTS.md | tail -1
echo "=== $(date) すべて終わり"; touch kobori_fujieft_1204.done
