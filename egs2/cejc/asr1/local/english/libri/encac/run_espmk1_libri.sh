#!/bin/bash
# 2026-12-02 silver13：提案手法（espmk1gs と同じ設定）を英語（LibriSpeech train-clean-100 の完了・継続のラベル）で学習する．
# 英語の音声認識モデル（libri_epd/asr1 の asr_20261201-libri100-cbc-blk42-sp）の学習が終わるのを待ってから始める（GPU を同時に使わない）．
# 日本語との違い：2 クラス（NCLS=2），補助タスクは BPE 500（--bpe），検証は学習データの 5% の話者（--valid_spk_frac 0.05．13 話者）．
# ほかは espmk1gs と同じ（CTCW=1.0・MAXSEC=12・lr 5e-4・2 エポック・bs 4 × acc 16）．
A=~/2025/espnet/egs2/libri_epd/asr1
E=$A/exp/asr_20261201-libri100-cbc-blk42-sp
O=$A/exp/encac_espmk1_libri100_20261202
until [ -e $A/run_libri_asr.done ] && [ -e $E/valid.loss.ave.pth ]; do
  pgrep -f run_libri_asr.sh >/dev/null || [ -e $A/run_libri_asr.done ] || { echo "$(date) 英語の音声認識の学習が止まった"; exit 1; }
  sleep 300
done
echo "=== $(date) 学習を始める"
cd ~/2026/work/encac_libri
export ENC=espnet:$E/valid.loss.ave.pth ESP_ASR1=$A ASR1=$A GTCONF=$E/config.yaml NCLS=2 TEXT_LANG=en
export PYTHONPATH=$HOME/2025/espnet PYTORCH_ALLOC_CONF=expandable_segments:True
MAXSEC=12 CTCW=1.0 ~/anaconda3/envs/espnet/bin/python train_ac.py $O --lr 5e-4 --train train_tc100_epd --valid_spk_frac 0.05 \
  --bpe $A/data/en_token_list/bpe_unigram500/bpe.model --bs 4 --acc 16 > $O.log 2>&1 && echo 終わり $(date) > $O.done
echo "=== $(date) 終わり"
