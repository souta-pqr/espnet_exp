#!/bin/bash
# 2026-12-04：run_libri_eval.sh の写し．エポックを 2 → 6 にした（2 エポックでは検証の損失がまだ下がっていた）．ほかは同じ
# 2026-12-03 silver13：英語の提案手法を，学習データにも評価と同じ無音を足して学び直し，LibriSpeech の dev-clean（応答の決め方を選ぶ）と
# test-clean（評価）で，CEJC と同じ逐次入力の評価にかける．
# 無音を足す理由（12/3．ユーザと決めた）：朗読は区間末の後の間が短い（完了の後の中央値 0.70 秒）．
#   - 評価：CEJC と同じ数え方（後ろに 2 秒以上の間がある完了の区間で latency）ができない
#   - 学習：区間末＋0〜2 秒の入力に次の発話の頭の声が入る（試しの 2 章では 233 区間のすべて）．無音の中で判定する評価と入力が食い違う
#   → 完了・継続を問わず，すべての発話区間末の後に 5 秒の無音（デジタルの 0）を足す．学習も評価も同じ
#   1. make_pad.py：train-clean-100 に無音を足す（CPU．ラベル付けと同時に流す）→ data/train_tc100_epd_pad5
#   2. ラベル付け（~/2026/work/libri_label/run_libri_evalsets.sh）が終わるのを待つ（GPU を空ける）
#   3. 学び直す（espmk1gs と同じ設定．exp/encac_espmk1_libri100pad5_20261203）→ 逐次の重み weights/encac_espmk1libripad5.pt（照合も）
#   4. dev-clean・test-clean に無音を足す → silero の確率 → 逐次入力の書き出し（p0・CEJC と同じ計算時間の表）
#   5. 応答の決め方の選び直し（rt_pick_x.py．相槌が無いので，rt_rule.py の「相槌の後に応答した割合」を 0 とする写しを使う）
#   6. 論文の評価項目（paper_metrics.py．2 値）
# 起動：setsid nohup bash run_libri_eval.sh > run_libri_eval.log 2>&1 < /dev/null &
# 止まったら同じスクリプトを流し直せば続きから．
set -u
W=~/2026/work/libri_eval
A=~/2025/espnet/egs2/libri_epd/asr1
E=$A/exp/asr_20261201-libri100-cbc-blk42-sp
O=$A/exp/encac_espmk1_libri100pad5e6_20261204
R=~/2026/work/rt_eval_20261102
P=~/2026/work/exp-realtime-epd-pool
LLM=~/anaconda3/envs/llm/bin/python
EPD=~/anaconda3/envs/epd/bin/python
ESP=~/anaconda3/envs/espnet/bin/python   # 学習・書き出しは espnet の環境（epd の環境の torch は GPU 非対応）
C=1:0.01,2:0.011,5:0.0134,10:0.0259,20:0.0529,30:0.0785,45:0.1179,60:0.1549,90:0.2328   # CEJC の提案手法と同じ計算時間の表（エンコーダは同じ構成）
N=espmk1libripad5e6
Wt=weights/encac_$N.pt
cd $W

echo "=== $(date) 1. train-clean-100 に無音を足す"
[ -s $A/data/train_tc100_epd_pad5/segments ] || nice $LLM make_pad.py $A/data/train_tc100_epd 5 $A/data/train_tc100_epd_pad5 $W/wav_train_tc100_pad5 || exit 1

echo "=== $(date) 2. ラベル付けを待つ"
until [ -e ~/2026/work/libri_label/libri_evalsets.done ]; do
  pgrep -u kobori -f run_libri_evalsets.sh > /dev/null || [ -e ~/2026/work/libri_label/libri_evalsets.done ] || { echo "$(date) ラベル付けが止まった"; exit 1; }
  sleep 300
done
until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -lt 2000 ]; do echo "$(date) GPU が空かない"; sleep 300; done

echo "=== $(date) 3. 学び直す"
export ENC=espnet:$E/valid.loss.ave.pth ESP_ASR1=$A ASR1=$A GTCONF=$E/config.yaml NCLS=2 TEXT_LANG=en
if [ ! -e $O.done ]; then
  (cd ~/2026/work/encac_libri; PYTHONPATH=$HOME/2025/espnet PYTORCH_ALLOC_CONF=expandable_segments:True MAXSEC=12 CTCW=1.0 $ESP train_ac.py $O --epochs 6 --lr 5e-4 --train train_tc100_epd_pad5 --valid_spk_frac 0.05 \
    --bpe $A/data/en_token_list/bpe_unigram500/bpe.model --bs 4 --acc 16 > $O.log 2>&1) && echo 終わり $(date) > $O.done || { echo "$(date) 学習に失敗"; exit 1; }
fi
tail -n 2 $O.log
(cd ~/2026/work/encac_libri; PYTHONPATH=$HOME/2025/espnet OMP_NUM_THREADS=2 $ESP export_encac_libri.py $O/best.pt $P/$Wt 2>&1 | grep -v Flash) || exit 1
(cd $P; sed "s/P(継続)・P(完了)・P(相槌) の差の最大 {d\[0\]:.2e}・{d\[1\]:.2e}・{d\[2\]:.2e}/クラスごとの差の最大 {d}/" tools/check_encac.py > tools/kobori_check_2cls.py; \
  OMP_NUM_THREADS=2 $EPD tools/kobori_check_2cls.py $Wt 2>&1 | grep -v Flash | tail -n 2; rm -f tools/kobori_check_2cls.py)

for n in dev_clean test_clean; do
  d=$A/data/${n}_epd_pad5
  echo "=== $(date) 4. 無音を足す・silero・書き出し $n"
  [ -s $d/segments ] || nice $LLM make_pad.py $A/data/${n}_epd 5 $d $W/wav_${n}_pad5 || exit 1
  if [ ! -e vad_${n}_pad5.done ]; then
    (cd $P; for i in 0 1 2 3; do PYTHONPATH=. OMP_NUM_THREADS=1 $EPD $R/train_vad.py $d/wav.scp $W/vad_${n}_pad5 $i 4 > $W/log_vad_${n}_$i.txt 2>&1 & done; wait)
    [ $(ls vad_${n}_pad5 | grep -c '\.npy$') -eq $(wc -l < $d/wav.scp) ] || { echo "silero が足りない $n"; exit 1; }
    touch vad_${n}_pad5.done
  fi
  if [ ! -e dump_${n}_$N.done ]; then
    (cd $P; for i in 0 1 2 3; do PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 $ESP $R/rt_dump.py --wav_scp $d/wav.scp --out $W/dump_${n}_$N \
      --shard $i --nshard 4 --model encac --device cuda --encac $Wt --encac_cost $C --encac_ctx p0 > $W/log_dump_${n}_$i.txt 2>&1 & done; wait)
    [ $(ls dump_${n}_$N | grep -c '\.npz$') -eq $(wc -l < $d/wav.scp) ] || { echo "書き出しが足りない $n"; exit 1; }
    touch dump_${n}_$N.done
  fi
done

echo "=== $(date) 5. 応答の決め方の選び直し"
nice $EPD rt_pick_x.py $A/data/dev_clean_epd_pad5 $W/vad_dev_clean_pad5 $W/dump_dev_clean_$N $A/data/test_clean_epd_pad5 $W/vad_test_clean_pad5 $W/dump_test_clean_$N > pickx_$N.txt 2>&1
echo "=== $(date) 6. 論文の評価項目"
nice $EPD $R/paper_metrics.py $A/data/dev_clean_epd_pad5 $W/dump_dev_clean_$N $A/data/test_clean_epd_pad5 $W/dump_test_clean_$N > paper_metrics_$N.txt 2>&1
echo "=== $(date) すべて終わり"; touch run_libri_eval_e6.done
