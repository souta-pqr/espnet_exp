#!/bin/bash
# 2026-12-06（ユーザ了承「その内容で行なって」）：Seamless の dev・test 全体での評価と，英語の提案手法の Seamless での学び直し．
#   1. dev・test の書き出し（run_si_nat_dump_1206.sh）とラベル（nat_devtest_labels.done．silver3 の fetch_si.sh が書く）を待つ
#      → nat_dev で応答の決め方を選び nat_test で測る（提案手法 espmk1libripad5e6・VAP 2 チャネル・VAP 1 チャネル・Smart Turn）
#   2. train のラベル（nat_train_labels.done）を待つ → data/si_train・si_dev を作る（文字は大文字・句読点を外す．BPE は LibriSpeech のもの）
#      → 学び直す（LibriSpeech の英語の音声認識のエンコーダから．CEJC の提案手法と同じ CLIP=1・MAXSEC=12・CTCW=1.0．3 エポック）
#      → 逐次の重み → dev・test の書き出し → 選び直し・評価
# 起動：setsid nohup bash run_si_chain_1206.sh > run_si_chain_1206.log 2>&1 < /dev/null &
set -u
W=~/2026/work/si_eval; L=~/2026/work/libri_eval; R=~/2026/work/rt_eval_20261102; P=~/2026/work/exp-realtime-epd-pool
EPD=~/anaconda3/envs/epd/bin/python; ESP=~/anaconda3/envs/espnet/bin/python
E=/autofs/diamond5/share/users/kobori/seamless_eval
A=~/2025/espnet/egs2/libri_epd/asr1; EA=$A/exp/asr_20261201-libri100-cbc-blk42-sp
O=$A/exp/encac_espmk1_si_20261206; N=espmk1si; Wt=weights/encac_$N.pt
C=1:0.01,2:0.011,5:0.0134,10:0.0259,20:0.0529,30:0.0785,45:0.1179,60:0.1549,90:0.2328
cd $W
evalpick() {  # 名前（dump_nat_{dev,test}_$1）
  for s in dev test; do mkdir -p nat_${s}_data; ln -sf $E/nat_$s/segments nat_${s}_data/segments; ln -sf $E/nat_$s/tag.llm nat_${s}_data/tag; done
  (cd $L; nice $EPD rt_pick_x.py $W/nat_dev_data $W/vad_nat_dev $W/dump_nat_dev_$1 $W/nat_test_data $W/vad_nat_test $W/dump_nat_test_$1 > $W/pickx_nat_$1.txt 2>&1)
  (cd $L; nice $EPD $R/paper_metrics.py $W/nat_dev_data $W/dump_nat_dev_$1 $W/nat_test_data $W/dump_nat_test_$1 > $W/paper_metrics_nat_$1.txt 2>&1)
  echo "$(date) 評価 $1"; tail -n 2 paper_metrics_nat_$1.txt
}
echo "=== $(date) 1. 書き出しと dev・test のラベルを待つ"
until [ -e run_si_nat_dump_1206.done ] && [ -e $E/nat_devtest_labels.done ]; do
  [ -e run_si_nat_dump_1206.done ] || pgrep -f run_si_nat_dump_1206.sh > /dev/null || { echo "$(date) 書き出しが止まった"; exit 1; }
  sleep 300
done
for n in espmk1libripad5e6 vapst vapmono stpub; do [ -e pickx_nat_$n.txt ] || evalpick $n; done

echo "=== $(date) 2. train のラベルを待つ"
until [ -e $E/nat_train_labels.done ]; do sleep 600; done
mkd() {  # 元のデータ 出力の名前
  d=$A/data/$2; mkdir -p $d
  cp $E/$1/wav.scp $E/$1/segments $d/; cp $E/$1/tag.llm $d/tag
  python3 -c "
import re,sys
for l in open(sys.argv[1]):
    u,t=(l.rstrip(\"\n\").split(\" \",1)+[\"\"])[:2]
    print(u, re.sub(r\"\s+\",\" \",re.sub(r\"[^A-Z\x27 ]\",\" \",t.upper().replace(\"-\",\" \"))).strip())
" $E/$1/text > $d/text
  awk "NR==FNR{t[\$1]=1;next} (\$1 in t)" $d/tag $d/segments > $d/segments.tmp && mv $d/segments.tmp $d/segments   # ラベルのない区間を外す
  echo "$2 区間 $(wc -l < $d/segments)"
}
[ -s $A/data/si_train/tag ] || mkd nat_train si_train
[ -s $A/data/si_dev/tag ] || mkd nat_dev si_dev
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; do sleep 300; done
echo "=== $(date) 学び直し"
export ENC=espnet:$EA/valid.loss.ave.pth ESP_ASR1=$A ASR1=$A GTCONF=$EA/config.yaml NCLS=2 TEXT_LANG=en
if [ ! -e $O.done ]; then
  (cd ~/2026/work/encac_libri; PYTHONPATH=$HOME/2025/espnet PYTORCH_ALLOC_CONF=expandable_segments:True CLIP=1 MAXSEC=12 CTCW=1.0 $ESP train_ac.py $O --epochs 3 --lr 5e-4 \
    --train si_train --valid si_dev --bpe $A/data/en_token_list/bpe_unigram500/bpe.model --bs 4 --acc 16 > $O.log 2>&1) && echo 終わり $(date) > $O.done || { echo "$(date) 学習に失敗"; exit 1; }
fi
tail -n 2 $O.log
(cd ~/2026/work/encac_libri; PYTHONPATH=$HOME/2025/espnet OMP_NUM_THREADS=2 $ESP export_encac_libri.py $O/best.pt $P/$Wt 2>&1 | grep -v Flash) || exit 1
(cd $P; sed "s/P(継続)・P(完了)・P(相槌) の差の最大 {d\[0\]:.2e}・{d\[1\]:.2e}・{d\[2\]:.2e}/クラスごとの差の最大 {d}/" tools/check_encac.py > tools/kobori_check_2cls.py; \
  OMP_NUM_THREADS=2 $EPD tools/kobori_check_2cls.py $Wt 2>&1 | grep -v Flash | tail -n 2; rm -f tools/kobori_check_2cls.py)
for s in dev test; do
  o=$W/dump_nat_${s}_$N; S=$E/nat_$s/wav.scp
  [ -e $o.done ] && continue
  echo "=== $(date) 書き出し $s"
  (cd $P; for i in 0 1 2 3; do PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 $ESP $R/rt_dump.py --wav_scp $S --out $o --shard $i --nshard 4 --model encac --device cuda --encac $Wt --encac_cost $C --encac_ctx p0 > $W/log_dump_nat_${s}_${N}_$i.txt 2>&1 & done; wait)
  [ $(ls $o | grep -c "\.npz$") -eq $(wc -l < $S) ] && touch $o.done || { echo "書き出しが足りない $s"; exit 1; }
done
evalpick $N
echo "=== $(date) すべて終わり"; touch run_si_chain_1206.done
