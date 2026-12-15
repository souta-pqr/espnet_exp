#!/bin/bash
# 2026-12-04 silver13（CPU．silver11 は他の人が予約しているので移した）：CEJC の音声認識（asr_20261006-pureasr-g-blk42-sp．評価データの score_wer 28.8%）に，
# silver13 で学習した文字の言語モデル（kobori_lm_1204.sh）を浅く組み合わせる．
#   1. 開発データの 3000 区間（固定の乱数）で，言語モデル（cejc・cejclab）と重み（0.1〜0.5）を選ぶ．重み 0 も同じ区間で測る
#   2. 最も良い組み合わせで評価データ（42,130 区間）を認識する
# 数え方：score_wer と同じ（空白区切りの文字を単位とする編集距離）と，タグ（(F・(D・)・<mask>・<unclear>）を除いた文字．cer_lm.py
# 起動：setsid nohup bash kobori_lmdec_1204.sh > kobori_lmdec_1204.log 2>&1 < /dev/null &
set -u
cd ~/2025/espnet/egs2/cejc/asr1
PY=$HOME/anaconda3/envs/espnet/bin/python; export PYTHONPATH=$HOME/2025/espnet
# CSJ の切り出し（16 並列）が終わってから始める．1 本約 0.9 GB なので 6 本まで（学習と同じ機械）
until [ -e dump/raw/csj_valid/.done ]; do sleep 120; done
E=exp/asr_20261006-pureasr-g-blk42-sp
W=exp/lmdec_20261204
mkdir -p $W
[ -s $W/dev3k.keys ] || awk '{print $1}' dump/raw/dev_g/wav.scp | shuf -n 3000 --random-source=<(yes) | sort > $W/dev3k.keys
awk '{print $1}' dump/raw/eval_g/wav.scp > $W/eval.keys

dec() {  # 名前 言語モデル 重み データ キー 並列数
  local name=$1 lm=$2 w=$3 set=$4 keys=$5 nj=$6 O=$W/$1
  [ -s $O/hyp.txt ] && return
  rm -rf $O; mkdir -p $O; split -n l/$nj -d -a 2 $keys $O/keys.
  for k in $O/keys.*; do i=${k##*.}
    OMP_NUM_THREADS=1 nice $PY -m espnet2.bin.asr_inference --batch_size 1 --ngpu 0 --data_path_and_name_and_type dump/raw/$set/wav.scp,speech,sound \
      --key_file $k --asr_train_config $E/config.yaml --asr_model_file $E/valid.loss.ave.pth \
      $( [ $lm != none ] && echo --lm_train_config $lm/config.yaml --lm_file $lm/valid.loss.best.pth --lm_weight $w ) \
      --output_dir $O/out.$i --config myconf/decode_cbs_transducer_bounded.yaml > $O/log.$i 2>&1 &
  done; wait
  cat $O/out.*/1best_recog/text | sort > $O/hyp.tmp
  [ $(wc -l < $O/hyp.tmp) -eq $(wc -l < $keys) ] && mv $O/hyp.tmp $O/hyp.txt || echo "$(date) 認識が足りない $name"
  echo "$name $($PY cer_lm.py dump/raw/$set/text $O/hyp.txt)"
}

echo "=== $(date) 重み 0"
# 重み 0 は silver11 で測った（24.21／23.39）
for tag in cejc cejclab; do
  L=exp/lm_${tag}_lstm1024_20261204
  [ -s $L/valid.loss.best.pth ] || { echo "言語モデルがない $L"; exit 1; }
  echo "=== $(date) $tag"
  for w in 0.1 0.2 0.3 0.5; do
    dec dev3k_${tag}_$w $L $w dev_g $W/dev3k.keys 6
    :
  done; wait
done
best=$(for f in $W/dev3k_*/hyp.txt; do n=$(basename $(dirname $f)); echo "$n $($PY cer_lm.py dump/raw/dev_g/text $f | awk '{print $2}')"; done | sort -k2 -n | head -1 | cut -d' ' -f1)
echo "=== $(date) 開発で最も良い：$best"
tag=$(echo $best | cut -d_ -f2); w=$(echo $best | cut -d_ -f3)
if [ "$tag" = lm0 ]; then echo "言語モデルは効かない"; else dec eval_${tag}_$w exp/lm_${tag}_lstm1024_20261204 $w eval_g $W/eval.keys 6; fi
# 重み 0 の評価は既存の結果（28.83／27.94）
echo "=== $(date) すべて終わり"; touch kobori_lmdec_1204.done
