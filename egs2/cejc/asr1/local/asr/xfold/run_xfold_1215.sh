#!/bin/bash
# 2026-12-15：silver12（ユーザ「誰も使っていないので，数日かかるものでもいい」）．音声認識の誤りに強い文字のモデルのための準備．
#   CEJC の学習データを会話ごとに 2 つ（f0：227 会話・f1：226 会話）に分け，片方で学習した音声認識でもう片方を認識する
#   （学習データ全体のモデルで学習データを認識すると誤りが少なすぎる：学習データ 11%・評価データ 28%）．
#   音声認識の作りは今の音声認識（exp/asr_20261204-fujiecsj-g-blk42-sp）と同じ（CSJ のエンコーダから始め，3 通りの速さ，30 エポック・patience 5）．
#   GPU が 16 GB なので batch_bins を半分（350,000）にし，accum_grad を倍（16）にして 1 更新の量をそろえた．
#   開発データ（dev_g）は今の音声認識で認識する（学習に入っていないので評価データと同じ条件）．
#   結果：hyp/train_g/text（2 つの半分の認識を合わせたもの）・hyp/dev_g/text・hyp/cer.txt．終わりは run_xfold_1215.done
# 起動（silver12）：cd $O && setsid nohup bash run_xfold_1215.sh > run_xfold_1215.log 2>&1 < /dev/null &
O=/autofs/diamond5/share/users/kobori/asr_xfold
cd $O
PY=~/anaconda3/envs/espnet/bin/python
export PYTHONPATH=$O/code
until [ -e /autofs/diamond5/share/users/kobori/text_ctx_s12/run_text_ctx_s12_1215c.done ]; do sleep 60; done

train() {  # 名前（f0・f1）
  local f=$1 E=$O/exp/asr_$1
  [ -e $E/valid.loss.ave.pth ] && return 0
  echo "=== $(date) 学習 $f"
  OMP_NUM_THREADS=4 $PY -m espnet2.bin.turntaking_asr_train --config config_$f.yaml --output_dir $E --ngpu 1 \
    --batch_bins 350000 --accum_grad 16 --resume true --num_workers 4 --use_tensorboard false > $O/exp/train_$f.log 2>&1 \
    || { echo "$(date) 学習に失敗 $f"; grep -v -i warn $O/exp/train_$f.log | tail -n 5; return 1; }
  grep "epoch results" $E/train.log | tail -n 1 | cut -c1-200
  echo "=== $(date) 学習の終わり $f"
}
decode() {  # 出力 config 重み wav.scp 本数
  local D=$1 C=$2 M=$3 S=$4 nj=$5
  [ -e $D/text ] && return 0
  mkdir -p $D/log; echo "=== $(date) 認識 $D（$(wc -l < $S) 区間・$nj 本）"
  split -n l/$nj -d -a 2 <(cut -d' ' -f1 $S) $D/log/keys.
  for k in $D/log/keys.*; do
    i=${k##*.}
    OMP_NUM_THREADS=1 nice $PY -m espnet2.bin.turntaking_asr_inference --batch_size 1 --ngpu 0 \
      --data_path_and_name_and_type $S,speech,kaldi_ark --key_file $k --asr_train_config $C --asr_model_file $M \
      --output_dir $D/log/out.$i --config $O/decode_cbs_transducer_bounded.yaml > $D/log/infer.$i.log 2>&1 &
  done
  wait
  cat $D/log/out.*/1best_recog/text | sort > $D/text.tmp
  if [ $(wc -l < $D/text.tmp) -eq $(wc -l < $S) ]; then mv $D/text.tmp $D/text; echo "=== $(date) 認識の終わり $D"
  else echo "$(date) 認識が足りない $D：$(wc -l < $D/text.tmp)／$(wc -l < $S)"; fi
}

mkdir -p exp hyp
train f0 || exit 1
# f1 の学習（GPU）と並べて，f0 のモデルでの認識と開発データの認識を CPU で行う（16 本．メモリは 1 本 約 1.5 GB）
( decode $O/hyp/f0_test exp/asr_f0/config.yaml exp/asr_f0/valid.loss.ave.pth data/f0_test/wav.scp 12
  decode $O/hyp/dev_g full/config.yaml full/valid.loss.ave.pth data/dev_gark/wav.scp 12 ) &
train f1 || exit 1
wait
decode $O/hyp/f1_test exp/asr_f1/config.yaml exp/asr_f1/valid.loss.ave.pth data/f1_test/wav.scp 24
mkdir -p hyp/train_g
[ -e hyp/f0_test/text ] && [ -e hyp/f1_test/text ] && sort hyp/f0_test/text hyp/f1_test/text > hyp/train_g/text
nice $PY $O/cer.py data/f0_test/text hyp/f0_test/text data/f1_test/text hyp/f1_test/text data/dev_gark/text hyp/dev_g/text > hyp/cer.txt 2>&1
cat hyp/cer.txt
echo "=== $(date) すべて終わり"; touch run_xfold_1215.done
