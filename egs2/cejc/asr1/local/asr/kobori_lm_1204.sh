#!/bin/bash
# 2026-12-04 silver13：CEJC の音声認識の誤りを減らす 1 つ目．文字の言語モデル（LSTM 2 層 1024）を学習し，transducer に浅く組み合わせる（認識は silver11 の CPU で）．
#   cejc    ：CEJC の学習データの書き起こしだけ（silver11 の dump/raw/lm_train.txt と同じ．312,688 文）
#   cejclab ：CEJC を 2 回＋LaboroTVSpeech の書き起こし（約 160 万文．laboro2cejc.py で CEJC の形に直した）
# 起動：setsid nohup bash kobori_lm_1204.sh > kobori_lm_1204.log 2>&1 < /dev/null &
set -u
cd ~/2025/espnet/egs2/cejc/asr1
PY=~/anaconda3/envs/espnet/bin/python
export PYTHONPATH=$HOME/2025/espnet
TL=data/jp_g_token_list/word/tokens.txt
N=$(wc -l < $TL)
C=myconf/train_lm_lstm1024.yaml
D=lm_text
[ -s $D/lm_cejclab.txt ] || { cat $D/lm_cejc.txt; sed 's/^/r2_/' $D/lm_cejc.txt; cat $D/lm_laboro.txt; } > $D/lm_cejclab.txt
for tag in cejc cejclab; do
  T=$D/lm_$tag.txt; S=exp/lm_stats_${tag}_20261204; O=exp/lm_${tag}_lstm1024_20261204
  [ -e $O.done ] && continue
  echo "=== $(date) $tag：統計"
  if [ ! -s $S/train/text_shape.word ]; then
    $PY -m espnet2.bin.lm_train --collect_stats true --use_preprocessor true --token_type word --token_list $TL \
      --non_linguistic_symbols none --cleaner none --g2p none \
      --train_data_path_and_name_and_type $T,text,text --valid_data_path_and_name_and_type dump/raw/dev_g/text,text,text \
      --train_shape_file $T --valid_shape_file dump/raw/dev_g/text --output_dir $S --config $C > $S.log 2>&1 || { echo 統計に失敗; exit 1; }
    for s in train valid; do awk -v N=$N '{print $0 "," N}' $S/$s/text_shape > $S/$s/text_shape.word; done
  fi
  echo "=== $(date) $tag：学習"
  $PY -m espnet2.bin.lm_train --ngpu 1 --use_preprocessor true --token_type word --token_list $TL \
    --non_linguistic_symbols none --cleaner none --g2p none \
    --train_data_path_and_name_and_type $T,text,text --train_shape_file $S/train/text_shape.word \
    --valid_data_path_and_name_and_type dump/raw/dev_g/text,text,text --valid_shape_file $S/valid/text_shape.word \
    --fold_length 150 --resume true --output_dir $O --config $C $( [ $tag = cejclab ] && echo --max_epoch 8 --patience 2 ) > $O.log 2>&1 || { echo 学習に失敗 $tag; exit 1; }
  grep -E "[0-9]+epoch results" $O.log | sed -E "s/.*INFO: ([0-9]+epoch).*\[valid\] (loss=[0-9.]+).*/\1 \2/" | tail -n 3
  touch $O.done
done
echo "=== $(date) すべて終わり"; touch kobori_lm_1204.done
