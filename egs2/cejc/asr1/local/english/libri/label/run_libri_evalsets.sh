#!/bin/bash
# 2026-12-03 silver13：英語の評価データ（dev-clean：応答の決め方を選ぶ．test-clean：評価）に完了・継続のラベルを付け，提案手法の評価データの形にする．
# train-clean-100 と同じ手順：
#   1. libri_prep.py：発話区間末と文脈，libri_seg.py：発話区間末の時刻と章ごとの wav（どちらも CPU．LLM と重ねない）
#   2. gemma で判定（思考あり・上限 2,560 トークン．GPU）
#   3. 答えが取れなかったものを上限 7,168 で判定し直す（GPU）
#   4. merge_and_eval.py：まとめと「and」の基準
#   5. libri_build_data.py：libri_epd/asr1/data/{dev,test}_clean_epd（wav.scp・segments・text・tag）
# 起動：setsid nohup bash run_libri_evalsets.sh > run_libri_evalsets.log 2>&1 < /dev/null &
# 止まったら同じスクリプトを流し直せば続きから（.done のある段は飛ばす）．
set -u
cd ~/2026/work/libri_label
PY=~/anaconda3/envs/llm/bin/python
L=/home/kobori/2025/espnet/egs2/libri_epd/asr1/downloads/LibriSpeech   # 手元のコピー（12/2 に NAS の読み出しが一時的に失敗したため）
A=/home/kobori/2025/espnet/egs2/libri_epd/asr1
M=/autofs/diamond5/share/cache/huggingface/hub/models--google--gemma-4-31B-it-qat-w4a16-ct/snapshots/52f3f65bc7a02d555763bc923bd1d9094898219d
SETS="dev-clean test-clean"

echo "=== $(date) 1. 発話区間末と文脈・発話区間末の時刻と章ごとの wav（CPU．2 つのデータ × 2 つに分ける × 2 スクリプト × 2 スレッド）"
for s in $SETS; do
  n=${s/-/_}
  for i in 0 1; do
    [ -e ${n}_$i.done ] || (SHARD=$i NSHARD=2 THREADS=2 OMP_NUM_THREADS=2 nice $PY libri_prep.py $L $s pc/$s.json 99999 ${n}_$i.jsonl > prep_${n}_$i.log 2>&1 && touch ${n}_$i.done) &
    [ -e seg_${n}_$i.done ] || (SHARD=$i NSHARD=2 THREADS=2 OMP_NUM_THREADS=2 nice $PY libri_seg.py $L $s wav_$n seg_${n}_$i.jsonl > seg_${n}_$i.log 2>&1 && touch seg_${n}_$i.done) &
  done
done
wait
for s in $SETS; do
  n=${s/-/_}
  for i in 0 1; do [ -e ${n}_$i.done ] && [ -e seg_${n}_$i.done ] || { echo "${n}_$i が終わっていない"; exit 1; }; done
  cat ${n}_0.jsonl ${n}_1.jsonl > $n.jsonl
  echo "$s：発話区間末 $(wc -l < $n.jsonl) 個"
done

echo "=== $(date) 2. gemma で判定（GPU）"
until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge 30500 ]; do echo "$(date) GPU のメモリが空かない"; sleep 120; done
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in $SETS; do
  n=${s/-/_}
  [ -e g31_think_$n.done ] && continue
  $PY libri_llm.py $n.jsonl $M g31_think_$n --thinking --max-tokens 2560 > g31_think_$n.out 2>&1 && touch g31_think_$n.done
  echo "=== $(date) $s の判定 終わり"
done

echo "=== $(date) 3. 答えが取れなかったものを判定し直す"
for s in $SETS; do
  n=${s/-/_}
  [ -e g31_think_$n.done ] || { echo "$s の判定が終わっていない"; exit 1; }
  [ -e g31_think_${n}_fail7k.done ] && continue
  $PY -c "
import json
bad = {json.loads(l)['id'] for l in open('g31_think_$n.jsonl') if json.loads(l)['label'] is None}
with open('${n}_fail.jsonl', 'w') as o:
    for l in open('$n.jsonl'):
        if json.loads(l)['id'] in bad: o.write(l)
print('$s：答えが取れなかった', len(bad))"
  if [ -s ${n}_fail.jsonl ]; then
    $PY libri_llm.py ${n}_fail.jsonl $M g31_think_${n}_fail7k --thinking --max-tokens 7168 --max-model-len 7680 > g31_think_${n}_fail7k.out 2>&1 && touch g31_think_${n}_fail7k.done
  else
    touch g31_think_${n}_fail7k.done
  fi
done

echo "=== $(date) 4・5. まとめと「and」の基準，評価データの形"
for s in $SETS; do
  n=${s/-/_}
  python3 merge_and_eval.py $n || exit 1
  $PY libri_build_data.py seg_${n}_[01].jsonl g31_think_${n}_merged_and.jsonl $PWD/wav_$n $A/data/${n}_epd || exit 1
done
echo "=== $(date) すべて終わり"; touch libri_evalsets.done
