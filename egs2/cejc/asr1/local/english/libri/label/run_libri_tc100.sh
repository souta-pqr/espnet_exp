#!/bin/bash
# 2026-11-28 silver13：LibriSpeech の train-clean-100 の全部（585 章）にラベルを付ける．
# 1. 発話区間末と文脈を作る（CPU．章を 3 つに分けて並べる．Easy Turn の書き出しと同時に流す）．
# 2. Easy Turn の書き出し（chain36）が終わり（1 万個ずつ．1 つ約 4.5 時間），GPU のメモリが 30.5 GB 以上空いたら，gemma で判定する（思考を出力する・例なし．試しで一致率 90.4%）．
cd ~/2026/work/libri_label
PY=~/anaconda3/envs/llm/bin/python
L=/autofs/diamond2/share/corpus/LibriSpeech
echo "=== $(date) 発話区間末と文脈を作る"
for i in 0 1 2; do
  [ -e tc100_$i.done ] && continue
  (SHARD=$i NSHARD=3 THREADS=4 OMP_NUM_THREADS=4 nice $PY libri_prep.py $L train-clean-100 pc/train-clean-100.json 99999 tc100_$i.jsonl > prep_tc100_$i.log 2>&1 && touch tc100_$i.done) &
done
wait
for i in 0 1 2; do [ -e tc100_$i.done ] || { echo "tc100_$i が終わっていない"; exit 1; }; done
cat tc100_0.jsonl tc100_1.jsonl tc100_2.jsonl > tc100.jsonl
echo "=== $(date) 発話区間末 $(wc -l < tc100.jsonl) 個"
until [ -e ~/2026/work/rt_eval_20261102/chain36.done ] && [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge 30500 ]; do sleep 120; done
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/autofs/diamond5/share/cache/huggingface/hub/models--google--gemma-4-31B-it-qat-w4a16-ct/snapshots/52f3f65bc7a02d555763bc923bd1d9094898219d
echo "=== $(date) 判定を始める．GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
# 1 万個ずつに分けて流す（途中で止めても，終わった分は残る．止めたら同じスクリプトを流し直せば続きから）
[ -e tc100_part_00 ] || split -d -l 10000 tc100.jsonl tc100_part_
for f in tc100_part_??; do
  k=${f#tc100_part_}
  [ -e g31_think_tc100_$k.done ] && continue
  $PY libri_llm.py $f $M g31_think_tc100_$k --thinking --max-tokens 2560 > g31_think_tc100_$k.out 2>&1 && touch g31_think_tc100_$k.done
  echo "=== $(date) $f 終わり"
done
echo "=== $(date) 終わり"; touch libri_tc100.done
