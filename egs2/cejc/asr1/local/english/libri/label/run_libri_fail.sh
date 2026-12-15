#!/bin/bash
# 2026-11-30 silver13：train-clean-100 の判定で答えが取れなかった 3,512 個（思考が --max-tokens 2560 で打ち切られた）を，上限 7168 で判定し直す（8192・長さ 9216 は KV キャッシュが足りず起動できなかった．11:20）．
# GPU のメモリが 30.5 GB 以上空いてから始める．
cd ~/2026/work/libri_label
PY=~/anaconda3/envs/llm/bin/python
$PY -c "
import json, glob
bad = {json.loads(l)['id'] for f in sorted(glob.glob('g31_think_tc100_0?.jsonl')) for l in open(f) if json.loads(l)['label'] is None}
with open('tc100_fail.jsonl', 'w') as o:
    for l in open('tc100.jsonl'):
        if json.loads(l)['id'] in bad: o.write(l)
print(len(bad))"
until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge 30500 ]; do sleep 60; done
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/autofs/diamond5/share/cache/huggingface/hub/models--google--gemma-4-31B-it-qat-w4a16-ct/snapshots/52f3f65bc7a02d555763bc923bd1d9094898219d
echo "=== $(date) 判定し直す（$(wc -l < tc100_fail.jsonl) 個）"
$PY libri_llm.py tc100_fail.jsonl $M g31_think_tc100_fail7k --thinking --max-tokens 7168 --max-model-len 7680 > g31_think_tc100_fail7k.out 2>&1 && touch g31_think_tc100_fail7k.done
echo "=== $(date) 終わり"
