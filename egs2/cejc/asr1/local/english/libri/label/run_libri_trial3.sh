#!/bin/bash
# 2026-11-28：LibriSpeech のラベル付けの試し（dev-clean の 6 章・発話区間末 221 件）を，silver13 の GPU で流す．
# chain33 が終わり，GPU の空きが 30 GB 以上になってから（vLLM は GPU 全体の 0.92 を取る）．
# 思考なし・思考あり × 例なし・判断に困りそうな例（作例 4 つ）あり の 4 通り．
cd ~/2026/work/libri_label
until [ -e ~/2026/work/rt_eval_20261102/chain33.done ] && [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge 30500 ]; do sleep 120; done
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/autofs/diamond5/share/cache/huggingface/hub/models--google--gemma-4-31B-it-qat-w4a16-ct/snapshots/52f3f65bc7a02d555763bc923bd1d9094898219d
PY=~/anaconda3/envs/llm/bin/python
echo "=== $(date) 始める．GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
$PY libri_llm.py trial_dev6.jsonl $M g31_nothink --max-tokens 64 > g31_nothink.out 2>&1
$PY libri_llm.py trial_dev6.jsonl $M g31_think --thinking --max-tokens 2560 > g31_think.out 2>&1
$PY libri_llm.py trial_dev6.jsonl $M g31_nothink_shots --shots --max-tokens 64 > g31_nothink_shots.out 2>&1
$PY libri_llm.py trial_dev6.jsonl $M g31_think_shots --shots --thinking --max-tokens 2560 > g31_think_shots.out 2>&1
echo "=== $(date) 終わり"; touch libri_trial.done
