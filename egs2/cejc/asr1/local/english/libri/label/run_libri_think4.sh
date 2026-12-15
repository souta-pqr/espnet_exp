#!/bin/bash
# 2026-11-28：trial3 で思考あり・例なし（g31_think）だけが，前の vLLM の GPU のメモリが空く前に始まって落ちた．それだけを流し直す．
# chain34 の ema45 のスコアの書き出しが終わり，noaux の重みがまだ来ていない間（GPU が空く間）に流す．
cd ~/2026/work/libri_label
D=~/2026/work/rt_eval_20261102
until [ -e $D/dump_eval_g_espmk1gsema45.done ] && [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge 30500 ]; do sleep 60; done
if [ -e ~/2025/espnet/egs2/cejc/asr1/exp/encac_espmk1gsnoaux_20261128.done ]; then echo "=== $(date) noaux が来ていたので流さない"; exit 0; fi
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/autofs/diamond5/share/cache/huggingface/hub/models--google--gemma-4-31B-it-qat-w4a16-ct/snapshots/52f3f65bc7a02d555763bc923bd1d9094898219d
PY=~/anaconda3/envs/llm/bin/python
echo "=== $(date) 始める．GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
mv g31_think.out g31_think_oom1128.out
$PY libri_llm.py trial_dev6.jsonl $M g31_think --thinking --max-tokens 2560 > g31_think.out 2>&1
echo "=== $(date) 終わり"; touch libri_think4.done
