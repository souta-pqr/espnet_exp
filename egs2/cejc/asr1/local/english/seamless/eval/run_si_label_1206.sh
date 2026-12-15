#!/bin/bash
# 2026-12-06（ユーザ了承）：Seamless の train のラベル付けのうち si_train7（15,282 件）を silver13 の GPU で付ける．
#   津田沼と同じ gen_label.py・モデル（gemma-4-31B-it-qat-w4a16）・プロンプト（system_en_dlg.txt）・設定（--max-tokens 4096 --max-model-len 9216）．
#   書き出し（run_si_nat_dump_1206.sh）が終わって GPU が空いてから．出力は diamond5 の label/out/g31_si_train7.jsonl．
#   件数がそろったら g31_si_train7.done を置く（silver3 の fetch_si.sh が 8 本そろったら nat_train の tag.llm にまとめる）．止めても同じコマンドで続きから．
# 起動：setsid nohup bash run_si_label_1206.sh > run_si_label_1206.log 2>&1 < /dev/null &
set -u
W=~/2026/work/si_eval; LB=/autofs/diamond5/share/users/kobori/seamless_eval/label; G=/autofs/diamond5/share/users/kobori/citgpu/relabel_g
M=/autofs/diamond5/share/cache/huggingface/hub/models--google--gemma-4-31B-it-qat-w4a16-ct/snapshots/52f3f65bc7a02d555763bc923bd1d9094898219d
n=si_train7; k=7; m=15288   # submit_si_train.sh と同じ分け方（8 本・1 本 15,288 行）
cd $W
until [ -e run_si_nat_dump_1206.done ]; do
  pgrep -f run_si_nat_dump_1206.sh > /dev/null || { echo "$(date) 書き出しが止まった"; exit 1; }
  sleep 300
done
[ -s items_$n.jsonl ] || sed -n "$((k * m + 1)),$(((k + 1) * m))p" $LB/items_nat_train.jsonl > items_$n.jsonl
echo "=== $(date) $n $(wc -l < items_$n.jsonl) 件"
HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ~/anaconda3/envs/llm/bin/python $G/gen_label.py \
  --items items_$n.jsonl --system $LB/system_en_dlg.txt --model $M --out $LB/out/g31_$n.jsonl --max-tokens 4096 --max-model-len 9216 --gpu-mem 0.97   # 5090 は 0.92 だと KV が 6.55 GB で足りない（12/6）
[ $(wc -l < $LB/out/g31_$n.jsonl) -ge $(wc -l < items_$n.jsonl) ] && touch $LB/out/g31_$n.done && echo "=== $(date) 終わり"
