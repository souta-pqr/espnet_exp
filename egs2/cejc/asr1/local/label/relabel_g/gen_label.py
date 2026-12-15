#!/usr/bin/env python
"""GPGPU（津田沼 H100）で gemma-4-31B-it（thinking on）に CEJC の発話区間末を判定させる（2026-12-04）．
silver13 ~/relabel_llm/run_full.py（--family gemma --thinking）と同じ描画・貪欲デコード．答えの読み取りは silver 側でする．
  python gen_label.py --items items.jsonl --system system_add_g.txt --model <dir> --out out.jsonl
items.jsonl：1 行 {"line_no", "user"}．out.jsonl：1 行 {"line_no", "final", "ntok", "finish"}
final は思考を除いた最終応答（思考が閉じずに打ち切られたら null）．書き済みの line_no は飛ばす（再開できる）．
"""
import argparse
import json
import os
import re
import time


def final_text(raw):
    """run_gold_prompts.final_text の gemma の分岐と同じ．"""
    if "<|channel>" in raw:
        if "<channel|>" not in raw:
            return None
        raw = raw.rsplit("<channel|>", 1)[1]
    return re.sub(r"<\|?[a-z_]+\|?>", "", raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=2560)
    ap.add_argument("--max-model-len", type=int, default=7680)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--tp", type=int, default=1, help="GPU を何枚に分けて載せるか（新習志野の A4500 は 2．12/6）")
    ap.add_argument("--after-chunk", help="チャンクを書くたびに実行するシェルのコマンド（暗号化して保存する等）")
    a = ap.parse_args()

    done = set(); good = []
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            if l.endswith("\n"):
                try:
                    done.add(json.loads(l)["line_no"]); good.append(l)
                except (ValueError, KeyError):
                    pass
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(good)
    items = [json.loads(l) for l in open(a.items, encoding="utf-8")]
    todo = [r for r in items if r["line_no"] not in done]
    print(f"対象 {len(items)} 件 / 済み {len(items) - len(todo)} / 残り {len(todo)}", flush=True)
    if not todo:
        return

    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem, enable_prefix_caching=True,
              tensor_parallel_size=a.tp, disable_custom_all_reduce=a.tp > 1)  # A4500 の間では custom all-reduce が動かない（12/6）
    tok = llm.get_tokenizer()
    print(f"モデル読み込み {time.time() - t0:.0f} 秒", flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, skip_special_tokens=False)
    sys_p = open(a.system, encoding="utf-8").read().strip()

    def render(user):
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)

    n = 0; t_run = 0.0
    with open(a.out, "a", encoding="utf-8") as f:
        while todo:
            ch = todo[:a.chunk]; todo = todo[a.chunk:]
            t1 = time.time()
            outs = llm.generate([render(r["user"]) for r in ch], sp, use_tqdm=False)
            dt = time.time() - t1
            for r, o in zip(ch, outs):
                c = o.outputs[0]
                f.write(json.dumps({"line_no": r["line_no"], "final": final_text(c.text), "ntok": len(c.token_ids),
                                    "finish": c.finish_reason}, ensure_ascii=False) + "\n")
            f.flush()
            if a.after_chunk:
                os.system(a.after_chunk)
            n += len(ch); t_run += dt
            print(f"{time.strftime('%F %T')}  {len(items) - len(todo)}/{len(items)}  {dt / len(ch):.3f} s/件  "
                  f"残り {len(todo) * t_run / n / 3600:.1f} 時間", flush=True)
    print(f"完了: 今回 {n} 件 / {t_run / 3600:.2f} 時間", flush=True)


if __name__ == "__main__":
    main()
