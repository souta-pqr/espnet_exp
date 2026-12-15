"""LibriSpeech の発話区間末（libri_prep.py の出力）を，LLM で完了・継続に判定する（2026-11-27．試し）．
CEJC の判定（gemma-4-31B・思考あり・(e) 版の基準）を英語の朗読に合わせたプロンプト．
例文は作例（11/28．LibriSpeech の本文に無いことを確かめた．元は本文から取っていて，試しのデータにも入っていた）．句読点のない書き起こしを見せ，
句読点つきの LibriSpeech-PC は答え合わせだけに使う（. ? ! → 完了，, ; : と句読点なし → 継続．発話の終わりで句読点なしは数えない）．

  python libri_llm.py <jsonl> <model> <名前> [--thinking] [--max-tokens N]
"""
import argparse, json, re, sys, time
from collections import Counter

SYSTEM = """You will read part of the transcript of an English audiobook read aloud by one speaker. The transcript is lowercase and has no punctuation. The speaker paused at the point marked <PAUSE>.

Decide whether, at this pause, the speaker has finished what they wanted to say, that is, a complete sentence or thought, so that a listener could naturally respond (COMPLETE), or whether the speaker is in the middle of a sentence and will continue it (INCOMPLETE).

COMPLETE if the words right before the pause end a complete sentence, for example:
(a) a statement that is complete in grammar and meaning ("she left the keys on the kitchen table")
(b) a question or an exclamation ("are you coming with us tonight", "how strange this place looks")
(c) a command or a request ("close the window please")
(d) a complete piece of quoted speech, including short replies ("okay then"), or a quote followed by its reporting clause ("i shall wait here she replied")
(e) a sentence that ends with an inversion, an afterthought, or a noun phrase that completes the thought

INCOMPLETE if the sentence clearly continues, for example:
- it ends with a conjunction, a preposition, an article, a possessive, an auxiliary or a linking verb ("and", "of the", "his", "is")
- a subordinate or introductory phrase or clause without its main clause ("after the rain stopped", "with her new umbrella")
- a subject or verb that still needs its object or complement
- a list, a comparison or an apposition that is still going on
- a reporting phrase that introduces a quote ("he said", "she answered")
- a clause that the text after the pause continues as the same sentence

Use the text after the pause only as supporting evidence: if it clearly begins a new sentence, that supports COMPLETE; if it continues the same sentence, that supports INCOMPLETE. Judge by grammar and meaning, not by the length of the pause.

Output exactly one line and nothing else:
Answer: COMPLETE
or
Answer: INCOMPLETE"""


SHOTS = """

Here are worked examples of difficult cases. The reasons are only explanations; your own output must be the single Answer line.

Example 1
Transcript:
the room was quiet for a long time i will not go back there tonight she replied <PAUSE> the fire had burned low and nobody wanted to add more wood
Reason: "she replied" can look unfinished, but here it is the reporting clause after a complete quote, and the text after the pause starts a new sentence.
Answer: COMPLETE

Example 2
Transcript:
when the guests had gone she sat down by the window and opened the old wooden box <PAUSE> that her grandmother had given her on her tenth birthday and looked inside
Reason: the words before the pause could end a sentence, but the text after the pause continues the same sentence with a relative clause.
Answer: INCOMPLETE

Example 3
Transcript:
the storm had passed by morning and the captain looked at the tired sailors and said <PAUSE> we leave at dawn whether the wind changes or not
Reason: "and said" introduces the quote that follows, so the sentence is not finished at the pause.
Answer: INCOMPLETE

Example 4
Transcript:
nobody in the village could remember anything like it it had been a long winter a very long winter indeed <PAUSE> in march the snow finally began to melt
Reason: "a very long winter indeed" is an afterthought that completes the thought, and a new sentence begins after the pause.
Answer: COMPLETE"""


def user(it):
    return f"Transcript:\n{it['before']} <PAUSE> {it['after']}"


def ref(it):
    p = it["pc_punct"]
    if p in (".", "?", "!"): return 1
    if p in (",", ";", ":"): return 0
    if p == "" and not it["utt_end"]: return 0
    return None


def parse(txt):
    m = re.findall(r"Answer:\s*\**\s*(COMPLETE|INCOMPLETE)", txt)
    return None if not m else int(m[-1] == "COMPLETE")


ap = argparse.ArgumentParser()
ap.add_argument("jsonl"); ap.add_argument("model"); ap.add_argument("name")
ap.add_argument("--thinking", action="store_true"); ap.add_argument("--max-tokens", type=int, default=2560)
ap.add_argument("--max-model-len", type=int, default=6144)
ap.add_argument("--shots", action="store_true", help="判断に困りそうな例（作例 4 つ．LibriSpeech の本文に無いことを確かめた）をシステムの指示の後に足す（11/28）")
a = ap.parse_args()
items = [json.loads(l) for l in open(a.jsonl)]

from vllm import LLM, SamplingParams
t0 = time.time()
llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=0.92, enable_prefix_caching=True)
tok = llm.get_tokenizer()
print(f"モデル読み込み {time.time() - t0:.0f} 秒", flush=True)
sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, skip_special_tokens=False)
prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM + (SHOTS if a.shots else "")}, {"role": "user", "content": user(it)}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=a.thinking) for it in items]
nin = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
t1 = time.time()
outs = llm.generate(prompts, sp, use_tqdm=False)
dt = time.time() - t1
res, ntok, bad = [], [], 0
with open(f"{a.name}.jsonl", "w") as f:
    for it, o in zip(items, outs):
        txt = o.outputs[0].text
        unclosed = "<|channel>" in txt and "<channel|>" not in txt      # 思考が閉じずに打ち切られた（CEJC と同じく読めなかった扱い）
        lab = None if unclosed else parse(txt.rsplit("<channel|>", 1)[-1])
        bad += lab is None
        res.append(lab); ntok.append(len(o.outputs[0].token_ids))
        f.write(json.dumps(dict(id=it["id"], label=lab, ref=ref(it), ntok=ntok[-1], tail=txt[-300:]), ensure_ascii=False) + "\n")
print(f"{a.name}：{len(items)} 件を {dt:.0f} 秒（1 秒あたり {len(items) / dt:.2f} 件）．入力 平均 {sum(nin) / len(nin):.0f} トークン，"
      f"出力 平均 {sum(ntok) / len(ntok):.0f}・最大 {max(ntok)} トークン．読めなかった {bad} 件")
c = Counter((ref(it), r) for it, r in zip(items, res))
ok = [(ref(it), r) for it, r in zip(items, res) if ref(it) is not None and r is not None]
print(f"完了と判定 {sum(r == 1 for r in res)} / {len(res)}．句読点の参照と比べられる {len(ok)} 件で一致 {sum(x == y for x, y in ok) / len(ok):.1%}")
print("（参照, 判定）の件数", sorted(c.items(), key=lambda z: str(z[0])))
for it, r in zip(items, res):
    if ref(it) is not None and r is not None and ref(it) != r:
        print(f"  食い違い 参照{ref(it)} 判定{r}  ...{it['before'][-70:]} <PAUSE> {it['after'][:40]}")
