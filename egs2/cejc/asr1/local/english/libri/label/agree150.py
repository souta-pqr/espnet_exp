"""〇〇のラベル（claude150.txt）と gemma（思考あり）の一致率（2026-11-30）．句読点（LibriSpeech-PC）との一致率も並べる"""
import json, glob
ids = json.load(open("check150_ids.json"))
my = [int(l.split()[1]) for l in open("claude150.txt") if not l.startswith("#")]
G = {}
for f in sorted(glob.glob("g31_think_tc100_0?.jsonl")):
    for l in open(f):
        d = json.loads(l); G[d["id"]] = d["label"]
items = {json.loads(l)["id"]: json.loads(l) for l in open("tc100.jsonl")}
def ref(it):
    p = it["pc_punct"]
    if p in (".", "?", "!"): return 1
    if p in (",", ";", ":"): return 0
    if p == "" and not it["utt_end"]: return 0
    return None
g = [G[i] for i in ids]; r = [ref(items[i]) for i in ids]
ok = [(m, x) for m, x in zip(my, g) if x is not None]
print(f"〇〇と gemma：{sum(m == x for m, x in ok)}/{len(ok)} = {sum(m == x for m, x in ok) / len(ok):.1%}（gemma が答えなかった {g.count(None)} 件を除く）")
print(f"  失敗を不一致に数えると {sum(m == x for m, x in zip(my, g))}/{len(my)} = {sum(m == x for m, x in zip(my, g)) / len(my):.1%}")
for nm, a in (("〇〇", my), ("gemma", g)):
    pr = [(x, y) for x, y in zip(a, r) if x is not None and y is not None]
    print(f"{nm} と句読点：{sum(x == y for x, y in pr)}/{len(pr)} = {sum(x == y for x, y in pr) / len(pr):.1%}")
from collections import Counter
print("〇〇×gemma", Counter(zip(my, g)))
print("食い違い", [k for k, (m, x) in enumerate(zip(my, g)) if x is not None and m != x])
