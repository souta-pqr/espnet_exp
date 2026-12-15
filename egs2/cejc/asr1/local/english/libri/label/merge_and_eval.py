"""LibriSpeech の評価データ（dev-clean・test-clean）のラベルをまとめる（2026-12-03）．train-clean-100 の merge_fail.py と apply_and_rule.py を 1 本にしたもの．
1. 元の判定（g31_think_<名前>.jsonl）で答えが取れなかった区間に，判定し直した結果（g31_think_<名前>_fail7k.jsonl）を入れる（同じ id は出てきた順に当てる）
2. 「and」の基準：発話区間末の後が「and」で始まり，LibriSpeech-PC で直前が「,」なら継続，「. ? !」なら完了
  python3 merge_and_eval.py <名前（dev_clean など）> → g31_think_<名前>_merged_and.jsonl"""
import collections, json, os, sys
n = sys.argv[1]
it = {}
for l in open(f"{n}.jsonl"):
    d = json.loads(l); it.setdefault(d["id"], d)
fail = collections.defaultdict(list)
if os.path.exists(f"g31_think_{n}_fail7k.jsonl"):
    for l in open(f"g31_think_{n}_fail7k.jsonl"):
        d = json.loads(l); fail[d["id"]].append(d)
used, c, out = 0, collections.Counter(), []
for l in open(f"g31_think_{n}.jsonl"):
    d = json.loads(l)
    if d["label"] is None and fail[d["id"]]:
        r = fail[d["id"]].pop(0); d = dict(d, label=r["label"], ntok=r["ntok"], tail=r["tail"], redo=True); used += 1
    x = it[d["id"]]; a = x["after"].split()
    if a and a[0] == "and" and x["pc_punct"] in (",", ".", "?", "!"):
        new = 0 if x["pc_punct"] == "," else 1
        if d["label"] != new:
            c[(x["pc_punct"], d["label"], new)] += 1
            d = dict(d, label=new, rule="and")
    out.append(d)
with open(f"g31_think_{n}_merged_and.jsonl", "w") as f:
    for d in out: f.write(json.dumps(d, ensure_ascii=False) + "\n")
print(n, "行", len(out), "判定し直しを当てた", used, "余り", sum(len(v) for v in fail.values()), "and で変えた", sum(c.values()), dict(c))
print(collections.Counter(str(d["label"]) for d in out))
