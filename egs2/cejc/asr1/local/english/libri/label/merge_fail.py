"""LibriSpeech train-clean-100 のラベルをまとめる（2026-11-30）．
元の判定（g31_think_tc100_00..07，順序は tc100_part_00..07）のうち答えが取れなかった区間に，
判定し直した結果（g31_think_tc100_fail7k，最大 7,168 トークン）を入れる．
同じ id が 2 回ある（同じ語の境目に間が 2 つ）ときは，答えなしの区間に，やり直しの結果を出てきた順に当てる．
  python3 merge_fail.py → g31_think_tc100_merged.jsonl"""
import json, collections
orig = [json.loads(l) for i in range(8) for l in open(f"g31_think_tc100_{i:02d}.jsonl")]
fail = collections.defaultdict(list)
for l in open("g31_think_tc100_fail7k.jsonl"):
    d = json.loads(l); fail[d["id"]].append(d)
used = 0
with open("g31_think_tc100_merged.jsonl", "w") as f:
    for d in orig:
        if d["label"] is None and fail[d["id"]]:
            r = fail[d["id"]].pop(0); d = dict(d, label=r["label"], ntok=r["ntok"], tail=r["tail"], redo=True); used += 1
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
m = [json.loads(l) for l in open("g31_think_tc100_merged.jsonl")]
print("行", len(m), "当てた", used, "余り", sum(len(v) for v in fail.values()))
print(collections.Counter(str(d["label"]) for d in m))
