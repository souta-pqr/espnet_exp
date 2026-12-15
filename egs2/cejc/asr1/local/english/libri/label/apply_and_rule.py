"""「and」で始まる節が発話区間末の後に続く区間の基準（2026-11-30 ユーザと決めた）．
同じ文が続く（LibriSpeech-PC で直前が「,」）なら継続，文が終わって新しい文が「And」で始まる（直前が「. ? !」）なら完了．
大規模言語モデルには句読点を見せていないので，この型だけ句読点で決める．ほかの区間は g31_think_tc100_merged.jsonl のまま．
  python3 apply_and_rule.py → g31_think_tc100_merged_and.jsonl"""
import json, collections
it = {}
for l in open("tc100.jsonl"):
    d = json.loads(l); it.setdefault(d["id"], d)
c = collections.Counter(); out = []
for l in open("g31_think_tc100_merged.jsonl"):
    d = json.loads(l); x = it[d["id"]]; a = x["after"].split()
    if a and a[0] == "and" and x["pc_punct"] in (",", ".", "?", "!"):
        new = 0 if x["pc_punct"] == "," else 1
        if d["label"] != new:
            c[(x["pc_punct"], d["label"], new)] += 1
            d = dict(d, label=new, rule="and")
    out.append(d)
with open("g31_think_tc100_merged_and.jsonl", "w") as f:
    for d in out: f.write(json.dumps(d, ensure_ascii=False) + "\n")
print("変えた", sum(c.values()), dict(c))
print(collections.Counter(str(d["label"]) for d in out))
