"""津田沼の英語のラベル（復号した out の jsonl）を，評価・学習データの tag.llm（完了＝1・継続＝0）にまとめる（2026-12-06）．
答えが出なかった区間は書かない（評価・学習から外れる）．
  python3 -I merge_si.py <データのディレクトリ> <既にある tag.llm か -> <items.jsonl>:<out.jsonl> ...
"""
import sys, json, re, collections
D, old = sys.argv[1], sys.argv[2]
pat = re.compile(r"Answer:\s*\**\s*(COMPLETE|INCOMPLETE)")
tag = {} if old == "-" else dict(l.split() for l in open(old))
c = collections.Counter(); c["使い回し"] = len(tag)
for pr in sys.argv[3:]:
    ip, ops = pr.split(":")          # 1 つの items を何本かに分けて流したときは out をカンマで並べる
    utt = {d["line_no"]: d["utt"] for d in map(json.loads, open(ip))}
    got = set()
    for l in (l for op in ops.split(",") for l in open(op)):
        d = json.loads(l); m = pat.findall(d["final"] or ""); got.add(d["line_no"])
        if not m: c["答えなし"] += 1; continue
        tag[utt[d["line_no"]]] = "1" if m[-1] == "COMPLETE" else "0"; c[m[-1]] += 1
    c["出力なし"] += len(set(utt) - got)
segs = [l.split()[0] for l in open(f"{D}/segments")]
with open(f"{D}/tag.llm", "w") as f:
    for u in segs:
        if u in tag: f.write(f"{u} {tag[u]}\n")
print(D, dict(c), "区間", len(segs), "ラベル", sum(u in tag for u in segs), flush=True)
