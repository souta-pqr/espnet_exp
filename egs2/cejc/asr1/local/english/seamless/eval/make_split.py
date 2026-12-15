"""Seamless dev0000 の 216 組をセッション（V_S．話者の組）ごとに 2 つに分け，応答の決め方を選ぶ側（a）と評価する側（b）の data・書き出しを作る（2026-12-06）
  ラベルは tag.llm（gemma の完了＝1・継続＝0．答えの出なかった 3 区間は除く）．python3 make_split.py <data> <書き出し> <出力の頭>"""
import sys, os, collections
src, dump, out = sys.argv[1:4]
recs = sorted(l.split()[0] for l in open(f"{src}/wav.scp"))
ses = sorted({r.split("_I")[0] for r in recs})
side = {s: "ab"[i % 2] for i, s in enumerate(ses)}
tag = dict(l.split() for l in open(f"{src}/tag.llm"))
for x in "ab":
    d = f"{out}_{x}"; os.makedirs(f"{d}/data", exist_ok=True); os.makedirs(f"{d}/dump", exist_ok=True)
    R = {r for r in recs if side[r.split("_I")[0]] == x}
    with open(f"{d}/data/wav.scp", "w") as f: f.writelines(l for l in open(f"{src}/wav.scp") if l.split()[0] in R)
    n = collections.Counter()
    with open(f"{d}/data/segments", "w") as fs, open(f"{d}/data/tag", "w") as ft:
        for l in open(f"{src}/segments"):
            u, r = l.split()[:2]
            if r not in R: continue
            fs.write(l)
            if u in tag: ft.write(f"{u} {tag[u]}\n"); n[tag[u]] += 1
    for r in R:
        p = f"{d}/dump/{r}.npz"
        if not os.path.lexists(p): os.symlink(f"{dump}/{r}.npz", p)
    print(x, "セッション", sum(side[s] == x for s in ses), "録音", len(R), "ラベル", dict(n))
