#!/usr/bin/env python
"""正解と認識結果の組を並べて CER を出す（記号を外し空白を除いた文字の編集距離．text_ctx.py の norm と同じ外し方）"""
import re, sys
def norm(t):
    t = re.sub(r"<(mask|unclear)>", "＊", t); t = re.sub(r"\([A-Z?]+ ?", "", t).replace(")", "")
    return t.replace(" ", "")
def rd(p):
    d = {}
    for l in open(p):
        u, *t = l.rstrip("\n").split(" ", 1); d[u] = norm(t[0]) if t else ""
    return d
def ed(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
a = sys.argv[1:]
for k in range(0, len(a), 2):
    ref, hyp = rd(a[k]), rd(a[k + 1]); us = [u for u in hyp if u in ref]
    e = sum(ed(ref[u], hyp[u]) for u in us); n = sum(len(ref[u]) for u in us)
    print(f"{a[k + 1]}：CER {100 * e / max(n, 1):.2f}%（{len(us)} 区間・{n} 文字）")
