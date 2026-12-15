#!/usr/bin/env python
"""CEJC の評価データで，書き起こしが (F …) で終わる発話区間末（末尾がフィラー）の 2 値の正解率を方式ごとに測る（2026-11-30）．
判定する時点は paper_metrics.py と同じ（区間末の後の最初の無音の中で最初に出たスコア）．
  python filler_cejc.py <data_eval> 名前=<dump> ...
"""
import sys, re, glob, os
from collections import defaultdict, Counter
import numpy as np
from paper_metrics import first_score

data = sys.argv[1]
tag = {l.split()[0]: int(l.split()[1]) for l in open(f"{data}/tag")}
fil = {l.split(maxsplit=1)[0]: bool(re.search(r"\(F [^)]*\)\s*$", l)) for l in open(f"{data}/text")}
seg = defaultdict(list)
for l in open(f"{data}/segments"):
    u, rec, b, e = l.split(); seg[rec].append((float(b), float(e), tag.get(u, -1), fil.get(u, False)))
print("末尾がフィラーの区間のラベル（0 継続・1 完了・2 相槌）", Counter(l for v in seg.values() for _, _, l, f in v if f))
for a in sys.argv[2:]:
    name, dd = a.split("=", 1)
    R = defaultdict(list)
    for p in sorted(glob.glob(f"{dd}/*.npz")):
        rec = os.path.basename(p)[:-4]; z = np.load(p); sil = z["p"] < 0.5
        sg = sorted(seg[rec])
        for j, (b, e, lab, f) in enumerate(sg):
            if lab not in (0, 1): continue
            lim = sg[j + 1][0] if j + 1 < len(sg) else np.inf
            v = first_score(sil, z["st"], z["ss"], z["sb"], e, lim)
            if v is None: continue
            R[f].append((lab, v[0] >= 0.5))
    for f in (True, False):
        y = np.array([l for l, _ in R[f]]); p = np.array([q for _, q in R[f]])
        c0 = (~p[y == 0]).mean() if (y == 0).any() else float("nan"); c1 = p[y == 1].mean() if (y == 1).any() else float("nan")
        print(f"{name}\t{'末尾がフィラー' if f else 'それ以外'}\t{len(y)} 区間（継続 {(y == 0).sum()}）\t継続の正解率 {c0:.1%}\t完了の正解率 {c1:.1%}")
