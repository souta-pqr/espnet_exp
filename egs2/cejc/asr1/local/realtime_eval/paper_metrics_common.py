#!/usr/bin/env python
"""paper_metrics.py の 2 値・3 状態を，渡した全方式でスコアが出た区間だけで測る（2026-11-29．Easy Turn は判定ありが 86.8% と少ないため）．
  python paper_metrics_common.py <data_eval> <名前>=<dump_eval> ...（--pairs の Shift/Hold は測らない）"""
import sys
from paper_metrics import load, first_score, report_seg
import numpy as np

data = sys.argv[1]
M = [a.split("=", 1) for a in sys.argv[2:]]
X = {}
for name, dd in M:
    D = load(data, dd); r = []
    for rec in sorted(D):
        sil, st, ss, sb, sg = D[rec]
        for j, (b, e, lab) in enumerate(sg):
            if lab < 0: continue
            lim = sg[j + 1][0] if j + 1 < len(sg) else np.inf
            r.append(((rec, j), lab, first_score(sil, st, ss, sb, e, lim)))
    X[name] = r
keys = [set(k for k, _, v in X[n] if v is not None) for n, _ in M]
common = set.intersection(*keys)
print(f"# 全方式でスコアが出た区間 {len(common)}（{len(common) / len(X[M[0][0]]):.1%}）")
for n, _ in M:
    print(n); report_seg([(l, v) for k, l, v in X[n] if k in common])
