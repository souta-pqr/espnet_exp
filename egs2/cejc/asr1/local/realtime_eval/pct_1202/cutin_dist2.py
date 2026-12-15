#!/usr/bin/env python
"""cut-in が起きた時刻の分布を，11/29 に選び直した設定でやり直す（2026-12-02）．
cutin_dist.py（11/27）と同じ数え方．方式ごとに自分の書き出し（Data）と決め方を使い，応答した条件（1・2・3）も残す．
  python cutin_dist2.py <data> <silero> <出力 npz> 方式名=書き出しのディレクトリ|g1,th1,g2,th2,S,phi ...
"""
import sys
import numpy as np
from rt_rule import Data, fmt

data, sdir, out = sys.argv[1:4]
res = {}
for a in sys.argv[4:]:
    name, rest = a.split("=", 1)
    ddir, rule = rest.split("|")
    D = Data(data, sdir, ddir)
    r = tuple(None if v in ("", "-", "None") else float(v) for v in rule.split(","))
    t, se, cond = D.events(r)
    o = np.argsort(t); t, se, cond = t[o], se[o], cond[o]
    b, e, hor = D.b, D.e, D.hor
    i1 = np.searchsorted(t, e, "left") - 1; i1c = np.maximum(i1, 0)
    mid = (i1 >= 0) & (t[i1c] >= b) & (se[i1c] >= b)
    i2 = np.maximum(np.searchsorted(t, e, "left"), np.searchsorted(se, b, "left"))
    ok = i2 < len(t); i2c = np.minimum(i2, len(t) - 1); ok &= t[i2c] <= hor
    s = D.heard; end, cont = s & (D.lab == 1), s & (D.lab == 0)
    cut = (end & mid) | (cont & (mid | ok))
    j = np.where(mid, i1c, i2c)[cut]
    tt, ss, cc = t[j], se[j], cond[j]
    k = np.clip(np.searchsorted(D.t, tt - 1e-6), 0, len(D.t) - 1)
    rid = D.rid[k]
    mx = np.maximum.reduceat(D.run, D.first); sil_len = dict(zip(D.rid[D.first].tolist(), mx.tolist()))
    x = np.array([sil_len[q] for q in rid]); y = tt - ss
    print(f"{name}\t{fmt(D.score((t, se, cond)))}")
    print(f"   cut-in {len(x)} 件・無音 2 秒未満 {np.mean(x < 2):.1%}・無音 5 秒以上 {np.mean(x >= 4.99):.1%}・条件 1/2/3 "
          f"{np.mean(cc == 1):.1%}/{np.mean(cc == 2):.1%}/{np.mean(cc == 3):.1%}・応答まで 2.5 秒以上 {np.mean(y >= 2.5 - 1e-6):.1%}・継続の区間 {np.mean(D.lab[cut] == 0):.1%}", flush=True)
    res[name] = np.stack([x, y, D.lab[cut], cc])
np.savez(out, **res)
