"""完了の発話区間末（同じ話者が次に話すまで 3 秒以上）で，無音が始まってからの時間ごとの完了の確率（中央値）．python si_score_vs_sil.py <名前> <data> <silero> <dump>"""
import sys
import numpy as np
sys.path.insert(0, "/home/kobori/2026/work/libri_eval")
from rt_rule import Data
name, data, sdir, ddir = sys.argv[1:5]
D = Data(data, sdir, ddir)
o = np.argsort(D.t); t, sc, run = D.t[o], D.sc[o], D.run[o]
for lab, m in (("完了", D.heard & (D.lab == 1) & (D.g >= 3)), ("継続", D.heard & (D.lab == 0) & (D.g >= 3))):
    out = []
    for r in np.round(np.arange(0.4, 3.01, 0.2), 1):
        v = []
        for e in D.e[m]:
            lo, hi = np.searchsorted(t, e), np.searchsorted(t, e + 5)
            k = np.flatnonzero(np.abs(run[lo:hi] - r) < 0.02)
            if len(k) and sc[lo + k[0]] > 0: v.append(sc[lo + k[0]])
        out.append(f"{r}s={np.median(v):.3f}(n={len(v)})" if v else f"{r}s=-")
    print(name, lab, " ".join(out))
