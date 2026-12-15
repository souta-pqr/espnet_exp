"""Seamless の test data で，応答しなかった区間と cut-in の内訳を見る（2026-12-09）．
python si_miss_why.py <名前> <data> <silero> <dump> <g1> <th1>
"""
import sys
import numpy as np
sys.path.insert(0, "/home/kobori/2026/work/libri_eval")
from rt_rule import Data

name, data, sdir, ddir, g1, th1 = sys.argv[1:7]; g1, th1 = float(g1), float(th1)
D = Data(data, sdir, ddir)
s = D.heard
end, cont = s & (D.lab == 1), s & (D.lab == 0)
st = end & (D.g >= 2.0)
# 各発話区間末について，e から hor までの無音のフレーム（g1 以上続いたもの）での最大のスコア
o = np.argsort(D.t); t, sc, run = D.t[o], D.sc[o], D.run[o]
lo = np.searchsorted(t, D.e, "left"); hi = np.searchsorted(t, D.hor, "right")
mx = np.full(len(D.e), -1.0); anysil = np.zeros(len(D.e), bool); anyg1 = np.zeros(len(D.e), bool)
for i in range(len(D.e)):
    if hi[i] > lo[i]:
        anysil[i] = True
        r = run[lo[i]:hi[i]] >= g1
        if r.any(): anyg1[i] = True; mx[i] = sc[lo[i]:hi[i]][r].max()
n = st.sum()
print(f"## {name}  決め方 無音 {g1} 秒以上・閾値 {th1}")
print(f"完了の発話区間末（次まで 2 秒以上）{n}・継続 {cont.sum()}・完了の全体 {end.sum()}")
print(f"  e〜5 秒の間に silero の無音が無い {np.mean(~anysil[st]):.1%}")
print(f"  無音はあるが {g1} 秒以上続かない {np.mean(anysil[st] & ~anyg1[st]):.1%}")
print(f"  {g1} 秒以上の無音はあるがスコアが出ない（0 以下）{np.mean(anyg1[st] & (mx[st] <= 0)):.1%}")
print(f"  スコアはあるが閾値未満 {np.mean(anyg1[st] & (mx[st] > 0) & (mx[st] < th1)):.1%}")
print(f"  閾値以上 {np.mean(mx[st] >= th1):.1%}")
q = [10, 25, 50, 75, 90]
for lab, m in (("完了(次まで2秒以上)", st), ("継続", cont)):
    v = mx[m & anyg1]
    print(f"  最大スコアの分位 {lab}: " + " ".join(f"{p}%={np.percentile(v, p):.3f}" for p in q)
          + f"  ≥0.98 {np.mean(v >= 0.98):.1%}  ≥0.99 {np.mean(v >= 0.99):.1%}  ≥0.995 {np.mean(v >= 0.995):.1%}")
# cut-in の内訳
ev = D.events((g1, th1, None, None, None, None))
tt, se, _ = ev; oo = np.argsort(tt); tt, se = tt[oo], se[oo]
b, e, hor = D.b, D.e, D.hor
i1 = np.searchsorted(tt, e, "left") - 1; i1c = np.maximum(i1, 0)
mid = (i1 >= 0) & (tt[i1c] >= b) & (se[i1c] >= b)
i2 = np.maximum(np.searchsorted(tt, e, "left"), np.searchsorted(se, b, "left"))
ok = i2 < len(tt); i2c = np.minimum(i2, len(tt) - 1); ok &= tt[i2c] <= hor
den = end.sum() + cont.sum()
print(f"  cut-in rate {((end & mid).sum() + (cont & (mid | ok)).sum()) / den:.1%}："
      f"完了の区間の途中の間 {(end & mid).sum() / den:.1%}・継続の区間の途中の間 {(cont & mid).sum() / den:.1%}・継続の区間末の後 {(cont & ~mid & ok).sum() / den:.1%}")
print(f"  継続の区間の割合 {cont.sum() / den:.1%}")
