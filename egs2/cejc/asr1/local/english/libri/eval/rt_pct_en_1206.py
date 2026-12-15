#!/usr/bin/env python
# （2026-12-06 英語用の写し：同じディレクトリの rt_rule.py（相槌の区間が無いときの扱いを足した版）を使う．Seamless の評価で規則 1 だけで選ぶため．now は使わないので curvex には /dev/null を渡す）
"""12/4 教授の指摘への対応（2026-12-04）．rt_rule.py の Data を使う．
  1. latency を 25・50・90 パーセンタイルで見る
  2. cut-in の無音の長さを 5 秒で打ち切らずに求める（silero の確率から，声が戻るまでの長さ）
  3. 閾値を下げる処理（規則 2：無音 g2 秒で閾値を th2 に下げる）をやめた決め方を開発データで選び直す
  4. 時間ごとの cut-in の累積（無音が始まってからの時間 → その時刻までに起きた cut-in の割合）
決め方：
  now   ：報告書 1204 の決め方（curvex_<方式>.txt から読む）
  nog2  ：規則 2 なし（規則 1 と，相槌の確率の規則 3 は候補に残す）
  only1 ：規則 1 だけ（無音 g1 秒以上・完了の確率 th1 以上で応答）
  python rt_pct_1204.py <名前> <curvex.txt> <dev data> <silero> <dump> <eval data> <silero> <dump> <出力 npz>
  CONST=1：スコアを全部 1（silero-vad のみ）
"""
import ast, itertools, os, re, sys
import numpy as np
from rt_rule import Data, HOP

MISS, BC = float(os.environ.get("MISS", 0.12)), 0.10   # MISS=1：応答しなかった割合の上限を外す
CAPS = (0.06, 0.07, 0.08)


class DataF(Data):
    """無音ごとの打ち切らない長さ（秒）を full に持つ（rid の順は Data と同じ）"""
    def __init__(self, *a):
        super().__init__(*a)
        F = []
        for rec in self.recs:
            p = np.load(f"{a[2]}/{rec}.npz")["p"]
            sil = p < 0.5
            st = np.flatnonzero(sil & ~np.r_[False, sil[:-1]])
            en = np.flatnonzero(sil & ~np.r_[sil[1:], False]) + 1   # 無音の終わり（次の声のフレーム）
            F.append((en - st) * HOP)
        self.full = np.concatenate(F)


def lat_arr(D, ev):
    """完了の発話区間末（次の発話まで 2 秒以上）ごとの latency（応答しなかったら inf．途中で応答したものは除く）"""
    t, se, cond = ev
    o = np.argsort(t); t, se = t[o], se[o]
    b, e, hor = D.b, D.e, D.hor
    i1 = np.searchsorted(t, e, "left") - 1
    mid = (i1 >= 0) & (t[np.maximum(i1, 0)] >= b) & (se[np.maximum(i1, 0)] >= b)
    i2 = np.maximum(np.searchsorted(t, e, "left"), np.searchsorted(se, b, "left"))
    ok = i2 < len(t); i2c = np.minimum(i2, len(t) - 1); ok &= t[i2c] <= hor
    lt = np.where(ok, t[i2c] - e, np.inf)
    st = D.heard & (D.lab == 1) & (D.g >= 2.0)
    return lt[st & ~mid]


def cutins(D, ev):
    """cut-in ごとの（打ち切らない無音の長さ，無音が始まってから応答までの時間，ラベル）と分母（完了＋継続の区間の数）"""
    t, se, cond = ev
    o = np.argsort(t); t, se = t[o], se[o]
    b, e, hor = D.b, D.e, D.hor
    i1 = np.searchsorted(t, e, "left") - 1; i1c = np.maximum(i1, 0)
    mid = (i1 >= 0) & (t[i1c] >= b) & (se[i1c] >= b)
    i2 = np.maximum(np.searchsorted(t, e, "left"), np.searchsorted(se, b, "left"))
    ok = i2 < len(t); i2c = np.minimum(i2, len(t) - 1); ok &= t[i2c] <= hor
    s = D.heard; end, cont = s & (D.lab == 1), s & (D.lab == 0)
    cut = (end & mid) | (cont & (mid | ok))
    j = np.where(mid, i1c, i2c)[cut]
    tt, ss = t[j], se[j]
    k = np.clip(np.searchsorted(D.t, tt - 1e-6), 0, len(D.t) - 1)
    return np.stack([D.full[D.rid[k]], tt - ss, D.lab[cut]]), int(end.sum() + cont.sum())


def grid(kind):
    G1 = (0.4, 0.5, 0.6); TH1 = np.r_[np.round(np.arange(0.50, 0.981, 0.02), 2), 0.99]
    S3 = [(S, p) for S in (2.0, 2.5, 3.0) for p in (0.1, 0.3, 0.5, 0.7, 0.9, 2.0)] + [(None, None)]
    if kind == "only1": S3 = [(None, None)]
    return [(g1, float(th1), None, None, S, p) for g1, th1, (S, p) in itertools.product(G1, TH1, S3)]


name, cx = sys.argv[1:3]
D = DataF(*sys.argv[3:6]); E = DataF(*sys.argv[6:9]); out = sys.argv[9]
const = os.environ.get("CONST") == "1"
if const:
    for X in (D, E): X.sc[:] = 1.0; X.pb[:] = 0.0
now = {}
for l in open(cx):
    f = l.rstrip("\n").split("\t")
    if len(f) > 2 and f[0][:1] == "0" and f[1].startswith("("): now[round(float(f[0]), 3)] = ast.literal_eval(re.sub(r"np\.float64\(([^)]*)\)", r"\1", f[1]))
sel = {("now", c): now.get(c) for c in CAPS}
kinds = ["now"] if const else ["now"] + os.environ.get("KINDS", "nog2,only1").split(",")
for kind in kinds[1:]:
    rows = [(r, D.score(D.events(r))) for r in grid(kind)]
    for c in CAPS:
        okr = [x for x in rows if x[1]["cut"] <= c and x[1]["miss"] <= MISS and x[1]["bc"] <= BC]
        sel[(kind, c)] = min(okr, key=lambda x: (x[1]["lat"], x[1]["miss"]))[0] if okr else None
res = {}
print("方式\t決め方の種類\t上限\t決め方\t評価cut\t応答なし\t相槌の後\tlatency 25%\t50%\t90%\t応答した分 25%\t50%\t90%\t平均")
for (kind, c), r in sel.items():
    if r is None: print(f"{name}\t{kind}\t{c}\tなし"); continue
    ev = E.events(r); m = E.score(ev); la = lat_arr(E, ev); fin = la[np.isfinite(la)]
    q = np.percentile(la, [25, 50, 90]); qf = np.percentile(fin, [25, 50, 90])
    print(f"{name}\t{kind}\t{c}\t{r}\t{m['cut']:.4f}\t{m['miss']:.4f}\t{m['bc']:.4f}\t" + "\t".join(f"{v:.3f}" for v in q) + "\t"
          + "\t".join(f"{v:.3f}" for v in qf) + f"\t{fin.mean():.3f}", flush=True)
    res[f"{kind}_{c}_lat"] = la
    ci, n = cutins(E, ev); res[f"{kind}_{c}_cut"] = ci; res[f"{kind}_{c}_n"] = n
    res[f"{kind}_{c}_rule"] = np.array([np.nan if v is None else v for v in r])
np.savez(out, **res)
