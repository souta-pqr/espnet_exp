#!/usr/bin/env python
"""比較手法の論文の評価項目を，rt_dump.py の書き出し（逐次入力のスコア）から測る（2026-11-29）．
判定する時点：書き起こしの発話区間末 e の後，silero-vad が無音と判定した最初の無音の中で，最初に出たスコア
（逐次入力で応答を決めるときに最初に使えるスコア．時刻を決め打ちしない）．無音が無い・スコアが出ない区間は「判定なし」に数える．
  - 2 値（Smart Turn）：完了(1) と継続(0) の区間．P(完了) ≥ 0.5 で完了．正解率・バランス正解率・完了の適合率と再現率・AUC
  - 3 状態（Easy Turn）：完了・継続・相槌．argmax(P(継続)=1−P(完了)−P(相槌), P(完了), P(相槌))．状態ごとの正解率（再現率）．P(相槌) を出す方式だけ
  - Shift/Hold（VAP）：2 人の会話で，A の区間末の後に両者が 0.25 秒以上黙った所．次に話すのが B なら Shift．
    A のチャネルのスコアで Shift を当てる．閾値は開発データでバランス正解率が最大の値（VAP の論文と同じ）．バランス正解率・AUC
  python paper_metrics.py <data_dev> <dump_dev> <data_eval> <dump_eval> [--pairs]   （--pairs：書き出しにある録音のうち，同じ会話の 2 チャネルで Shift/Hold も測る）
"""
import glob, os, sys
from collections import defaultdict
import numpy as np

HOP = 512 / 16000
MAXW = 1.0     # 区間末からこの秒数までに無音が始まらなければ判定なし


def load(data, ddir):
    seg = defaultdict(list)
    tag = {l.split()[0]: int(l.split()[1]) for l in open(f"{data}/tag")}
    for l in open(f"{data}/segments"):
        u, rec, b, e = l.split(); seg[rec].append((float(b), float(e), tag.get(u, -1)))
    out = {}
    for p in sorted(glob.glob(f"{ddir}/*.npz")):
        rec = os.path.basename(p)[:-4]
        d = np.load(p)
        out[rec] = (d["p"] < 0.5, d["st"], d["ss"], d["sb"], sorted(seg[rec]))
    return out


def first_score(sil, st, ss, sb, e, lim):
    """e の後の最初の無音の中で最初に出たスコア（無ければ None）"""
    n = len(sil); t = (np.arange(n) + 1) * HOP
    i = np.searchsorted(t, e - 1e-9)
    while i < n and not sil[i] and t[i] < e + MAXW: i += 1
    if i >= n or not sil[i] or t[i] >= min(e + MAXW, lim): return None
    j0 = i
    while j0 > 0 and sil[j0 - 1]: j0 -= 1           # 無音の始まり
    j1 = i
    while j1 < n and sil[j1]: j1 += 1               # 無音の終わり
    a, b = t[j0] - HOP, min(t[j1 - 1] if j1 > j0 else t[j0], lim)
    k = np.flatnonzero((st >= a - 1e-6) & (st <= b + 1e-6) & (ss >= 0))
    return None if len(k) == 0 else (float(ss[k[0]]), float(sb[k[0]]))


def items(D):
    X = []
    for rec, (sil, st, ss, sb, sg) in D.items():
        for j, (b, e, lab) in enumerate(sg):
            if lab < 0: continue
            lim = sg[j + 1][0] if j + 1 < len(sg) else np.inf
            X.append((lab, first_score(sil, st, ss, sb, e, lim)))
    return X


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                       # 同じ値は平均の順位
        m = s == v; r[m] = r[m].mean()
    P, N = y.sum(), (1 - y).sum()
    return (r[y == 1].sum() - P * (P + 1) / 2) / (P * N)


def report_seg(X):
    n = len(X); ok = [(l, v) for l, v in X if v is not None]
    print(f"  区間 {n}・判定あり {len(ok) / n:.1%}")
    B = [(l, None if v is None else v[0]) for l, v in X if l in (0, 1)]
    y = np.array([l for l, _ in B]); s = np.array([-1.0 if v is None else v for _, v in B])
    pr = s >= 0.5
    tp, tn = (pr & (y == 1)).sum(), (~pr & (y == 0)).sum()
    print(f"  2 値（完了 {int(y.sum())}・継続 {int((1 - y).sum())}．判定なしは継続と予測したとみなす）："
          f"正解率 {(tp + tn) / len(y):.1%}  バランス正解率 {(tp / y.sum() + tn / (1 - y).sum()) / 2:.1%}  "
          f"完了の適合率 {tp / max(pr.sum(), 1):.1%}  再現率 {tp / y.sum():.1%}  "
          f"誤って完了 {(pr & (y == 0)).sum() / (1 - y).sum():.1%}  AUC {auc(y[s >= 0], s[s >= 0]):.3f}（判定ありのみ）")
    if max((v[1] for _, v in ok), default=0) > 0:
        C = np.zeros((3, 3), int)
        for l, v in X:
            if v is None: pdx = 0
            else: pdx = int(np.argmax([1 - v[0] - v[1], v[0], v[1]]))
            C[l, pdx] += 1
        rc = C.diagonal() / C.sum(1)
        print(f"  3 状態（判定なしは継続）：正解率 {C.trace() / C.sum():.1%}  継続 {rc[0]:.1%}  完了 {rc[1]:.1%}  相槌 {rc[2]:.1%}  "
              f"平均 {rc.mean():.1%}  ／ 混同（行＝正解 継続・完了・相槌）{C.tolist()}")


def shift_hold(D):
    by = defaultdict(list)
    for rec in D: by[rec.rsplit("_", 1)[0]].append(rec)
    Y, S = [], []
    for ses, recs in by.items():
        if len(recs) != 2: continue
        for A, B in (recs, recs[::-1]):
            sil, st, ss, sb, sa = D[A]; sbg = D[B][4]
            bb = np.array([x[0] for x in sbg]); be = np.array([x[1] for x in sbg])
            for j, (b, e, lab) in enumerate(sa):
                nA = sa[j + 1][0] if j + 1 < len(sa) else np.inf
                if ((bb <= e) & (be > e)).any(): continue          # B が話している
                k = bb > e; nB = bb[k].min() if k.any() else np.inf
                nxt = min(nA, nB)
                if not np.isfinite(nxt) or nxt - e < 0.25: continue
                v = first_score(sil, st, ss, sb, e, nxt)
                if v is None: continue
                Y.append(int(nB < nA)); S.append(v[0])
    return np.array(Y), np.array(S)


def bal(y, s, th):
    pr = s >= th
    return ((pr & (y == 1)).sum() / y.sum() + (~pr & (y == 0)).sum() / (1 - y).sum()) / 2


if __name__ == "__main__":
    dd, ddump, de, edump = sys.argv[1:5]
    D, E = load(dd, ddump), load(de, edump)
    print(f"# {edump}（開発 {len(D)} 本・評価 {len(E)} 本）")
    print("評価データ："); report_seg(items(E))
    if "--pairs" in sys.argv:
        yd, sd = shift_hold(D); ye, se = shift_hold(E)
        ths = np.unique(np.round(sd, 3))
        th = max(ths, key=lambda t: bal(yd, sd, t))
        print(f"  Shift/Hold（両者が 0.25 秒以上黙った所．評価 {len(ye)} 個・Shift {ye.mean():.1%}．閾値 {th:.3f} は開発で選んだ）："
              f"バランス正解率 {bal(ye, se, th):.1%}（開発 {bal(yd, sd, th):.1%}）  AUC {auc(ye, se):.3f}")
