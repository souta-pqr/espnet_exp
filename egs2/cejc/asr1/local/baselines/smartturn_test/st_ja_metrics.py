#!/usr/bin/env python
"""Smart Turn の日本語のテストデータ（834 件）での 2 値の評価（2026-11-30）．
各クリップの末尾に 1 秒の無音を足して実時間の枠組みに流した書き出し（rt_dump.py）から，
「最後の無音（クリップの終わりを含む silero の無音）の最初のスコア」を判定に使う．CEJC の paper_metrics.py と同じ決め方．
  python st_ja_metrics.py ja.tsv 名前=dump_dir ...
"""
import sys, os
import numpy as np

HOP = 0.032
lab = {}
for l in open(sys.argv[1]):
    u, y, mid, end = l.split()
    lab[u] = int(y)


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                       # 同点は平均の順位
        m = s == v; r[m] = r[m].mean()
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


for a in sys.argv[2:]:
    name, dd = a.split("=", 1)
    Y, S, miss = [], [], 0
    for u, y in sorted(lab.items()):
        z = np.load(os.path.join(dd, u + ".npz"))
        run, st, ss = z["run"], z["st"], z["ss"]
        # 最後の無音の始まり：run（無音の長さ）が最後に 0 から増え始めたフレーム
        sp = np.nonzero(run == 0)[0]
        t0 = (sp[-1] + 1) * HOP if len(sp) else 0.0
        k = np.nonzero(st >= t0 - 1e-6)[0]
        if len(k) == 0:
            miss += 1; continue
        Y.append(y); S.append(float(ss[k[0]]))
    Y, S = np.array(Y), np.array(S)
    p = S >= 0.5
    tpr = (p & (Y == 1)).sum() / (Y == 1).sum(); tnr = (~p & (Y == 0)).sum() / (Y == 0).sum()
    acc = (p == (Y == 1)).mean()
    print(f"{name}\t判定あり {len(Y)}/{len(lab)}\t正解率 {acc:.1%}\tバランス正解率 {(tpr + tnr) / 2:.1%}"
          f"\t完了の再現率 {tpr:.1%}\t継続の再現率 {tnr:.1%}\tAUC {auc(Y, S):.3f}")
