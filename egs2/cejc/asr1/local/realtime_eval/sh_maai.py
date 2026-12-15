#!/usr/bin/env python
"""Shift/Hold を maai の論文（Inoue+ LREC-COLING 2024，IWSDS 2024）の条件に寄せて測る（2026-12-02）．
paper_metrics.py（11/29）との違い：
  - 前後の発話がどちらも 1 秒より長い所だけ（論文と同じ）
  - 閾値を選ばない：VAP は相手の p_now ≥ 0.5（2 チャネルの p_now は和が 1 なので，大きい方の話者を次の話者とするのと同じ）．提案手法は P(完了) ≥ 0.5
  - スコア：両者が黙ってから最初に出たスコア（LREC：無音の 0.05 秒後の p_now．書き出しは約 0.1 秒ごとなので最初の 1 つ）と，無音の中のスコアの平均（IWSDS）
  python sh_maai.py <data_eval> 名前=<dump_eval> ...
"""
import sys
from collections import defaultdict
import numpy as np
from paper_metrics import load, auc


def events(D):
    by = defaultdict(list)
    for rec in D: by[rec.rsplit("_", 1)[0]].append(rec)
    Y, F, M, DT = [], [], [], []
    for ses, recs in by.items():
        if len(recs) != 2: continue
        for A, B in (recs, recs[::-1]):
            sil, st, ss, sb, sa = D[A]; sbg = D[B][4]
            for j, (b, e, lab) in enumerate(sa):
                if any(x[0] <= e < x[1] for x in sbg): continue                  # B が話している
                nA = sa[j + 1] if j + 1 < len(sa) else None
                nB = min((x for x in sbg if x[0] > e), default=None, key=lambda x: x[0])
                nxt = min([x for x in (nA, nB) if x is not None], default=None, key=lambda x: x[0])
                if nxt is None or nxt[0] - e <= 0.25: continue
                if e - b <= 1.0 or nxt[1] - nxt[0] <= 1.0: continue              # 前後の発話が 1 秒より長い
                k = np.flatnonzero((st > e) & (st <= nxt[0]) & (ss >= 0))
                if len(k) == 0: continue
                Y.append(int(nxt is nB)); F.append(ss[k[0]]); M.append(ss[k].mean()); DT.append(st[k[0]] - e)
    return np.array(Y), np.array(F), np.array(M), np.array(DT)


def bal(y, s, th=0.5):
    pr = s >= th
    return ((pr & (y == 1)).sum() / y.sum() + (~pr & (y == 0)).sum() / (1 - y).sum()) / 2


de = sys.argv[1]
for a in sys.argv[2:]:
    name, d = a.split("=", 1)
    y, f, m, dt = events(load(de, d))
    print(f"{name}\t{len(y)} 個・Shift {y.mean():.1%}・最初のスコアの時刻 中央値 {np.median(dt):.3f} 秒\t"
          f"最初のスコア：バランス正解率 {bal(y, f):.1%}  AUC {auc(y, f):.3f}\t平均：バランス正解率 {bal(y, m):.1%}  AUC {auc(y, m):.3f}", flush=True)
