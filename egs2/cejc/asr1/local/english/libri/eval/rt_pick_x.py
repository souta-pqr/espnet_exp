#!/usr/bin/env python
"""rt_pick.py の候補を広げた版（2026-11-28．比較手法にも同じ選び方を使うため）．
  - 3 つ目の条件（無音が S 秒続き，相槌の確率が phi 未満なら応答）を使わない候補（S＝None）を足す：相槌の確率を出さない方式（Smart Turn・VAP）は
    この条件が「S 秒で必ず応答」になり，相槌の後の応答が減らせないため．
  - 1 つ目の条件の閾値に 0.99 を足す．
  提案手法にも同じ候補で選び直し，候補を広げて結果が変わるかを見る．
  python rt_pick_x.py <data> <silero> <書き出し> <評価 data> <silero> <書き出し>"""
import itertools, sys
import numpy as np
from rt_rule import Data, fmt
D = Data(*sys.argv[1:4]); E = Data(*sys.argv[4:7])
import os
G1 = tuple(float(v) for v in os.environ.get("G1", "0.4,0.5,0.6").split(","));   # G1：無音の長さの下限の候補（11/28：0.1〜0.3 秒も試す）
TH1 = np.r_[np.round(np.arange(0.50, 0.981, 0.02), 2), 0.99]
G2 = (None, 1.5, 2.0, 2.5); TH2 = (0.3, 0.4, 0.5, 0.6)
S3 = [(S, p) for S in (2.0, 2.5, 3.0) for p in (0.1, 0.3, 0.5, 0.7, 0.9, 2.0)] + [(None, None)]
rows = []
for g1, th1, g2, (S, phi) in itertools.product(G1, TH1, G2, S3):
    for th2 in (TH2 if g2 is not None else (None,)):
        if g2 is not None and (g2 <= g1 or th2 >= th1): continue
        r = (g1, float(th1), g2, th2, S, phi)
        rows.append((r, D.score(D.events(r))))
print(f"候補 {len(rows)}．開発で cut-in が最も低い：", min(rows, key=lambda x: x[1]["cut"])[0], fmt(min(rows, key=lambda x: x[1]["cut"])[1]))
for cut in (0.08, 0.07, 0.06):
    ok = [x for x in rows if x[1]["cut"] <= cut]
    if ok: print(f"   cut-in ≤ {cut:.0%} の中で 応答しなかった の最小 {min(x[1]['miss'] for x in ok):.1%}・相槌の後 の最小 {min(x[1]['bc'] for x in ok):.1%}")
import os
NOBC = os.environ.get("NOBC") == "1"   # 相槌の後の制約を外す（VAP のステレオ版：相手のチャネルに実際の相手の声が入り，相槌の後に相手が話し続けると応答に数えられるため．11/28）
for cut, miss, bc in ((0.08, 0.10, 0.10), (0.07, 0.12, 0.10), (0.06, 0.12, 0.20), (0.06, 0.15, 0.10), (0.06, 1.0, 0.10)):
    if NOBC: bc = 1.0
    ok = [x for x in rows if x[1]["cut"] <= cut and x[1]["miss"] <= miss and x[1]["bc"] <= bc]
    print(f"== cut-in ≤ {cut:.0%}・応答しなかった ≤ {miss:.0%}・相槌の後 ≤ {bc:.0%}：", end="")
    if not ok: print("なし"); continue
    r, m = min(ok, key=lambda x: (x[1]["lat"], x[1]["miss"]))
    print(r); print("   開発：", fmt(m)); print("   評価：", fmt(E.score(E.events(r))))
