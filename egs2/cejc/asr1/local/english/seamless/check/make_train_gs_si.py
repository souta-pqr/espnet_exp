#!/usr/bin/env python
"""Seamless Interaction の学習データを，実時間と同じ silero の音声区間で作り直す（2026-12-09）．
CEJC の rt_eval_20261102/make_train_gs.py（11/19）と同じ規則．違いは次だけ：
  - 書き起こしの区間はラベルのないものも含めて全部使う（区間の中の無音の判定と，無音の前の最後の区間を正しく選ぶため）．
    選んだ区間にラベルがなければ使わない．
  - 区間の文字は英語の語を空白でつないだもの（data/si_train12/text と同じ形）．
  python make_train_gs_si.py <全部の segments> <tag> <text> <wav.scp> <silero の dir> <出力 dir>
"""
import os
import sys
from collections import Counter, defaultdict

import numpy as np

fseg, ftag, ftxt, fwav, sd, out = sys.argv[1:7]
H = 512 / 16000
tag = dict(l.split() for l in open(ftag))
txt = {}
for l in open(ftxt):
    u, *t = l.rstrip("\n").split(" ", 1)
    txt[u] = t[0] if t else ""
wav = dict(l.rstrip("\n").split(" ", 1) for l in open(fwav))
segs = defaultdict(list)
for l in open(fseg):
    u, r, b, e = l.split()
    if r in wav:
        segs[r].append((float(b), float(e), u))

os.makedirs(out, exist_ok=True)
fs, ft, fx = open(f"{out}/segments", "w"), open(f"{out}/tag", "w"), open(f"{out}/text", "w")
n = Counter()
for r in sorted(segs):
    ss = sorted(segs[r])
    p = np.load(f"{sd}/{r}.npy").astype(np.float32)
    sp = p >= 0.5
    ed = np.diff(np.r_[0, (~sp).astype(int), 0])
    s0, s1 = np.where(ed == 1)[0], np.where(ed == -1)[0]
    lg = (s1 - s0) * H >= 0.4
    ls0, ls1 = s0[lg] * H, s1[lg] * H
    on = np.where(np.diff(np.r_[0, sp.astype(int)]) == 1)[0]
    if len(on) == 0:
        continue
    heads = np.r_[on[0] * H, ls1] - 0.2
    bs = np.array([b for b, _, _ in ss]); es = np.array([e for _, e, _ in ss])
    used = set()
    for s in ls0:
        hh = heads[heads < s]
        if len(hh) == 0:
            continue
        h = max(0.0, hh[-1])
        inside = np.where((bs + 0.1 < s) & (s + 0.4 < es - 0.1))[0]
        if len(inside):
            lab, t, kind = "0", "", "区間の中の無音（継続）"
        else:
            k = np.where(es <= s + 0.3)[0]
            if len(k) == 0:
                continue
            k = k[-1]
            heard = sp[int(bs[k] / H):int(es[k] / H) + 1].any()
            if k in used or s > es[k] + 5.0 or h >= es[k] or not heard:
                n["使わない無音"] += 1
                continue
            used.add(k)
            u = ss[k][2]
            if u not in tag:
                n["使わない無音（ラベルなし）"] += 1
                continue
            lab = tag[u]
            part = np.where((bs < h - 0.3) & (es > h + 0.3))[0]
            full = [ss[i][2] for i in range(len(ss)) if bs[i] >= h - 0.3 and es[i] <= s + 0.3]
            t = "" if len(part) or any(v not in txt for v in full) else " ".join(txt[v] for v in full)
            kind = {"0": "継続", "1": "完了"}[lab] + ("（複数の区間）" if len(full) > 1 else "") + ("（文字なし）" if not t else "")
        n[kind] += 1
        uid = f"{r}_{int(round(h * 1000)):07d}_{int(round(s * 1000)):07d}s"
        fs.write(f"{uid} {r} {h:.3f} {s:.3f}\n"); ft.write(f"{uid} {lab}\n"); fx.write(f"{uid} {t}\n")
for f in (fs, ft, fx):
    f.close()
with open(f"{out}/wav.scp", "w") as f:
    for r in sorted(segs):
        f.write(f"{r} {wav[r]}\n")
for k, v in sorted(n.items()):
    print(f"{k}\t{v}")
print("計", sum(v for k, v in n.items() if not k.startswith("使わない")), "（元の区間", sum(len(v) for v in segs.values()), "）")
