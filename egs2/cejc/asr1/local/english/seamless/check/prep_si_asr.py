"""Seamless Interaction（演技なし）の書き起こしの区間から，英語の音声認識を学習する ESPnet の data ディレクトリを作る（2026-12-10）．
  python prep_si_asr.py <出力 data ディレクトリ> <seamless_eval の nat_* ディレクトリ ...>
- 文字：小文字にし，句読点を除く（' は残す．- は空白に）．数字・$・%・&・ASCII 以外の文字を含む区間は除く（読み方が決まらないため）
- 長さ：0.3〜20 秒．1 語あたり 3 秒より長い区間（時刻がずれて伸びた区間）と，1 秒あたり 7 語より多い区間は除く
- 話者＝録音（話者ごとのファイル）．wav.scp・segments・text・utt2spk・spk2utt を書く
"""
import os
import re
import sys
from collections import Counter

out, srcs = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
seg, txt, wav = {}, {}, {}
for d in srcs:
    for l in open(f"{d}/segments"):
        u, r, b, e = l.split()
        seg[u] = (r, float(b), float(e))
    for l in open(f"{d}/text"):
        u, *t = l.rstrip("\n").split(" ", 1)
        txt[u] = t[0] if t else ""
    for l in open(f"{d}/wav.scp"):
        r, p = l.split(maxsplit=1)
        wav[r] = p.strip()
bad = re.compile(r"[^a-z' ]")
n, keep = Counter(), {}
for u, (r, b, e) in seg.items():
    t = txt.get(u, "").lower().replace("-", " ")
    t = re.sub(r"[.,?!;:\"()\[\]]", " ", t)
    t = " ".join(w.strip("'") for w in t.split() if w.strip("'"))
    dur = e - b
    if r not in wav:
        n["録音なし"] += 1
    elif not t:
        n["文字なし"] += 1
    elif bad.search(t) or not t.isascii():
        n["数字・記号"] += 1
    elif not 0.3 <= dur <= 20.0:
        n["長さ"] += 1
    elif dur / len(t.split()) > 3.0 or len(t.split()) / dur > 7.0:
        n["話す速さ"] += 1
    else:
        keep[u] = (r, b, e, t)
        n["使う"] += 1
recs = sorted({v[0] for v in keep.values()})
with open(f"{out}/wav.scp", "w") as f:
    for r in recs:
        f.write(f"{r} {wav[r]}\n")
with open(f"{out}/segments", "w") as fs, open(f"{out}/text", "w") as ft, open(f"{out}/utt2spk", "w") as fu:
    for u in sorted(keep):
        r, b, e, t = keep[u]
        fs.write(f"{u} {r} {b:.3f} {e:.3f}\n"); ft.write(f"{u} {t}\n"); fu.write(f"{u} {r}\n")
with open(f"{out}/spk2utt", "w") as f:
    by = {}
    for u in sorted(keep):
        by.setdefault(keep[u][0], []).append(u)
    for r in recs:
        f.write(f"{r} {' '.join(by[r])}\n")
h = sum(e - b for _, b, e, _ in keep.values()) / 3600
print(out, dict(n), f"録音 {len(recs)}・{h:.1f} 時間")
