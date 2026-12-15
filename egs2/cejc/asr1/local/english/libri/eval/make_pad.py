"""LibriSpeech の評価データ（libri_build_data.py の出力）の，すべての発話区間末の後に同じ長さの無音を足す（2026-12-03．ユーザと決めた）．
朗読では区間末の後の間が短く（完了の後の中央値 0.70 秒），CEJC と同じ数え方（後ろに 2 秒以上の間がある完了の区間で latency）ができないため．
完了・継続を問わず足すので，無音の長さからは答えが分からない．無音はデジタルの 0（Smart Turn のテストデータで末尾に足したのと同じ）．
区間末 e（無音の頭）の直後に足す．元の間はその後ろに残る．segments の時刻は足した分だけずらす．
  python make_pad.py <data（wav.scp・segments・text・tag）> <足す秒数> <出力 data> <wav の出力先>"""
import os, sys
from collections import defaultdict
import numpy as np, soundfile as sf

src, pad, out, wdir = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
SR = 16000
os.makedirs(out, exist_ok=True); os.makedirs(wdir, exist_ok=True)
wav = dict(l.split() for l in open(f"{src}/wav.scp"))
seg = defaultdict(list)
for l in open(f"{src}/segments"):
    u, r, b, e = l.split(); seg[r].append((u, float(b), float(e)))
P = int(round(pad * SR))
rows = []
for r in sorted(seg):
    x, sr = sf.read(wav[r], dtype="int16"); assert sr == SR and x.ndim == 1
    ends = sorted({int(round(e * SR)) for _, _, e in seg[r]})
    pieces, prev = [], 0
    for k in ends:
        pieces += [x[prev:k], np.zeros(P, np.int16)]; prev = k
    pieces.append(x[prev:])
    sf.write(f"{wdir}/{r}.wav.tmp", np.concatenate(pieces), SR, subtype="PCM_16", format="WAV")
    os.replace(f"{wdir}/{r}.wav.tmp", f"{wdir}/{r}.wav")
    E = np.array(ends)
    for u, b, e in seg[r]:
        # b：b より前（b と同じ時刻を含む）に足した分だけずらす．e：e より前に足した分（e の直後に足す分は含めない）
        rows.append((u, r, b + np.searchsorted(E, int(round(b * SR)), "right") * pad, e + np.searchsorted(E, int(round(e * SR)), "left") * pad))
with open(f"{out}/wav.scp", "w") as f:
    for r in sorted(seg): f.write(f"{r} {os.path.abspath(wdir)}/{r}.wav\n")
with open(f"{out}/segments", "w") as f:
    for u, r, b, e in sorted(rows): f.write(f"{u} {r} {b:.3f} {e:.3f}\n")
for name in ("text", "tag"):
    with open(f"{src}/{name}") as fi, open(f"{out}/{name}", "w") as fo: fo.write(fi.read())
print(f"{src} → {out}：録音 {len(seg)}・区間 {len(rows)}・足した無音 {pad} 秒 × {sum(len({e for _, _, e in v}) for v in seg.values())}")
