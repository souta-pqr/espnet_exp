"""書き起こしの区間ごとに音声があるか（一部だけ音が抜けているファイルを探す）．python3 -I seg_check.py <tar の置き場所> <出力 tsv>"""
import sys, os, glob, json, tarfile, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_shards_lib import read_wav
src, out = sys.argv[1], sys.argv[2]
f = open(out, "w"); f.write("tar\tid\tn_seg\tn_dead\tdead_sec\tseg_sec\tdead_examples\n")
for tp in sorted(glob.glob(f"{src}/*.tar")):
    recs = collections.defaultdict(dict)
    with tarfile.open(tp) as t:
        for m in t:
            stem, ext = os.path.splitext(m.name)
            if ext == ".json": recs[stem]["tr"] = [(x["start"], x["end"], x["transcript"][:30]) for x in json.load(t.extractfile(m)).get("metadata:transcript") or []]
            elif ext == ".wav":
                sr, ch, a, _ = read_wav(t.extractfile(m).read()); fl = sr // 100; k = len(a) // fl
                recs[stem]["e"] = np.sqrt((a[:k * fl].reshape(k, fl) ** 2).mean(1) + 1e-12)
    for stem, r in recs.items():
        if "e" not in r or "tr" not in r: continue
        e = r["e"]; dead = []; ss = 0.0
        for s, t_, txt in r["tr"]:
            seg = e[int(s * 100):max(int(t_ * 100), int(s * 100) + 1)]; ss += t_ - s
            if len(seg) == 0 or np.percentile(seg, 95) < 10 ** (-55 / 20): dead.append((round(s, 1), round(t_, 1), txt))
        f.write(f"{os.path.basename(tp)}\t{stem}\t{len(r['tr'])}\t{len(dead)}\t{sum(b - a for a, b, _ in dead):.1f}\t{ss:.1f}\t{dead[:2]}\n")
    f.flush(); print(os.path.basename(tp), flush=True)
