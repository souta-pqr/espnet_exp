"""nat16k（16 kHz に直した dev・test）の不備を調べる：無音のファイル・音の抜けた区間・書き起こしや VAD の欠け・相手の声の入り込み・同じ音声の重複
  python3 -I check_nat16k.py <nat16k/split> <出力 tsv>
"""
import sys, os, json, glob, wave, hashlib
import numpy as np
src, out = sys.argv[1], sys.argv[2]
db = lambda x: float(20 * np.log10(x + 1e-12))
def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
f = open(out, "w")
f.write("id\tdur\tp95_db\tsilent_frac\tn_tr\tn_vad\ttr_end\tvad_end\town_vad_db\tnonvad_db\tn_dead\tdead_sec\tseg_sec\tmd5\n")
for wp in sorted(glob.glob(f"{src}/wav16k/*.wav")):
    fid = os.path.basename(wp)[:-4]
    w = wave.open(wp); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768; w.close()
    k = len(a) // 160
    if k == 0: f.write(f"{fid}\t{len(a)/16000:.1f}" + "\t" * 12 + "\n"); continue
    e =np.sqrt((a[:k * 160].reshape(k, 160) ** 2).mean(1) + 1e-12)
    tr = jl(f"{src}/transcript/{fid}.jsonl"); vad = jl(f"{src}/vad/{fid}.jsonl")
    m = np.zeros(k, bool)
    for v in vad: m[int(v["start"] * 100):int(v["end"] * 100)] = True
    own = db(np.median(e[m])) if m.any() else ""; non = db(np.median(e[~m])) if (~m).any() else ""
    nd = 0; ds = 0.0; ss = 0.0
    for s in tr:
        seg = e[int(s["start"] * 100):max(int(s["end"] * 100), int(s["start"] * 100) + 1)]; ss += s["end"] - s["start"]
        if len(seg) == 0 or np.percentile(seg, 95) < 10 ** (-55 / 20): nd += 1; ds += s["end"] - s["start"]
    f.write(f"{fid}\t{len(a)/16000:.1f}\t{db(np.percentile(e,95)):.1f}\t{(e < 10**(-60/20)).mean():.3f}\t{len(tr)}\t{len(vad)}\t"
            f"{max([s['end'] for s in tr], default='')}\t{max([v['end'] for v in vad], default='')}\t{own}\t{non}\t{nd}\t{ds:.1f}\t{ss:.1f}\t"
            f"{hashlib.md5(a[:16000*60].tobytes()).hexdigest()}\n")
    f.flush()
print("終わり", out, flush=True)
