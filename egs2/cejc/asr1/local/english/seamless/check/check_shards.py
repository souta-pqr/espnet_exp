"""Seamless Interaction（naturalistic/dev/0000）の中身を確かめる（2026-12-05．CPU だけ．silver3）
tar を 1 本ずつ読み，参加者ごとに：ファイルのそろい具合・wav のヘッダと長さ・音量（無音や壊れの検出）・書き起こしと VAD の量と範囲を書き出す．
  python3 -I check_shards.py <tar の置き場所> <出力 tsv>
"""
import sys, os, io, glob, json, tarfile, wave, collections
import numpy as np
src, out = sys.argv[1], sys.argv[2]
cols = ["tar", "id", "has_json", "has_wav", "has_mp4", "has_npz", "wav_bytes", "sr", "ch", "dur", "rms_db", "p95_db", "silent_frac",
        "clip_frac", "fmt", "n_tr", "n_words", "tr_start", "tr_end", "n_vad", "vad_sec", "vad_end", "own_vad_db", "nonvad_db", "err"]
f = open(out, "w"); f.write("\t".join(cols) + "\n")
def read_wav(b):
    """RIFF を手で読む（wave は浮動小数を読めない）．1 チャネル目を [-1, 1] の float32 で返す"""
    import struct
    assert b[:4] == b"RIFF" and b[8:12] == b"WAVE"
    i, fmt = 12, None
    while i + 8 <= len(b):
        cid, sz = b[i:i + 4], struct.unpack("<I", b[i + 4:i + 8])[0]
        if cid == b"fmt ": tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", b[i + 8:i + 24]); fmt = (tag, bits)
        if cid == b"data":
            d = b[i + 8:i + 8 + sz]
            if fmt[0] == 3 and fmt[1] == 32: a = np.frombuffer(d[:len(d) // (4 * ch) * 4 * ch], "<f4")
            elif fmt[0] == 1 and fmt[1] == 16: a = np.frombuffer(d[:len(d) // (2 * ch) * 2 * ch], "<i2").astype(np.float32) / 32768
            else: raise ValueError(f"fmt {fmt}")
            return sr, ch, a.reshape(-1, ch)[:, 0], f"{fmt[0]}/{fmt[1]}"
        i += 8 + sz + (sz & 1)
    raise ValueError("no data")
def db(x): return 20 * np.log10(max(float(x), 1e-9))
for tp in sorted(glob.glob(f"{src}/*.tar")):
    recs = collections.defaultdict(dict)
    with tarfile.open(tp) as t:
        for m in t:
            if not m.isfile(): continue
            stem, ext = os.path.splitext(m.name); r = recs[stem]; r["has_" + ext[1:]] = 1
            if ext == ".json":
                try:
                    d = json.load(t.extractfile(m)); tr = d.get("metadata:transcript") or []; vd = d.get("metadata:vad") or []
                    r.update(n_tr=len(tr), n_words=sum(len(x.get("words") or []) for x in tr),
                             tr_start=min([x["start"] for x in tr], default=-1), tr_end=max([x["end"] for x in tr], default=-1),
                             n_vad=len(vd), vad_sec=sum(x["end"] - x["start"] for x in vd), vad_end=max([x["end"] for x in vd], default=-1))
                    r["_vad"] = [(x["start"], x["end"]) for x in vd]
                except Exception as e: r["err"] = r.get("err", "") + f"json:{e!r}"[:80]
            elif ext == ".wav":
                r["wav_bytes"] = m.size
                try:
                    sr, ch, a, fmt = read_wav(t.extractfile(m).read())   # 中身は 32 bit 浮動小数（format 3）．README の 16 bit とは違う
                    r.update(sr=sr, ch=ch, dur=len(a) / sr, fmt=fmt)
                    fl = sr // 100; k = len(a) // fl
                    e = np.sqrt((a[:k * fl].reshape(k, fl) ** 2).mean(1) + 1e-12) if k else np.zeros(1)
                    r.update(rms_db=db(np.sqrt((a ** 2).mean() + 1e-12)), p95_db=db(np.percentile(e, 95)), silent_frac=float((e < 10 ** (-60 / 20)).mean()),
                             clip_frac=float((np.abs(a) > 0.999).mean()))
                    r["_e"] = e
                except Exception as ex: r["err"] = r.get("err", "") + f"wav:{ex!r}"[:80]
    for stem, r in recs.items():
        if "_e" in r and r.get("_vad") is not None:      # 自分の VAD の内と外の音量（外が大きい＝相手の声の入り込み・雑音）
            e = r["_e"]; mk = np.zeros(len(e), bool)
            for s, t_ in r["_vad"]: mk[int(s * 100):int(t_ * 100)] = True
            if mk.any(): r["own_vad_db"] = db(np.median(e[mk]))
            if (~mk).any(): r["nonvad_db"] = db(np.median(e[~mk]))
        row = [os.path.basename(tp), stem] + [r.get(c, 0 if c.startswith("has_") else "") for c in cols[2:]]
        f.write("\t".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + "\n")
    f.flush(); print(os.path.basename(tp), len(recs), flush=True)
