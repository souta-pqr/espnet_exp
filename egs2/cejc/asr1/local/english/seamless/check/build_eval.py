"""Seamless Interaction（naturalistic/dev/0000）から英語の評価データを作る（2026-12-05．silver3・CPU）
- 2 人とも音声・書き起こし・VAD がある組だけ（ほぼ無音のファイルがある組は除く．shards_dev0000.tsv の p95_db < -55）
- 話者ごとに 16 kHz・16 bit の wav（wav/<id>.wav）と，組のステレオ（wav_stereo/<V_S_I>.wav．左＝id 順で先の人）
- 発話区間は書き起こしの区間（start〜最後の語の end）．音のない区間（95 パーセンタイル < -55 dB）と語のない区間は除く
- tag.turn：区間末のあと，同じ人の次の区間より先に相手が新しい区間を始めたら 1（交替），そうでなければ 0（保持）．相手の区間の中で終わったものは 2（重なりの中）
  python3 -I build_eval.py <tar の置き場所> <shards_dev0000.tsv> <出力ディレクトリ>
"""
import sys, os, glob, json, tarfile, csv, collections
import numpy as np
from scipy.signal import resample_poly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_shards_lib import read_wav
src, shards, out = sys.argv[1:4]
R = {r["id"]: r for r in csv.DictReader(open(shards), delimiter="\t")}
bad = {k for k, r in R.items() if float(r["p95_db"]) < -55 or int(r["n_tr"]) == 0 or int(r["n_vad"]) == 0}
g = collections.defaultdict(list)
for k in R: g[k.rsplit("_P", 1)[0]].append(k)
use = {k for v in g.values() if len(v) == 2 and not (set(v) & bad) for k in v}
os.makedirs(f"{out}/wav", exist_ok=True); os.makedirs(f"{out}/wav_stereo", exist_ok=True)
segs, audio, done = {}, {}, set()
for tp in sorted(glob.glob(f"{src}/*.tar")):
    with tarfile.open(tp) as t:
        for m in t:
            stem, ext = os.path.splitext(m.name)
            if stem not in use or stem in done and ext == ".wav": continue
            if ext == ".json": segs[stem] = json.load(t.extractfile(m)).get("metadata:transcript") or []
            elif ext == ".wav":
                sr, ch, a, _ = read_wav(t.extractfile(m).read()); assert sr == 48000
                y = np.clip(resample_poly(a, 1, 3), -1, 1); audio[stem] = (y * 32767).astype(np.int16); done.add(stem)
    print(os.path.basename(tp), len(done), flush=True)
import wave
def wr(p, x, ch=1):
    w = wave.open(p, "wb"); w.setnchannels(ch); w.setsampwidth(2); w.setframerate(16000); w.writeframes(x.tobytes()); w.close()
fs = {n: open(f"{out}/{n}", "w") for n in ["wav.scp", "segments", "text", "tag.turn", "utt2spk", "info.tsv"]}
fs["info.tsv"].write("utt\tstart\tend\tgap_next_self\tgap_next_other\tturn\n")
stat = collections.Counter()
for pair in sorted(g):
    v = sorted(g[pair])
    if not set(v) <= use: continue
    n = min(len(audio[k]) for k in v); wr(f"{out}/wav_stereo/{pair}.wav", np.stack([audio[k][:n] for k in v], 1), 2)
    iv = {}
    for k in v:
        wr(f"{out}/wav/{k}.wav", audio[k]); fs["wav.scp"].write(f"{k} {out}/wav/{k}.wav\n")
        e = audio[k].astype(np.float32) / 32768; e = np.sqrt((e[:len(e) // 160 * 160].reshape(-1, 160) ** 2).mean(1) + 1e-12)
        L = []
        for x in segs[k]:
            w = [y for y in (x.get("words") or []) if y.get("end") is not None and y.get("start") is not None]   # 時刻が空の語がある
            if not w: stat["語なし"] += 1; continue
            s, t_ = float(x["start"] if x.get("start") is not None else w[0]["start"]), float(w[-1]["end"])
            seg = e[int(s * 100):max(int(t_ * 100), int(s * 100) + 1)]
            if len(seg) == 0 or np.percentile(seg, 95) < 10 ** (-55 / 20): stat["音なし"] += 1; continue
            L.append((s, t_, x["transcript"].strip()))
        iv[k] = sorted(L)
    for k in v:
        o = [x for x in v if x != k][0]
        for j, (s, t_, txt) in enumerate(iv[k]):
            nxt_self = iv[k][j + 1][0] if j + 1 < len(iv[k]) else 1e9
            inside = any(a < t_ < b for a, b, _ in iv[o])
            nxt_o = min([a for a, _, _ in iv[o] if a >= t_ - 0.0] or [1e9])
            turn = 2 if inside else int(nxt_o < nxt_self)
            u = f"{k}_{int(round(t_ * 100)):06d}"; stat[f"turn={turn}"] += 1
            fs["segments"].write(f"{u} {k} {s:.3f} {t_:.3f}\n"); fs["text"].write(f"{u} {txt}\n"); fs["tag.turn"].write(f"{u} {turn}\n"); fs["utt2spk"].write(f"{u} {k}\n")
            fs["info.tsv"].write(f"{u}\t{s:.3f}\t{t_:.3f}\t{nxt_self - t_:.3f}\t{nxt_o - t_:.3f}\t{turn}\n")
for f in fs.values(): f.close()
print("組", len({k.rsplit('_P', 1)[0] for k in use}), "話者", len(use), dict(stat))
