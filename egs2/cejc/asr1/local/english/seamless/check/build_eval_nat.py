"""build_eval.py の nat16k 版（2026-12-06）：16 kHz に直した dev・test から評価データを作る．中身の決め方は build_eval.py と同じ．
- 除く組：どちらかが 1 秒未満・ほぼ無音（p95 < -55 dB）・書き起こしなし・VAD なし（check_nat16k.py の tsv）
- wav.scp は nat16k の wav16k をそのまま指す．VAP 用に組のステレオ（wav_stereo/<V_S_I>.wav．左＝id 順で先の人）だけ書く
- 12/11：出力が nat_train* のときはステレオを書かない（VAP は dev・test でしか使わず，それも相手のマイクを wav.scp から読む．train で約 300 GB を使っていた）
  python3 -I build_eval_nat.py <nat16k/split> <nat16k_split.tsv> <出力ディレクトリ>
"""
import sys, os, json, csv, collections, wave
import numpy as np
src, tsv, out = sys.argv[1:4]
R = {r["id"]: r for r in csv.DictReader(open(tsv), delimiter="\t")}
bad = {k for k, r in R.items() if float(r["dur"]) < 1 or float(r["p95_db"]) < -55 or int(r["n_tr"]) == 0 or int(r["n_vad"]) == 0}
g = collections.defaultdict(list)
for k in R: g[k.rsplit("_P", 1)[0]].append(k)
STEREO = not os.path.basename(out.rstrip("/")).startswith("nat_train")
os.makedirs(out, exist_ok=True)   # 12/12：ステレオを書かないときも出力ディレクトリは作る（12/11 の変更で b9 が止まった）
if STEREO: os.makedirs(f"{out}/wav_stereo", exist_ok=True)
def rd(k):
    w = wave.open(f"{src}/wav16k/{k}.wav"); a = np.frombuffer(w.readframes(w.getnframes()), np.int16); w.close(); return a
def wr(p, x, ch=1):
    w = wave.open(p, "wb"); w.setnchannels(ch); w.setsampwidth(2); w.setframerate(16000); w.writeframes(x.tobytes()); w.close()
fs = {n: open(f"{out}/{n}", "w") for n in ["wav.scp", "segments", "text", "tag.turn", "utt2spk", "info.tsv"]}
fs["info.tsv"].write("utt\tstart\tend\tgap_next_self\tgap_next_other\tturn\n")
stat = collections.Counter()
for pair in sorted(g):
    v = sorted(g[pair])
    if len(v) != 2 or set(v) & bad: stat["除いた組"] += 1; continue
    audio = {k: rd(k) for k in v}
    if STEREO: n = min(len(audio[k]) for k in v); wr(f"{out}/wav_stereo/{pair}.wav", np.stack([audio[k][:n] for k in v], 1), 2)
    iv = {}
    for k in v:
        fs["wav.scp"].write(f"{k} {src}/wav16k/{k}.wav\n")
        e = audio[k].astype(np.float32) / 32768; e = np.sqrt((e[:len(e) // 160 * 160].reshape(-1, 160) ** 2).mean(1) + 1e-12)
        L = []
        for l in open(f"{src}/transcript/{k}.jsonl"):
            if not l.strip(): continue
            x = json.loads(l)
            w = [y for y in (x.get("words") or []) if y.get("end") is not None and y.get("start") is not None]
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
            nxt_o = min([a for a, _, _ in iv[o] if a >= t_] or [1e9])
            turn = 2 if inside else int(nxt_o < nxt_self)
            u = f"{k}_{int(round(t_ * 100)):06d}"; stat[f"turn={turn}"] += 1
            fs["segments"].write(f"{u} {k} {s:.3f} {t_:.3f}\n"); fs["text"].write(f"{u} {txt}\n"); fs["tag.turn"].write(f"{u} {turn}\n"); fs["utt2spk"].write(f"{u} {k}\n")
            fs["info.tsv"].write(f"{u}\t{s:.3f}\t{t_:.3f}\t{nxt_self - t_:.3f}\t{nxt_o - t_:.3f}\t{turn}\n")
    stat["組"] += 1
for f in fs.values(): f.close()
print(dict(stat), flush=True)
