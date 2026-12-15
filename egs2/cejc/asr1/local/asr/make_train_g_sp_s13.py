"""12/4 silver13：CEJC の train_g（速度 0.9・1.0・1.1）の dump を silver13 の中だけで作る（silver11 は他の人が予約しているので写さない）．
- 速度 1.0 の flac は dump/raw/org/train_g_sp/data/format.*/ にある．書き起こし・話者・tag は data/train_gx（train_g＋train_g_extra）から選ぶ
- 速度 0.9・1.1 は silver11 から途中まで写したもの（rsync が名前を付け直した後のものだけ＝完全）を使い，足りない分を sox の speed で作る
  （ESPnet の perturb_data_dir_speed.sh と同じ sox の speed．書き出し先は data/s13/）
- 出力：dump/raw/train_g_sp/{wav.scp,text,utt2spk,spk2utt,utt2uniq,utt2num_samples,tag,feats_type,audio_format}
python make_train_g_sp_s13.py [並列数]
"""
import os, sys, glob, subprocess
from multiprocessing import Pool
import soundfile as sf

NJ = int(sys.argv[1]) if len(sys.argv) > 1 else 12
O = "dump/raw/org/train_g_sp/data"
have = {}
for p in glob.glob(f"{O}/format.*/*.flac"):
    n = os.path.basename(p)
    if not n.startswith("."):
        have[n[:-5]] = p
for p in glob.glob(f"{O}/format.*/.*.flac.*"):   # rsync の書きかけ
    os.remove(p)
rd = lambda f: dict((l.rstrip("\n").split(" ", 1) + [""])[:2] for l in open(f))
text, u2s, tag = rd("data/train_gx/text"), rd("data/train_gx/utt2spk"), rd("data/train_gx/tag")
base = sorted(u for u in have if not u.startswith("sp"))
miss_text = [u for u in base if u not in text]
print(f"速度 1.0：{len(base)} 区間（書き起こしなし {len(miss_text)}）", flush=True)
base = [u for u in base if u in text]
os.makedirs(f"{O}/s13", exist_ok=True)
todo = []
for f in ("0.9", "1.1"):
    for u in base:
        k = f"sp{f}-{u}"
        if k not in have:
            have[k] = f"{O}/s13/{k}.flac"
            todo.append((have[u], have[k], f))
print(f"sox で作る：{len(todo)}", flush=True)


def run(a):
    src, dst, f = a
    if not os.path.exists(dst):
        subprocess.run(["sox", src, dst + ".tmp.flac", "speed", f], check=True)
        os.rename(dst + ".tmp.flac", dst)


with Pool(NJ) as p:
    for i, _ in enumerate(p.imap_unordered(run, todo, chunksize=200)):
        if i % 50000 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
keys = sorted([u for u in base] + [f"sp{f}-{u}" for f in ("0.9", "1.1") for u in base])


def nsamp(k):
    return k, sf.info(have[k]).frames


with Pool(NJ) as p:
    ns = dict(p.imap_unordered(nsamp, keys, chunksize=500))
D = "dump/raw/train_g_sp"
os.makedirs(D, exist_ok=True)
orig = lambda k: k.split("-", 1)[1] if k.startswith("sp") else k
pre = lambda k: k.split("-", 1)[0] + "-" if k.startswith("sp") else ""
with open(f"{D}/wav.scp", "w") as fw, open(f"{D}/text", "w") as ft, open(f"{D}/utt2spk", "w") as fs, \
        open(f"{D}/utt2uniq", "w") as fq, open(f"{D}/utt2num_samples", "w") as fn, open(f"{D}/tag", "w") as fg:
    for k in keys:
        u = orig(k)
        fw.write(f"{k} {have[k]}\n"); ft.write(f"{k} {text[u]}\n"); fs.write(f"{k} {pre(k)}{u2s[u]}\n")
        fq.write(f"{k} {u}\n"); fn.write(f"{k} {ns[k]}\n"); fg.write(f"{k} {tag.get(u, '1')}\n")
open(f"{D}/feats_type", "w").write("raw\n"); open(f"{D}/audio_format", "w").write("flac\n")
print(f"できた：{len(keys)} 区間 {sum(ns.values()) / 16000 / 3600:.1f} 時間", flush=True)
