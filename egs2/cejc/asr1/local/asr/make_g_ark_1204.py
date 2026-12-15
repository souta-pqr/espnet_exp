"""12/4 silver13：CEJC の train_g_sp（速度 0.9・1.0・1.1）と dev_g を flac.ark にまとめて diamond5 に書く．
小さいファイルを 1 つずつ /home の HDD に書くと書き込みが律速（13 個/秒）なのと，/home には大きなデータを置かない（ユーザ）ため．
- 速度 1.0：dump/raw/org/train_g_sp/data/format.*/ の既存の flac（sp で始まらないもの．書き起こしは data/train_gx）
- 速度 0.9・1.1：速度 1.0 の flac から sox の speed で作る（ESPnet の perturb_data_dir_speed.sh と同じ）．パイプで渡し，ファイルは作らない
- dev_g：dump/raw/dev_g の flac をそのまま ark に（asr.sh は学習と検証を同じ形式で読むため．dump/raw/dev_gark）
- 出力：dump/raw/train_g_sp/・dump/raw/dev_gark/（audio_format は flac.ark．ark の本体は OUT）
python make_g_ark_1204.py [並列数]
"""
import os, sys, glob, subprocess
from multiprocessing.pool import ThreadPool

NJ = int(sys.argv[1]) if len(sys.argv) > 1 else 8
OUT = "/autofs/diamond5/share/users/kobori/asr_dump_1204"
CWD = os.getcwd()
rd = lambda f: dict((l.rstrip("\n").split(" ", 1) + [""])[:2] for l in open(f))


def to_ark(name, entries):
    """entries：[(key, wav.scp の 2 列目)]（key の順）→ OUT/name/format.i/data_wav.ark．{key: ark の位置}・{key: 標本数} を返す"""
    d = f"{OUT}/{name}"
    subprocess.run(["rm", "-rf", d], check=True)
    os.makedirs(d)
    n = (len(entries) + NJ - 1) // NJ
    def one(i):
        part = entries[i * n:(i + 1) * n]
        with open(f"{d}/in.{i}.scp", "w") as f:
            f.writelines(f"{k} {w}\n" for k, w in part)
        with open(f"{d}/log.{i}", "w") as lg:
            subprocess.run(["python3", "pyscripts/audio/format_wav_scp.py", "--fs", "16k", "--audio-format", "flac.ark",
                            "--multi-columns-input", "false", "--multi-columns-output", "false",
                            f"{d}/in.{i}.scp", f"{d}/format.{i}"], check=True, stdout=lg, stderr=lg)
    with ThreadPool(NJ) as p:
        p.map(one, range(NJ))
    pos, ns = {}, {}
    for i in range(NJ):
        pos.update(rd(f"{d}/format.{i}/wav.scp")); ns.update(rd(f"{d}/format.{i}/utt2num_samples"))
    assert len(pos) == len(entries), (name, len(pos), len(entries))
    return pos, ns


def write(D, keys, pos, ns, cols):
    os.makedirs(D, exist_ok=True)
    with open(f"{D}/wav.scp", "w") as f:
        f.writelines(f"{k} {pos[k]}\n" for k in keys)
    with open(f"{D}/utt2num_samples", "w") as f:
        f.writelines(f"{k} {ns[k]}\n" for k in keys)
    for c, v in cols.items():
        with open(f"{D}/{c}", "w") as f:
            f.writelines(f"{k} {v[k]}\n" for k in keys)
    open(f"{D}/feats_type", "w").write("raw\n"); open(f"{D}/audio_format", "w").write("flac.ark\n")
    subprocess.run(f"utils/utt2spk_to_spk2utt.pl {D}/utt2spk > {D}/spk2utt", shell=True, check=True)


# dev_g（小さいので先に．形式の確かめにもなる）
D0 = "dump/raw/dev_g"
w0 = rd(f"{D0}/wav.scp")
keys = sorted(w0)
pos, ns = to_ark("dev_g", [(k, os.path.join(CWD, w0[k])) for k in keys])
write("dump/raw/dev_gark", keys, pos, ns, {c: rd(f"{D0}/{c}") for c in ("text", "utt2spk", "tag")})
print(f"dev_gark：{len(keys)} 区間 {sum(int(ns[k]) for k in keys) / 16000 / 3600:.1f} 時間", flush=True)

# train_g_sp
O = "dump/raw/org/train_g_sp/data"
have = {}
for p in glob.glob(f"{O}/format.*/*.flac"):
    b = os.path.basename(p)
    if not b.startswith(".") and not b.startswith("sp"):
        have[b[:-5]] = os.path.join(CWD, p)
text, u2s, tag = rd("data/train_gx/text"), rd("data/train_gx/utt2spk"), rd("data/train_gx/tag")
base = sorted(u for u in have if u in text)
print(f"速度 1.0：{len(base)} 区間（書き起こしなし {len(have) - len(base)}）", flush=True)
ent = {}
for u in base:
    ent[u] = have[u]
    for f in ("0.9", "1.1"):
        ent[f"sp{f}-{u}"] = f"sox {have[u]} -t wav - speed {f} |"
keys = sorted(ent)
pos, ns = to_ark("train_g_sp", [(k, ent[k]) for k in keys])
orig = lambda k: k.split("-", 1)[1] if k.startswith("sp") else k
pre = lambda k: k.split("-", 1)[0] + "-" if k.startswith("sp") else ""
write("dump/raw/train_g_sp", keys, pos, ns, {
    "text": {k: text[orig(k)] for k in keys},
    "utt2spk": {k: pre(k) + u2s[orig(k)] for k in keys},
    "utt2uniq": {k: orig(k) for k in keys},
    "tag": {k: tag.get(orig(k), "1") for k in keys},
})
print(f"train_g_sp：{len(keys)} 区間 {sum(int(ns[k]) for k in keys) / 16000 / 3600:.1f} 時間", flush=True)
