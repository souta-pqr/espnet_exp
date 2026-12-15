"""Seamless Interaction の naturalistic dev・test を，音声と書き起こし・VAD だけ 1 ファイルずつ落とす（2026-12-05 ユーザ了承．silver3）
wav（48 kHz・32 bit 浮動小数）はその場で 16 kHz・16 bit に直して置き，元は残さない．映像・動きの特徴量は落とさない．続きから再開できる．
  python3 -I dl_audio_meta.py <filelist.csv> <出力の頭> <split ...>
"""
import sys, os, csv, io, time, urllib.request, wave, concurrent.futures as cf
import numpy as np
from scipy.signal import resample_poly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_shards_lib import read_wav
fl, out, splits = sys.argv[1], sys.argv[2], sys.argv[3:]
U = "https://dl.fbaipublicfiles.com/seamless_interaction"
ids = [(r["split"], r["file_id"]) for r in csv.DictReader(open(fl)) if r["label"] == "naturalistic" and r["split"] in splits]
print(len(ids), "ファイル", flush=True)
def get(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r: return r.read()
        except Exception as e:
            if getattr(e, "code", None) == 404: return None
            time.sleep(5 * (i + 1))
    raise RuntimeError(url)
def one(sp, fid):
    d = f"{out}/{sp}"; wp = f"{d}/wav16k/{fid}.wav"
    if os.path.exists(wp) and all(os.path.exists(f"{d}/{m}/{fid}.jsonl") for m in ("transcript", "vad")): return "あり"
    for m in ("transcript", "vad"):
        b = get(f"{U}/naturalistic/{sp}/metadata/{m}/{fid}.jsonl")
        os.makedirs(f"{d}/{m}", exist_ok=True)
        if b is not None: open(f"{d}/{m}/{fid}.jsonl", "wb").write(b)
        else: open(f"{d}/{m}/{fid}.jsonl", "wb").write(b"")     # 無いことを記録
    b = get(f"{U}/naturalistic/{sp}/audio/{fid}.wav")
    if b is None: return "音声なし"
    sr, ch, a, fmt = read_wav(b); y = (np.clip(resample_poly(a, 1, sr // 16000), -1, 1) * 32767).astype(np.int16)
    os.makedirs(f"{d}/wav16k", exist_ok=True); tmp = wp + ".tmp"
    w = wave.open(tmp, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(y.tobytes()); w.close(); os.replace(tmp, wp)
    return "ok"
c = {}; t0 = time.time()
with cf.ThreadPoolExecutor(4) as ex:
    for i, r in enumerate(ex.map(lambda x: one(*x), ids)):
        c[r] = c.get(r, 0) + 1
        if i % 100 == 0: print(time.strftime("%T"), i, c, f"{time.time() - t0:.0f} 秒", flush=True)
print("終わり", c, flush=True)
