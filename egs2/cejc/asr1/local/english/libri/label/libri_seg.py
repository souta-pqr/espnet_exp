"""LibriSpeech の発話区間末のラベルを，提案手法の学習データ（segments・text・wav.scp）の形にするための時刻を作る（2026-12-02）．

libri_prep.py と同じ手順（silero-vad の確率 0.5 未満が 0.4 秒以上続いた無音の頭・wav2vec2 の CTC で単語の時刻）で
発話区間末を作り直し，id（発話:章の中で何語目か）でラベルと対応させる．libri_prep.py は時刻を残していなかった．
  発話区間末 e：無音の頭（発話の終わりは，その発話の最後の声のフレームの終わり）
  区間の頭 b：同じ発話の中で，e より前に終わった最後の無音（0.4 秒以上）の終わり．無ければその発話の最初の声のフレーム
  区間の文字：b より前の無音の頭までに終わった単語の後から，e までに終わった単語まで（libri_prep.py の数え方と同じ）
音声は章ごとに発話を順につないだ 1 本の wav にする（区間末の後に次の発話が続くように．CEJC の録音と同じ読み方になる）．

  python libri_seg.py <LibriSpeech の場所> <subset> <wav の出力先> <出力 jsonl>   （SHARD・NSHARD で章を分ける）
"""
import json, os, sys, time
from collections import defaultdict
import numpy as np, soundfile as sf, torch

root, subset, wavdir, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
torch.set_num_threads(int(os.environ.get("THREADS", 8)))
SR, HOP, MINSIL = 16000, 512, 0.4
os.makedirs(wavdir, exist_ok=True)

rows = [l.rstrip("\n").split("\t") for l in open(f"{root}/manifests/{subset}.tsv")][1:]
chap = defaultdict(list)
for r in rows:
    chap[(r[1], r[2])].append((r[0], r[5], r[6], float(r[3])))
keys = sorted(chap)
keys = keys[int(os.environ.get("SHARD", 0))::int(os.environ.get("NSHARD", 1))]

from silero_vad import load_silero_vad
vad = load_silero_vad()
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
proc = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
asr = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").eval()
vocab = proc.tokenizer.get_vocab(); blank = proc.tokenizer.pad_token_id


def silences(x):
    """libri_prep.py と同じ．加えて最初の声のフレームの頭（秒）を返す"""
    vad.reset_states()
    p = np.array([vad(torch.from_numpy(x[i:i + HOP]), SR).item() for i in range(0, len(x) - HOP + 1, HOP)])
    sil = p < 0.5
    out, i = [], 0
    while i < len(sil):
        if sil[i]:
            j = i
            while j < len(sil) and sil[j]: j += 1
            if (j - i) * HOP / SR >= MINSIL and i > 0 and p[:i].max() >= 0.5:
                out.append((i * HOP / SR, (j - i) * HOP / SR, j == len(sil)))
            i = j
        else:
            i += 1
    voiced = np.flatnonzero(~sil)
    first = voiced[0] * HOP / SR if len(voiced) else 0.0
    last = (voiced[-1] + 1) * HOP / SR if len(voiced) else 0.0
    return out, first, last


def align(x, text):
    """libri_prep.py と同じ"""
    with torch.no_grad():
        em = asr(torch.from_numpy(x)[None]).logits[0].log_softmax(-1).numpy()
    toks = [vocab[c if c != " " else "|"] for c in text]
    T, N = len(em), len(toks)
    tr = np.full((T + 1, N + 1), -np.inf); tr[0, 0] = 0
    tr[1:, 0] = np.cumsum(em[:, blank])
    for t in range(T):
        tr[t + 1, 1:] = np.maximum(tr[t, 1:] + em[t, blank], tr[t, :-1] + em[t, toks])
    t, j, path = T, N, []
    while j > 0 and t > 0:
        stay, chg = tr[t - 1, j] + em[t - 1, blank], tr[t - 1, j - 1] + em[t - 1, toks[j - 1]]
        if chg > stay: path.append((j - 1, t - 1)); j -= 1
        t -= 1
    fr = {}
    for k, t in path: fr.setdefault(k, []).append(t)
    ratio = len(x) / SR / T
    words, k = [], 0
    for w in text.split(" "):
        idx = [fr[i] for i in range(k, k + len(w)) if i in fr]
        flat = [t for v in idx for t in v]
        words.append((w, min(flat) * ratio if flat else None, (max(flat) + 1) * ratio if flat else None))
        k += len(w) + 1
    return words


def read(path):
    """12/2：NAS の読み出しが一時的に失敗して止まったので，少し待って読み直す"""
    for k in range(10):
        try:
            return sf.read(path, dtype="float32")
        except Exception as ex:
            print(f"読み直し {k + 1} 回目 {path}: {ex}", flush=True); time.sleep(30)
    return sf.read(path, dtype="float32")


# 12/2：続きから再開する．wav まで書き終えた章の行だけ残す（wav は章の行を書いた後に書く）
done = set()
if os.path.exists(out):
    keep = [l for l in open(out) if os.path.exists(f"{wavdir}/{json.loads(l)['rec']}.wav")]
    done = {json.loads(l)["rec"] for l in keep}
    open(out, "w").writelines(keep)
f = open(out, "a")
t0, dur, nseg = time.time(), 0.0, 0
for key in keys:
    cid = f"{key[0]}-{key[1]}"
    if cid in done:
        continue
    wavs, off, base = [], 0.0, 0
    for uid, text, flac, d in sorted(chap[key]):
        x, sr = read(f"{root}/{flac}"); assert sr == SR
        dur += len(x) / SR
        sils, first, sp_end = silences(x)
        words = align(x, text)
        ws = text.split(" ")
        cnt = lambda s0: sum(1 for _, b, e in words if e is not None and e <= s0 + 0.1)
        # 無音（ファイルの最後を除く）の頭・終わりと，そこまでに終わった単語の数
        S = [(s0, s0 + L, cnt(s0)) for s0, L, tail in sils if not tail]
        marks = [(s0, n) for s0, _, n in S if 0 < n < len(words)] + [(sp_end, len(words))]
        for e, n in marks:
            prev = [(s1, np_) for s0, s1, np_ in S if s1 <= e + 1e-6]
            b, n0 = (prev[-1][0], prev[-1][1]) if prev else (first, 0)
            f.write(json.dumps(dict(id=f"{uid}:{base + n}", utt=uid, rec=cid, b=round(off + b, 3), e=round(off + e, 3),
                                    text=" ".join(ws[n0:n])), ensure_ascii=False) + "\n")
            nseg += 1
        wavs.append(x); off += len(x) / SR; base += len(words)
    f.flush()
    sf.write(f"{wavdir}/{cid}.wav.tmp", np.concatenate(wavs), SR, subtype="PCM_16", format="WAV")
    os.replace(f"{wavdir}/{cid}.wav.tmp", f"{wavdir}/{cid}.wav")
f.close()
print(f"{len(keys)} 章・{dur / 60:.1f} 分 → 区間 {nseg}．処理 {time.time() - t0:.0f} 秒（CPU）", flush=True)
