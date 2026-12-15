"""LibriSpeech に完了・継続のラベルを付けるための，発話区間末と文脈を作る（2026-11-27．試し）．

発話区間末：silero-vad の確率 0.5 未満が 0.4 秒以上続いた無音の頭（CEJC の train_gs・逐次処理と同じ切り方）と，各発話（ファイル）の音声の終わり．
各発話区間末までの文字列：wav2vec2（facebook/wav2vec2-base-960h）の CTC で書き起こしに単語の時刻を合わせ（Viterbi），
  無音の頭より前に終わった単語までとする．
文脈：同じ章（話者・章）の発話を順につなぎ，発話区間末の前の文字列（直前 80 語まで）と後の文字列（次の 30 語まで）．
参照：LibriSpeech-PC（句読点つき．CC BY 4.0）で，発話区間末の直前の単語の後の句読点．

  python libri_prep.py <LibriSpeech の場所> <subset> <PC の json> <章の数> <出力 jsonl>
"""
import json, os, sys, time
from collections import defaultdict
import numpy as np, soundfile as sf, torch

root, subset, pcjson, nch, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
torch.set_num_threads(int(os.environ.get("THREADS", 8)))
SR, HOP, MINSIL = 16000, 512, 0.4

# ---- 発話の一覧（章ごと） ----
rows = [l.rstrip("\n").split("\t") for l in open(f"{root}/manifests/{subset}.tsv")][1:]
chap = defaultdict(list)
for r in rows:
    chap[(r[1], r[2])].append((r[0], r[5], r[6], float(r[3])))
keys = sorted(chap)[:nch]
keys = keys[int(os.environ.get("SHARD", 0))::int(os.environ.get("NSHARD", 1))]   # 11/28：章を分けて並べて流す（SHARD・NSHARD）
pc = {}
for l in open(pcjson):
    d = json.loads(l); pc[os.path.basename(d["audio_filepath"])[:-5]] = d["text"]

# ---- モデル ----
from silero_vad import load_silero_vad
vad = load_silero_vad()
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
proc = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
asr = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").eval()
vocab = proc.tokenizer.get_vocab(); blank = proc.tokenizer.pad_token_id


def silences(x):
    vad.reset_states()
    p = np.array([vad(torch.from_numpy(x[i:i + HOP]), SR).item() for i in range(0, len(x) - HOP + 1, HOP)])
    sil = p < 0.5
    out, i = [], 0
    while i < len(sil):
        if sil[i]:
            j = i
            while j < len(sil) and sil[j]: j += 1
            if (j - i) * HOP / SR >= MINSIL and i > 0 and p[:i].max() >= 0.5:   # 声の後の無音だけ
                out.append((i * HOP / SR, (j - i) * HOP / SR, j == len(sil)))
            i = j
        else:
            i += 1
    last = np.flatnonzero(~sil)
    return out, ((last[-1] + 1) * HOP / SR if len(last) else 0.0)


def align(x, text):
    """書き起こしの各単語の (頭, 終わり)（秒）．CTC の Viterbi（torchaudio のチュートリアルと同じ）"""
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


items, t0, dur = [], time.time(), 0.0
for key in keys:
    allw = []                                         # 章の単語（文字列）
    marks = []                                        # (単語の位置, 発話, 無音の長さ, 発話の終わりか)
    for uid, text, flac, d in sorted(chap[key]):
        x, sr = sf.read(f"{root}/{flac}", dtype="float32"); assert sr == SR
        dur += len(x) / SR
        sils, sp_end = silences(x)
        words = align(x, text)
        base = len(allw)
        allw += [w for w, _, _ in words]
        for s0, L, tail in sils:
            if tail: continue                         # ファイルの最後の無音は，発話の終わりとして別に数える
            n = sum(1 for _, b, e in words if e is not None and e <= s0 + 0.1)
            if 0 < n < len(words):
                marks.append((base + n, uid, round(L, 2), False))
        marks.append((len(allw), uid, None, True))
    # 句読点の参照（PC の単語は書き起こしと同じ並び．大文字にして句読点を外すと一致するものだけ使う）
    pcw = []
    for uid, *_ in sorted(chap[key]):
        t = pc.get(uid)
        n_u = len(next(tt for u2, tt, _, _ in chap[key] if u2 == uid).split(" "))
        ws = t.split(" ") if t else [None] * n_u
        if t and len(ws) != n_u: ws = [None] * n_u
        pcw += ws
    for pos, uid, L, uend in marks:
        last = pcw[pos - 1] if pos - 1 < len(pcw) else None
        punct = None if last is None else (last[-1] if last[-1] in ".?!,;:\"'”" and not last[-1].isalnum() else "")
        items.append(dict(id=f"{uid}:{pos}", utt=uid, utt_end=uend, sil=L,
                          before=" ".join(allw[max(0, pos - 80):pos]).lower(),
                          after=" ".join(allw[pos:pos + 30]).lower(), pc_last=last, pc_punct=punct))
with open(out, "w") as f:
    for it in items: f.write(json.dumps(it, ensure_ascii=False) + "\n")
nutt = sum(len(chap[k]) for k in keys)
nin = sum(1 for it in items if not it["utt_end"])
print(f"{len(keys)} 章・{nutt} 発話・{dur / 60:.1f} 分 → 発話区間末 {len(items)}（発話の中の無音 {nin}，発話の終わり {len(items) - nin}）．"
      f"1 時間あたり {len(items) / dur * 3600:.0f}．処理 {time.time() - t0:.0f} 秒（CPU）")
from collections import Counter
print("参照の句読点（直前の単語の後）", Counter(it["pc_punct"] for it in items).most_common())
