"""1 チャネルの VAP（maai の vap_mono．公開の重み．CC BY-NC-ND 4.0）で，各区間の頭から区間末 +5 秒までの「本人が話し終える度合い」を出す（2026-10-30）。

本人のマイクの音声だけを入れる（提案手法・silero と同じ）．ch2（無音）を入れていた 2 チャネルの VAP（../vap_ft_20261029）より入力の条件が提案手法に近い．
maai の実時間処理と同じ：0.1 秒ごとに「直前 320 サンプル＋新しい 1600 サンプル」を符号化し（CPC の GRU の状態は持ち越す），
埋め込みの直近 200 フレーム（20 秒）を VAP に通して最後の時点の出力を取る（KV キャッシュなし）．録音（チャネル）をまとめて一括で流す。
出力 p_now・p_future は「本人がこの先（0〜0.6 秒・0.6〜2.0 秒）話している割合の期待値」なので，スコアは 1 − p_now（out）と 1 − p_future（out の _fut.tsv）。
k 回目の出力は 0.02 + 0.1×(k+1) 秒までの音声で出る。出力は eot_eval.py の --dump 形式（utt true pos elapsed p_cont p_end p_bc）．p_bc＝0。
  python vap_mono_dump.py data/eval_g tt_preds/vap_mono_eval_g_post5.0.tsv [学習し直した重み]
"""
import sys, wave, collections, time, types, importlib.util
import numpy as np, torch
for m in ("pyaudio", "pygame"):                 # maai の入出力は使わない（silver13 には無い）
    if m not in sys.modules and importlib.util.find_spec(m) is None:
        sys.modules[m] = types.ModuleType(m)
from maai import Maai, MaaiInput

POST, STEP, PAD, CTX, SR = 5.0, 1600, 320, 200, 16000
data, out = sys.argv[1], sys.argv[2]
dev = "cuda"
mm = Maai(mode="vap", lang="jp", frame_rate=10, context_len_sec=20, audio_ch1=MaaiInput.Zero(), device=dev, mc=False, use_kv_cache=False)
assert mm.variant == "vap_mono", mm.variant
m = mm.vap.eval()
if len(sys.argv) > 3:                           # CEJC で学習し直した重み（../vap_mono_ft_20261030）
    m.load_state_dict(torch.load(sys.argv[3], map_location=dev))


def score(x1):
    o1 = m.ar_channel(x1)
    o = m.ar(o1["x"])
    probs = m.vap_head(o["x"][:, -1:]).softmax(-1)
    pn = m.objective.probs_self_activity(probs, from_bin=m.BINS_P_NOW[0], to_bin=m.BINS_P_NOW[-1])[:, 0]
    pf = m.objective.probs_self_activity(probs, from_bin=m.BINS_PFUTURE[0], to_bin=m.BINS_PFUTURE[-1])[:, 0]
    return 1 - pn, 1 - pf


def read(path):
    w = wave.open(path); assert w.getframerate() == SR and w.getnchannels() == 1
    return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


wavs = dict(l.split() for l in open(f"{data}/wav.scp"))
segs = collections.defaultdict(list)
for l in open(f"{data}/segments"):
    u, rec, b, e = l.split(); segs[rec].append((u, float(b), float(e)))
recs = sorted(segs, key=lambda r: wave.open(wavs[r]).getnframes())
B = 24
t0 = time.time()
f = open(out, "w"); ff = open(out.replace(".tsv", "_fut.tsv"), "w")
for fo in (f, ff):
    fo.write("utt\ttrue\tpos\telapsed\tp_cont\tp_end\tp_bc\n")
for g0 in range(0, len(recs), B):
    grp = recs[g0:g0 + B]
    X = [read(wavs[r]) for r in grp]
    n = (max(len(x) for x in X) - PAD) // STEP
    A = np.zeros((len(X), PAD + n * STEP), np.float32)
    for i, x in enumerate(X):
        A[i, :min(len(x), A.shape[1])] = x[:A.shape[1]]
    A = torch.from_numpy(A).to(dev)
    P = np.zeros((len(X), n), np.float32); PF = np.zeros((len(X), n), np.float32)
    m.encoder1.reset_streaming_state()
    E1 = None
    with torch.no_grad():
        for k in range(n):
            e1 = m.encode_audio(A[:, None, k * STEP:k * STEP + PAD + STEP])
            E1 = e1 if E1 is None else torch.cat([E1, e1], 1)[:, -CTX:]
            pn, pf = score(E1)
            P[:, k] = pn.float().cpu().numpy(); PF[:, k] = pf.float().cpu().numpy()
    tt = (PAD + STEP * (np.arange(n) + 1)) / SR
    for i, r in enumerate(grp):
        for u, b, e in segs[r]:
            k = np.where((tt > b) & (tt <= e + POST))[0]
            for j, kk in enumerate(k):
                f.write(f"{u}\t-1\t{j}\t{tt[kk] - b:.4f}\t{1 - P[i, kk]:.6f}\t{P[i, kk]:.6f}\t0\n")
                ff.write(f"{u}\t-1\t{j}\t{tt[kk] - b:.4f}\t{1 - PF[i, kk]:.6f}\t{PF[i, kk]:.6f}\t0\n")
    print(f"{g0 + len(grp)}/{len(recs)} チャネル（{n / 600:.1f} 分ぶん）{time.time() - t0:.0f} 秒", flush=True)
    del A
f.close(); ff.close()
print(f"ok {time.time() - t0:.0f} 秒")
