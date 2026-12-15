"""VAP（maai の英語の公開の重み．CC BY-NC-ND 4.0）を Seamless Interaction の train で学び直す（2026-12-14，silver13．ユーザ「ファインチューニングしていい」）．
CEJC で学び直したときの 2 本（silver9 vap_stereo/train_vap_stereo.py・silver13 tt_analysis/vap_mono_ft_gs_20261202/train_vap_mono.py）を 1 本にまとめ，
データだけを提案手法と同じ Seamless の学習データ（si_train12_gs・si_dev_gs．本人が話している区間＝silero-vad の音声区間）に替えた．
  --stereo 1：2 チャネル（ch1＝本人，ch2＝同じ会話のもう 1 人のマイク．評価の --partner と同じ）．正解は 2 人がこの先 2 秒に話しているか（256 通り）
  --stereo 0：1 チャネル専用の vap_mono（本人のマイクだけ）．正解は本人がこの先 2 秒に話しているか（16 通り）
符号化は maai の実時間処理と同じ（0.1 秒ごとに「直前 320 サンプル＋新しい 1600 サンプル」．GRU の状態は持ち越す）をまとめて計算する（--check で逐次と比べる）．
学習するのは Transformer（ar_channel・ar）と出力層（vap_head）．エンコーダ（CPC・ダウンサンプル）は凍結．20 秒の窓・最初の 7 秒は損失に入れない．
CEJC の 2 チャネルは 1 エポック目の後に過学習したので，--eval_every ごとに検証して最良を残す．重みは評価の --vap_stereo_ft・--vap_mono_ft にそのまま渡せる（Maai の vap の state_dict）．

  python train_vap_si.py <出力ディレクトリ> --stereo 1|0 [--check] [--max_steps N]
"""
import sys, os, types, math, time, wave, argparse, collections
import numpy as np, torch, torch.nn.functional as F
import importlib.util
for _m in ("pyaudio", "pyaudiowpatch", "pygame"):              # maai の入出力は使わない（silver13 には無い）
    if _m not in sys.modules and importlib.util.find_spec(_m) is None:
        sys.modules[_m] = types.ModuleType(_m)
from maai import Maai, MaaiInput
from maai.input import Base

DATA = "/home/kobori/2025/espnet/egs2/libri_epd/asr1/data"
SR, STEP, PAD, CTX, HOR = 16000, 1600, 320, 200, 20       # 0.1 秒・先頭の重なり・文脈のフレーム数・先の 2 秒（ステップ数）
NWIN, WARM_STEPS = 200, 70                                 # 窓 20 秒（200 ステップ）．最初の 7 秒は損失に入れない

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--stereo", type=int, required=True)
ap.add_argument("--check", action="store_true")
ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--device", default="cuda", help="--check を CPU で確かめるとき cpu")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--eval_every", type=int, default=500)
ap.add_argument("--dev_files", type=int, default=300, help="検証に使う dev のファイル数（会話の単位で頭から．検証を軽くするため）")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(0); np.random.seed(0)
dev = torch.device(args.device)
ST = bool(args.stereo)


class Silent(Base):                                         # 2 チャネルのモデルを選ばせるため（評価の vap.py と同じ）
    pass


kw = dict(mode="vap", lang="en", frame_rate=10, context_len_sec=20, audio_ch1=MaaiInput.Zero(), device=args.device, mc=False, use_kv_cache=False)
if ST:
    kw["audio_ch2"] = Silent()
mm = Maai(**kw)
assert mm.is_mono == (not ST), mm.variant
m = mm.vap
ENCS = [m.encoder1, m.encoder2] if ST else [m.encoder1]
frozen = [p for e in ENCS for p in e.parameters()]
if hasattr(m, "va_classifier"):
    frozen += list(m.va_classifier.parameters())             # VAP の損失に使わない
for e in ENCS:
    e.eval()
for p in frozen:
    p.requires_grad_(False)


def encode(enc, a):
    """maai の実時間処理と同じ符号化をまとめて行う。a：(B, PAD + STEP × N) → (B, 3N, 256)．"""
    B = a.shape[0]
    ch = a.unfold(1, PAD + STEP, STEP)
    N = ch.shape[1]
    z = enc.encoder.gEncoder(ch.reshape(B * N, 1, -1))
    z = z[:, :, 1:-1].reshape(B, N, 256, -1).permute(0, 1, 3, 2).reshape(B, -1, 256)
    enc.encoder.gAR.hidden = None
    z = enc.encoder.gAR(z)
    enc.encoder.gAR.hidden = None
    z = enc.downsample(z.reshape(B * N, -1, 256))
    return z.reshape(B, -1, 256)


def logits_steps(a, b=None):
    with torch.no_grad():
        x1 = encode(m.encoder1, a)
        x2 = encode(m.encoder2, b) if ST else None
    if ST:
        out = m.ar(m.ar_channel(x1)["x"], m.ar_channel(x2)["x"])
    else:
        out = m.ar(m.ar_channel(x1)["x"])
    k = x1.shape[1] // a.unfold(1, PAD + STEP, STEP).shape[1]
    return m.vap_head(out["x"][:, k - 1::k])


if args.check:
    m.eval()
    g = torch.Generator().manual_seed(0)
    a = (torch.randn(2, PAD + STEP * 80, generator=g) * 0.1).to(dev)
    b = (torch.randn(2, PAD + STEP * 80, generator=g) * 0.1).to(dev)
    with torch.no_grad():
        L = logits_steps(a, b)
        for e in ENCS:
            e.reset_streaming_state()
        E1 = E2 = None; seq = []
        for k in range(80):
            sl = slice(k * STEP, k * STEP + PAD + STEP)
            if ST:
                e1, e2 = m.encode_audio(a[:, None, sl], b[:, None, sl])
                E2 = e2 if E2 is None else torch.cat([E2, e2], 1)[:, -CTX:]
            else:
                e1 = m.encode_audio(a[:, None, sl])
            E1 = e1 if E1 is None else torch.cat([E1, e1], 1)[:, -CTX:]
            o = m.ar(m.ar_channel(E1)["x"], m.ar_channel(E2)["x"]) if ST else m.ar(m.ar_channel(E1)["x"])
            seq.append(m.vap_head(o["x"][:, -1]))
        S = torch.stack(seq, 1)
    d = (L.softmax(-1) - S.softmax(-1)).abs()
    print(f"逐次との差：確率の最大 {d.max().item():.2e}（ステップ 0〜69 {d[:, :70].max().item():.2e}，70〜 {d[:, 70:].max().item():.2e}）", flush=True)
    sys.exit(0)


# ---- データ ----
def load(d, max_files=0):
    wav = dict(l.split() for l in open(f"{DATA}/{d}/wav.scp"))
    segs = collections.defaultdict(list)
    for l in open(f"{DATA}/{d}/segments"):
        u, rec, b, e = l.split(); segs[rec].append((float(b), float(e)))
    conv = collections.defaultdict(list)
    for rec in sorted(wav):
        conv[rec.rsplit("_", 1)[0]].append(rec)
    conv = {c: v for c, v in sorted(conv.items()) if len(v) == 2}    # 2 人そろう会話だけ（評価の --partner と同じ）
    if max_files:
        conv = dict(list(conv.items())[:max_files // 2])
    items, va = [], {}
    for c, recs in conv.items():
        for rec in recs:
            pr = [r for r in recs if r != rec][0]
            n = min(os.path.getsize(wav[rec]), os.path.getsize(wav[pr])) // 2 - 22   # 16 bit・ヘッダ 44 バイト（wave で開くと NFS で遅い．12/14 に 5 本で一致を確かめた）
            ns = (n - PAD) // STEP
            if ns < NWIN + HOR + 1:
                continue
            t = PAD / SR + STEP / SR * (np.arange(ns) + 0.5)

            def act(r2):
                v = np.zeros(ns, np.float32)
                for b, e in segs.get(r2, []):
                    v[(t >= b) & (t < e)] = 1
                return v
            va[rec] = np.stack([act(rec), act(pr)], 1) if ST else act(rec)[:, None]
            items.append((rec, wav[rec], wav[pr], ns))
    print(f"{d}：会話 {len(conv)}・チャネル {len(items)}・{sum(n for *_, n in items) / 36000:.0f} 時間", flush=True)
    return items, va


class DS(torch.utils.data.Dataset):
    def __init__(self, items, va, fixed):
        self.va, self.fixed = va, fixed
        self.win = [(rec, p, pp, s, ns) for rec, p, pp, ns in items for s in range(0, ns - NWIN - HOR, NWIN)]

    def __len__(self):
        return len(self.win)

    def __getitem__(self, i):
        rec, path, ppath, s, ns = self.win[i]
        if not self.fixed:
            s = int(np.random.randint(0, max(1, ns - NWIN - HOR)))
        xs = []
        for pth in ((path, ppath) if ST else (path,)):
            w = wave.open(pth); w.setpos(s * STEP)
            xs.append(torch.from_numpy(np.frombuffer(w.readframes(PAD + STEP * NWIN), dtype=np.int16).astype(np.float32) / 32768.0))
            w.close()
        if not ST:
            xs.append(torch.zeros(1))
        return xs[0], xs[1], torch.from_numpy(self.va[rec][s:s + NWIN + HOR])


def loader(ds, shuffle):
    return torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=shuffle, num_workers=args.workers, pin_memory=True,
                                       drop_last=shuffle, persistent_workers=True)


def step_loss(a, b, va):
    lg = logits_steps(a, b if ST else None)
    lab = m.objective.get_labels(va)[:, :lg.shape[1]]
    return F.cross_entropy(lg[:, WARM_STEPS:].reshape(-1, lg.shape[-1]).float(), lab[:, WARM_STEPS:].reshape(-1))


tr_items, tr_va = load("si_train12_gs"); dv_items, dv_va = load("si_dev_gs", args.dev_files)
ds_tr, ds_dv = DS(tr_items, tr_va, False), DS(dv_items, dv_va, True)
print(f"1 エポック {len(ds_tr)} 窓・検証 {len(ds_dv)} 窓．本人が話している割合 {np.mean(np.concatenate([v[:, 0] for v in tr_va.values()])):.3f}", flush=True)
dl_tr, dl_dv = loader(ds_tr, True), loader(ds_dv, False)
params = [p for p in m.parameters() if p.requires_grad]
print(f"{'2 チャネル' if ST else '1 チャネル'}．学習するパラメータ {sum(p.numel() for p in params) / 1e6:.2f}M．lr {args.lr}・{args.epochs} エポック", flush=True)
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
total = args.max_steps or args.epochs * len(dl_tr)
warm = int(0.05 * total)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))


def train_mode():
    m.train()
    for e in ENCS:
        e.eval()


def evaluate():
    m.eval(); tot, n = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for a, b, va in dl_dv:
            l = step_loss(a.to(dev, non_blocking=True), b.to(dev, non_blocking=True), va.to(dev, non_blocking=True))
            tot += l.item() * len(a); n += len(a)
    train_mode()
    return tot / n


best = math.inf
if not args.max_steps:
    best = evaluate()
    print(f"[学習前（公開の重み）] 検証の損失 {best:.4f}", flush=True)
    torch.save(m.state_dict(), f"{args.out}/best.pth")


def check_best(tag):
    global best
    v = evaluate(); mark = ""
    if v < best:
        best = v; torch.save(m.state_dict(), f"{args.out}/best.pth"); mark = "  ← 最良"
    print(f"[{tag}] 検証の損失 {v:.4f}{mark}", flush=True)


train_mode()
step, t0, run, done = 0, time.time(), [], False
for ep in range(args.epochs):
    for a, b, va in dl_tr:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = step_loss(a.to(dev, non_blocking=True), b.to(dev, non_blocking=True), va.to(dev, non_blocking=True))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        run.append(loss.item()); step += 1
        if step % 100 == 0 or (args.max_steps and step % 10 == 0):
            print(f"エポック {ep + 1} 更新 {step}/{total}  損失 {np.mean(run[-300:]):.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"{time.time() - t0:.0f} 秒  GPU メモリ最大 {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if args.eval_every and not args.max_steps and step % args.eval_every == 0:
            check_best(f"更新 {step}")
        if step >= total:
            done = True; break
    if not args.max_steps:
        check_best(f"エポック {ep + 1}")
    if done:
        break
torch.save(m.state_dict(), f"{args.out}/last.pth")
print(f"完了．最良の検証の損失 {best:.4f}  {time.time() - t0:.0f} 秒", flush=True)
