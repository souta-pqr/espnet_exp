"""提案手法（contextual block conformer エンコーダ＋フレームの平均＋線形層，補助タスクは CTC）を，前もって作った fbank から学習する（2026-12-04）．
GPGPU（新習志野）用．silver13 の encac_pool/train_ac.py を CLIP=1・MAXSEC=12・CTCW=1.0・POOL=0 で動かしたときと同じ学習にする：
データ（train_gs の区間・読み出し位置・CLIP）・損失・最適化・検証（dev_g の 4000 区間）・再開（last.pt）は train_ac.py と同じ．
違いは入力だけ：波形を frontend に通す代わりに feat_data.FeatDS の fbank を使う（frontend の重みは残すので，書き出しは今までどおり）．
文字は番号で受け取る（番号と文字の対応表は持たない）．
  python train_ac_feat.py <出力> --feat <特徴量の置き場所> --conf conf.yaml --stats feats_stats.npz --init <事前学習の pth> [--lr 5e-4 --bs 2 --acc 32]
"""
import os, math, time, random, argparse
import numpy as np, torch, yaml
from feat_data import FeatDS, collate

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--feat", required=True, help="train_gs.{f16,npz}・val4000.{f16,npz} の置き場所")
ap.add_argument("--conf", required=True, help="frontend_conf・encoder_conf・vocab_size だけの設定（token_list は入れない）")
ap.add_argument("--stats", required=True)
ap.add_argument("--init", required=True)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--acc", type=int, default=4)
ap.add_argument("--ctcw", type=float, default=1.0)
ap.add_argument("--ckpt_every", type=int, default=500)
ap.add_argument("--warmup", type=int, default=1000)
ap.add_argument("--workers", type=int, default=2)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(0); random.seed(0); np.random.seed(0)
CLS = {"<incomplete>": 0, "<complete>": 1, "<backchannel>": 2}


class ESP(torch.nn.Module):
    """enc_plug.ESP と同じ構成（WSUM・TAIL・POOL・EMA なし）．frontend は重みを持つだけで通さない"""
    def __init__(self, cfg, stats):
        super().__init__()
        from espnet2.asr.encoder.contextual_block_conformer_encoder import ContextualBlockConformerEncoder
        from espnet2.asr.frontend.default import DefaultFrontend
        from espnet2.layers.global_mvn import GlobalMVN
        self.frontend = DefaultFrontend(**cfg["frontend_conf"])
        self.normalize = GlobalMVN(stats)
        self.encoder = ContextualBlockConformerEncoder(self.frontend.output_size(), **cfg["encoder_conf"])
        self.head = torch.nn.Linear(cfg["encoder_conf"]["output_size"], 3)

    def forward(self, feats):
        dev = self.head.weight.device
        lens = torch.tensor([len(f) for f in feats], device=dev)
        x = torch.nn.utils.rnn.pad_sequence(list(feats), batch_first=True).to(dev)
        f, fl = self.normalize(x, lens)
        h, hl, _ = self.encoder(f, fl)
        i = torch.arange(h.size(1), device=dev)[None]
        k = (i < hl[:, None]).float()
        return self.head((h * k[..., None]).sum(1) / k.sum(1, keepdim=True))


cfg = yaml.safe_load(open(args.conf))
m = ESP(cfg, args.stats)
sd = torch.load(args.init, map_location="cpu")
sd = {k: v for k, v in sd.items() if k.startswith(("frontend.", "normalize.", "encoder."))}
r = m.load_state_dict(sd, strict=False)
assert not r.unexpected_keys and all(k.startswith("head.") for k in r.missing_keys), r
m = m.cuda()
m.encoder.gradient_checkpointing = True
m.train()

aux = torch.nn.Linear(m.head.in_features, cfg["vocab_size"]).cuda(); enc_out = {}
m.encoder.register_forward_hook(lambda mod, i, o: enc_out.__setitem__("x", o))


def ctc_loss(ids, segs):
    """区間の終わりまでのフレームで，その区間の文字を当てる（train_ac.py と同じ）"""
    h, hl = enc_out["x"][0], enc_out["x"][1]
    use = [i for i, (t, s) in enumerate(zip(ids, segs)) if s > 0 and 0 < len(t) <= int(s * 16000 / 528)]
    if not use:
        return h.sum() * 0.0
    n = torch.tensor([min(int(hl[i]), int(segs[i] * 16000 / 528) + 1) for i in use])
    y = [torch.as_tensor(ids[i], dtype=torch.long) for i in use]
    lp = aux(h[use]).log_softmax(-1).transpose(0, 1)
    return torch.nn.functional.ctc_loss(lp, torch.cat(y), n, torch.tensor([len(v) for v in y]), blank=0, zero_infinity=True)


def loss_batch(feats, tags, segs=None, ids=None):
    y = torch.tensor([CLS[t] for t in tags], device="cuda")
    lg = m(feats)
    l = torch.nn.functional.cross_entropy(lg, y)
    if segs is not None:
        l = l + args.ctcw * ctc_loss(ids, segs)
    return l, (lg.argmax(1) == y).sum().item()


@torch.no_grad()
def validate(dl):
    m.eval(); ls, ok, n = [], 0, 0
    for feats, _, tags, *_ in dl:
        l, k = loss_batch(feats, tags); ls.append(l.item()); ok += k; n += len(tags)
    m.train()
    return float(np.mean(ls)), ok / n


class EpochSampler(torch.utils.data.Sampler):
    def __init__(self, n):
        self.n, self.ep, self.start = n, 1, 0
    def __iter__(self):
        return iter(np.random.default_rng(self.ep).permutation(self.n)[self.start:].tolist())
    def __len__(self):
        return self.n - self.start


tr = FeatDS(f"{args.feat}/train_gs", False)
va = FeatDS(f"{args.feat}/val4000", True)
sampler = EpochSampler(len(tr))
dl = torch.utils.data.DataLoader(tr, batch_size=args.bs, sampler=sampler, num_workers=args.workers,
                                 collate_fn=collate, drop_last=True, persistent_workers=True)
dv = torch.utils.data.DataLoader(va, batch_size=args.bs, shuffle=False, num_workers=args.workers, collate_fn=collate)
opt = torch.optim.AdamW([{"params": m.encoder.parameters(), "lr": args.lr}, {"params": list(m.head.parameters()) + list(aux.parameters()), "lr": 1e-3}],
                        betas=(0.9, 0.99), eps=1e-6, weight_decay=0.01)
nb = len(tr) // args.bs
total = args.epochs * nb // args.acc
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / args.warmup, max(0.0, (total - s) / max(1, total - args.warmup))))
print(f"学習 {len(tr)} 区間・検証 {len(va)} 区間・更新 {total} 回", flush=True)
best, step, t0 = math.inf, 0, time.time()
ep0, kb0, CK = 1, 0, f"{args.out}/last.pt"
if os.path.exists(CK):
    c = torch.load(CK, map_location="cuda", weights_only=False)
    m.load_state_dict(c["m"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); aux.load_state_dict(c["aux"])
    best, step, ep0, kb0 = c["best"], c["step"], c["ep"], c["kb"]
    print(f"途中から再開：エポック {ep0} の {kb0} バッチ目・更新 {step} 回", flush=True)
for ep in range(ep0, args.epochs + 1):
    run = []
    kb = kb0 if ep == ep0 else 0
    sampler.ep, sampler.start = ep, kb * args.bs
    for k, (feats, ids, tags, _, segs) in enumerate(dl, start=kb):
        loss, _ = loss_batch(feats, tags, segs, ids=ids)
        (loss / args.acc).backward(); run.append(loss.item())
        if (k + 1) % args.acc:
            continue
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 100 == 0:
            print(f"エポック {ep} 更新 {step}/{total}  損失 {np.mean(run[-100 * args.acc:]):.4f}  {time.time() - t0:.0f} 秒  "
                  f"GPU メモリ最大 {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if step % 2000 == 0 or (k + 1) // args.acc == nb // args.acc:
            vl, acc = validate(dv)
            mark = ""
            if vl < best:
                best = vl; mark = "  ← 最良"
                torch.save(m.state_dict(), f"{args.out}/best.pt")
                torch.save(aux.state_dict(), f"{args.out}/best_aux.pt")
            print(f"[エポック {ep} 更新 {step}] 検証の損失 {vl:.4f}  正解率 {acc:.4f}{mark}", flush=True)
        if step % args.ckpt_every == 0 or (k + 1) // args.acc == nb // args.acc:
            c = {"m": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "best": best, "step": step, "ep": ep, "kb": k + 1, "aux": aux.state_dict()}
            torch.save(c, CK + ".tmp"); os.replace(CK + ".tmp", CK)
print(f"完了．最良の検証の損失 {best:.4f}  {time.time() - t0:.0f} 秒", flush=True)
if os.path.exists(CK):
    os.remove(CK)
open(f"{args.out}/done", "w").write("done\n")
