#!/usr/bin/env python
"""圧縮器を「元の文を復元する」学習で先に学ばせる（2026-12-13．ユーザ「圧縮から元の文を復元する事前学習もやりたい」）．

ならったもの：
  - ICAE [Ge+ 2024]：学習するエンコーダが文を少数の記憶スロットに圧縮し，固定した言語モデルが記憶スロットだけから元の文を復元する．
  - RetroMAE [Xiao+ 2022]：エンコーダ専用のモデルで，文のベクトルと強く隠した（50〜70%）文から元の文を当てさせ，ベクトルに情報を詰めさせる．
  ModernBERT は文を生成しないので，RetroMAE と同じく「隠した語を当てる」形で復元させる．
作り：
  - 圧縮器（学習する）：text_ctx.py の --pool mem と同じ．[CLS]・記憶トークン nmem 個・区間の文字（「自分:…」「相手:…」）・[SEP] を ModernBERT に通し，
    記憶トークンの位置の出力を線形層（proj）に通して nmem 個のベクトルにする．名前（enc・mem・proj）は text_ctx.py の Model と同じ．
  - 復元器（固定）：事前学習したままの ModernBERT（語を当てる頭つき）．[CLS]・圧縮した nmem 個のベクトル・区間の文字の mask 割合を [MASK] にしたもの・[SEP] から，
    隠した語を当てる．復元器を固定するので，圧縮したベクトルは「元の ModernBERT が読める形」に学ばれる（text_ctx.py では元の ModernBERT から学び直すため）．
データ：CEJC の学習データ（train_gx）の区間の文字．話し手の印は自分・相手を半々にする．ラベルは使わない．
確かめ：開発データ（dev_g）の 4,000 区間で，隠した語の正解率を「圧縮したベクトルあり」と「なし（0 にする）」で比べる．
  python text_ctx_pre.py <出力ディレクトリ> --nmem 4 --mask 0.7
"""
import argparse, os, random, re, time
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--model", default="llm-jp/llm-jp-modernbert-base")
ap.add_argument("--data", default=os.path.expanduser("~/2025/espnet/egs2/cejc/asr1/data"))
ap.add_argument("--train", default="train_gx")
ap.add_argument("--dev", default="dev_g")
ap.add_argument("--nmem", type=int, default=4)
ap.add_argument("--mask", type=float, default=0.7, help="復元器に渡す文字のうち [MASK] にする割合（RetroMAE は 0.5〜0.7）")
ap.add_argument("--unit_len", type=int, default=128)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--lr_new", type=float, default=5e-4, help="記憶トークンと proj（新しく作る重み）の学習率")
ap.add_argument("--nval", type=int, default=4000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer


def norm(t):   # text_ctx.py と同じ
    t = re.sub(r"<(mask|unclear)>", "＊", t)
    t = re.sub(r"\([A-Z?]+ ?", "", t).replace(")", "")
    return t.replace(" ", "")


def texts(d):
    out = []
    for l in open(f"{a.data}/{d}/text"):
        u, *t = l.rstrip("\n").split(" ", 1)
        t = norm(t[0]) if t else ""
        if t: out.append(t)
    return out


tk = AutoTokenizer.from_pretrained(a.model)
CLS, SEP, PAD, MASK = tk.cls_token_id, tk.sep_token_id, tk.pad_token_id, tk.mask_token_id
tr, dv = texts(a.train), texts(a.dev)
rng = random.Random(0); dv = rng.sample(dv, min(a.nval, len(dv)))
ids = lambda s: tk(s, add_special_tokens=False)["input_ids"][-(a.unit_len - 2):]


class Comp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(a.model)
        D = self.enc.config.hidden_size
        self.proj = torch.nn.Linear(D, D)
        self.mem = torch.nn.Parameter(torch.randn(a.nmem, D) * 0.02)


comp = Comp().cuda(); comp.train()
dec = AutoModelForMaskedLM.from_pretrained(a.model).cuda().eval()
for p in dec.parameters(): p.requires_grad_(False)
E = comp.enc.get_input_embeddings(); Ed = dec.get_input_embeddings()


def batch(strs, use_mem=True):
    """文字のリスト → 隠した語の損失（和）・正解数・隠した語の数"""
    dev = "cuda"
    xs = [ids(("自分:" if random.random() < 0.5 else "相手:") + s) for s in strs]
    B, L = len(xs), max(len(x) for x in xs)
    t = torch.full((B, L), PAD, device=dev); m = torch.zeros(B, L, dtype=torch.long, device=dev)
    for i, x in enumerate(xs): t[i, :len(x)] = torch.tensor(x, device=dev); m[i, :len(x)] = 1
    one = lambda v: torch.full((B, 1), v, device=dev)
    # 圧縮：[CLS] 記憶 文字 [SEP]
    e = torch.cat([E(one(CLS)), comp.mem.expand(B, -1, -1).to(E.weight.dtype), E(t), E(one(SEP))], 1)
    me = torch.cat([torch.ones(B, 1 + a.nmem, dtype=torch.long, device=dev), m, torch.ones(B, 1, dtype=torch.long, device=dev)], 1)
    h = comp.enc(inputs_embeds=e, attention_mask=me).last_hidden_state[:, 1:1 + a.nmem]
    v = comp.proj(h)
    if not use_mem: v = torch.zeros_like(v)
    # 復元：[CLS] 圧縮したベクトル 隠した文字 [SEP]
    hide = (torch.rand(B, L, device=dev) < a.mask) & (m == 1)
    ti = torch.where(hide, torch.full_like(t, MASK), t)
    ed = torch.cat([Ed(one(CLS)), v.to(Ed.weight.dtype), Ed(ti), Ed(one(SEP))], 1)
    lg = dec(inputs_embeds=ed, attention_mask=me).logits[:, 1 + a.nmem:1 + a.nmem + L]
    tgt = torch.where(hide, t, torch.full_like(t, -100))
    loss = torch.nn.functional.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tgt.reshape(-1), ignore_index=-100, reduction="sum")
    corr = ((lg.argmax(-1) == t) & hide).sum()
    return loss, int(corr), int(hide.sum())


@torch.no_grad()
def evaluate(use_mem):
    comp.eval(); c = n = 0; s = 0.0
    random.seed(1)
    for k in range(0, len(dv), 128):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, cc, nn = batch(dv[k:k + 128], use_mem)
        s += float(l); c += cc; n += nn
    comp.train(); random.seed(a.seed + int(time.time()))
    return s / max(n, 1), c / max(n, 1)


t0 = time.time()
print(f"train {len(tr)} 区間・dev {len(dv)} 区間．nmem {a.nmem}・mask {a.mask}", flush=True)
for um in (True, False):
    l, acc = evaluate(um); print(f"学習前：圧縮{'あり' if um else 'なし'}  損失 {l:.3f}  隠した語の正解率 {acc:.3f}", flush=True)
new = [comp.mem] + list(comp.proj.parameters())
opt = torch.optim.AdamW([{"params": [p for n_, p in comp.named_parameters() if n_.startswith("enc.")]},
                         {"params": new, "lr": a.lr_new}], lr=a.lr, weight_decay=0.01)
steps = int(len(tr) / a.bs * a.epochs); warm = int(steps * 0.05)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
idx = list(range(len(tr))); step = 0
while step < steps:
    random.shuffle(idx)
    for k in range(0, len(idx) - a.bs + 1, a.bs):
        if step >= steps: break
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, _, n = batch([tr[i] for i in idx[k:k + a.bs]])
        opt.zero_grad(set_to_none=True); (l / max(n, 1)).backward()
        torch.nn.utils.clip_grad_norm_(comp.parameters(), 1.0); opt.step(); sch.step(); step += 1
        if step % 500 == 0 or step == steps:
            print(f"更新 {step}/{steps}  損失 {float(l) / max(n, 1):.3f}  {time.time() - t0:.0f} 秒  GPU メモリ最大 {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
for um in (True, False):
    l, acc = evaluate(um); print(f"学習後：圧縮{'あり' if um else 'なし'}  損失 {l:.3f}  隠した語の正解率 {acc:.3f}", flush=True)
torch.save({k: v.cpu() for k, v in comp.state_dict().items()}, f"{a.out}/comp.pt")
print(f"完了 {time.time() - t0:.0f} 秒．{a.out}/comp.pt", flush=True)
