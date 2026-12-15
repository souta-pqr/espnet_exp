#!/usr/bin/env python
"""ModernBERT を話し言葉の書き起こしに慣らす事前学習（隠した語を当てる学習を続ける．2026-12-14）．
理由：復元の事前学習をした重みから始めた r32pre（89.4%）が，元の ModernBERT から始めた r32（88.9%）を上回った．元の ModernBERT は
  CEJC の区間で隠した語の正解率が 15.7% しかなく，話し言葉に慣れていない．上回った理由が「圧縮の学習」でなく「話し言葉に慣れたこと」なら，
  ふつうの隠した語の学習（領域に合わせた事前学習の続き．Gururangan+ 2020 "Don't Stop Pretraining"）でも同じだけ伸び，
  CEJC より多い話し言葉（CSJ の書き起こし．国語研の同じ書き方）を足せばさらに伸びるはず．
入力の形：text_ctx.py と同じく，同じ会話の続いた区間を「自分:…」「相手:…」（最後の区間の話し手が自分）と [SEP] で区切って並べる．
  会話ごとに区間を終わりの順に並べ，max_len トークンに収まるだけ詰めて 1 本にする（重ならない）．
学習：ModernBERT と同じく 30% を隠す（8 割 [MASK]・1 割 別の語・1 割 そのまま）．
確かめ：dev_g から作った並び 2,000 本で，15% を隠したときの正解率（学習前・後）．
保存：text_ctx.py の --init で読める名前（enc.…）で enc.pt．
  python text_ctx_dapt.py <出力> --src train_gx:1,csj_train:1 --epochs 2
"""
import argparse, os, random, re, time
from collections import defaultdict
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--model", default="llm-jp/llm-jp-modernbert-base")
ap.add_argument("--data", default="/autofs/diamond5/share/users/kobori/text_ctx_s12/data")
ap.add_argument("--src", default="train_gx:1", help="データ:繰り返し回数 をカンマ区切り")
ap.add_argument("--dev", default="dev_g")
ap.add_argument("--max_len", type=int, default=256)
ap.add_argument("--mask", type=float, default=0.3)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--nval", type=int, default=2000)
ap.add_argument("--max_steps", type=int, default=0, help="試し用")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
from transformers import AutoModelForMaskedLM, AutoTokenizer


def norm(t):   # text_ctx.py と同じ
    t = re.sub(r"<(mask|unclear)>", "＊", t)
    t = re.sub(r"\([A-Z?]+ ?", "", t).replace(")", "")
    return t.replace(" ", "")


tk = AutoTokenizer.from_pretrained(a.model)
CLS, SEP, PAD, MASK = tk.cls_token_id, tk.sep_token_id, tk.pad_token_id, tk.mask_token_id


def chunks(d):
    """会話ごとに区間を終わりの順に並べ，max_len に収まるだけ詰めた並び（トークン列）のリスト"""
    txt = {}
    for l in open(f"{a.data}/{d}/text"):
        u, *t = l.rstrip("\n").split(" ", 1); t = norm(t[0]) if t else ""
        if t: txt[u] = t
    ses = defaultdict(list)
    for l in open(f"{a.data}/{d}/segments"):
        u, r, b, e = l.split()
        if u not in txt: continue
        spk = r if re.search(r"_IC\d+$", r) else r + "_" + u.split("_")[2]   # CEJC は録音（IC）ごと，CSJ は区間の名前の L・R
        ses[re.sub(r"_IC\d+$", "", r)].append((float(e), float(b), u, spk))
    us = list(txt)   # text_ctx.py と同じく「印:文字」をまとめてトークンにする
    tok = {w: dict(zip(us, tk([w + ":" + txt[u] for u in us], add_special_tokens=False)["input_ids"])) for w in ("自分", "相手")}
    out = []
    for L in ses.values():
        L.sort(); cur, n = [], 0
        for x in L:
            k = max(len(tok["自分"][x[2]]), len(tok["相手"][x[2]])) + 1
            if cur and n + k > a.max_len - 1: out.append(cur); cur, n = [], 0
            cur.append(x); n += k
        if cur: out.append(cur)
    res = []
    for c in out:
        me = c[-1][3]
        s = sum((tok["自分" if y[3] == me else "相手"][y[2]] + [SEP] for y in c), [])
        res.append([CLS] + s[-(a.max_len - 1):])
    return res


t0 = time.time()
tr = []
for s in a.src.split(","):
    d, k = s.split(":"); c = chunks(d); tr += c * int(k)
    print(f"{d}：{len(c)} 本（{sum(map(len, c))} トークン）× {k}", flush=True)
dv = chunks(a.dev); dv = random.Random(0).sample(dv, min(a.nval, len(dv)))
print(f"学習 {len(tr)} 本・確かめ {len(dv)} 本．並びを作るのに {time.time() - t0:.0f} 秒", flush=True)

model = AutoModelForMaskedLM.from_pretrained(a.model).cuda(); model.train()
V = model.config.vocab_size
SPECIAL = torch.tensor(sorted(set(tk.all_special_ids)), device="cuda")


def batch(xs, rate, gen=None):
    B, L = len(xs), max(len(x) for x in xs)
    t = torch.full((B, L), PAD, device="cuda"); m = torch.zeros(B, L, dtype=torch.long, device="cuda")
    for i, x in enumerate(xs): t[i, :len(x)] = torch.tensor(x, device="cuda"); m[i, :len(x)] = 1
    r = torch.rand(B, L, device="cuda", generator=gen)
    hide = (r < rate) & (m == 1) & ~torch.isin(t, SPECIAL)
    r2 = torch.rand(B, L, device="cuda", generator=gen)
    inp = torch.where(hide & (r2 < 0.8), torch.full_like(t, MASK), t)
    inp = torch.where(hide & (r2 >= 0.8) & (r2 < 0.9), torch.randint(0, V, (B, L), device="cuda", generator=gen), inp)
    with torch.autocast("cuda", dtype=torch.bfloat16):   # 語彙 10 万の出力は隠した位置だけで計算する（全位置だと 6 GB）
        h = model.model(input_ids=inp, attention_mask=m).last_hidden_state[hide]
        lg = model.decoder(model.head(h))
    tgt = t[hide]
    loss = torch.nn.functional.cross_entropy(lg.float(), tgt, reduction="sum")
    return loss, int((lg.argmax(-1) == tgt).sum()), int(hide.sum())


@torch.no_grad()
def evaluate():
    model.eval(); g = torch.Generator(device="cuda"); g.manual_seed(1); s = 0.0; c = n = 0
    for k in range(0, len(dv), 64):
        l, cc, nn = batch(dv[k:k + 64], 0.15, g); s += float(l); c += cc; n += nn
    model.train()
    return s / max(n, 1), c / max(n, 1)


l, acc = evaluate(); print(f"学習前：確かめの損失 {l:.3f}  隠した語の正解率 {acc:.3f}", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
steps = int(len(tr) / a.bs * a.epochs)
if a.max_steps: steps = min(steps, a.max_steps)
warm = int(steps * 0.05)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
idx = list(range(len(tr))); step = 0
while step < steps:
    random.shuffle(idx)
    for k in range(0, len(idx) - a.bs + 1, a.bs):
        if step >= steps: break
        l, _, n = batch([tr[i] for i in idx[k:k + a.bs]], a.mask)
        opt.zero_grad(set_to_none=True); (l / max(n, 1)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); step += 1
        if step % 500 == 0 or step == steps:
            print(f"更新 {step}/{steps}  損失 {float(l) / max(n, 1):.3f}  {time.time() - t0:.0f} 秒  GPU メモリ最大 {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if step % 5000 == 0 or step == steps:
            l2, acc = evaluate(); print(f"[更新 {step}] 確かめの損失 {l2:.3f}  隠した語の正解率 {acc:.3f}", flush=True)
torch.save({"enc." + k: v.cpu() for k, v in model.model.state_dict().items()}, f"{a.out}/enc.pt")
print(f"完了 {time.time() - t0:.0f} 秒．{a.out}/enc.pt", flush=True)
