#!/usr/bin/env python
"""正解の書き起こしから発話区間末のラベル（継続・完了・相槌）を当てるテキストモデル（2026-12-11．ユーザ「text エンコーダで正解の書き起こしで
どのくらいできるか（実時間の実装は度外視した上限）．過去の情報を伸ばしてどの程度変わるか．過去の文脈は Transformer のようにずっと見るのではなく，
圧縮して入れたい（過去の粒度を変える）」）．

入力（判定する時点＝判定対象の区間の終わりで分かっている文字だけ．同じ会話の両方の話し手）：
  - 判定対象の区間の文字（「自分:…」）
  - 過去の区間：判定対象の区間の終わりまでに終わった区間を，終わった順に新しい方から
      raw K 個 ：そのまま文字（トークン）で入れる（「自分:…」「相手:…」）
      cmp M 個 ：raw より古い M 個を，G 個ずつまとめて 1 つのベクトルに圧縮して入れる（同じエンコーダで別に符号化し，先頭の位置の出力を
                 線形層に通したもの）．入力の頭に置く
  時刻・間の長さ・次に誰が話すかは入れない（文字の情報だけの上限）．
モデル：llm-jp-modernbert-base（22 層・768 次元・最大 8,192 トークン）＋先頭の位置の出力に線形層（3 クラス）．全体を学習する．
学習：train_gx（書き起こしの区間．gemma のラベル）を 1 エポック．dev_g の 4,000 区間で 2,000 更新ごとに検証し，損失が最小の重みで dev_g・eval_g を予測．
評価：完了と継続の区間で，P(完了) ≥ 0.5 で完了とした balanced accuracy と，P(完了) の AUC（paper_metrics.py の 2 値と同じ数え方．相槌の区間は除く）．
  python text_ctx.py <出力ディレクトリ> --raw K --cmp M --group G
"""
import argparse, bisect, json, math, os, random, re, time
from collections import defaultdict
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--raw", type=int, default=0, help="文字のまま入れる過去の区間の数")
ap.add_argument("--cmp", type=int, default=0, help="圧縮して入れる過去の区間の数（raw より古いもの）")
ap.add_argument("--group", type=int, default=1, help="圧縮するとき，何区間を 1 つのベクトルにするか")
ap.add_argument("--model", default="llm-jp/llm-jp-modernbert-base")
ap.add_argument("--data", default=os.path.expanduser("~/2025/espnet/egs2/cejc/asr1/data"))
ap.add_argument("--train", default="train_gx")
ap.add_argument("--dev", default="dev_g")
ap.add_argument("--eval", default="eval_g")
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--gate", type=int, default=0, help="1：圧縮したベクトルに 0 から学ぶゲートを掛ける")
ap.add_argument("--acc", type=int, default=1, help="1 回の更新を何回に分けて計算するか（bs は分けた合計）")
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--max_len", type=int, default=1024)
ap.add_argument("--tgt_len", type=int, default=128)
ap.add_argument("--unit_len", type=int, default=128, help="圧縮する 1 まとまりのトークン数の上限（新しい方を残す）")
ap.add_argument("--nval", type=int, default=4000)
ap.add_argument("--val_every", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--only", default="", choices=["", "self", "other"], help="12/14：過去の区間を，現発話と同じ話者（self）か別の話者（other）の区間だけにする．新しい方から raw+cmp 個")
ap.add_argument("--nospk", type=int, default=0, help="12/14：1 なら「自分:」「相手:」の印を付けない（話者の区別の効果を測る）")
ap.add_argument("--max_eval", type=int, default=0, help="試し用：dev・eval の区間数の上限")
ap.add_argument("--pool", default="cls", choices=["cls", "mean", "mem"],
                help="12/13：圧縮のまとまりから何を取り出すか．cls＝先頭の位置の出力（今まで）．mean＝全トークンの出力の平均（Sentence-BERT・DeCLUTR）．"
                     "mem＝学習する記憶トークンを nmem 個入れ，その位置の出力を nmem 個のベクトルにする（gist tokens・ICAE）")
ap.add_argument("--nmem", type=int, default=4, help="--pool mem のとき，1 まとまりから出すベクトルの数")
ap.add_argument("--ctx_layers", type=int, default=0,
                help="12/13：圧縮したベクトルの並びに，この層数の Transformer をかけてから入れる（発話ごとのベクトルを会話の流れで見直す．DialogBERT・HDR-BERT）")
ap.add_argument("--init", default="", help="12/13：text_ctx_pre.py で復元の事前学習をした圧縮器（enc・mem・proj）から始める")
ap.add_argument("--eval_text", default="", help="12/12：eval の文字（判定対象・過去とも）をこのファイル（音声認識の結果）に置き換える．学習・検証は正解の書き起こしのまま")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
from transformers import AutoModel, AutoTokenizer


def norm(t):   # train_et_data.norm と同じ（記号を外し，空白を除く）
    t = re.sub(r"<(mask|unclear)>", "＊", t)
    t = re.sub(r"\([A-Z?]+ ?", "", t).replace(")", "")
    return t.replace(" ", "")


def build(d):
    """各区間 → (utt, ラベル, 判定対象の文字, 過去の区間の [(話し手, 文字)]（古い順）)"""
    P = f"{a.data}/{d}"
    tag = dict(l.split() for l in open(f"{P}/tag"))
    txt = {}
    for l in open(a.eval_text if d == a.eval and a.eval_text else f"{P}/text"):
        u, *t = l.rstrip("\n").split(" ", 1); txt[u] = norm(t[0]) if t else ""
    ses = defaultdict(list)
    for l in open(f"{P}/segments"):
        u, r, b, e = l.split(); ses[re.sub(r"_IC\d+$", "", r)].append((float(e), float(b), u, r))
    rows, H = [], a.raw + a.cmp
    for k, L in ses.items():
        L.sort(); ends = [x[0] for x in L]
        for i, (e, b, u, r) in enumerate(L):
            if u not in tag: continue
            j = bisect.bisect_right(ends, e)          # 終わりが e 以下の区間（自分を含む）
            if a.only:                                # 片方の話者の区間だけを，新しい方から H 個
                past = []
                for x in reversed(L[:j]):
                    if len(past) >= H: break
                    if x[2] != u and (x[3] == r) == (a.only == "self"): past.insert(0, x)
            else:
                past = [x for x in L[max(0, j - H - 1):j] if x[2] != u][-H:] if H else []
            rows.append((u, int(tag[u]), txt[u], [("自分" if x[3] == r else "相手", txt[x[2]]) for x in past]))
    return rows


tk = AutoTokenizer.from_pretrained(a.model)
CLS, SEP, PAD = tk.cls_token_id, tk.sep_token_id, tk.pad_token_id
_cache = {}
def ids(s):
    if s not in _cache: _cache[s] = tk(s, add_special_tokens=False)["input_ids"]
    return _cache[s]


def encode(row):
    """1 区間 → (文字のトークン列, 圧縮するまとまりのトークン列のリスト)"""
    u, y, cur, past = row
    lab = (lambda w, t: t) if a.nospk else (lambda w, t: f"{w}:{t}")
    tgt = ids(lab("自分", cur))[-a.tgt_len:]
    rawp, cmpp = past[len(past) - a.raw:] if a.raw else [], past[:max(0, len(past) - a.raw)]
    budget = a.max_len - len(tgt) - 3 - math.ceil(len(cmpp) / a.group)
    ctx = []
    for w, t in reversed(rawp):                      # 新しい方から入るだけ
        x = ids(lab(w, t)) + [SEP]
        if len(ctx) + len(x) > budget: break
        ctx = x + ctx
    units = []
    for s in range(len(cmpp), 0, -a.group):          # 新しい方からまとめる（いちばん古いまとまりが端数）
        grp = cmpp[max(0, s - a.group):s]
        units.insert(0, [CLS] + sum((ids(lab(w, t)) + [SEP] for w, t in grp), [])[-(a.unit_len - 1):])
    return ctx + tgt + [SEP], units, y


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(a.model)
        D = self.enc.config.hidden_size
        self.proj = torch.nn.Linear(D, D)
        self.head = torch.nn.Linear(D, 3)
        # 12/12 --gate：圧縮したベクトルに tanh(g)（g は 0 から学ぶ）を掛ける．1 区間ずつ圧縮すると学習の始めの損失が大きく（0.96．文字だけは 0.34），
        #   1 エポックで文字だけの版に届かなかったため．始めは圧縮なしと同じ入力になり，役に立つ分だけ足す（Flamingo のゲートと同じ考え）
        self.gate = torch.nn.Parameter(torch.zeros(1)) if a.gate else None
        if a.pool == "mem": self.mem = torch.nn.Parameter(torch.randn(a.nmem, D) * 0.02)
        if a.ctx_layers:
            self.cpos = torch.nn.Parameter(torch.zeros(256, D))
            self.cenc = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(D, 12, 4 * D, 0.1, batch_first=True, norm_first=True), a.ctx_layers)

    def first(self, emb, mask):
        return self.enc(inputs_embeds=emb, attention_mask=mask).last_hidden_state[:, 0]

    def forward(self, batch):
        E = self.enc.get_input_embeddings(); dev = self.head.weight.device
        seqs, units = [b[0] for b in batch], [b[1] for b in batch]
        cv = [[] for _ in batch]
        flat = [(i, x) for i, us in enumerate(units) for x in us]
        if flat:                                       # 圧縮：まとまりごとに符号化して先頭の位置の出力
            L = max(len(x) for _, x in flat)
            t = torch.full((len(flat), L), PAD, device=dev); m = torch.zeros_like(t)
            for k, (_, x) in enumerate(flat): t[k, :len(x)] = torch.tensor(x, device=dev); m[k, :len(x)] = 1
            e = E(t)
            if a.pool == "mem":                        # [CLS] の後に記憶トークンを入れる（双方向なので位置は頭でよい）
                e = torch.cat([e[:, :1], self.mem.to(e.dtype).expand(len(flat), -1, -1), e[:, 1:]], 1)
                m = torch.cat([m[:, :1], torch.ones(len(flat), a.nmem, dtype=m.dtype, device=dev), m[:, 1:]], 1)
            h = self.enc(inputs_embeds=e, attention_mask=m).last_hidden_state
            if a.pool == "cls": v = h[:, :1]
            elif a.pool == "mean": v = ((h * m[..., None]).sum(1) / m.sum(1, keepdim=True))[:, None]
            else: v = h[:, 1:1 + a.nmem]
            v = self.proj(v)                           # (まとまりの数, 1 または nmem, D)
            for k, (i, _) in enumerate(flat): cv[i].extend(v[k])
            if a.ctx_layers:                           # 会話ごとに，圧縮したベクトルの並びを Transformer で見直す
                n = max(len(c) for c in cv)
                x = torch.zeros(len(cv), n, v.shape[-1], device=dev, dtype=v.dtype); pm = torch.ones(len(cv), n, dtype=torch.bool, device=dev)
                for i, c in enumerate(cv):
                    if c: x[i, :len(c)] = torch.stack(c); pm[i, :len(c)] = False
                pm[:, 0] = False                       # 全部が埋め草の行で注意が NaN にならないように
                x = self.cenc(x + self.cpos[:n].to(x.dtype), src_key_padding_mask=pm)
                cv = [list(x[i, :len(c)]) for i, c in enumerate(cv)]
            if self.gate is not None: cv = [[torch.tanh(self.gate) * u for u in c] for c in cv]
        L = max(1 + len(c) + len(s) for c, s in zip(cv, seqs))
        D = self.head.in_features
        emb = torch.zeros(len(batch), L, D, device=dev); mask = torch.zeros(len(batch), L, dtype=torch.long, device=dev)
        for i, (c, s) in enumerate(zip(cv, seqs)):
            parts = [E(torch.tensor([CLS], device=dev))]
            if c: parts.append(torch.stack(c).to(parts[0].dtype))
            parts.append(E(torch.tensor(s, device=dev)))
            x = torch.cat(parts); emb[i, :len(x)] = x; mask[i, :len(x)] = 1
        return self.head(self.first(emb, mask))


def metrics(p, y):
    m = y != 2; s, t = p[m, 1], (y[m] == 1).astype(int)
    pr = s >= 0.5
    ba = ((pr & (t == 1)).sum() / max(t.sum(), 1) + (~pr & (t == 0)).sum() / max((1 - t).sum(), 1)) / 2
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True); sm = np.zeros(len(cnt)); np.add.at(sm, inv, r); r = (sm / cnt)[inv]
    n1 = t.sum(); n0 = len(t) - n1
    auc = (r[t == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
    acc3 = (p.argmax(1) == y).mean()
    return {"balanced_accuracy": float(ba), "auc": float(auc), "acc3": float(acc3), "n_bin": int(m.sum()), "n": int(len(y))}


@torch.no_grad()
def predict(model, rows, bs=None):
    bs = bs or max(1, 64 // a.acc)
    model.eval(); P = []
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][3]))
    enc = [None] * len(rows)
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]; b = [encode(rows[i]) for i in idx]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(b).float().softmax(-1).cpu().numpy()
        for i, o in zip(idx, out): enc[i] = o
    model.train()
    return np.stack(enc), np.array([r[1] for r in rows])


t0 = time.time()
tr, dv, ev = build(a.train), build(a.dev), build(a.eval)
if a.max_eval: dv, ev = dv[:a.max_eval], ev[:a.max_eval]
rng = random.Random(0); val = rng.sample(dv, min(a.nval, len(dv)))
cnt = np.bincount([r[1] for r in tr], minlength=3); W = torch.tensor(cnt[1] / cnt, dtype=torch.float32).cuda()
print(f"train {len(tr)}・dev {len(dv)}・eval {len(ev)}．クラスの数 {cnt.tolist()}・重み {W.tolist()}．raw {a.raw}・cmp {a.cmp}・group {a.group}・pool {a.pool}・nmem {a.nmem}・ctx_layers {a.ctx_layers}・seed {a.seed}・nospk {a.nospk}・only {a.only}", flush=True)
ex = encode(tr[len(tr) // 2]); print("入力の例（文字の部分）:", tk.decode(ex[0])[-200:], "／圧縮のまとまり", len(ex[1]), flush=True)
model = Model().cuda(); model.train()
if a.init:
    r = model.load_state_dict(torch.load(a.init, map_location="cuda"), strict=False)
    print(f"{a.init} から始める．読まなかった重み {r.missing_keys}・余った重み {r.unexpected_keys}", flush=True)
gp = [model.gate] if model.gate is not None else []   # ゲートは 1 つの数なので学習率を大きく（1e-3）・減衰なし
opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if p is not model.gate]}]
                        + ([{"params": gp, "lr": 1e-3, "weight_decay": 0.0}] if gp else []), lr=a.lr, weight_decay=0.01)
steps = int(len(tr) / a.bs * a.epochs); warm = int(steps * 0.05)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
best, best_sd, step, log = 1e9, None, 0, []
idx = list(range(len(tr)))
while step < steps:
    random.shuffle(idx)
    for k in range(0, len(idx) - a.bs + 1, a.bs):
        if step >= steps: break
        b = [encode(tr[i]) for i in idx[k:k + a.bs]]
        y = torch.tensor([x[2] for x in b]).cuda(); den = W[y].sum()
        opt.zero_grad(set_to_none=True); m = a.bs // a.acc; loss = 0.0
        for j in range(0, a.bs, m):   # 12/11：圧縮のまとまりが多いと GPU に乗らないので，a.acc 回に分けて勾配をためる（重みつきの平均は分けない場合と同じ）
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l = torch.nn.functional.cross_entropy(model(b[j:j + m]).float(), y[j:j + m], weight=W, reduction="sum") / den
            l.backward(); loss += l.detach()
        # ゲートの勾配は 30 個×768 次元の和で 100 前後になり，まとめて切ると他の勾配が数百分の 1 になるので，ゲートは切る対象から外す
        torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1.0); opt.step(); sch.step(); step += 1
        if step % 200 == 0:
            print(f"更新 {step}/{steps}  損失 {loss.item():.4f}  {time.time() - t0:.0f} 秒  GPU メモリ最大 {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if step % a.val_every == 0 or step == steps:
            p, yv = predict(model, val)
            vl = float(torch.nn.functional.cross_entropy(torch.log(torch.tensor(p) + 1e-9), torch.tensor(yv), weight=W.cpu()))
            mt = metrics(p, yv); log.append({"step": step, "val_loss": vl, **mt})
            mark = ""
            if vl < best:
                best, mark = vl, "  ← 最良"; best_sd = {k_: v.detach().to("cpu", copy=True) for k_, v in model.state_dict().items()}
            print(f"[更新 {step}] 検証の損失 {vl:.4f}  BA {mt['balanced_accuracy']:.3f}  AUC {mt['auc']:.3f}{mark}" + (f"  ゲート tanh(g) {torch.tanh(model.gate).item():.3f}" if model.gate is not None else ""), flush=True)
model.load_state_dict(best_sd)
res = {"args": vars(a), "log": log}
for nm, rows in (("dev", dv), ("eval", ev)):
    p, y = predict(model, rows)
    res[nm] = metrics(p, y)
    np.savez(f"{a.out}/pred_{nm}.npz", utt=np.array([r[0] for r in rows]), p=p, y=y)
    print(f"{nm}：balanced accuracy {res[nm]['balanced_accuracy']:.3f}  AUC {res[nm]['auc']:.3f}  3 クラスの正解率 {res[nm]['acc3']:.3f}（2 値 {res[nm]['n_bin']} 区間）", flush=True)
json.dump(res, open(f"{a.out}/result.json", "w"), ensure_ascii=False, indent=1)
print(f"完了 {time.time() - t0:.0f} 秒", flush=True)
