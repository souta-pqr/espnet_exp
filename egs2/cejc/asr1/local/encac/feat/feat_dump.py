"""提案手法の学習（train_ac.py．CLIP=1・MAXSEC=12・CTCW>0）が読む範囲の fbank を先に作る（2026-12-04．GPGPU の新習志野で学習するため）．
GPGPU には生のコーパスを送らない（ユーザ 12/4）→ 特徴量と文字の番号だけを送る．番号と文字の対応表（token_list）は送らない．

区間ごとに，読み出しうる最も広い範囲 [r0, r1] の波形から DefaultFrontend（n_fft 512・hop 132・80 次元）で log-mel を作る．
  r0 = max(区間の頭, 区間末 − 12 秒)，r1 = min(区間末 + min(2 秒, 次の区間の頭までの間), 録音の長さ)（サンプル）
学習のときは読み出し位置 s1 と s0 = max(区間の頭, s1 − 12 秒) から，(s0 − r0) / 132 のフレームから 1 + (s1 − s0) // 132 フレームを切り出す．
  python feat_dump.py <data 名> <出力の頭> [--first N]   # dev_g は train_ac.py と同じ 4000 区間だけ（--nval）
出力：<頭>.f16（float16 の (フレーム, 80) を並べたもの）と <頭>.npz（区間ごとの位置・長さ・r0・区間の頭と末・間・タグ・文字の番号）
"""
import argparse, os, sys, time, wave
import numpy as np, torch, yaml
sys.path.insert(0, os.path.expanduser("~/2026/work/encac_pool"))
import train_et_data as T                      # load（norm を含む）・CLIP の間の計算を同じものにする
from espnet2.asr.frontend.default import DefaultFrontend

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out")
ap.add_argument("--nval", type=int, default=0, help="train_ac.py の検証と同じく，並べ替えて先頭の N 区間だけ")
a = ap.parse_args()
torch.set_num_threads(2)
SR, HOP, MAXS, POST = 16000, 132, 12 * 16000, 2.0
GTCONF = f"{T.ASR1}/exp/asr_20261030-turntaking-xfmr-pool_attn-frame2-blk42xh2-gts31-same_n5_p30/config.yaml"
cfg = yaml.safe_load(open(GTCONF))
TOK = {t: i for i, t in enumerate(cfg["token_list"])}
fe = DefaultFrontend(**cfg["frontend_conf"]).eval()
CLS = {"<incomplete>": 0, "<complete>": 1, "<backchannel>": 2}

items = T.load(a.data)
if a.nval:
    items = [items[i] for i in np.random.default_rng(0).permutation(len(items))[:a.nval]]
T.CLIP = True
gap = T.DS(items, False).gap                    # 区間末から同じ録音の次の区間の頭まで（秒）
n = len(items)
r0 = np.zeros(n, np.int64); r1 = np.zeros(n, np.int64); row = np.zeros(n, np.int64); nf = np.zeros(n, np.int64)
ids, ido = [], np.zeros(n + 1, np.int64)
order = sorted(range(n), key=lambda i: (items[i][0], items[i][1]))   # 録音ごとにまとめて読む
f = open(a.out + ".f16", "wb"); cur = 0; t0 = time.time(); last = None; w = None
for c, i in enumerate(order):
    path, b, e, txt, tag = items[i]
    if path != last:
        if w is not None:
            w.close()
        w = wave.open(path); W = w.getnframes(); last = path
    bs = int(round(b * SR)); es = int(round(e * SR))
    r0[i] = max(bs, es - MAXS)
    r1[i] = min(int(round((e + min(POST, gap[i])) * SR)), W)
    w.setpos(r0[i])
    x = np.frombuffer(w.readframes(max(r1[i] - r0[i], 400)), dtype=np.int16).astype(np.float32) / 32768
    with torch.no_grad():
        y, yl = fe(torch.from_numpy(x.copy())[None], torch.tensor([len(x)]))
    y = y[0, :yl[0]].numpy().astype(np.float16)
    y.tofile(f); row[i] = cur; nf[i] = len(y); cur += len(y)
    if c % 5000 == 0:
        print(f"{time.strftime('%T')} {c}/{n}  {cur} フレーム  {time.time() - t0:.0f} 秒", flush=True)
f.close()
for i in range(n):
    ids.append(np.array([TOK.get(ch, 1) for ch in items[i][3]], np.int32)); ido[i + 1] = ido[i] + len(ids[-1])
np.savez(a.out + ".npz", row=row, nf=nf, r0=r0, r1=r1, b=np.array([it[1] for it in items]), e=np.array([it[2] for it in items]),
         gap=gap, tag=np.array([CLS[it[4]] for it in items], np.int8), ids=np.concatenate(ids), ido=ido)
print(f"完了 {n} 区間  {cur} フレーム（{cur * 160 / 2**30:.1f} GB）  {time.time() - t0:.0f} 秒", flush=True)
