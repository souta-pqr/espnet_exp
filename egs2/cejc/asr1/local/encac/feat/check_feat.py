"""feat_data.FeatDS（前もって作った fbank を切る）と train_et_data.DS（波形を切って frontend）が同じ入力・同じ出力になるかを確かめる（2026-12-04）．
検証の 4000 区間（読み出し位置は固定）の先頭 N 区間で，fbank の差と，提案手法（espmk1gsclip の best.pt）の 3 クラスの確率の差を見る．CPU で動かす．
  ENC=espnet:<pth> python check_feat.py <val4000 の頭> <best.pt> [N]
"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/2026/work/encac_pool"))
import train_et_data as T
import enc_plug as P
from feat_data import FeatDS

torch.set_num_threads(4)
head, best = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 200
T.CLIP = True; T.MAXSEC = 12.0; T.CTCW = 1.0; T.FEAT = lambda w: w
va = T.load("dev_g")
va = [va[i] for i in np.random.default_rng(0).permutation(len(va))[:4000]]
dw = T.DS(va, True); df = FeatDS(head, True)
m = P.ESP(); m.load_state_dict(torch.load(best, map_location="cpu")); m.eval()
fe_forward = m.frontend.forward
dmax, dmid, dp, agree, nlen, segok = [], [], [], 0, 0, 0
for i in range(N):
    w, txt, tag, _, seg = dw[i]
    x, ids, tag2, _, seg2 = df[i]
    assert tag == tag2 and len(txt) == len(ids)
    segok += (seg == seg2)
    with torch.no_grad():
        f, fl = m.frontend(w[None], torch.tensor([len(w)]))
        f = f[0, :fl[0]]
        nlen += (len(f) == len(x))
        L = min(len(f), len(x))
        d = (f[:L] - x[:L]).abs()
        dmax.append(d.max().item()); dmid.append(d[3:L - 3].max().item() if L > 8 else 0.0)
        pw = m([w]).softmax(-1)[0]
        m.frontend.forward = lambda a, b: (a, b)
        pf = m([x]).softmax(-1)[0]
        m.frontend.forward = fe_forward
    dp.append((pw - pf).abs().max().item()); agree += int(pw.argmax() == pf.argmax())
print(f"{N} 区間：フレーム数の一致 {nlen}/{N}，区間の長さ（CTC）の一致 {segok}/{N}")
print(f"fbank の差：最大 {max(dmax):.4f}（中央値 {np.median(dmax):.4f}），端の 3 フレームを除くと最大 {max(dmid):.4f}")
print(f"3 クラスの確率の差：最大 {max(dp):.4f}，平均 {np.mean(dp):.4f}，予測の一致 {agree}/{N}")
