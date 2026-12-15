#!/usr/bin/env python
"""2026-12-14：split_uo3.py と同じ予測で，一般的な指標（クラスごとの precision・recall・F1，macro F1，正解率，混同行列）を出す．
ユーザ「少しわかりにくい指標．もっと一般的なものに」．クラス 0 継続・1 完了・2 相槌．
  python split_f1.py （silver13 の ~/2026/work/text_ctx で．epd 環境）
"""
import io, contextlib, runpy, os
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "split_uo3.py"))
gold, ALL, T = g["gold"], g["ALL"], g["T"]
C = ["継続", "完了", "相槌"]


def rep(name, pred):
    y = np.array([gold[u] for u in ALL]); p = np.array([pred[u] for u in ALL])
    M = np.array([[np.sum((y == i) & (p == j)) for j in range(3)] for i in range(3)])
    P = M.diagonal() / np.maximum(M.sum(0), 1); R = M.diagonal() / M.sum(1); F = 2 * P * R / np.maximum(P + R, 1e-9)
    print(f"{name:14s} 正解率 {np.mean(y == p) * 100:5.1f}  macroF1 {F.mean() * 100:5.1f}  "
          + "  ".join(f"{C[i]} P {P[i] * 100:5.1f} R {R[i] * 100:5.1f} F1 {F[i] * 100:5.1f}" for i in range(3))
          + "  混同（行＝正解）" + str(M.tolist()))


print("正解の数 " + "  ".join(f"{C[i]} {sum(v == i for v in gold.values())}" for i in range(3)))
for n in ["r0", "r2", "r16", "r0asr", "r2asr"]:
    d = np.load(T + f"/{n}/pred_eval.npz")
    rep(n, dict(zip(d["utt"], d["p"].argmax(1).tolist())))
rep("音声の提案手法", g["pred"])
