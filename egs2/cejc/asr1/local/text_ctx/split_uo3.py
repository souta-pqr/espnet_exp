#!/usr/bin/env python
"""2026-12-14：split_uo.py の 3 クラス版．完了・継続・相槌のすべての区間で，正解したか（argmax が正解のクラスと同じか）の割合を出す．
区間の分け方：完了・継続の区間は gemma に発話の文字だけを見せた答え（split_uo.py と同じ）で 3 つ，相槌の区間は別にまとめる．
音声の提案手法：区間末の後の最初の無音の中の最初のスコアで argmax(P(継続)=1−P(完了)−P(相槌), P(完了), P(相槌))．判定なしは継続．
  python split_uo3.py   （silver13 の ~/2026/work/text_ctx で．epd 環境）
"""
import io, contextlib, runpy, os
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "split_uo.py"))
T, A, RT, pm, gold, grp = g["T"], g["A"], g["RT"], g["pm"], g["gold"], g["grp"]
ALL = list(gold)
gr = {u: ("相槌" if y == 2 else grp[u]) for u, y in gold.items()}
G = ["全体", "一致", "決められない", "不一致", "相槌"]
mem = {k: [u for u in ALL if k == "全体" or gr[u] == k] for k in G}
print("区間の数 " + "  ".join(f"{k} {len(mem[k])}" for k in G))


def row(name, pred):
    print(f"{name:14s} " + "  ".join(f"{np.mean([pred[u] == gold[u] for u in mem[k]]) * 100:5.1f}" for k in G))


print("条件          " + "  ".join(G) + "（正解率 %）")
for n in ["r0", "r2", "r16", "r0asr", "r2asr"]:
    d = np.load(f"{T}/{n}/pred_eval.npz")
    row(n, dict(zip(d["utt"], d["p"].argmax(1).tolist())))
E = pm.load(f"{A}/data/eval_g", f"{RT}/dump_eval_g_espmk1gsclip")
uid = {}
for l in open(f"{A}/data/eval_g/segments"):
    u, rec, b, e = l.split(); uid[(rec, float(b), float(e))] = u
pred, nj = {}, 0
for rec, (sil, st, ss, sb, sg) in E.items():
    for j, (b, e, lab) in enumerate(sg):
        if lab < 0: continue
        lim = sg[j + 1][0] if j + 1 < len(sg) else np.inf
        v = pm.first_score(sil, st, ss, sb, e, lim)
        u = uid[(rec, b, e)]
        if v is None: pred[u] = 0; nj += 1
        else: pred[u] = int(np.argmax([1 - v[0] - v[1], v[0], v[1]]))
print(f"音声：判定なし {nj}・スコアのない区間 {sum(u not in pred for u in ALL)}")
for u in ALL: pred.setdefault(u, 0)
row("音声の提案手法", pred)
