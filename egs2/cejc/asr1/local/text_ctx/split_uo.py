#!/usr/bin/env python
"""2026-12-12：CEJC の評価データの完了・継続の区間を，gemma-4-31B-it に発話の文字だけを見せた答え（cj_uo）で分け，
文字の上限のモデル（text_ctx の各条件）と音声の提案手法（espmk1gsclip）の balanced accuracy・AUC を部分ごとに出す．
  一致：発話だけの答え（はい＝完了・いいえ＝継続）が正解と同じ
  決められない：発話だけでは決められないと答えた
  不一致：発話だけの答えが正解と違う
文字のモデルは P(完了) ≥ 0.5．音声は paper_metrics.py と同じ数え方（判定なしは継続と予測したとみなす．AUC は判定ありのみ）．
  python split_uo.py   （silver13 の ~/2026/work/text_ctx で．epd 環境）
"""
import json, os, sys
import numpy as np

R = "/autofs/diamond5/share/users/kobori/citgpu/relabel_g"
T = os.path.expanduser("~/2026/work/text_ctx")
RT = os.path.expanduser("~/2026/work/rt_eval_20261102")
A = os.path.expanduser("~/2025/espnet/egs2/cejc/asr1")
sys.path.insert(0, RT)
import paper_metrics as pm

l2u = {}
for l in open(f"{R}/data/items_cejc_uo.jsonl"):
    d = json.loads(l); l2u[d["line_no"]] = d["utt"]
ans = {}
for i in (0, 1):
    for l in open(f"{R}/out/g31_cj_uo_{i}.jsonl"):
        d = json.loads(l); f = d["final"] or ""
        a = "決められない" if "決められない" in f else "はい" if "はい" in f else "いいえ" if "いいえ" in f else "その他"
        ans[l2u[d["line_no"]]] = a

# 正解（0 継続・1 完了・2 相槌）は文字のモデルの予測ファイルの y
base = np.load(f"{T}/r0/pred_eval.npz")
gold = dict(zip(base["utt"], base["y"].tolist()))
U = [u for u, y in gold.items() if y in (0, 1)]
grp = {}
for u in U:
    a = ans.get(u)
    if a is None: grp[u] = "答えなし"
    elif a == "決められない": grp[u] = "決められない"
    elif a in ("はい", "いいえ"): grp[u] = "一致" if (a == "はい") == (gold[u] == 1) else "不一致"
    else: grp[u] = "その他"
G = ["全体", "一致", "決められない", "不一致"]
def members(g): return [u for u in U if g == "全体" or grp[u] == g]

print(f"完了・継続の区間 {len(U)}")
for g in G[1:] + ["答えなし", "その他"]:
    m = members(g)
    if not m: continue
    y = np.array([gold[u] for u in m])
    print(f"  {g}：{len(m)} 区間（{len(m) / len(U):.1%}）・完了 {y.mean():.1%}")
# gemma の発話だけの答えの当たり方（決められないを除く）
m = [u for u in U if ans.get(u) in ("はい", "いいえ")]
y = np.array([gold[u] for u in m]); p = np.array([ans[u] == "はい" for u in m])
print(f"発話だけの答え（決められないを除く {len(m)} 区間）：balanced accuracy {((p & (y == 1)).sum() / y.sum() + (~p & (y == 0)).sum() / (1 - y).sum()) / 2:.1%}")


def ba_auc(y, s, judged=None):
    pr = s >= 0.5
    ba = ((pr & (y == 1)).sum() / max(y.sum(), 1) + (~pr & (y == 0)).sum() / max((1 - y).sum(), 1)) / 2
    k = np.ones(len(y), bool) if judged is None else judged
    au = pm.auc(y[k], s[k]) if 0 < y[k].sum() < k.sum() else float("nan")
    return ba, au


def row(name, score, judged=None):
    out = []
    for g in G:
        m = members(g)
        y = np.array([gold[u] for u in m]); s = np.array([score[u] for u in m])
        j = None if judged is None else np.array([judged[u] for u in m])
        out.append(ba_auc(y, s, j))
    print(f"{name:14s} " + "  ".join(f"{ba * 100:5.1f} {au:.3f}" for ba, au in out))


print("\n条件           " + "  ".join(f"{g}(BA AUC)" for g in G))
for n in ["r0", "r1", "r2", "r4", "r8", "r16", "r32", "r2c30g5", "r4c60g10", "c32g1", "r2c30g1",
          "c2g1G", "c32g1G", "r2c30g1G", "r2c30g5G", "r0e3", "r2e3", "r2c30g1Ge3", "r0asr", "r2asr",
          "c32memG", "c32meanG", "c32ctxG", "r32s1", "c32g1Gs1", "c32memGpre", "r32pre", "r32pres1", "r32nospk", "r2nospk", "r2self", "r2other", "r32self", "r32other", "r2nospks1", "r32nospks1"]:  # 12/13：従来研究にならった圧縮と乱数を変えた版
    f = f"{T}/{n}/pred_eval.npz"
    if not os.path.exists(f): continue
    d = np.load(f)
    row(n, dict(zip(d["utt"], d["p"][:, 1].astype(float))))

# 音声の提案手法：区間ごとに最初に使えるスコア（paper_metrics.py の items と同じ）
E = pm.load(f"{A}/data/eval_g", f"{RT}/dump_eval_g_espmk1gsclip")
uid = {}
for l in open(f"{A}/data/eval_g/segments"):
    u, rec, b, e = l.split(); uid[(rec, float(b), float(e))] = u
sc, jd = {}, {}
for rec, (sil, st, ss, sb, sg) in E.items():
    for j, (b, e, lab) in enumerate(sg):
        if lab < 0: continue
        lim = sg[j + 1][0] if j + 1 < len(sg) else np.inf
        v = pm.first_score(sil, st, ss, sb, e, lim)
        u = uid[(rec, b, e)]
        sc[u] = -1.0 if v is None else v[0]; jd[u] = v is not None
miss = [u for u in U if u not in sc]
print(f"音声：スコアのない区間 {len(miss)}")
for u in miss: sc[u] = -1.0; jd[u] = False
row("音声の提案手法", sc, jd)
