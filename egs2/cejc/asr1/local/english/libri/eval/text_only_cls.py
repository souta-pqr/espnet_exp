"""12/4：英語の完了・継続が文字だけで当てられるかを確かめる．
正解の書き起こし（区間の文字）だけで，ロジスティック回帰（語の 1〜3 グラム．全体と末尾 4 語を分けて）を学習し，
dev-clean で正則化の強さを選び，test-clean で balanced accuracy・AUC を出す．
python text_only_cls.py <学習の data> <dev の data> <test の data>
"""
import sys
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def load(d):
    tag = dict(l.split() for l in open(f"{d}/tag"))
    xs, ys = [], []
    for l in open(f"{d}/text"):
        k, *w = l.split()
        xs.append(" ".join(w)); ys.append(int(tag[k]))
    return xs, np.array(ys)


def tail(xs, n=4):
    return [" ".join(x.split()[-n:]) for x in xs]


(trx, try_), (dvx, dvy), (tex, tey) = (load(d) for d in sys.argv[1:4])
va = TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True)
vt = TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, token_pattern=r"\S+")
feat = lambda xs, fit=False: hstack([(va.fit_transform if fit else va.transform)(xs),
                                     (vt.fit_transform if fit else vt.transform)(["<s> " + t + " </s>" for t in tail(xs)])]).tocsr()
Xtr = feat(trx, fit=True); Xdv = feat(dvx); Xte = feat(tex)
print(f"学習 {len(try_)}（完了 {try_.mean():.1%}）・dev {len(dvy)}・test {len(tey)}（完了 {tey.mean():.1%}）")
best = None
for C in [0.1, 0.3, 1, 3, 10, 30]:
    m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, try_)
    p = m.predict_proba(Xdv)[:, 1]
    ba = balanced_accuracy_score(dvy, p >= 0.5); auc = roc_auc_score(dvy, p)
    print(f"C={C:<4} dev：balanced accuracy {ba:.1%}  AUC {auc:.3f}")
    if best is None or auc > best[0]:
        best = (auc, C, m)
_, C, m = best
p = m.predict_proba(Xte)[:, 1]
pred = p >= 0.5
fpr = (pred & (tey == 0)).sum() / (tey == 0).sum()
print(f"== C={C} test：balanced accuracy {balanced_accuracy_score(tey, pred):.1%}  AUC {roc_auc_score(tey, p):.3f}  誤って完了 {fpr:.1%}")
# 末尾の語だけ（1 語）の参考
v1 = TfidfVectorizer(token_pattern=r"\S+")
f1 = lambda xs: [x.split()[-1] if x else "" for x in xs]
m1 = LogisticRegression(max_iter=3000, class_weight="balanced").fit(v1.fit_transform(f1(trx)), try_)
p1 = m1.predict_proba(v1.transform(f1(tex)))[:, 1]
print(f"参考（末尾の 1 語だけ）test：balanced accuracy {balanced_accuracy_score(tey, p1 >= 0.5):.1%}  AUC {roc_auc_score(tey, p1):.3f}")
