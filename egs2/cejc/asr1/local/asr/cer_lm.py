"""12/4：認識結果の誤り率．python cer_lm.py <正解の text> <認識結果の text>
出力：score_wer と同じ数え方（空白区切りの文字を単位）の誤り率%　タグを除いた文字の誤り率%　区間数
"""
import sys, editdistance
TAGS = {"(F", "(D", ")", "<mask>", "<unclear>"}
ref = dict((l.rstrip("\n").split(" ", 1) + [""])[:2] for l in open(sys.argv[1]))
e1 = n1 = e2 = n2 = k = 0
for l in open(sys.argv[2]):
    u, h = (l.rstrip("\n").split(" ", 1) + [""])[:2]
    r = ref[u].split(); h = h.split()
    e1 += editdistance.eval(r, h); n1 += len(r)
    r2 = [t for t in r if t not in TAGS]; h2 = [t for t in h if t not in TAGS]
    e2 += editdistance.eval(r2, h2); n2 += len(r2); k += 1
print(f"{100 * e1 / n1:.2f} {100 * e2 / n2:.2f} {k}")
