# 2026-12-09：Smart Turn の規則 1 だけの決め方で，開発データの cut-in と latency を下限ごとに並べる（なぜ上限 7% で 0.5 秒が選ばれたか）
import sys, numpy as np
from rt_rule import Data
D = Data(*sys.argv[1:4])
print("g1\tth1\tcut\tmiss\tlat")
for g1 in (0.4, 0.5, 0.6):
    for th in (0.74, 0.76, 0.78, 0.80, 0.82, 0.84, 0.86):
        m = D.score(D.events((g1, th, None, None, None, None)))
        print(g1, th, "%.4f" % m["cut"], "%.4f" % m["miss"], "%.3f" % m["lat"], sep="\t", flush=True)
