"""逐次のモデル（epd/models/encac.py）の 1 回の計算時間を，入力の長さごとに測る（2026-12-10）．rt_dump.py の --encac_cost に渡す文字列を出す．
GPU に他の計算が載っていないときに流す．python measure_encac_cost.py <重み .pt>（exp-realtime-epd-pool で）
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from epd.models.encac import SR, load_model

m = load_model(sys.argv[1], "cuda")
rng = np.random.default_rng(0)
out = []
for sec in (1, 2, 5, 10, 20, 30, 45, 60, 90):
    x = (rng.standard_normal(int(sec * SR)) * 0.05).astype(np.float32)
    for _ in range(3):
        m(x)
    ts = []
    for _ in range(10):
        torch.cuda.synchronize(); a = time.time(); m(x); torch.cuda.synchronize(); ts.append(time.time() - a)
    out.append(f"{sec}:{np.median(ts):.4f}")
print(",".join(out))
