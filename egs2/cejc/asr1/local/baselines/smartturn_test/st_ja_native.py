#!/usr/bin/env python
"""Smart Turn を公式と同じ使い方で測る（2026-11-30）：クリップ全体（末尾の無音は足さない）の最後の 8 秒を 1 回だけ入れる．
  cd ~/2026/work/exp-realtime-epd-pool && python st_ja_native.py ja.tsv ja_wav [onnx|pth のパス]"""
import sys, os
import numpy as np, soundfile as sf
sys.path.insert(0, os.getcwd())
from epd.models.smart_turn import SmartTurnScorer as SmartTurn
tsv, wd, w = sys.argv[1:4]
m = SmartTurn(onnx_path=w if w.endswith(".onnx") else None, pth_path=None if w.endswith(".onnx") else w)
Y, S = [], []
for l in open(tsv):
    u, y = l.split()[:2]
    x, sr = sf.read(f"{wd}/{u}.flac", dtype="float32"); assert sr == 16000
    Y.append(int(y)); S.append(float(m.run(x[-8 * 16000:])))
Y, S = np.array(Y), np.array(S); p = S >= 0.5
tpr = (p & (Y == 1)).sum() / (Y == 1).sum(); tnr = (~p & (Y == 0)).sum() / (Y == 0).sum()
print(f"{os.path.basename(w)}\t正解率 {(p == (Y == 1)).mean():.1%}\tバランス正解率 {(tpr + tnr) / 2:.1%}\t完了 {tpr:.1%}\t継続 {tnr:.1%}")
