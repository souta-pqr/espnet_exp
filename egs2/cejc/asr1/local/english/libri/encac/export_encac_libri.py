"""英語の提案手法（run_espmk1_libri.sh の exp/encac_espmk1_libri100_20261202/best.pt）を，逐次のコード（exp-realtime-epd-pool/epd/models/encac.py）で
読める形に書き出す（2026-12-03．tools/export_encac.py の英語版．照合用の区間を英語の学習データの 1 区間にした）．

  cd ~/2026/work/encac_libri
  ENC=espnet:<英語の音声認識の pth> GTCONF=<その config.yaml> ESP_ASR1=<libri_epd/asr1> ASR1=<同じ> NCLS=2 PYTHONPATH=~/2025/espnet \
      ~/anaconda3/envs/espnet/bin/python export_encac_libri.py <best.pt> <出力 .pt>
"""
import os
import sys
import wave

import numpy as np
import torch
import yaml

sys.path.insert(0, os.getcwd())
import enc_plug as P

src, dst = sys.argv[1], sys.argv[2]
cfg = yaml.safe_load(open(P.GTCONF))
m = P.ESP()
m.load_state_dict(torch.load(src, map_location="cpu"))
m.eval()
torch.save({"frontend_conf": cfg["frontend_conf"], "encoder_conf": cfg["encoder_conf"],
            "state_dict": m.state_dict(), "tail": P.TAIL}, dst)

# 照合用：英語の学習データの最初の区間の頭から，区間末 + 0〜3 秒の各時刻まで（0.1 秒ごと）の音声で確率を出す
d = f"{P.ASR1}/data/train_tc100_epd"
utt, rec, b, e = open(f"{d}/segments").readline().split()
b, e = float(b), float(e)
wavs = dict(l.split() for l in open(f"{d}/wav.scp"))
w = wave.open(wavs[rec])
w.setpos(int(round(b * 16000)))
x = np.frombuffer(w.readframes(int(round((e - b + 3.2) * 16000))), dtype=np.int16).astype(np.float32) / 32768
ts = np.round(np.arange(1, int((e - b + 3.0) / 0.1) + 1) * 0.1, 4)
with torch.no_grad():
    prob = np.stack([m([torch.from_numpy(x[:int(round(t * 16000))])]).softmax(-1)[0].numpy() for t in ts])
np.savez(dst.replace(".pt", "_ref.npz"), utt=utt, x=x, ts=ts, prob=prob)
print(f"書き出した：{dst}．照合用の区間 {utt}（{len(ts)} 時刻）．クラスの数 {prob.shape[1]}")
