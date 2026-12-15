"""Whisper のエンコーダで学習した提案手法（train_ac.py の best.pt）を，逐次のコード（exp-realtime-epd-pool/epd/models/encac.py の _WModel）で
読める形に書き出す（2026-12-10．export_encac_libri.py の Whisper 版．照合用の区間も同じ）．

  cd ~/2026/work/encac_libri
  ENC=whisper:openai/whisper-small [WLAYERS=N] NCLS=2 ESP_ASR1=<libri_epd/asr1> ASR1=<同じ> GTCONF=<英語の音声認識の config.yaml> \
      PYTHONPATH=pylib_hf:~/2026/work/easy_turn/pylib_tf446:~/2025/espnet HF_HUB_OFFLINE=1 HF_HOME=/autofs/diamond5/share/cache/huggingface \
      ~/anaconda3/envs/espnet/bin/python export_encac_whisper.py <best.pt> <出力 .pt>
"""
import os
import sys
import wave

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import enc_plug as P
from transformers import WhisperConfig

src, dst = sys.argv[1], sys.argv[2]
assert P.KIND == "whisper" and ":chunk=" not in P.ENC
m = P.HF(pretrained=False)
m.load_state_dict(torch.load(src, map_location="cpu"))
m = m.cuda().eval()
cfg = WhisperConfig.from_pretrained(P.ENC.split(":")[1]).to_dict()
torch.save({"kind": "whisper", "config": cfg, "layers": P.WLAYERS, "state_dict": {k: v.cpu() for k, v in m.state_dict().items()}}, dst)

# 照合用：export_encac_libri.py と同じ区間の頭から，区間末 + 0〜3 秒の各時刻まで（0.1 秒ごと）の音声で確率を出す
d = f"{P.ASR1}/data/train_tc100_epd"
utt, rec, b, e = open(f"{d}/segments").readline().split()
b, e = float(b), float(e)
wavs = dict(l.split() for l in open(f"{d}/wav.scp"))
w = wave.open(wavs[rec])
w.setpos(int(round(b * 16000)))
x = np.frombuffer(w.readframes(int(round((e - b + 3.2) * 16000))), dtype=np.int16).astype(np.float32) / 32768
ts = np.round(np.arange(1, int((e - b + 3.0) / 0.1) + 1) * 0.1, 4)
with torch.no_grad():
    prob = np.stack([m([P.feat(torch.from_numpy(x[:int(round(t * 16000))]))]).softmax(-1)[0].float().cpu().numpy() for t in ts])
np.savez(dst.replace(".pt", "_ref.npz"), utt=utt, x=x, ts=ts, prob=prob)
print(f"書き出した：{dst}．照合用の区間 {utt}（{len(ts)} 時刻）．クラスの数 {prob.shape[1]}．層の数 {len(m.enc.layers)}")
