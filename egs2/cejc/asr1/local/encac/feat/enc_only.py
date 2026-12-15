"""ESPnet の音声認識の重みから frontend・normalize・encoder だけを残す（GPGPU に送る分を減らす．2026-12-05）
  python enc_only.py <入力 pth> <出力 pth>"""
import sys, torch
sd = torch.load(sys.argv[1], map_location="cpu")
sd = {k: v for k, v in sd.items() if k.startswith(("frontend.", "normalize.", "encoder."))}
print(len(sd), "個", sum(v.numel() for v in sd.values()), "要素")
torch.save(sd, sys.argv[2])
