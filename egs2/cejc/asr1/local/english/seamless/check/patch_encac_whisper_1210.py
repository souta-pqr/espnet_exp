"""epd/models/encac.py に Whisper のエンコーダの読み込みを足す（2026-12-10）．python patch_encac_whisper_1210.py <encac.py>"""
import sys

p = sys.argv[1]
s = open(p).read()
old_load = '''def load_model(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = _Model(ck)
'''
new_load = '''class _WModel(torch.nn.Module):
    """12/10：Whisper のエンコーダ（transformers）＋フレームの平均＋線形層．学習のコード（encac_libri/enc_plug.py の HF．chunk なし）と同じ出し方．
    入力は最後の 30 秒まで．log-mel は入力全体の最大値 − 8 で下を切る（Whisper と同じ）．重みは encac_libri/export_encac_whisper.py で作る．"""

    def __init__(self, ck):
        super().__init__()
        import librosa
        from transformers import WhisperConfig
        from transformers.models.whisper.modeling_whisper import WhisperEncoder
        cfg = WhisperConfig(**ck["config"])
        self.enc = WhisperEncoder(cfg)
        if ck.get("layers"):
            self.enc.layers = self.enc.layers[:ck["layers"]]
        w = ck["state_dict"]["head.weight"]
        self.head = torch.nn.Linear(w.shape[1], w.shape[0])
        self.register_buffer("mel", torch.from_numpy(librosa.filters.mel(sr=SR, n_fft=400, n_mels=cfg.num_mel_bins)), persistent=False)
        self.register_buffer("win", torch.hann_window(400), persistent=False)

    @torch.no_grad()
    def forward(self, x):
        dev = self.head.weight.device
        wav = torch.from_numpy(np.ascontiguousarray(x[-30 * SR:])).to(dev)
        st = torch.stft(wav, 400, 160, window=self.win, return_complex=True)
        ls = torch.clamp(self.mel @ (st[..., :-1].abs() ** 2), min=1e-10).log10()
        ls = torch.maximum(ls, ls.max() - 8.0)
        f = ((ls + 4.0) / 4.0)[None]                                  # (1, 80, T)
        e = self.enc
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            h = torch.nn.functional.gelu(e.conv1(f))
            h = torch.nn.functional.gelu(e.conv2(h)).transpose(1, 2)
            h = h + e.embed_positions.weight[:h.size(1)]
            for layer in e.layers:
                h = layer(h, None, None)[0]
            h = e.layer_norm(h)
        return self.head(h[0].float().mean(0)).softmax(-1).cpu().numpy()


def load_model(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = _WModel(ck) if ck.get("kind") == "whisper" else _Model(ck)   # 12/10：Whisper のエンコーダ
'''
assert s.count(old_load) == 1
open(p, "w").write(s.replace(old_load, new_load))
print("ok")
