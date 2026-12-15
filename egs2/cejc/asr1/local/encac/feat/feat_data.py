"""feat_dump.py で作った fbank から，train_et_data.DS（CLIP=1・MAXSEC=12・CTCW>0）と同じ区間を切り出す（2026-12-04）．
DS は波形を [s0, s1) で切って frontend に通す．ここでは前もって [r0, r1) で作った fbank から同じ範囲のフレームを切る．
読み出し位置はフレームの刻み（132 サンプル＝8.25 ミリ秒）に丸める．端の 2 フレームほどは frontend の詰め物（反射）の分だけ値が違う．
返す形は DS と同じ (特徴量, 文字の番号, タグ, プロンプトの代わりの None, 区間の長さ（秒．頭が切れたら −1）)．
"""
import numpy as np, torch

SR, HOP, MAXS, POST = 16000, 132, 12 * 16000, 2.0
TAGS = {0: "<incomplete>", 1: "<complete>", 2: "<backchannel>"}


class FeatDS(torch.utils.data.Dataset):
    def __init__(self, head, fixed):
        z = np.load(head + ".npz")
        self.z = {k: z[k] for k in z.files}
        self.head = head
        self.mm = None                                  # ワーカーごとに開く
        n = len(self.z["row"])
        self.off = np.random.default_rng(0).uniform(0, POST, n) if fixed else None

    def __len__(self):
        return len(self.z["row"])

    def crop(self, i, off):
        z = self.z
        off = min(off, z["gap"][i])                     # CLIP
        bs = int(round(z["b"][i] * SR))
        s1 = min(int(round((z["e"][i] + off) * SR)), int(z["r1"][i]))
        s0 = max(bs, s1 - MAXS)
        k = int(round((s0 - z["r0"][i]) / HOP))
        m = 1 + max(s1 - s0, 400) // HOP
        k = min(max(k, 0), int(z["nf"][i]) - 1); m = min(m, int(z["nf"][i]) - k)
        return k, m, s0 == bs

    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.memmap(self.head + ".f16", dtype=np.float16, mode="r").reshape(-1, 80)
        off = self.off[i] if self.off is not None else np.random.uniform(0, POST)
        k, m, whole = self.crop(i, off)
        r = int(self.z["row"][i])
        x = torch.from_numpy(np.asarray(self.mm[r + k:r + k + m], dtype=np.float32))
        ids = self.z["ids"][self.z["ido"][i]:self.z["ido"][i + 1]]
        seg = float(self.z["e"][i] - self.z["b"][i]) if whole else -1.0
        return x, ids, TAGS[int(self.z["tag"][i])], None, seg


def collate(b):
    return list(zip(*b))
