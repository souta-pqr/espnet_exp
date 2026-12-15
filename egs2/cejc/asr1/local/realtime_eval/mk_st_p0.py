"""11/28：Smart Turn にも提案手法（encac の ctx="p0"）と同じ入力の範囲（今の声のかたまりだけ）とスコアを出す時刻（無音の間だけ・
無音に入ってから 0.1 秒ごと・3.1 秒まで）を足す．こうするとスコアが前の応答によらず，rt_dump・rt_pick で後から応答の決め方を選べる．
train_gs で学び直した Smart Turn（区間＝声のかたまりの頭から学習）の使い方とも合う．"""
import os
R = os.path.expanduser("~/2026/work/exp-realtime-epd-pool/")


def patch(p, rep):
    s = open(p).read()
    for a, b in rep:
        assert s.count(a) == 1, (p, a[:70])
        s = s.replace(a, b)
    open(p, "w").write(s)


patch(R + "epd/models/smart_turn.py", [
 ('  --smart_ft   weights/smartturn_ft.pth        … CEJC で学び直した重み（silver13 の exp/smartturn_ft_20261028/best.pth）\n',
  '  --smart_ft   weights/smartturn_ft.pth        … CEJC で学び直した重み（silver13 の exp/smartturn_ft_20261028/best.pth）\n'
  '11/28：--smart_ctx p0 で，提案手法（encac.py の ctx="p0"）と同じく，今の声のかたまりの頭からの音声だけを入れ，無音の間だけ\n'
  '（無音に入ってから 0.1 秒ごと，3.1 秒まで）スコアを出す．スコアが前の応答によらないので，後から応答の決め方を当てはめられる．\n'),
 ('SR, N8, STEP = 16000, 8 * 16000, 1600\n',
  'SR, N8, STEP = 16000, 8 * 16000, 1600\nHOP, PAUSE, PRE, HOLD = 512, 0.4, 0.2, 3.1   # ctx="p0"：encac.py と同じ（声のかたまりを区切る無音・かたまりの頭の前に残す長さ・スコアを出す上限．秒）\n'),
 ('    def __init__(self, onnx_path=None, pth_path=None, device="cpu", threads=1, lazy=False):\n',
  '    def __init__(self, onnx_path=None, pth_path=None, device="cpu", threads=1, lazy=False, ctx=None):\n        self.ctx = ctx\n'),
 ('    def start(self):\n        self.buf = []\n        self.n = 0\n        self.next_t = STEP\n\n    def push(self, x, silent=True):\n',
  '    def start(self):\n        self.buf = []\n        self.n = 0\n        self.next_t = STEP\n'
  '        self.cut, self.head = None, 0    # ctx="p0"：無音に入った位置・今の声のかたまりの頭（サンプル）\n\n'
  '    def _push_p0(self, x, silent):\n'
  '        t0 = self.n\n        self.buf.append(np.asarray(x, np.float32))\n        self.n += len(x)\n        out = []\n'
  '        if not silent:\n'
  '            if self.cut is not None:\n'
  '                out.append((self.n / SR, 0.0, 0.0))\n'
  '                if t0 - self.cut >= PAUSE * SR:\n'
  '                    self.head = max(0, t0 - int(PRE * SR))\n'
  '            self.cut = None\n            return out\n'
  '        if self.cut is None:                                   # 無音に入った\n'
  '            self.cut = max(t0 - HOP, 1)\n            self.next_t = self.cut + STEP\n'
  '        if self.next_t <= self.n and self.next_t <= self.cut + HOLD * SR:\n'
  '            audio = np.concatenate(self.buf)\n            self.buf = [audio]\n'
  '            while self.next_t <= self.n and self.next_t <= self.cut + HOLD * SR:\n'
  '                out.append((self.next_t / SR, self.run(audio[self.head:self.next_t]), 0.0))\n'
  '                self.next_t += STEP\n'
  '        return out\n\n'
  '    def push(self, x, silent=True):\n'
  '        if self.ctx == "p0":\n            return self._push_p0(x, silent)\n'),
])

patch(R + "epd/models/__init__.py", [
 ('                               device=a.device, threads=a.threads, lazy=a.lazy)',
  '                               device=a.device, threads=a.threads, lazy=a.lazy, ctx=getattr(a, "smart_ctx", None))'),
])

patch(R + "run_live.py", [
 ('    ap.add_argument("--lazy", action="store_true", help="Smart Turn：無音の間だけ計算する")',
  '    ap.add_argument("--lazy", action="store_true", help="Smart Turn：無音の間だけ計算する")\n'
  '    ap.add_argument("--smart_ctx", default=None, help="Smart Turn：p0 で今の声のかたまりの頭からだけを入れ，無音の間だけスコアを出す（提案手法と同じ．11/28）")'),
])
print("ok")
