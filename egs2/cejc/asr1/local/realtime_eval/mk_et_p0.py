"""11/28：Easy Turn にも提案手法（encac の ctx="p0"）と同じ入力の範囲（今の声のかたまりだけ）を足す．
入れる長さの上限も引数で変えられるようにする（train_gs で学び直した版は最後の 12 秒で学習した）．"""
import os
R = os.path.expanduser("~/2026/work/exp-realtime-epd-pool/")


def patch(p, rep):
    s = open(p).read()
    for a, b in rep:
        assert s.count(a) == 1, (p, a[:70])
        s = s.replace(a, b)
    open(p, "w").write(s)


patch(R + "epd/models/easy_turn.py", [
 ('無音の始まりは engine が渡す silent（silero の確率 0.5 未満）で決める（評価は無音の長さを数え始めたフレーム．ほぼ同じ）．\n',
  '無音の始まりは engine が渡す silent（silero の確率 0.5 未満）で決める（評価は無音の長さを数え始めたフレーム．ほぼ同じ）．\n'
  '11/28：--et_ctx p0 で，提案手法（encac.py の ctx="p0"）と同じく今の声のかたまりの頭からの音声だけを入れる（スコアが前の応答によらない）．\n'
  '--et_maxs で入れる長さの上限（秒）を変えられる（train_gs で学び直した版は 12）．\n'),
 ('MAXS, TIMEOUT = 25, 10\n', 'MAXS, TIMEOUT = 25, 10\nPAUSE, PRE = 0.4, 0.2   # ctx="p0"：encac.py と同じ（声のかたまりを区切る無音・かたまりの頭の前に残す長さ．秒）\n'),
 ('    def __init__(self, url="http://127.0.0.1:8770"):\n        self.url = url\n',
  '    def __init__(self, url="http://127.0.0.1:8770", ctx=None, maxs=MAXS):\n        self.url = url\n        self.ctx, self.maxs = ctx, maxs\n'),
 ('        x = np.asarray(x, np.float32)[-MAXS * SR:]', '        x = np.asarray(x, np.float32)[-int(self.maxs * SR):]'),
 ('        self.pending = []            # 計算は終わったが，計算にかかった時間がまだ過ぎていないスコア [(出す時刻, スコア, P(相槌))]\n',
  '        self.pending = []            # 計算は終わったが，計算にかかった時間がまだ過ぎていないスコア [(出す時刻, スコア, P(相槌))]\n'
  '        self.head = 0                # ctx="p0"：今の声のかたまりの頭（サンプル）\n'),
 ('        if not silent:\n            if self.text is not None:\n                out.append((n / SR, 0.0, 0.0))\n            self.text, self.pending = None, []\n            return out',
  '        if not silent:\n            if self.text is not None:\n                out.append((n / SR, 0.0, 0.0))\n'
  '                if self.ctx == "p0" and t0 - self.cut >= PAUSE * SR:\n                    self.head = max(0, t0 - int(PRE * SR))\n'
  '            self.text, self.pending = None, []\n            return out'),
 ('            r = self._post("/transcribe", self.buf[:self.cut])', '            r = self._post("/transcribe", self.buf[self.head:self.cut])'),
 ('            r = self._post("/tag?text=" + urllib.parse.quote(self.text), self.buf[:self.next_t])',
  '            r = self._post("/tag?text=" + urllib.parse.quote(self.text), self.buf[self.head:self.next_t])'),
])

patch(R + "epd/models/__init__.py", [
 ('        return EasyTurnScorer(a.et_url)',
  '        return EasyTurnScorer(a.et_url, ctx=getattr(a, "et_ctx", None), maxs=getattr(a, "et_maxs", None) or 25)'),
])

patch(R + "run_live.py", [
 ('    ap.add_argument("--et_url", default="http://127.0.0.1:8770", help="easy_turn_ft：tools/et_server.py の URL")',
  '    ap.add_argument("--et_url", default="http://127.0.0.1:8770", help="easy_turn_ft：tools/et_server.py の URL")\n'
  '    ap.add_argument("--et_ctx", default=None, help="easy_turn_ft：p0 で今の声のかたまりの頭からだけを入れる（提案手法と同じ．11/28）")\n'
  '    ap.add_argument("--et_maxs", type=float, default=None, help="easy_turn_ft：入れる長さの上限（秒．既定 25．train_gs で学び直した版は 12．11/28）")'),
])
print("ok")
