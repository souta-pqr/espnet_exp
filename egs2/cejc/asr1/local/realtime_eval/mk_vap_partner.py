"""11/28：VAP のステレオ版の ch2 に，無音でなく実際の相手のマイクの音声を入れられるようにする（VAP の論文と同じ使い方）．
exp-realtime-epd-pool の epd/models/vap.py・epd/models/__init__.py・run_live.py と，rt_eval_20261102/rt_dump.py を直す．"""
import os
R = os.path.expanduser("~/2026/work/exp-realtime-epd-pool/")
D = os.path.expanduser("~/2026/work/rt_eval_20261102/")


def patch(p, rep):
    s = open(p).read()
    for a, b in rep:
        assert s.count(a) == 1, (p, a[:70])
        s = s.replace(a, b)
    open(p, "w").write(s)


patch(R + "epd/models/vap.py", [
 ("              （この先 0〜0.6 秒に話しているのが ch2＝システムである確率）．--vap_local に CEJC で学び直した重みを渡せる．\n",
  "              （この先 0〜0.6 秒に話しているのが ch2＝システムである確率）．--vap_local に CEJC で学び直した重みを渡せる．\n"
  "              11/28：set_partner で ch2 に実際の相手のマイクの音声を入れられる（VAP の論文と同じ使い方．録音で評価するとき）．\n"
  "              --vap_stereo_ft に train_vap_stereo.py の重み（VapGPT の state_dict）を渡す．\n"),
 ("        self.step = int(round(SR / frame_rate))\n        self.start()",
  "        self.step = int(round(SR / frame_rate))\n        self.partner, self.pos = None, 0   # ch2 に入れる相手の音声（全体）と，これまでに渡したサンプル数\n        self.start()"),
 ("    def add_past(self, audio):\n        pass",
  "    def set_partner(self, y):\n        \"\"\"ch2 に入れる相手の音声（本人の録音と同じ長さ・時刻の全体）．これから渡す音声の頭から使う\"\"\"\n"
  "        self.partner, self.pos = np.asarray(y, np.float32), 0\n\n"
  "    def _ch2(self, c):\n        if self.partner is None:\n            return np.zeros_like(c)\n"
  "        y = self.partner[self.pos:self.pos + len(c)]\n        self.pos += len(c)\n"
  "        return y if len(y) == len(c) else np.pad(y, (0, len(c) - len(y)))\n\n"
  "    def add_past(self, audio):\n        pass"),
 ("            c = x[i:i + 160]\n            self.m.process(c, np.zeros_like(c))\n            while not self.m.result_dict_queue.empty():\n                r = self.m.result_dict_queue.get()",
  "            c = x[i:i + 160]\n            self.m.process(c, self._ch2(c))\n            while not self.m.result_dict_queue.empty():\n                r = self.m.result_dict_queue.get()"),
 ("            c = x[i:i + 160]\n            self.m.process(c, np.zeros_like(c))\n        while not self.m.result_dict_queue.empty():\n            self.m.result_dict_queue.get()",
  "            c = x[i:i + 160]\n            self.m.process(c, self._ch2(c))\n        while not self.m.result_dict_queue.empty():\n            self.m.result_dict_queue.get()"),
])

patch(R + "epd/models/__init__.py", [
 ('                         ft=a.vap_mono_ft if name == "vap_mono_ft" else None)',
  '                         ft=a.vap_mono_ft if name == "vap_mono_ft" else (getattr(a, "vap_stereo_ft", None) if name == "vap_stereo" else None))'),
])

patch(R + "run_live.py", [
 ('    ap.add_argument("--vap_local", default=None, help="vap_stereo：学び直した重み")',
  '    ap.add_argument("--vap_local", default=None, help="vap_stereo：学び直した重み")\n'
  '    ap.add_argument("--vap_stereo_ft", default=None, help="vap_stereo：train_vap_stereo.py で学び直した重み（VapGPT の state_dict．11/28）")'),
])

patch(D + "rt_dump.py", [
 ("    (_, _, e, _), = build(a)\n",
  "    (_, _, e, _), = build(a)\n"
  "    if a.partner:                         # 11/28：VAP のステレオ版の ch2 に，同じ会話のもう一方のチャネル（相手のマイク）を入れる\n"
  "        y, sr2 = sf.read(a.partner_of[rec], dtype=\"float32\")\n"
  "        assert sr2 == SR and y.ndim == 1\n"
  "        e.scorer.set_partner(y)\n"),
 ('    ap.add_argument("--nshard", type=int, default=1)\n    a = ap.parse_args()',
  '    ap.add_argument("--nshard", type=int, default=1)\n'
  '    ap.add_argument("--partner", action="store_true", help="vap_stereo：ch2 に相手のマイクを入れる．wav_scp は 2 人の会話だけ（会話ごとにチャネル 2 本）にする（11/28）")\n'
  '    a = ap.parse_args()'),
 ("    recs = [l.split() for l in open(a.wav_scp) if l.strip()]\n",
  "    recs = [l.split() for l in open(a.wav_scp) if l.strip()]\n"
  "    if a.partner:\n"
  "        conv = {}\n"
  "        for rec, path in recs:\n"
  "            conv.setdefault(rec.rsplit(\"_\", 1)[0], []).append((rec, path))\n"
  "        assert all(len(v) == 2 for v in conv.values()), \"--partner：会話ごとにチャネルが 2 本でない\"\n"
  "        a.partner_of = {r: [p for r2, p in conv[r.rsplit(\"_\", 1)[0]] if r2 != r][0] for r, _ in recs}\n"),
])
print("ok")
