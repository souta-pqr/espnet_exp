p = "train_et.py"; s = open(p).read()
rep = [
 ('--no_text（11/02）：', '--train train_gs --maxsec 12（11/28）：提案手法（espmk1gs）と同じ学習データ・同じ入力の長さ（区間の終わりの 12 秒まで）で学び直す\n--no_text（11/02）：'),
 ('ap.add_argument("--no_text", action="store_true", help="書き起こしを出さずにタグだけを出す")',
  'ap.add_argument("--no_text", action="store_true", help="書き起こしを出さずにタグだけを出す")\n'
  'ap.add_argument("--train", default="train_gx", help="学習データ（11/28：提案手法と同じ train_gs も）")\n'
  'ap.add_argument("--maxsec", type=float, default=0, help="0 より大きいと，入力を読み出し位置の前の maxsec 秒までにする（train_gs は最長 91 秒の区間があるため．提案手法は 12．11/28）")'),
 ('        s0 = int(round(b * SR)); s1 = min(int(round((e + off) * SR)), w.getnframes())\n        w.setpos(s0)',
  '        s0 = int(round(b * SR)); s1 = min(int(round((e + off) * SR)), w.getnframes())\n'
  '        if args.maxsec:\n            s0 = max(s0, s1 - int(args.maxsec * SR))\n        w.setpos(s0)'),
 ('tr = load("train_gx")', 'tr = load(args.train)'),
]
for a, b in rep:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(p, "w").write(s)
print("ok")
