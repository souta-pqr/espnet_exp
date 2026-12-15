"""12/4：CSJ（日本語話し言葉コーパス）を，CEJC の音声認識の事前学習に使う形（Kaldi 形式）に直す．
書き起こしは TRN/Form2（転記基本単位ごとに 1 行）．CEJC の書き起こしの流儀に合わせて：
  (F x)→(F x )，(D x)・(D2 x)→(D x )，(A 読み;表記)→読み，(? x,y)→x，(?)→<unclear>，(M x)・(O x)・(X x)→x，
  ×（伏せ字）の続き→<mask>，<雑音> などの < > は消す，句読点・記号は消す．1 文字ずつ空白で区切る．
CEJC の文字一覧にない文字を含む単位は使わない（出力層を CEJC と同じにするため）．
python csj_prep.py <CSJ> <CEJC の tokens.txt> <出力の data の親> [検証に回す講演数]
→ <親>/csj_train，<親>/csj_valid（wav.scp・segments・text・utt2spk・spk2utt・tag（すべて 1．区間末の損失は使わない））
"""
import sys, os, re, glob, wave, random, collections

C, TL, OUT = sys.argv[1:4]
NVAL = int(sys.argv[4]) if len(sys.argv) > 4 else 30
tok = set(l.strip() for l in open(TL))
DROP = set("。、，．・？！?!「」『』（）()〈〉…‥　 ;,.:：；/／-－")


def conv(s):
    s = re.sub(r"<[^<>]*>", "", s)                      # <雑音>・<息>・<H> など
    s = re.sub(r"×+", "\x01", s)                         # 伏せ字
    for _ in range(10):                                  # 内側のタグから順に
        t = s
        s = re.sub(r"\(F ([^()]*)\)", lambda m: f"\x02F{m.group(1)}\x03", s)
        s = re.sub(r"\(D2? ([^()]*)\)", lambda m: f"\x02D{m.group(1)}\x03", s)
        s = re.sub(r"\(A ([^();]*);[^()]*\)", r"\1", s)
        s = re.sub(r"\(\? ([^(),]*)(,[^()]*)?\)", r"\1", s)
        s = re.sub(r"\(\?\)", "\x04", s)
        s = re.sub(r"\([MOXR] ([^()]*)\)", r"\1", s)
        if s == t:
            break
    if "(" in s or ")" in s:
        return None
    out = []
    for c in s:
        if c == "\x01":
            if not out or out[-1] != "<mask>":
                out.append("<mask>")
        elif c == "\x02":
            out.append(None)                              # 次の 1 文字でタグの種類を決める
        elif out and out[-1] is None:
            out[-1] = "(" + c
        elif c == "\x03":
            out.append(")")
        elif c == "\x04":
            out.append("<unclear>")
        elif c in DROP or c.isspace():
            continue
        else:
            out.append(c)
    out = [t for t in out if t is not None]
    # 中身が空になったタグ（(F ) など）を消す
    res = []
    for t in out:
        if t == ")" and res and res[-1] in ("(F", "(D"):
            res.pop(); continue
        res.append(t)
    return res


talks = sorted(glob.glob(f"{C}/TRN/Form2/*/*.trn"))
wavs = {os.path.basename(p)[:-4]: p for p in glob.glob(f"{C}/WAV/*/*.wav")}
random.seed(0)
names = [os.path.basename(t)[:-4] for t in talks if os.path.basename(t)[:-4] in wavs]
val = set(random.sample(names, NVAL))
st = collections.Counter(); oovc = collections.Counter(); hours = collections.Counter()
fo = {}
for part in ("csj_train", "csj_valid"):
    os.makedirs(f"{OUT}/{part}", exist_ok=True)
    fo[part] = {k: open(f"{OUT}/{part}/{k}", "w") for k in ("wav.scp", "segments", "text", "utt2spk", "tag")}
for t in talks:
    name = os.path.basename(t)[:-4]
    if name not in wavs:
        st["音声なし"] += 1; continue
    part = "csj_valid" if name in val else "csj_train"
    nch = wave.open(wavs[name]).getnchannels()
    chans = set()
    for l in open(t, encoding="cp932", errors="replace"):
        m = re.match(r"^(\d+) (\d+\.\d+)-(\d+\.\d+) ([LR]):(.*)$", l.rstrip("\r\n"))
        if not m:
            continue
        i, b, e, ch, s = m.groups(); b, e = float(b), float(e)
        toks = conv(s)
        if toks is None:
            st["タグが崩れた"] += 1; continue
        if not any(len(x) == 1 for x in toks):            # 文字が 1 つもない（雑音・伏せ字だけなど）
            st["中身なし"] += 1; continue
        bad = [x for x in toks if x not in tok]
        if bad:
            st["文字一覧にない"] += 1; oovc.update(bad); continue
        if not 0.2 <= e - b <= 20:
            st["長さ"] += 1; continue
        rec = f"CSJ_{name}_{ch}" if nch == 2 else f"CSJ_{name}"
        spk = f"CSJ_{name}_{ch}"
        u = f"{spk}_{int(b * 1000):07d}_{int(e * 1000):07d}"
        if rec not in chans:
            chans.add(rec)
            w = wavs[name] if nch == 1 else f"sox {wavs[name]} -t wav - remix {1 if ch == 'L' else 2} |"
            fo[part]["wav.scp"].write(f"{rec} {w}\n")
        fo[part]["segments"].write(f"{u} {rec} {b:.3f} {e:.3f}\n")
        fo[part]["text"].write(f"{u} {' '.join(toks)}\n")
        fo[part]["utt2spk"].write(f"{u} {spk}\n")
        fo[part]["tag"].write(f"{u} 1\n")
        st[part] += 1; hours[part] += e - b
for part in fo:
    for f in fo[part].values():
        f.close()
print(dict(st)); print({k: round(v / 3600, 1) for k, v in hours.items()}, "時間"); print(oovc.most_common(30))
