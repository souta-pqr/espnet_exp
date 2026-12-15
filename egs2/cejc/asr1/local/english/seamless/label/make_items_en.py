"""Seamless の評価データの区間末ごとに，LLM に渡す文（前後 10 発話・話者 A/B・発話の長さ・無音）を作る（2026-12-05）
  python3 make_items_en.py <データのディレクトリ> <出力 jsonl>"""
import sys, collections, json, re
# 句読点・大文字は答えの手がかりになるので外す（LibriSpeech と同じ．元の句読点は答え合わせだけに使う）
norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", t.lower())).strip()
D, out = sys.argv[1], sys.argv[2]
txt = dict(l.rstrip("\n").split(" ", 1) for l in open(f"{D}/text"))
seg = {l.split()[0]: (l.split()[1], float(l.split()[2]), float(l.split()[3])) for l in open(f"{D}/segments")}
pairs = collections.defaultdict(list)
for u, (rec, s, e) in seg.items(): pairs[rec.rsplit("_P", 1)[0]].append((s, e, rec, u))
def fmt(x, spk):
    return f"[{spk[x[2]]} | {x[1] - x[0]:.1f}s] {norm(txt[x[3]])}"
n = 0
with open(out, "w") as f:
    for p, L in sorted(pairs.items()):
        L.sort(); recs = sorted({x[2] for x in L})
        # 12/12：片方の話者に区間が 1 つもない組（b13 の V03_S1080_I00000079）は会話の文脈を作れないので除く
        if len(recs) < 2: print("話者が 1 人だけの組を除いた", p, len(L), "区間"); continue
        spk = {recs[0]: "A", recs[1]: "B"}
        for i, x in enumerate(L):
            before = [y for y in L[max(0, i - 10):i]]; after = L[i + 1:i + 11]
            lines = []
            prev = None
            for y in before:
                if prev is not None and y[0] - prev > 0.05: lines.append(f"(silence {y[0] - prev:.1f}s)")
                lines.append(fmt(y, spk)); prev = max(prev or 0, y[1])
            lines.append(""); lines.append("TARGET:"); lines.append(fmt(x, spk)); lines.append("")
            lines.append("After the TARGET:")
            prev = x[1]
            for y in after:
                if y[0] - prev > 0.05: lines.append(f"(silence {y[0] - prev:.1f}s)")
                lines.append(fmt(y, spk)); prev = max(prev, y[1])
            u = "Conversation before the TARGET:\n" + "\n".join(lines) + "\n\nIs the TARGET utterance COMPLETE or INCOMPLETE at its end?"
            f.write(json.dumps({"line_no": n, "utt": x[3], "user": u}, ensure_ascii=False) + "\n"); n += 1
print(n, "件")
