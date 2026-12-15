"""libri_seg.py の時刻と大規模言語モデルのラベル（g31_think_tc100_merged_and.jsonl）から，
提案手法の学習データ（wav.scp・segments・text・tag．CEJC の data/train_gs と同じ形）を作る（2026-12-02）．
ラベルが付かなかった区間（label が None．156 個）は外す．
同じ id が 2 回ある区間（74 個．発話の最後の単語の後に短い声があり，発話の終わりが単語の無い区間になったもの）は，最初（単語のある方）だけ使う．tag は 0＝継続，1＝完了（相槌は無い）．
  python libri_build_data.py <seg の jsonl…> <ラベルの jsonl> <wav の場所> <出力ディレクトリ>"""
import json, os, sys, collections
*segs, labf, wavdir, out = sys.argv[1:]
lab = {}
for l in open(labf):
    d = json.loads(l); lab.setdefault(d["id"], d["label"])
rows, recs, c, seen = [], set(), collections.Counter(), set()
for sf in segs:
    for l in open(sf):
        s = json.loads(l)
        if s["id"] in seen:
            c["同じ id の 2 回目"] += 1; continue
        seen.add(s["id"])
        y = lab.get(s["id"], "無し")
        c[str(y)] += 1
        if y not in (0, 1):
            continue
        uid, pos = s["id"].split(":")
        rows.append((f"{uid}_{int(pos):05d}", s["rec"], s["b"], s["e"], s["text"], y)); recs.add(s["rec"])
rows.sort()
os.makedirs(out, exist_ok=True)
with open(f"{out}/wav.scp", "w") as f:
    for r in sorted(recs): f.write(f"{r} {wavdir}/{r}.wav\n")
with open(f"{out}/segments", "w") as f:
    for u, r, b, e, _, _ in rows: f.write(f"{u} {r} {b:.3f} {e:.3f}\n")
with open(f"{out}/text", "w") as f:
    for u, _, _, _, t, _ in rows: f.write(f"{u} {t}\n")
with open(f"{out}/tag", "w") as f:
    for u, *_, y in rows: f.write(f"{u} {y}\n")
print("空の文字の区間", sum(1 for r in rows if not r[4]))
print("区間のラベル", dict(c), "→ 学習", len(rows), "区間・", len(recs), "章", collections.Counter(r[5] for r in rows))
