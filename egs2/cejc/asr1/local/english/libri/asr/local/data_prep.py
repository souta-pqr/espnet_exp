"""LibriSpeech の Kaldi 形式のデータを作る（2026-12-01）．manifests/<subset>.tsv から wav.scp・text・utt2spk を書く．
  python local/data_prep.py <LibriSpeech の場所> <subset> <出力の data ディレクトリ>
"""
import os, sys
root, subset, out = sys.argv[1:]
os.makedirs(out, exist_ok=True)
rows = [l.rstrip("\n").split("\t") for l in open(f"{root}/manifests/{subset}.tsv")][1:]
rows.sort(key=lambda r: r[0])
with open(f"{out}/wav.scp", "w") as w, open(f"{out}/text", "w") as t, open(f"{out}/utt2spk", "w") as u:
    for r in rows:
        uid, spk = r[0], r[1]
        w.write(f"{uid} {root}/{r[6]}\n")
        t.write(f"{uid} {r[5]}\n")
        u.write(f"{uid} {spk}-{r[2]}\n")   # 話者は「話者-章」（発話 ID の頭と同じなので並び順がそろう）
print(subset, len(rows))
