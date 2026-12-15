"""check_nat16k.py の結果をまとめる．python3 -I summarize_nat16k.py <tsv>"""
import sys, csv, collections, statistics as st
R = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))
fl = lambda r, k: float(r[k]) if r[k] not in ("", None) else None
print(f"参加者ファイル {len(R)}  合計 {sum(fl(r,'dur') for r in R)/3600:.1f} 時間")
bad = collections.defaultdict(set)
for r in R:
    i = r["id"]
    if fl(r, "dur") < 1: bad["wav が 1 秒未満"].add(i); continue
    if fl(r, "p95_db") < -55: bad["ほぼ無音（95 パーセンタイル < -55 dB）"].add(i)
    if int(r["n_tr"]) == 0: bad["書き起こしなし"].add(i)
    if int(r["n_vad"]) == 0: bad["VAD なし"].add(i)
    if r["tr_end"] and fl(r, "tr_end") > fl(r, "dur") + 1: bad["書き起こしが wav より長い"].add(i)
    if r["own_vad_db"] and r["nonvad_db"] and fl(r, "own_vad_db") - fl(r, "nonvad_db") < 10: bad["VAD 内外の音量差 < 10 dB"].add(i)
md5 = collections.defaultdict(list)
for r in R:
    if r["md5"] and r["id"] not in bad["ほぼ無音（95 パーセンタイル < -55 dB）"]: md5[r["md5"]].append(r["id"])
dup = [v for v in md5.values() if len(v) > 1]
for v in dup: bad["最初の 60 秒が別のファイルと同じ"].update(v)
for k, v in bad.items(): print(f"  {k}: {len(v)}  例 {sorted(v)[:3]}")
ns = sum(int(r["n_tr"] or 0) for r in R if r["id"] not in bad["ほぼ無音（95 パーセンタイル < -55 dB）"]); nd = sum(int(r["n_dead"] or 0) for r in R if r["id"] not in bad["ほぼ無音（95 パーセンタイル < -55 dB）"])
print(f"無音でないファイルの書き起こし区間 {ns}  うち音のない区間 {nd}（{100*nd/max(ns,1):.1f}%）")
g = collections.defaultdict(list)
for r in R: g[r["id"].rsplit("_P", 1)[0]].append(r)
print("会話ごとの参加者数:", dict(collections.Counter(len(v) for v in g.values())))
drop = set().union(*[bad[k] for k in ("wav が 1 秒未満", "ほぼ無音（95 パーセンタイル < -55 dB）", "書き起こしなし", "最初の 60 秒が別のファイルと同じ")])
ok = [v for v in g.values() if len(v) == 2 and not any(x["id"] in drop for x in v)]
print(f"使える組 {len(ok)}／{len(g)}  時間 {sum(min(fl(x,'dur') for x in v) for v in ok)/3600:.1f}  区間 {sum(int(x['n_tr']) for v in ok for x in v)}")
diff = sorted(fl(r, "own_vad_db") - fl(r, "nonvad_db") for r in R if r["own_vad_db"] and r["nonvad_db"] and r["id"] not in drop)
print(f"VAD 内外の音量差（dB）: 10% {diff[len(diff)//10]:.1f}  中央値 {st.median(diff):.1f}  90% {diff[9*len(diff)//10]:.1f}")
print("会社（V）ごと 全体:", dict(collections.Counter(r["id"][:3] for r in R)), " 無音:", dict(collections.Counter(i[:3] for i in bad["ほぼ無音（95 パーセンタイル < -55 dB）"])))
