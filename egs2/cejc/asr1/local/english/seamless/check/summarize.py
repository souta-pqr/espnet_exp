"""check_shards.py の結果をまとめる：不備のあるファイル・会話の組み・音量と VAD の食い違い・相手の声の入り込み"""
import sys, csv, collections, statistics as st
R = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))
fl = lambda r, k: float(r[k]) if r[k] not in ("", None) else None
print(f"参加者ファイル {len(R)} 件（tar {len({r['tar'] for r in R})} 本）")
print("そろい具合:", collections.Counter((r["has_json"], r["has_wav"], r["has_mp4"], r["has_npz"]) for r in R))
print("エラー:", [ (r["id"], r["err"]) for r in R if r["err"]][:10])
W = [r for r in R if r["has_wav"] == "1" and r["dur"]]
print("sr・ch・形式:", collections.Counter((r["sr"], r["ch"], r["fmt"]) for r in W))
d = [fl(r, "dur") for r in W]; print(f"長さ（秒） 合計 {sum(d)/3600:.1f} 時間  中央値 {st.median(d):.0f}  最小 {min(d):.1f}  最大 {max(d):.0f}")
bad = collections.defaultdict(list)
for r in R:
    if r["has_wav"] != "1": bad["wav なし"].append(r["id"]); continue
    if r["has_json"] != "1": bad["json なし"].append(r["id"])
    if not r["dur"] or fl(r, "dur") < 1: bad["wav が 1 秒未満"].append(r["id"]); continue
    if fl(r, "p95_db") < -55: bad["ほぼ無音（95 パーセンタイルの音量 < -55 dB）"].append(r["id"])
    if fl(r, "silent_frac") > 0.9: bad["90% 以上が -60 dB 未満"].append(r["id"])
    if fl(r, "clip_frac") > 0.001: bad["クリップ 0.1% 超"].append(r["id"])
    if r["has_json"] == "1":
        if int(r["n_tr"] or 0) == 0: bad["書き起こしなし"].append(r["id"])
        if int(r["n_vad"] or 0) == 0: bad["VAD なし"].append(r["id"])
        if r["tr_end"] and fl(r, "tr_end") > fl(r, "dur") + 1: bad["書き起こしが wav より長い"].append(r["id"])
        if r["vad_end"] and fl(r, "vad_end") > fl(r, "dur") + 1: bad["VAD が wav より長い"].append(r["id"])
        if r["own_vad_db"] and r["nonvad_db"] and fl(r, "own_vad_db") - fl(r, "nonvad_db") < 10: bad["VAD 内外の音量差 < 10 dB"].append(r["id"])
for k, v in bad.items(): print(f"{k}: {len(v)} 件  例 {v[:4]}")
# 会話の組み（同じ V・S・I）
g = collections.defaultdict(list)
for r in R: g[r["id"].rsplit("_P", 1)[0]].append(r)
c = collections.Counter(len(v) for v in g.values()); print("会話ごとの参加者数:", dict(c))
pairs = [v for v in g.values() if len(v) == 2 and all(x["has_wav"] == "1" and x["has_json"] == "1" for x in v)]
print(f"2 人とも wav と json がある会話 {len(pairs)}  時間 {sum(min(fl(x,'dur') for x in v) for v in pairs)/3600:.1f}")
dd = [abs(fl(v[0], "dur") - fl(v[1], "dur")) for v in pairs]; print(f"組の 2 本の長さの差 中央値 {st.median(dd):.2f} 秒  最大 {max(dd):.1f}")
diff = [fl(r, "own_vad_db") - fl(r, "nonvad_db") for r in W if r["own_vad_db"] and r["nonvad_db"]]
q = sorted(diff); print(f"VAD 内外の音量差（dB）: 10% {q[len(q)//10]:.1f}  中央値 {st.median(q):.1f}  90% {q[9*len(q)//10]:.1f}")
print("会社（V）ごとの数:", collections.Counter(r["id"][:3] for r in R))
