import csv, collections
R = {r["id"]: r for r in csv.DictReader(open("shards_dev0000.tsv"), delimiter="\t")}
f = lambda r, k: float(r[k]) if r[k] else None
sil = {k for k, r in R.items() if f(r, "p95_db") < -55}
print("ほぼ無音の件の（書き起こしあり, VADあり）:", collections.Counter((int(R[k]["n_tr"]) > 0, int(R[k]["n_vad"]) > 0) for k in sil))
print("ほぼ無音で書き起こしがある件（語数・VAD 秒・p95）:", [(k, R[k]["n_words"], R[k]["vad_sec"], R[k]["p95_db"]) for k in sil if int(R[k]["n_tr"]) > 0][:8])
g = collections.defaultdict(list)
for k in R: g[k.rsplit("_P", 1)[0]].append(k)
print("組のうち無音の人数:", dict(collections.Counter(sum(x in sil for x in v) for v in g.values() if len(v) == 2)))
ok = [v for v in g.values() if len(v) == 2 and not any(x in sil for x in v) and all(int(R[x]["n_tr"]) > 0 and int(R[x]["n_vad"]) > 0 for x in v)]
print(f"2 人とも音声・書き起こし・VAD がある組 {len(ok)}  {sum(f(R[v[0]], 'dur') for v in ok) / 3600:.1f} 時間")
print("3 人の会話:", [v for v in g.values() if len(v) == 3])
lo = sorted((round(f(r, "own_vad_db") - f(r, "nonvad_db"), 1), k) for k, r in R.items() if r["own_vad_db"] and r["nonvad_db"] and k not in sil)[:5]
print("VAD 内外の差が小さい 5 件:", lo)
mid = [k for k, r in R.items() if k not in sil and f(r, "silent_frac") > 0.5]
print("無音ではないが半分以上が -60 dB 未満:", len(mid), [(k, R[k]["silent_frac"], R[k]["vad_sec"], R[k]["dur"]) for k in mid[:5]])
