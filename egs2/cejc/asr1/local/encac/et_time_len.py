"""Easy Turn の 1 回の判定（書き起こし 1 回＋タグ 1 回，バッチ 1）にかかる時間を，入力の長さごとに測る（2026-11-30，silver13）．
et_speed.py と同じく et_dump.py の頭を読み込む．評価データの区間の頭から L 秒を切り出し，同じ音声を crops.npz に保存する（提案手法は prop_time_len.py で同じ音声を測る）．
  python et_time_len.py <best.pt> dev_g <出力の npz>
"""
import sys, os, time, numpy as np, torch
ck, d, outz = sys.argv[1:4]
sys.argv = [sys.argv[0], ck, d, "/dev/null", "0"]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "et_dump.py")).read().split("t0 = time.time()")[0]
exec(src)
LENS, N = (1, 2, 3, 5, 8, 12), 30
rng = np.random.default_rng(0)
crops = {}
for L in LENS:
    us = [u for u in utts if seg[u][2] - seg[u][1] >= L]; print(L, len(us), flush=True)
    crops[L] = [audio(seg[u][0], seg[u][1], float(L)) for u in rng.choice(us, min(N, len(us)), replace=False)]
np.savez(outz, **{f"L{L}_{i}": x.numpy() for L in LENS for i, x in enumerate(crops[L])})
for x in crops[LENS[0]][:5]:   # 暖機
    f = E.logmel(x); E.tag_probs(m, [f], transcribe([f]))
for L in LENS:
    T = []
    for x in crops[L]:
        torch.cuda.synchronize(); a = time.time()
        f = E.logmel(x); s = transcribe([f]); E.tag_probs(m, [f], s)
        torch.cuda.synchronize(); T.append(time.time() - a)
    print(f"Easy Turn\t{L} 秒\t中央 {np.median(T) * 1000:.0f} ms\t90% {np.percentile(T, 90) * 1000:.0f} ms", flush=True)
