#!/usr/bin/env python
"""CEJC の学習データを会話ごとに 2 つに分け，片方で学習した音声認識でもう片方を認識するためのデータを作る（2026-12-15）．
目的：文字のモデルを「音声認識の誤りを含む文字」で学習するため．学習データ全体で学習したモデルで学習データを認識すると，
  誤りが評価データ（CER 約 28%）よりずっと少ない（学習データで約 11%）ので，学習に使っていない半分を認識させる．
silver13 の egs2/cejc/asr1 で実行：python prep_xfold.py /autofs/diamond5/share/users/kobori/asr_xfold
作るもの（OUT/data/）：
  f{0,1}_sp/   学習用（その半分の会話の 3 通りの速さ）：wav.scp・text・tag と，統計の shape ファイルの部分集合
  f{0,1}_test/ 認識用（もう半分の会話の速さ 1.0）：wav.scp・text
  OUT/stats/feats_stats.npz（全体の正規化の統計をそのまま使う）・OUT/stats/valid/（検証の shape）
  OUT/config_f{0,1}.yaml（元のモデルの config.yaml の data・shape・stats・output_dir を書き換えたもの）
"""
import os, random, re, shutil, sys
from collections import defaultdict
import yaml

OUT = sys.argv[1]
SRC = "dump/raw/train_g_sp"; ST = "exp/asr_stats_raw_jp_g_word_sp"; EXP = "exp/asr_20261204-fujiecsj-g-blk42-sp"
conv = lambda u: "_".join(re.sub(r"^sp[0-9.]+-", "", u).split("_")[:2])   # C001_001
keys = [l.split(" ", 1)[0] for l in open(f"{SRC}/wav.scp")]
n = defaultdict(int)
for k in keys: n[conv(k)] += 1
cs = sorted(n); random.Random(1215).shuffle(cs)
fold, tot = {}, [0, 0]
for c in sorted(cs, key=lambda c: -n[c]):          # 大きい会話から，少ない方へ入れる
    f = 0 if tot[0] <= tot[1] else 1; fold[c] = f; tot[f] += n[c]
print("会話の数", sum(1 for c in fold if fold[c] == 0), sum(1 for c in fold if fold[c] == 1), "区間（3 通りの速さ）", tot)


def subset(src, dst, keep):
    with open(src) as fi, open(dst, "w") as fo:
        for l in fi:
            if keep(l.split(" ", 1)[0].split()[0]): fo.write(l)


os.makedirs(f"{OUT}/stats/valid", exist_ok=True)
shutil.copy(f"{ST}/train/feats_stats.npz", f"{OUT}/stats/feats_stats.npz")
for fn in ("speech_shape", "text_shape.word"): shutil.copy(f"{ST}/valid/{fn}", f"{OUT}/stats/valid/{fn}")
cfg0 = yaml.safe_load(open(f"{EXP}/config.yaml"))
for f in (0, 1):
    tr, te = f"{OUT}/data/f{f}_sp", f"{OUT}/data/f{f}_test"
    os.makedirs(tr, exist_ok=True); os.makedirs(te, exist_ok=True)
    intr = lambda u: fold[conv(u)] == f
    inte = lambda u: fold[conv(u)] != f and not u.startswith("sp")
    for fn in ("wav.scp", "text", "tag"): subset(f"{SRC}/{fn}", f"{tr}/{fn}", intr)
    for fn in ("wav.scp", "text"): subset(f"{SRC}/{fn}", f"{te}/{fn}", inte)
    for fn in ("speech_shape", "text_shape.word"): subset(f"{ST}/train/{fn}", f"{tr}/{fn}", intr)
    cfg = dict(cfg0)
    cfg["output_dir"] = f"{OUT}/exp/asr_f{f}"
    cfg["train_shape_file"] = [f"{tr}/speech_shape", f"{tr}/text_shape.word"]
    cfg["valid_shape_file"] = [f"{OUT}/stats/valid/speech_shape", f"{OUT}/stats/valid/text_shape.word"]
    cfg["train_data_path_and_name_and_type"] = [[f"{tr}/wav.scp", "speech", "kaldi_ark"], [f"{tr}/text", "text", "text"], [f"{tr}/tag", "tag_label", "text_int"]]
    cfg["valid_data_path_and_name_and_type"] = [[f"{OUT}/data/dev_gark/{x}", nm, ty] for x, nm, ty in
                                                (("wav.scp", "speech", "kaldi_ark"), ("text", "text", "text"), ("tag", "tag_label", "text_int"))]
    cfg["normalize_conf"] = dict(cfg0["normalize_conf"], stats_file=f"{OUT}/stats/feats_stats.npz")
    yaml.safe_dump(cfg, open(f"{OUT}/config_f{f}.yaml", "w"), allow_unicode=True, sort_keys=False)
    print(f"f{f}：学習 {sum(1 for _ in open(tr + '/wav.scp'))} 区間・認識 {sum(1 for _ in open(te + '/wav.scp'))} 区間")
os.makedirs(f"{OUT}/data/dev_gark", exist_ok=True)
for fn in ("wav.scp", "text", "tag"): shutil.copy(f"dump/raw/dev_gark/{fn}", f"{OUT}/data/dev_gark/{fn}")
print("init_param", cfg0.get("init_param"))
