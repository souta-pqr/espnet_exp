#!/bin/bash
# 2026-12-08（ユーザ了承「はい、それで進めていいです」）：Seamless の提案手法の学習データを増やす．silver3 から．
#   今の train（filelist_train2000．2,000 組）と重ならない naturalistic train の 2,000 組を選び，音声と書き起こし・VAD を落とす
#   → 不備を調べる（check_nat16k.py）→ 学習データを作る（build_eval_nat.py → seamless_eval/nat_train2）→ ラベル付けの items を作る
# 起動：setsid nohup bash prep_train_add_1208.sh > prep_train_add_1208.log 2>&1 < /dev/null &
set -eu
C=/autofs/diamond5/share/users/kobori/seamless_check; S=/autofs/diamond5/share/users/kobori/seamless_interaction
E=/autofs/diamond5/share/users/kobori/seamless_eval; L=$E/label
cd $C
python3 -I - $S/filelist.csv $S/filelist_train2000.csv $S/filelist_train_add2000.csv <<'EOF'
import sys, csv, random, collections
fl, old, out = sys.argv[1:4]
R = [r for r in csv.DictReader(open(fl)) if r["label"] == "naturalistic" and r["split"] == "train"]
used = {r["file_id"].rsplit("_P", 1)[0] for r in csv.DictReader(open(old))}
g = collections.defaultdict(list)
for r in R: g[r["file_id"].rsplit("_P", 1)[0]].append(r)
cand = sorted(p for p, v in g.items() if len(v) == 2 and p not in used)
pick = random.Random(1208).sample(cand, 2000)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(R[0].keys())); w.writeheader()
    for p in sorted(pick): w.writerows(sorted(g[p], key=lambda r: r["file_id"]))
print("候補", len(cand), "組．選んだ", len(pick), "組", flush=True)
EOF
echo "=== $(date) 落とす"
python3 -I dl_audio_meta.py $S/filelist_train_add2000.csv $S/nat16k_add train > dl_train_add2000.log 2>&1
tail -n 1 dl_train_add2000.log
echo "=== $(date) 不備を調べる"
python3 -I check_nat16k.py $S/nat16k_add/train nat16k_add_train.tsv > check_nat16k_add_train.log 2>&1
echo "=== $(date) 学習データを作る"
python3 -I build_eval_nat.py $S/nat16k_add/train nat16k_add_train.tsv $E/nat_train2 > build_eval_nat_train2.log 2>&1
cat build_eval_nat_train2.log
python3 -I $L/make_items_en.py $E/nat_train2 $L/items_nat_train2.jsonl
echo "items $(wc -l < $L/items_nat_train2.jsonl) 件"
echo "=== $(date) 終わり"; touch prep_train_add_1208.done
