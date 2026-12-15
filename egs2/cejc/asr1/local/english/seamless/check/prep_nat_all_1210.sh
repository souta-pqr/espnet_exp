#!/bin/bash
# 2026-12-10 22:30（ユーザ「ナチュラルなほうはぜんぶやっていきましょう」）：Seamless Interaction の演技なしの会話の train を残りすべて落とす．silver3 から．
#   今の train（filelist_train2000・filelist_train_add2000・filelist_train_add3_4000．計 8,000 組）と重ならない 37,239 組を 10 回（b4〜b13．各約 3,724 組）に分け，
#   1 回ずつ：音声と書き起こし・VAD を落とす → 不備を調べる → seamless_eval/nat_train<b> → ラベル付けの items → 14,415 件ずつに分ける（prep_label_train3_1210.sh と同じ）
#   ラベル付けは label_queue_1210.sh が，できた回から順に新習志野・津田沼へ投げる．
#   1 回あたり 約 2 時間・約 47 GB（16 kHz・16 bit の wav）．10 回で 約 20 時間・約 470 GB（diamond5 の share）．
# 起動（silver3）：cd /autofs/diamond5/share/users/kobori/seamless_check && setsid nohup bash prep_nat_all_1210.sh > prep_nat_all_1210.log 2>&1 < /dev/null &
set -u
C=/autofs/diamond5/share/users/kobori/seamless_check; S=/autofs/diamond5/share/users/kobori/seamless_interaction
E=/autofs/diamond5/share/users/kobori/seamless_eval; L=$E/label; P=14415
cd $C || exit 1
if [ ! -e $S/filelist_train_rest_b13.csv ]; then
  python3 -I - $S/filelist.csv $S $S/filelist_train2000.csv $S/filelist_train_add2000.csv $S/filelist_train_add3_4000.csv <<'EOF' || exit 1
import sys, csv, random, collections
fl, outd, *old = sys.argv[1:]
R = [r for r in csv.DictReader(open(fl)) if r["label"] == "naturalistic" and r["split"] == "train"]
used = {r["file_id"].rsplit("_P", 1)[0] for o in old for r in csv.DictReader(open(o))}
g = collections.defaultdict(list)
for r in R: g[r["file_id"].rsplit("_P", 1)[0]].append(r)
cand = sorted(p for p, v in g.items() if len(v) == 2 and p not in used)
random.Random(1211).shuffle(cand)
print("使用済み", len(used), "組．残り", len(cand), "組", flush=True)
for b in range(10):
    pick = sorted(cand[b::10])
    with open(f"{outd}/filelist_train_rest_b{b + 4}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(R[0].keys())); w.writeheader()
        for p in pick: w.writerows(sorted(g[p], key=lambda r: r["file_id"]))
    print(f"b{b + 4}", len(pick), "組", flush=True)
EOF
fi
for b in $(seq 4 13); do
  [ -e prep_nat_train$b.done ] && continue
  echo "=== $(date) b$b 落とす"
  nice python3 -I dl_audio_meta.py $S/filelist_train_rest_b$b.csv $S/nat16k_add$b train > dl_train_rest_b$b.log 2>&1 || { echo "b$b 落とせなかった"; exit 1; }
  tail -n 1 dl_train_rest_b$b.log
  nice python3 -I check_nat16k.py $S/nat16k_add$b/train nat16k_add${b}_train.tsv > check_nat16k_add${b}_train.log 2>&1 || exit 1
  nice python3 -I build_eval_nat.py $S/nat16k_add$b/train nat16k_add${b}_train.tsv $E/nat_train$b > build_eval_nat_train$b.log 2>&1 || exit 1
  tail -n 2 build_eval_nat_train$b.log
  python3 -I $L/make_items_en.py $E/nat_train$b $L/items_nat_train$b.jsonl || exit 1
  T=$(wc -l < $L/items_nat_train$b.jsonl); n=$(((T + P - 1) / P))
  for ((i = 0; i < n; i++)); do sed -n "$((i * P + 1)),$(((i + 1) * P))p" $L/items_nat_train$b.jsonl > $L/items_si_t${b}_$i.jsonl; done
  echo $n > $L/nchunks_t$b
  touch prep_nat_train$b.done; echo "=== $(date) b$b items $T 件・$n 本"
done
echo "=== $(date) すべて落とした"
