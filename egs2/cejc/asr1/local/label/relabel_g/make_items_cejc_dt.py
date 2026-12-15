"""CEJC の開発・評価データ（dev_g・eval_g の録音）の発話区間末を，「交替任意」入りのプロンプト（system_add_i.txt）で付け直す items を作る（2026-12-09）．
相槌の規則で決まる区間（rule_aizuchi）を除き，llm と rule_nextdiff の区間をすべて入れる（今の tag と同じく gemma が両方を判定した）．
user プロンプトは full_items.py と同じ（items_gold1000 と同じ作り方．重なる区間で文字列が一致するかも確かめる）．
  python3 -I make_items_cejc_dt.py data/rec_dev_eval_g.txt data/items_cejc_dt.jsonl
"""
import sys, json, collections
sys.path.insert(0, "/autofs/diamond5/share/users/kobori/relabel/scripts")
import full_items as F

R = "/autofs/diamond5/share/users/kobori/relabel"
recs = {l.strip() for l in open(sys.argv[1])}
utt = {}
for l in list(open(f"{R}/qwen3_fc_os_uttid.tsv"))[1:]:
    ln, u, _ = l.rstrip("\n").split("\t"); utt[int(ln)] = u
gold = {int(json.loads(l)["line_no"]): json.loads(l)["user"] for l in open(f"{F.SHARE}/citgpu/relabel_g/data/items_gold1000.jsonl")}
d = F.detector(); c = collections.Counter()
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for ln, route, h, t, p in F.iter_blocks():
        if "_".join(utt[ln].split("_")[:3]) not in recs: continue
        c[route] += 1
        if route == "rule_aizuchi": continue
        u = d.make_prompt(h, t, p)
        if ln in gold: c["gold と一致" if gold[ln] == u else "gold と不一致"] += 1
        f.write(json.dumps({"line_no": str(ln), "user": u}, ensure_ascii=False) + "\n")
print(dict(c), flush=True)
