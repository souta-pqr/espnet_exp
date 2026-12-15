"""CEJC の開発・評価データ（dev_g・eval_g の録音）の発話区間末を，判定対象の発話の文字だけを見せて gemma に判定させる items を作る（2026-12-11）．
ユーザ「LLM でその発話だけを見せて答えられそうなものと答えられそうでないもので区別してデータを作りたい」．
区間は make_items_cejc_dt.py と同じ（相槌の規則で決まる区間を除く）．前後の発話・話し手・長さ・重なり・間は渡さない．プロンプトは data/system_uttonly.txt．
  python3 -I make_items_cejc_uttonly.py data/rec_dev_eval_g.txt data/items_cejc_uo.jsonl
"""
import sys, json, collections
sys.path.insert(0, "/autofs/diamond5/share/users/kobori/relabel/scripts")
import full_items as F

R = "/autofs/diamond5/share/users/kobori/relabel"
recs = {l.strip() for l in open(sys.argv[1])}
utt = {}
for l in list(open(f"{R}/qwen3_fc_os_uttid.tsv"))[1:]:
    ln, u, _ = l.rstrip("\n").split("\t"); utt[int(ln)] = u
c = collections.Counter()
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for ln, route, h, t, p in F.iter_blocks():
        if "_".join(utt[ln].split("_")[:3]) not in recs: continue
        c[route] += 1
        if route == "rule_aizuchi": continue
        f.write(json.dumps({"line_no": str(ln), "utt": utt[ln], "user": "【判定対象発話】\n" + t.text.strip()}, ensure_ascii=False) + "\n")
print(dict(c), flush=True)
