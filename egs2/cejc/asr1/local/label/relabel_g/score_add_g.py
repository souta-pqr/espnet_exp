#!/usr/bin/env python
"""「どちらでもよい」（交替任意）を加えたプロンプト（system_add_g）の結果を人手正解 1,000 件と比べる（2026-12-04）．
  python score_add_g.py out.jsonl        # 復号した gen_label.py の出力
人手正解は完了 1／継続 0 の 2 値．答えの読み取りは run_gold.parse_response に「どちらでもよい」を足したもの．
比べる相手：同じ gemma の 2 値の版（full_e/gemma-4-31B-it-think.add_e.tsv．922 件は 0.868）．
"""
import collections
import json
import re
import sys

R = "/autofs/diamond5/share/users/kobori/relabel"
W = ("はい", "どちらでもよい", "いいえ", "相槌")


def parse(text):
    if text is None:
        return None
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    lines = [ln for ln in lines if "判定: はい または" not in ln and "以下の1行だけを出力" not in ln
             and "のいずれかで答えよ" not in ln and "のどれかに当てはまれば" not in ln]
    c = "\n".join(lines)
    pat = "(はい|どちらでもよい|いいえ|相槌)"
    m = re.search(rf"^判定\s*[:：]\s*{pat}\s*$", c, flags=re.M) or re.search(rf"^{pat}\s*$", c, flags=re.M)
    if not m:
        for ln in lines[:3]:
            m = re.search(pat, ln)
            if m:
                break
    return m.group(1) if m else None


gold = {}; route = {}
for l in open(f"{R}/gold1000_prompts.jsonl", encoding="utf-8"):
    r = json.loads(l); gold[r["line_no"]] = r["gold"]; route[r["line_no"]] = r["route"]
old = {}
for l in open(f"{R}/full_e/gemma-4-31B-it-think.add_e.tsv", encoding="utf-8"):
    p = l.rstrip("\n").split("\t")
    if len(p) == 2 and p[0].isdigit():
        old[int(p[0])] = p[1]
out = {}; ntok = []; fin = collections.Counter()
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l); out[r["line_no"]] = parse(r["final"]); ntok.append(r["ntok"]); fin[r["finish"]] += 1
print(f"件数 {len(out)}．読めなかった {sum(v is None for v in out.values())}．打ち切り {fin}．出力トークン 最大 {max(ntok)}")
for rt in ("llm", "rule_nextdiff"):
    ks = [k for k in out if route[k] == rt]
    print(f"\n== {rt}（{len(ks)} 件）：人手正解 × 答え")
    tab = collections.Counter((gold[k], out[k]) for k in ks)
    print("人手\\答え\t" + "\t".join(W) + "\t読めず")
    for g, nm in ((1, "完了"), (0, "継続")):
        print(nm + "\t" + "\t".join(str(tab[(g, w)]) for w in W) + f"\t{tab[(g, None)]}")
    # 「どちらでもよい」を除いた区間で，はい＝完了・いいえ＝継続の一致率（2 値の版と同じ区間でも）
    two = [k for k in ks if out[k] in ("はい", "いいえ")]
    acc = sum((out[k] == "はい") == (gold[k] == 1) for k in two) / max(len(two), 1)
    print(f"どちらでもよい を除いた {len(two)} 件の一致率 {acc:.3f}")
    ko = [k for k in two if k in old]
    if ko:
        print(f"  同じ {len(ko)} 件での 2 値の版の一致率 {sum((old[k] == 'はい') == (gold[k] == 1) for k in ko) / len(ko):.3f}")
    eh = [k for k in ks if out[k] == "どちらでもよい"]
    if eh:
        print(f"どちらでもよい {len(eh)} 件（{len(eh) / len(ks):.1%}）の 2 値の版の答え：{collections.Counter(old.get(k) for k in eh)}")
