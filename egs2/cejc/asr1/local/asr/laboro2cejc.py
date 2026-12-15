"""12/4：LaboroTVSpeech の書き起こし（語+品詞）を CEJC の言語モデル用の形（1 文字ずつ空白区切り，フィラーは (F … )）に直す．
python laboro2cejc.py <text.csv> > 出力
"""
import sys, unicodedata
for l in open(sys.argv[1]):
    k, t = l.rstrip("\n").split(",", 1)
    out = []
    for m in t.split():
        w, _, p = m.rpartition("+")
        w = unicodedata.normalize("NFKC", w) if any("！" <= c <= "～" for c in w) else w   # 全角英数字は半角に（CEJC の文字一覧に合わせる）
        cs = [c for c in w if c not in "。、，．！？・▁ "]
        if not cs:
            continue
        out += ["(F"] + cs + [")"] if p == "フィラー" else cs
    if out:
        print(f"laboro_{k}", " ".join(out))
