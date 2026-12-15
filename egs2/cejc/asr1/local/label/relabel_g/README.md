# relabel_g：gemma-4-31B-it でのラベル付け（2026-12-04〜）

大学の GPGPU（津田沼・新習志野）で gemma-4-31B-it に発話区間末を判定させたもの．ジョブの投入・データの送受信のスクリプトは含まない．

- `gen_label.py`：items（jsonl）とシステムプロンプトから，gemma の答えを書き出す（`../relabel_llm/run_full.py` と同じ描画・貪欲デコード）
- `make_items_cejc_dt.py`：「交替任意」入りのプロンプトで付け直す開発・評価データの items を作る（12/9）
- `make_items_cejc_uttonly.py`：判定する発話の文字だけを見せる items を作る（前後の発話・話し手・長さ・間なし．12/11）
- `score_add_g.py`：「どちらでもよい」（交替任意）を加えたプロンプトの答えを，人手で付けた 1,000 件と比べる
- `prompts/system_add_*.txt`：交替任意を加えたプロンプト（g〜k．`.ctx_1209` は文脈の書き方を変えた版）．`prompts/system_uttonly.txt`：発話の文字だけで答えさせるプロンプト

プロンプトの例はすべて作例．items（CEJC の書き起こし）と答えは含まない．
