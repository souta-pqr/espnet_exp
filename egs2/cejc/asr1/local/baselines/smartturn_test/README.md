# smartturn_test：Smart Turn の日本語のテストデータでの評価（2026-11-30）

Smart Turn v3.2 のテストデータ（pipecat-ai/smart-turn-data-v3.2-test，CC BY 4.0）の日本語 834 件で，各方式を測ったもの．

- `dl.sh`：テストデータを落とす
- `run_dump_ja*.sh`：末尾に 1 秒の無音を足して，CEJC と同じ逐次入力の枠組みで流しスコアを書き出す（`_st`：Smart Turn，`_et`：Easy Turn，`_noise`：約 −60 dB の雑音を足した 200 件）
- `st_ja_metrics.py`：最後の無音の最初のスコアで 2 値の評価をする（CEJC の `paper_metrics.py` と同じ決め方）
- `st_ja_native.py`：Smart Turn を公式と同じ使い方（クリップの最後の 8 秒を 1 回）で測る

テストデータの音声は含まない．
