# text_ctx：正解の書き起こしでの上限と過去の文脈（2026-12-11〜）

silver13 の `~/2026/work/text_ctx/` と，silver12 の `/autofs/diamond5/share/users/kobori/text_ctx_s12/`（`silver12/` に実行したもの）で使ったもの．

## モデル

- `text_ctx.py`：書き起こしの文字から完了・継続・相槌を当てる ModernBERT（llm-jp-modernbert-base）．過去の区間を文字のまま（`--raw K`）・圧縮したベクトル（`--cmp M --group G`）で入れる．
  - `--gate 1`：圧縮ベクトルに 0 から学ぶゲート tanh(g) を掛ける（12/12）
  - `--pool cls|mean|mem`・`--nmem`・`--ctx_layers`：圧縮の取り出し方（12/13）
  - `--init`：`text_ctx_pre.py`・`text_ctx_dapt.py` で事前学習した重みから始める
  - `--eval_text`：評価データの文字を音声認識の結果に置き換える（学習は正解のまま．12/12）
  - `--nospk 1`：「自分:」「相手:」の印を外す．`--only self|other`：過去の区間を片方の話者だけにする（12/14）
- `text_ctx_pre.py`：圧縮器を「元の文を復元する」学習で先に学ばせる（ICAE・RetroMAE にならう．12/13）
- `text_ctx_dapt.py`：ModernBERT を話し言葉の書き起こし（CEJC の学習データ，CSJ）で隠した語を当てる学習を続ける（12/14）

## 分析

- `split_uo.py`・`split_uo3.py`：評価データを，gemma に発話の文字だけを見せた答え（`../label/relabel_g/make_items_cejc_uttonly.py`）で分け，部分ごとの正解率を出す
- `split_f1.py`：クラスごとの precision・recall・F1 と macro F1（12/14）

## 実行したもの

- `run_text_ctx_121*.sh`：silver13 の条件の一覧（日付と内容は各ファイルの頭）
- `silver12/run_text_ctx_s12_*.sh`：silver12 で流したもの．`copy_s12_*.sh`：silver12 の結果を silver13 に写す

データ（CEJC の書き起こし）・学習した重み・予測は含まない．
