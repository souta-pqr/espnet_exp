# asr：CEJC の音声認識の誤りを減らす（2026-12-04〜）

silver13 の `~/2025/espnet/egs2/cejc/asr1/` で使ったもの．設定は `../../myconf/` の `train_asr_pureasr_conformer_blk42_{csjpre,csjft_g,fujiecsj_g}.yaml`・`train_lm_lstm1024.yaml`．

## 言語モデルの浅い組み合わせ（効かなかった）

- `kobori_lm_1204.sh`：文字の言語モデル（LSTM 2 層 1024）を CEJC の書き起こし／CEJC＋LaboroTVSpeech で学習する．`laboro2cejc.py`：LaboroTVSpeech の書き起こしを CEJC の形に直す
- `kobori_lmdec_1204_s13.sh`：開発データ 3,000 区間で重みを選ぶ．`cer_lm.py`：誤り率

## CSJ のエンコーダから学び直す

- `csj_prep.py`：CSJ を Kaldi 形式に直す（CEJC の文字一覧にない字の区間を除く）
- `kobori_csj*_1204.sh`・`kobori_csjcut*_1204.sh`：CSJ での事前学習の準備（途中でやめた．切り出しは flac.ark にまとめて書く形に直した）
- `make_g_ark_1204.py`・`make_train_g_sp_s13.py`：CEJC の学習データ（速度 3 通り）と開発データを flac.ark にまとめる
- `kobori_fujieft_1204.sh`：藤江先生の CSJ のモデル（fujie/espnet_asr_csj_writ_aux_cbs_transducer_081616_hop132）のエンコーダを初期値にして CEJC で学び直す

## xfold：学習データを 2 つに分けて互いに認識する（12/15〜）

- `xfold/prep_xfold.py`：学習データを会話ごとに 2 つに分け，学習・認識のデータと設定を作る
- `xfold/run_xfold_1215.sh`：片方で学習した音声認識でもう片方を認識し，音声認識の誤りを含む学習データの文字を作る（文字のモデルを誤りに強くするため）．`xfold/cer.py`：CER

音声・書き起こし・重みは含まない．
