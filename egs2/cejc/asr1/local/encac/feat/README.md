# feat：特徴量を先に作って提案手法を学習する（2026-12-04）

大学の GPGPU で提案手法を学習するため，音声の代わりに fbank を送って学習する形．ジョブの投入・送受信のスクリプトは含まない．

- `feat_dump.py`・`run_feat_gs.sh`：学習（`../train_ac.py`．CLIP=1・MAXSEC=12・CTCW>0）が読む範囲の fbank を先に作る
- `feat_data.py`：作った fbank から `train_et_data.DS` と同じ区間を切り出す．`check_feat.py`：波形から作る場合と同じ入力になるかを確かめる
- `train_ac_feat.py`：fbank から提案手法を学習する．`conf_espmk1gs.yaml`：設定
- `enc_only.py`：音声認識の重みから frontend・normalize・encoder だけを残す（送る量を減らす）
