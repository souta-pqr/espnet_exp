# english：英語での確認（2026-11-27〜）

## libri：LibriSpeech（朗読）

- `label/`：LibriSpeech の区間末に大規模言語モデルで完了・継続のラベルを付ける（`libri_llm.py`・`libri_prep.py`・`libri_seg.py`．`run_libri_*.sh` は試しと本番）
- `asr/`：英語の音声認識（contextual block conformer＋transducer）を学習する（silver13 の `egs2/libri_epd/asr1`．asr.sh は ESPnet のもの）
- `encac/`：英語の提案手法．`enc_plug.py` で Whisper のエンコーダにも替えられる（12/10）．`export_encac_whisper.py`：逐次処理のプログラムが読む形に書き出す
- `eval/`：評価．`make_pad.py`：区間末に 5 秒の無音を足す．`rt_pick_x.py`：開発データで決め方を選ぶ．`rt_pct_en_1206.py`：パーセンタイルと応答しなかった割合．`text_only_cls.py`：文字だけの分類器

## seamless：Meta の Seamless Interaction（会話）

- `check/`：音声と書き起こしを落として点検する（`dl_audio_meta.py`・`check_*.py`・`summarize*.py`），評価データ・学習データを作る（`build_eval*.py`・`make_train_gs_si.py`），学習と評価の流れ（`run_si_chain*.sh`）
- `label/`：英語の会話向けのプロンプト（`system_en_dlg.txt`．例は作例）と items の作り方（`make_items_en.py`），答えのまとめ（`merge_si.py`）
- `eval/`：比較手法と提案手法の書き出し・評価（`run_si_*.sh`）．`ft_base/`：比較手法（VAP 2 チャネル・1 チャネル，Smart Turn）を提案手法と同じ学習データで学び直す（12/14）
- `asr/`：Seamless Interaction の会話で音声認識を学習する（`run_si_asr_all_*.sh`）．`gpu_yield_1212.sh`：共用の GPU を他の人が使う間は止める

データ（音声・書き起こし．Seamless Interaction は CC BY-NC 4.0）・ラベル・重みは含まない．
