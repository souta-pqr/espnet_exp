"""LibriSpeech train-clean-100 の発話区間末から，〇〇との一致率を測る 150 件を選ぶ（2026-11-30．gemma の答えと句読点は見せない）"""
import json, random
L = [json.loads(l) for l in open("tc100.jsonl")]
random.seed(20261130); S = random.sample(L, 150)
json.dump([s["id"] for s in S], open("check150_ids.json", "w"))
for k, s in enumerate(S):
    b = s["before"].split()[-35:]; a = s["after"].split()[:15]
    print(f"{k}\t{' '.join(b)} <PAUSE> {' '.join(a)}")
