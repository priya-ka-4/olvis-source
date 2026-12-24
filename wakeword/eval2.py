"""Fair re-test on the CLEAN test set (data/real_test2): Whisper vs trained v1 vs trained v2.

- Pri's positives / look-alikes: data/real_test2 (never used for training or threshold choice)
- Pri's 1-minute talk: data/real/neg_talk (never used for training)
- False alarms/hour: LibriSpeech test speakers 20-39 (Whisper number reused from the first run: same audio)
"""
import json
import sys
import time

import numpy as np
import torch

import pipeline as P

ROOT, DATA = P.ROOT, P.DATA
T2 = DATA / "real_test2"
pos_files = sorted((T2 / "pos").glob("*.wav"))
conf_files = sorted((T2 / "neg_confusable").glob("*.wav"))
talk = P.read_wav(DATA / "real" / "neg_talk" / "talk_01.wav")
pad = np.zeros(int(0.5 * P.SR), np.int16)
test_streams = [np.load(P.FEAT / f"libri_{i:02d}.npy") for i in range(20, 40)]
libri_hours = sum(len(s) for s in test_streams) * 0.08 / 3600
talk_emb = P.embed_stream(talk)
pos_emb = [P.embed_stream(np.concatenate([pad, P.read_wav(f), pad])) for f in pos_files]
conf_emb = [P.embed_stream(np.concatenate([pad, P.read_wav(f), pad])) for f in conf_files]

res = {"n_pos": len(pos_files), "n_conf": len(conf_files), "libri_hours": round(libri_hours, 2)}
for name, pt, thr in (("trained_v1", "hey_olvis_v1.pt", 0.75), ("trained_v2", "hey_olvis.pt",
                                                                  json.loads((ROOT / "hey_olvis.json").read_text())["threshold"])):
    m = P.make_model(); m.load_state_dict(torch.load(ROOT / pt)); m.eval()
    ps = np.array([P.scores_stream(m, e).max() for e in pos_emb])
    cs = np.array([P.scores_stream(m, e).max() for e in conf_emb])
    ls = [P.scores_stream(m, s) for s in test_streams]
    ts = P.scores_stream(m, talk_emb)
    sweep = []
    for t in list(np.arange(0.05, 0.95, 0.05)) + [0.95, 0.97, 0.98, 0.99, 0.995, 0.999]:
        sweep.append({"thr": float(t), "recall": float((ps >= t).mean()), "confusable": int((cs >= t).sum()),
                      "fa_per_hour": sum(P.count_triggers(s, t) for s in ls) / libri_hours,
                      "fa_talk": P.count_triggers(ts, t)})
    at = min(sweep, key=lambda r: abs(r["thr"] - thr))
    res[name] = {"threshold_from_validation": thr, "at_threshold": at, "sweep": sweep,
                 "pos_scores": ps.round(3).tolist()}
    print(name, json.dumps(at), flush=True)

# Whisper on the clean clips (LibriSpeech false-alarm rate reused: identical audio and detector)
count = P.whisper_detector()
t = time.time()
w_pos = [count(np.concatenate([pad, P.read_wav(f), pad])) > 0 for f in pos_files]
w_conf = sum(count(P.read_wav(f)) > 0 for f in conf_files)
w_talk = count(talk)
prev = json.loads((ROOT / "results_v1.json").read_text())["whisper"]
res["whisper"] = {"recall": float(np.mean(w_pos)), "confusable": int(w_conf), "fa_talk": int(w_talk),
                  "fa_per_hour": prev["fa_per_hour_librispeech"], "cpu_sec_per_audio_hour": prev["cpu_sec_per_audio_hour"],
                  "pos_hits": [bool(x) for x in w_pos]}
res["trained_cpu_sec_per_audio_hour"] = json.loads((ROOT / "results_v1.json").read_text())["trained"]["cpu_sec_per_audio_hour"]
print("whisper", json.dumps(res["whisper"]), f"({time.time() - t:.0f}s)", flush=True)
(ROOT / "results_v2.json").write_text(json.dumps(res, indent=2))
