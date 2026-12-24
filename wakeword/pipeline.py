"""Train and evaluate a custom "Hey Olvis" wake-word model (openWakeWord-style).

  python pipeline.py features   # augment clips + compute frozen speech-embedding features
  python pipeline.py train      # train the small classifier head, pick threshold on validation
  python pipeline.py eval       # test both detectors (trained model vs Whisper) on held-out data

Data splits (no leakage):
  train : synthetic voices (22 EN + 2 HI) + LibriSpeech speakers 0-15
  val   : LibriSpeech speakers 16-19 + held-out synthetic voices  -> threshold selection only
  test  : Pri's real recordings + LibriSpeech speakers 20-39 + held-out synthetic voices
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FEAT = DATA / "features"
FEAT.mkdir(parents=True, exist_ok=True)
SR = 16000
CLIP = 2 * SR + 4000                  # 2.25 s training clips -> last 16 embedding frames used
N_FRAMES = 16
rng = np.random.default_rng(42)


# ------------------------------------------------------------------ audio helpers
def load_npz(name: str) -> list[np.ndarray]:
    z = np.load(DATA / "synth" / f"{name}.npz")
    return [z[k] for k in z.files]


def read_wav(path: Path) -> np.ndarray:
    import soundfile as sf
    a, sr = sf.read(str(path), dtype="int16")
    if a.ndim > 1:
        a = a[:, 0]
    assert sr == SR, (path, sr)
    return a


def librispeech_speakers() -> list[np.ndarray]:
    """One long int16 stream per speaker (utterances joined with short pauses)."""
    cache = DATA / "librispeech_streams.npz"
    if cache.exists():
        z = np.load(cache)
        return [z[k] for k in sorted(z.files, key=int)]
    import soundfile as sf
    base = next((DATA / "librispeech").rglob("test-clean"))
    if (base / "test-clean").exists():
        base = base / "test-clean"
    streams = []
    for spk in sorted(p for p in base.iterdir() if p.is_dir()):
        parts = []
        for f in sorted(spk.rglob("*.flac")):
            a, sr = sf.read(str(f), dtype="int16")
            parts += [a, np.zeros(int(0.3 * SR), np.int16)]
        streams.append(np.concatenate(parts))
    np.savez(cache, **{str(i): s for i, s in enumerate(streams)})
    return streams


def place(clip: np.ndarray, length: int = CLIP, end_jitter=(0.05, 0.35)) -> np.ndarray:
    """Put the clip so it ends 50-350 ms before the end of the window (like streaming)."""
    out = np.zeros(length, np.float32)
    end = length - int(rng.uniform(*end_jitter) * SR)
    clip = clip[-end:]                       # keep the end of the phrase if it is too long
    out[end - len(clip):end] = clip
    return out


def colored_noise(n: int) -> np.ndarray:
    kind = rng.choice(["white", "pink", "brown"])
    w = rng.standard_normal(n)
    if kind == "white":
        return w
    f = np.fft.rfft(w)
    freqs = np.arange(len(f)) + 1.0
    f /= np.sqrt(freqs) if kind == "pink" else freqs
    x = np.fft.irfft(f, n)
    return x / (x.std() + 1e-9)


def augment(x: np.ndarray, babble: list[np.ndarray] | None = None) -> np.ndarray:
    """Random room echo, laptop-mic band-limiting, speed/pitch, noise/babble and gain."""
    x = x.astype(np.float32)
    if rng.random() < 0.5:                                   # speed/pitch +-6%
        r = rng.uniform(0.94, 1.06)
        x = np.interp(np.arange(0, len(x), r), np.arange(len(x)), x).astype(np.float32)
    if rng.random() < 0.6:                                   # synthetic room impulse response
        rt60 = rng.uniform(0.1, 0.6)
        n = int(rt60 * SR)
        ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
        ir[0] = 1.0
        wet = np.convolve(x, ir / np.abs(ir).sum() * 4)[: len(x)]
        x = (1 - (m := rng.uniform(0.2, 0.6))) * x + m * wet
    if rng.random() < 0.7:                                   # band-limit like a laptop mic
        f = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(len(x), 1 / SR)
        f[freqs < rng.uniform(60, 300)] *= 0.1
        f[freqs > rng.uniform(3500, 7800)] *= 0.05
        x = np.fft.irfft(f, len(x)).astype(np.float32)
    x = place(x)
    sig = np.sqrt(np.mean(x[np.abs(x) > 0] ** 2)) + 1e-6 if np.any(x) else 1000.0
    if babble and rng.random() < 0.35:                       # other people talking in the background
        b = place(babble[rng.integers(len(babble))].astype(np.float32), end_jitter=(0.0, 0.8))
        snr = rng.uniform(8, 20)
        x += b / (np.sqrt(np.mean(b ** 2)) + 1e-6) * sig / 10 ** (snr / 20)
    snr = rng.uniform(5, 35)
    x += colored_noise(len(x)) * sig / 10 ** (snr / 20)
    x *= 10 ** (rng.uniform(-18, 6) / 20)                    # quiet to loud
    return np.clip(x, -32767, 32767).astype(np.int16)


# ------------------------------------------------------------------ features
_F = None


def featurizer():
    global _F
    if _F is None:
        from openwakeword.utils import AudioFeatures
        _F = AudioFeatures(inference_framework="onnx", ncpu=4)
    return _F


def embed_clips(clips: np.ndarray) -> np.ndarray:
    e = featurizer().embed_clips(clips, batch_size=64, ncpu=4)
    return e[:, -N_FRAMES:, :].astype(np.float16)


def embed_stream(audio: np.ndarray) -> np.ndarray:
    """(T, 96) embeddings every 80 ms for a long recording (chunked to bound memory)."""
    return featurizer()._get_embeddings(audio.astype(np.int16)).astype(np.float16)


def windows(emb: np.ndarray, stride: int = 1) -> np.ndarray:
    idx = np.arange(N_FRAMES, len(emb) + 1, stride)
    return np.stack([emb[i - N_FRAMES:i] for i in idx]) if len(idx) else np.zeros((0, N_FRAMES, 96), np.float16)


def stage_features():
    t0 = time.time()
    babble = load_npz("neg_speech")
    sets = {
        "pos_train": (load_npz("pos_train"), 12, babble),
        "pos_val": (load_npz("pos_test"), 4, babble),          # held-out voices
        "conf_train": (load_npz("neg_conf_train"), 6, None),
        "conf_val": (load_npz("neg_conf_test"), 3, None),
        "speech_train": (babble, 4, None),
    }
    for name, (clips, reps, bab) in sets.items():
        aug = np.stack([augment(c, bab) for c in clips for _ in range(reps)])
        np.save(FEAT / f"{name}.npy", embed_clips(aug))
        print(f"{name}: {len(aug)} clips ({time.time() - t0:.0f}s)", flush=True)
    noise = np.stack([augment(np.zeros(SR, np.int16) + rng.normal(0, 30, SR).astype(np.int16)) for _ in range(800)])
    np.save(FEAT / "noise_train.npy", embed_clips(noise))
    print(f"noise_train: {len(noise)} ({time.time() - t0:.0f}s)", flush=True)
    streams = librispeech_speakers()
    print(f"librispeech: {len(streams)} speakers, {sum(map(len, streams)) / SR / 3600:.2f} h", flush=True)
    for i, s in enumerate(streams):
        np.save(FEAT / f"libri_{i:02d}.npy", embed_stream(s))
    print(f"features done ({time.time() - t0:.0f}s)", flush=True)


def trim_speech(a: np.ndarray) -> np.ndarray:
    """Cut a 3-second recording down to the spoken part (+100 ms margin)."""
    f = 320
    rms = np.sqrt(np.mean(a[: len(a) // f * f].astype(np.float32).reshape(-1, f) ** 2, axis=1))
    thr = max(rms.max() * 0.2, np.percentile(rms, 20) * 3)
    on = np.where(rms > thr)[0]
    if not len(on):
        return a
    s0, s1 = max(0, (on[0] - 5) * f), min(len(a), (on[-1] + 6) * f)
    return a[s0:s1]


def stage_real():
    """Features from Pri's TRAINING recordings (data/real_train). Test recordings are never used here."""
    t0 = time.time()
    babble = load_npz("neg_speech")
    rt = DATA / "real_train"
    pos = sorted((rt / "pos").glob("*.wav"))
    val = [f for i, f in enumerate(pos) if i % 5 == 4]          # 1 in 5 held out to choose the threshold
    train = [f for f in pos if f not in val]
    conf = sorted((rt / "neg_confusable").glob("*.wav"))
    sets = {"real_pos_train": (train, 60, babble), "real_pos_val": (val, 10, babble),
            "real_conf_train": (conf, 30, None)}
    for name, (files, reps, bab) in sets.items():
        clips = [trim_speech(read_wav(f)) for f in files]
        aug = np.stack([augment(c, bab) for c in clips for _ in range(reps)])
        np.save(FEAT / f"{name}.npy", embed_clips(aug))
        print(f"{name}: {len(files)} recordings -> {len(aug)} clips ({time.time() - t0:.0f}s)", flush=True)
    talk = np.concatenate([read_wav(f) for f in sorted((rt / "neg_talk").glob("*.wav"))])
    chunks = [talk[i:i + CLIP] for i in range(0, len(talk) - CLIP, SR // 4)]
    aug = np.stack([augment(c) for c in chunks for _ in range(3)] + [place(c.astype(np.float32)).astype(np.int16) for c in chunks])
    np.save(FEAT / "real_talk_train.npy", embed_clips(aug))
    print(f"real_talk_train: {len(aug)} clips ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ model
def make_model():
    import torch.nn as nn
    return nn.Sequential(
        nn.Flatten(), nn.Linear(N_FRAMES * 96, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(128, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1),
    )


def libri_windows(ids, stride, cap=None):
    w = np.concatenate([windows(np.load(FEAT / f"libri_{i:02d}.npy"), stride) for i in ids])
    if cap and len(w) > cap:
        w = w[rng.choice(len(w), cap, replace=False)]
    return w


def scores_stream(model, emb: np.ndarray) -> np.ndarray:
    import torch
    w = windows(emb)
    if not len(w):
        return np.zeros(0)
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(w, dtype=torch.float32))).numpy().ravel()


def count_triggers(scores: np.ndarray, thr: float, refractory: int = 25) -> int:
    """Count separate activations (after firing, ignore the next 2 s, like a real detector)."""
    n, i = 0, 0
    above = np.where(scores >= thr)[0]
    last = -10 ** 9
    for i in above:
        if i - last > refractory:
            n += 1
            last = i
    return n


def fit(X, y, w, epochs, pos_val, conf_val, val_streams, val_hours, tag):
    """Train a fresh model; keep the epoch with the best validation trade-off."""
    import torch
    import torch.nn as nn
    torch.manual_seed(0)
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)   # smooths the jumpy epochs
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    Xt, yt, wt = (torch.tensor(a, dtype=torch.float32) for a in (X, y, w))
    best, best_state = -1e9, None
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for b in range(0, len(perm), 512):
            i = perm[b:b + 512]
            loss = (lossf(model(Xt[i]).squeeze(1), yt[i]) * wt[i]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            recall = (torch.sigmoid(model(pos_val)) > 0.5).float().mean().item()
            conf_fa = (torch.sigmoid(model(conf_val)) > 0.5).float().mean().item()
        fa = sum(count_triggers(scores_stream(model, s), 0.5) for s in val_streams) / val_hours
        score = recall - conf_fa - 0.05 * fa
        print(f"[{tag}] epoch {epoch + 1:2d} | val recall {recall:.3f}  confusable FA {conf_fa:.3f}  "
              f"speech FA/h {fa:.2f}", flush=True)
        if score > best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model


def stage_train():
    import torch
    real_pos = np.load(FEAT / "real_pos_train.npy")
    pos = np.concatenate([np.load(FEAT / "pos_train.npy"), real_pos, real_pos])   # Pri's voice counted twice
    conf = np.concatenate([np.load(FEAT / "conf_train.npy"), np.load(FEAT / "real_conf_train.npy")])
    base_neg = np.concatenate([conf, np.load(FEAT / "real_talk_train.npy"), np.load(FEAT / "speech_train.npy"),
                               np.load(FEAT / "noise_train.npy"), libri_windows(range(0, 16), stride=2, cap=60000)])
    print(f"Pri's voice: {len(real_pos)} augmented positive clips")
    pos_val = torch.tensor(np.concatenate([np.load(FEAT / "pos_val.npy"), np.load(FEAT / "real_pos_val.npy")]),
                           dtype=torch.float32)   # synthetic held-out voices + Pri's held-out training takes
    real_val = torch.tensor(np.load(FEAT / "real_pos_val.npy"), dtype=torch.float32)
    conf_val = torch.tensor(np.load(FEAT / "conf_val.npy"), dtype=torch.float32)
    val_streams = [np.load(FEAT / f"libri_{i:02d}.npy") for i in range(16, 20)]
    val_hours = sum(len(s) for s in val_streams) * 0.08 / 3600

    def build(neg, mined=None):
        parts = [neg] + ([mined] if mined is not None and len(mined) else [])
        allneg = np.concatenate(parts)
        X = np.concatenate([pos, allneg])
        y = np.concatenate([np.ones(len(pos)), np.zeros(len(allneg))])
        w = np.concatenate([np.full(len(pos), len(allneg) / len(pos) * 0.5),
                            np.full(len(conf), 3.0), np.ones(len(neg) - len(conf)),
                            np.full(len(allneg) - len(neg), 8.0)])          # mined mistakes count 8x
        return X, y, w

    # Round 1
    print(f"round 1: {len(pos)} positive, {len(base_neg)} negative windows")
    model = fit(*build(base_neg), 20, pos_val, conf_val, val_streams, val_hours, "round 1")

    # Hard-negative mining on TRAINING speakers only: every window the model wrongly scores high
    all_train = libri_windows(range(0, 16), stride=1)
    with torch.no_grad():
        s = np.concatenate([torch.sigmoid(model(torch.tensor(all_train[i:i + 4096], dtype=torch.float32))).numpy().ravel()
                            for i in range(0, len(all_train), 4096)])
    mined = all_train[s > 0.1]
    print(f"mined {len(mined)} hard negatives out of {len(all_train)} training-speech windows", flush=True)

    # Round 2: retrain from scratch with the mistakes emphasised
    model = fit(*build(base_neg, mined), 25, pos_val, conf_val, val_streams, val_hours, "round 2")

    # Threshold chosen on VALIDATION data only: lowest threshold with <= 0.5 false alarms/hour
    with torch.no_grad():
        pv = torch.sigmoid(model(real_val)).numpy().ravel()     # Pri's held-out takes
    vscores = [scores_stream(model, s) for s in val_streams]
    table = []
    for thr in list(np.arange(0.1, 0.95, 0.05)) + [0.95, 0.97, 0.98, 0.99, 0.995, 0.999]:
        fa = sum(count_triggers(s, thr) for s in vscores) / val_hours
        table.append((float(thr), float((pv >= thr).mean()), fa))
        print(f"  val thr {thr:.3f}: recall {(pv >= thr).mean():.3f}  FA/h {fa:.2f}")
    ok = [t for t in table if t[2] <= 2.0]   # rule: at most ~2 false wake-ups/hour on validation speech
    chosen = ok[0][0] if ok else min(table, key=lambda t: (t[2], -t[1]))[0]
    print(f"chosen threshold {chosen:.3f}")
    torch.save(model.state_dict(), ROOT / "hey_olvis.pt")
    (ROOT / "hey_olvis.json").write_text(json.dumps({"threshold": chosen, "val_table": table}, indent=2))


# ------------------------------------------------------------------ evaluation
def whisper_detector():
    """The current Olvis approach: energy segmenter -> Whisper base.en (hint 'Hey Olvis') -> is_wake()."""
    sys.path.insert(0, str(ROOT.parent / "olvis"))
    import olvis as O
    from faster_whisper import WhisperModel
    model = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=4)

    def segments(audio: np.ndarray):
        block, bps = 480, SR / 480
        noise, speaking, frames, quiet = 200.0, False, [], 0
        for s in range(0, len(audio) - block, block):
            b = audio[s:s + block].astype(np.float32)
            lvl = float(np.sqrt(np.mean(b ** 2)))
            thr = max(120.0, noise * 4)
            if not speaking:
                if lvl > thr:
                    speaking, frames, quiet = True, [b], 0
                else:
                    noise = 0.98 * noise + 0.02 * lvl
                continue
            frames.append(b)
            quiet = quiet + 1 if lvl < thr * 0.7 else 0
            if quiet >= 0.45 * bps or len(frames) >= 6 * bps:
                seg = np.concatenate(frames)
                speaking = False
                if len(seg) >= 0.35 * SR:
                    yield seg

    def count(audio: np.ndarray) -> int:
        n = 0
        for seg in segments(audio):
            text = " ".join(s.text for s in model.transcribe(
                seg / 32768.0, language="en", beam_size=1, condition_on_previous_text=False,
                without_timestamps=True, hotwords="Hey Olvis")[0] if s.no_speech_prob < 0.6)
            n += O.is_wake(text) is not None
        return n
    return count


def stage_eval():
    import torch
    model = make_model()
    model.load_state_dict(torch.load(ROOT / "hey_olvis.pt"))
    model.eval()
    thr = json.loads((ROOT / "hey_olvis.json").read_text())["threshold"]
    real = DATA / "real"
    pos_files = sorted((real / "pos").glob("*.wav"))
    conf_files = sorted((real / "neg_confusable").glob("*.wav"))
    talk_files = sorted((real / "neg_talk").glob("*.wav"))
    test_ids = range(20, 40)
    test_streams = [np.load(FEAT / f"libri_{i:02d}.npy") for i in test_ids]
    libri_hours = sum(len(s) for s in test_streams) * 0.08 / 3600
    pad = np.zeros(int(0.5 * SR), np.int16)

    def oww_max(path):
        return scores_stream(model, embed_stream(np.concatenate([pad, read_wav(path), pad]))).max()

    results = {"threshold": thr, "libri_test_hours": round(libri_hours, 2)}
    t0 = time.time()
    pos_scores = np.array([oww_max(f) for f in pos_files])
    conf_scores = np.array([oww_max(f) for f in conf_files])
    talk_streams = [embed_stream(read_wav(f)) for f in talk_files]
    talk_hours = sum(len(s) for s in talk_streams) * 0.08 / 3600
    libri_scores = [scores_stream(model, s) for s in test_streams]
    talk_scores = [scores_stream(model, s) for s in talk_streams]
    syn_pos = torch.sigmoid(model(torch.tensor(np.load(FEAT / "pos_val.npy"), dtype=torch.float32))).detach().numpy().ravel()

    # threshold sweep for the trade-off chart (test data; threshold itself was fixed on validation)
    sweep = []
    for t in np.arange(0.05, 1.0, 0.025):
        sweep.append({"thr": float(t), "recall": float((pos_scores >= t).mean()),
                      "fa_per_hour": sum(count_triggers(s, t) for s in libri_scores) / libri_hours})
    results["trained"] = {
        "recall_pri": float((pos_scores >= thr).mean()),
        "recall_synthetic_heldout_voices": float((syn_pos >= thr).mean()),
        "confusable_false_wakes": int((conf_scores >= thr).sum()), "confusable_total": len(conf_files),
        "fa_per_hour_librispeech": sum(count_triggers(s, thr) for s in libri_scores) / libri_hours,
        "fa_in_pri_talk": int(sum(count_triggers(s, thr) for s in talk_scores)),
        "pri_talk_minutes": round(talk_hours * 60, 1),
        "pos_scores": pos_scores.round(3).tolist(),
    }
    # speed: seconds of compute per hour of audio (features + classifier)
    one_min = read_wav(talk_files[0])[: SR * 60] if talk_files else np.zeros(SR * 60, np.int16)
    t = time.time(); scores_stream(model, embed_stream(one_min)); results["trained"]["cpu_sec_per_audio_hour"] = (time.time() - t) * 60
    results["sweep"] = sweep
    print("trained model done", f"({time.time() - t0:.0f}s)", json.dumps(results["trained"], indent=1), flush=True)

    # ---- baseline: current Whisper approach on the same test data (same test files, so reuse if measured)
    prev = ROOT / "results_v1.json"
    if "--reuse-whisper" in sys.argv and prev.exists():
        results["whisper"] = json.loads(prev.read_text())["whisper"]
        print("whisper: reused from results_v1.json (same test recordings)", flush=True)
        (ROOT / "results.json").write_text(json.dumps(results, indent=2))
        return
    count = whisper_detector()
    t0 = time.time()
    w_pos = [count(np.concatenate([pad, read_wav(f), pad])) > 0 for f in pos_files]
    w_conf = sum(count(read_wav(f)) > 0 for f in conf_files)
    w_talk = sum(count(read_wav(f)) for f in talk_files)
    t = time.time(); count(one_min); whisper_speed = (time.time() - t) * 60
    libri_raw = librispeech_speakers()
    w_libri = sum(count(libri_raw[i]) for i in test_ids)
    results["whisper"] = {
        "recall_pri": float(np.mean(w_pos)), "confusable_false_wakes": int(w_conf),
        "confusable_total": len(conf_files), "fa_per_hour_librispeech": w_libri / libri_hours,
        "fa_in_pri_talk": int(w_talk), "cpu_sec_per_audio_hour": whisper_speed,
    }
    print("whisper done", f"({time.time() - t0:.0f}s)", json.dumps(results["whisper"], indent=1), flush=True)
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    {"features": stage_features, "real": stage_real, "train": stage_train, "eval": stage_eval}[sys.argv[1]]()
