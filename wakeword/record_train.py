"""Record Pri's voice for TRAINING the wake-word model (kept apart from the 15 test recordings).

One Enter per round. In each round the screen shows a prompt every 3 seconds; say the phrase
once per prompt. The recording is cut into 3-second pieces automatically.
Everything stays on this laptop. Ctrl+C any time; finished rounds are kept.
"""
import sys
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

SR = 16000
GAP = 3.0                       # seconds per prompt
OUT = Path(__file__).resolve().parent / "data" / "real_train"

ROUNDS = [  # (folder, title, list of phrases shown one per prompt)
    ("pos", "Round 1 of 6: say it normally", ["Hey Olvis"] * 10),
    ("pos", "Round 2 of 6: say it quietly / softly", ["Hey Olvis"] * 10),
    ("pos", "Round 3 of 6: lean back or turn your head away", ["Hey Olvis"] * 10),
    ("pos", "Round 4 of 6: mix it up: fast, slow, tired, cheerful",
     ["Hey Olvis (fast)", "Hey Olvis (slow)", "Hey Olvis (tired)", "Hey Olvis (cheerful)", "Hey Olvis (fast)",
      "Hey Olvis (slow)", "Hey Olvis (loud)", "Hey Olvis (tired)", "Hey Olvis (cheerful)", "Hey Olvis"]),
    ("neg_confusable", "Round 5 of 6: these should NOT wake Olvis",
     ["Hey Elvis", "Hey Alexa", "All this", "Hey Siri", "Olivia", "Hey Olive",
      "Hello", "Hey always", "All of us", "Hey, listen"]),
]


TEST_MODE = len(sys.argv) > 1 and sys.argv[1] == "test"
if TEST_MODE:   # a fresh, clean TEST set (never used for training)
    OUT = OUT.parent / "real_test2"
    ROUNDS = [
        ("pos", "Test round 1 of 3: say it normally", ["Hey Olvis"] * 10),
        ("pos", "Test round 2 of 3: mix it up: quiet, leaning back, fast, slow, tired",
         ["Hey Olvis (quiet)", "Hey Olvis (lean back)", "Hey Olvis (fast)", "Hey Olvis (slow)", "Hey Olvis (tired)",
          "Hey Olvis (quiet)", "Hey Olvis (lean back)", "Hey Olvis (fast)", "Hey Olvis, open YouTube",
          "Hey Olvis, what time is it?"]),
        ("neg_confusable", "Test round 3 of 3: these should NOT wake Olvis",
         ["Hey Elvis", "Hey Alexa", "All this", "Hey Siri", "Olivia", "Hey Olive", "Hello", "All of us"]),
    ]


def save(audio: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(audio.tobytes())


def run_round(r: int, folder: str, title: str, phrases: list[str]) -> None:
    done = OUT / folder / f"r{r}_done"
    if done.exists():
        print(f"{title}: already recorded ✅")
        return
    print("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60)
    input("Press Enter, then say each phrase as it appears (one every 3 seconds)...")
    for n in (3, 2, 1):
        print(f"   {n}...", end="", flush=True); time.sleep(0.6)
    print()
    total = len(phrases) * GAP + 0.5
    audio = np.zeros(int(total * SR), np.int16)
    stream = sd.InputStream(samplerate=SR, channels=1, dtype="int16")
    stream.start()
    start = time.time(); pos = 0
    shown = -1
    while pos < len(audio):
        k = int((time.time() - start) / GAP)
        if k != shown and k < len(phrases):
            shown = k
            print(f"   🔴 [{k + 1:2d}/{len(phrases)}]  {phrases[k]}", flush=True)
        data, _ = stream.read(min(1600, len(audio) - pos))
        audio[pos:pos + len(data)] = data[:, 0]; pos += len(data)
    stream.stop(); stream.close()
    kept = 0
    for k in range(len(phrases)):
        piece = audio[int(k * GAP * SR): int((k * GAP + GAP + 0.3) * SR)]
        if np.abs(piece).max() > 300:
            save(piece, OUT / folder / f"r{r}_{k + 1:02d}.wav"); kept += 1
    done.parent.mkdir(parents=True, exist_ok=True); done.touch()
    print(f"   ✅ saved {kept} of {len(phrases)}" + ("" if kept == len(phrases) else "  (silent ones skipped)"))


def main():
    print(__doc__ if not TEST_MODE else "Recording a clean TEST set (kept apart from training).")
    print("Tip: wait until each red prompt appears, then say the phrase.")
    print("Mic:", sd.query_devices(kind="input")["name"])
    for r, (folder, title, phrases) in enumerate(ROUNDS, 1):
        run_round(r, folder, title, phrases)
    talk = OUT / "neg_talk" / "talk_01.wav"
    if not TEST_MODE and not talk.exists():
        print("\n" + "=" * 60 + "\nRound 6 of 6: talk normally for 1 minute (any language, don't say 'Olvis')\n" + "=" * 60)
        input("Press Enter to start...")
        print("   🔴 talking... (60 seconds)", flush=True)
        audio = sd.rec(60 * SR, samplerate=SR, channels=1, dtype="int16"); sd.wait()
        save(audio[:, 0], talk)
        print("   ✅ done")
    print("\n🎉 All done! Thank you. You can close this window.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Finished rounds are saved; run again to continue.")
        sys.exit(0)
