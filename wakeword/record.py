"""Record Pri's real voice test set for the "Hey Olvis" wake word.

Part 1: 30 "Hey Olvis" recordings in different styles   -> data/real/pos/
Part 2: 10 similar-sounding phrases that must NOT wake   -> data/real/neg_confusable/
Part 3: ~3 minutes of normal talking (no "Olvis")        -> data/real/neg_talk/
Everything stays on this laptop. Press Ctrl+C any time to stop; finished parts are kept.
"""
import sys
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

SR = 16000
OUT = Path(__file__).resolve().parent / "data" / "real"

POSITIVE = (
    [("Say normally:  Hey Olvis", 2.5)] * 4          # 4 already recorded
    + [("Say quietly:  Hey Olvis", 2.5)] * 2
    + [("Lean back (arm's length away), then say:  Hey Olvis", 2.5)] * 2
    + [("Say it quickly:  Hey Olvis", 2.0)]
    + [("Say it slowly:  Hey Olvis", 3.0)]
    + [("Say:  Hey Olvis, what time is it?", 4.0)]
    + [("Say:  Hey Olvis, open YouTube", 4.0)]
    + [("Say:  Hey Olvis, what's the weather?", 4.0)]
    + [("Say it like you're tired:  Hey Olvis", 2.5)]
    + [("Say it from across the room or turned away:  Hey Olvis", 2.5)]
)
CONFUSABLE = ["Hey Elvis", "Hey Alexa", "All this", "Hey Siri", "Olivia", "Hey Olive"]


def record(seconds: float) -> np.ndarray:
    for n in (3, 2, 1):
        print(f"   {n}...", end="", flush=True)
        time.sleep(0.5)
    print("   🔴 SPEAK NOW", flush=True)
    audio = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="int16")
    sd.wait()
    print("   ✅ done")
    return audio[:, 0]


def save(audio: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(audio.tobytes())


def loud_enough(audio: np.ndarray) -> bool:
    return np.abs(audio).max() > 300


def prompt_loop(items, folder, prefix):
    i = len(list((OUT / folder).glob("*.wav"))) if (OUT / folder).exists() else 0
    for k, (text, secs) in enumerate(items):
        if k < i:
            continue   # already recorded in an earlier run
        while True:
            print(f"\n[{k + 1}/{len(items)}] {text}")
            input("   Press Enter when ready...")
            audio = record(secs)
            if not loud_enough(audio):
                print("   ⚠️  That was very quiet / silent. Let's try again.")
                continue
            ans = input("   Keep it? [Enter = yes, r = redo]: ").strip().lower()
            if ans != "r":
                save(audio, OUT / folder / f"{prefix}_{k + 1:02d}.wav")
                break


def main():
    print(__doc__)
    print("Mic:", sd.query_devices(kind="input")["name"])
    print("Tip: sit how you normally sit at your laptop. Vary your voice naturally.\n")

    print("=" * 60, f"\nPART 1 of 3: say 'Hey Olvis' ({len(POSITIVE)} recordings)\n" + "=" * 60)
    prompt_loop(POSITIVE, "pos", "pos")

    print("\n" + "=" * 60, f"\nPART 2 of 3: phrases that should NOT wake Olvis ({len(CONFUSABLE)})\n" + "=" * 60)
    prompt_loop([(f"Say:  {p}", 2.5) for p in CONFUSABLE], "neg_confusable", "conf")

    talk = OUT / "neg_talk" / "talk_01.wav"
    if not talk.exists():
        print("\n" + "=" * 60, "\nPART 3 of 3: talk normally for 1 minute\n" + "=" * 60)
        print("Talk about anything: your day, a project, read a web page aloud.")
        print("Mix English and your other languages if you usually do. Just don't say 'Olvis'.")
        input("Press Enter to start the 1-minute recording...")
        audio = record(60)
        save(audio, talk)

    print("\n🎉 All done! Thank you. You can close this window.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Everything recorded so far is saved; run again to continue.")
        sys.exit(0)
