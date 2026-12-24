"""Generate synthetic speech for training/testing the "Hey Olvis" wake word with Kokoro TTS.

Positives : "Hey Olvis" variants, 28 English + 4 Hindi voices, 5 speeds.
            6 voices are held out entirely for a synthetic test set (no voice leakage).
Negatives : confusable phrases ("Hey Elvis", "all this", ...) and ordinary sentences.
Output    : data/synth/<split>.npz with int16 16 kHz clips (unaugmented; augmentation happens later).
"""
import os
import random
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
import numpy as np
from kokoro import KPipeline

OUT = Path(__file__).resolve().parent / "data" / "synth"
OUT.mkdir(parents=True, exist_ok=True)
random.seed(7)

EN_VOICES = ("af_alloy af_aoede af_bella af_heart af_jessica af_kore af_nicole af_nova af_river af_sarah "
             "af_sky am_adam am_echo am_eric am_fenrir am_liam am_michael am_onyx am_puck am_santa bf_alice "
             "bf_emma bf_isabella bf_lily bm_daniel bm_fable bm_george bm_lewis").split()
HI_VOICES = ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"]          # Indian-accented
HELD_OUT = {"af_nova", "am_michael", "bf_lily", "bm_daniel", "hf_beta", "hm_psi"}
SPEEDS = [0.8, 0.9, 1.0, 1.1, 1.25]

POS_EN = ["Hey Olvis", "Hey, Olvis.", "Hey Olvis!", "Hey Olvis?", "Hey Olvis,"]
POS_HI = ["हे ओल्विस", "हे, ओल्विस।", "हे ओल्विस!"]

CONFUSABLE = [
    "Hey Elvis", "Hey Alexa", "All this", "Hey Siri", "Olivia", "Hey, always", "Hey Olive", "Elvis Presley",
    "Hey all of you", "That's obvious", "Hello", "Hey", "Hey there", "Hey guys", "Hey, listen", "Olive oil",
    "All of this", "Elvis", "Hey Alvin", "Evolve is", "Hey Elsa", "Hey Oliver", "How was it", "Hey you",
    "Hey Google", "Hey Jarvis", "Okay, this", "Hey, all is well", "Hey Olivia", "Hey Calvin", "Hey Mavis",
    "Hey Travis", "Hey Dennis", "Hey Lewis", "Pelvis", "Hey, what is this", "Hey, hold this", "Hey love is",
]
SENTENCES = [
    "I'll send you the notes after the meeting.", "Can you pass me the charger?", "The bus was late again today.",
    "We need to finish the project report by Friday.", "Did you watch the game last night?",
    "My manager wants an update on the documentation.", "Let's grab coffee after class.",
    "The weather is really nice this afternoon.", "I think the model is overfitting on the training data.",
    "Please upload the files to the shared drive.", "What time does the lab open tomorrow?",
    "I'm going to the grocery store, do you need anything?", "This song reminds me of home.",
    "The professor extended the deadline by two days.", "Turn left at the next signal.",
    "Have you applied for the internship yet?", "I forgot my password again.", "The GPU memory is almost full.",
    "My mom called me this morning.", "We should test the code before deploying it.",
    "It's been raining since last night.", "Could you explain that one more time?", "The movie was amazing.",
    "I need to renew my visa documents.", "Let me share my screen.", "Can everyone hear me okay?",
    "Thanks for watching, see you in the next video.", "Don't forget to like and subscribe.",
    "The dataset has about ten thousand samples.", "I'm cooking biryani for dinner tonight.",
    "Hold on, someone is at the door.", "The traffic on the highway was terrible.",
    "Let's schedule a call for next week.", "Hello everyone, welcome to the presentation.",
    "I always forget where I put my keys.", "This algorithm runs in linear time.",
    "Did you see the email from the department?", "My laptop battery is dying.",
    "Everything is going well, how about you?", "We'll discuss this in the next standup.",
    "All of this needs to be done today.", "Alexa, play some music.", "Hey, how are you doing?",
    "What's the plan for the weekend?", "The library closes at midnight.", "I'm really tired today.",
    "Please mute yourself when you're not speaking.", "That's an interesting question.",
    "The interview went better than I expected.", "Let's go over the slides once more.",
]


def synth(pipe, text, voice, speed):
    chunks = [np.asarray(a, dtype=np.float32) for _, _, a in pipe(text, voice=voice, speed=speed) if a is not None]
    if not chunks:
        return None
    a = np.concatenate(chunks)
    a16 = np.interp(np.arange(0, len(a), 1.5), np.arange(len(a)), a)        # 24 kHz -> 16 kHz
    a16 = a16 / (np.abs(a16).max() + 1e-6) * 0.7
    return (a16 * 32767).astype(np.int16)


def main():
    pipes = {"a": KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M"),
             "b": KPipeline(lang_code="b", repo_id="hexgrad/Kokoro-82M"),
             "h": KPipeline(lang_code="h", repo_id="hexgrad/Kokoro-82M")}
    sets = {"pos_train": [], "pos_test": [], "neg_conf_train": [], "neg_conf_test": [], "neg_speech": []}
    t0 = time.time()
    for v in EN_VOICES + HI_VOICES:
        pipe = pipes[v[0]]
        texts = POS_HI if v in HI_VOICES else POS_EN
        split = "test" if v in HELD_OUT else "train"
        for speed in SPEEDS:
            for text in random.sample(texts, min(3, len(texts))):
                a = synth(pipe, text, v, speed)
                if a is not None:
                    sets[f"pos_{split}"].append(a)
        if v in HI_VOICES:
            continue
        for text in random.sample(CONFUSABLE, 14):
            a = synth(pipe, text, v, random.choice([0.9, 1.0, 1.1]))
            if a is not None:
                sets[f"neg_conf_{split}"].append(a)
        if split == "train":
            for text in random.sample(SENTENCES, 8):
                a = synth(pipe, text, v, random.choice([0.9, 1.0, 1.1]))
                if a is not None:
                    sets["neg_speech"].append(a)
        print(f"{v}: done ({time.time() - t0:.0f}s) " + ", ".join(f"{k}={len(x)}" for k, x in sets.items()), flush=True)
    for k, clips in sets.items():
        np.savez_compressed(OUT / f"{k}.npz", *clips)
    print("saved:", {k: len(x) for k, x in sets.items()})


if __name__ == "__main__":
    main()
