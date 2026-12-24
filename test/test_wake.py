import os, sys, time
os.environ["HF_HUB_OFFLINE"] = "0"
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "olvis"))
from olvis import WAKE_RE
from kokoro import KPipeline
from faster_whisper import WhisperModel

tiny = WhisperModel("tiny.en", device="cpu", compute_type="int8", cpu_threads=4)
pipes = {"a": KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M"),
         "b": KPipeline(lang_code="b", repo_id="hexgrad/Kokoro-82M")}
phrases = ["Hey Olvis.", "Hey Olvis, open YouTube.", "Hi Olvis, what time is it?",
           "Hello everyone, how are you?", "I like Elvis Presley songs.", "Hey Alexa.", "We did all this today."]
clips = {}
for v in ["af_heart", "am_adam", "bf_emma", "bm_george"]:
    for p in phrases:
        a = np.concatenate([np.asarray(x) for _, _, x in pipes[v[0]](p, voice=v)]).astype(np.float32)
        clips[(v, p)] = np.interp(np.arange(0, len(a), 1.5), np.arange(len(a)), a).astype(np.float32)

for hw in [None, "Olvis"]:
    hits = misses = false = 0
    print("hotwords:", hw)
    for (v, p), a16 in clips.items():
        segs, _ = tiny.transcribe(a16, language="en", beam_size=1, condition_on_previous_text=False,
                                  without_timestamps=True, hotwords=hw)
        txt = " ".join(s.text for s in segs).strip()
        wake = bool(WAKE_RE.search(txt))
        should = "Olvis" in p
        hits += wake and should; misses += should and not wake; false += wake and not should
        print(f"  {v:9} {p!r:30} heard {txt!r:38} wake={wake}")
    print(f"  => detected {hits}, missed {misses}, false alarms {false}")
