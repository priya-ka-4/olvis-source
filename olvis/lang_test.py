"""Check the Telugu / Hindi pieces: voices, language detection + transcription, and same-language replies.

Speech for the ears test is synthesised (Kokoro Hindi, MMS Telugu), so it is a plumbing check;
the real accuracy test uses Pri's own voice.
"""
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
import httpx
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

OUT = os.path.join(os.path.dirname(__file__), "lang_test_out")
os.makedirs(OUT, exist_ok=True)

SENTENCES = {
    "hi": ["आज मौसम कैसा है?", "यूट्यूब खोलो", "मुझे दस मिनट में याद दिलाना", "भारत की राजधानी क्या है?"],
    "te": ["ఈరోజు వాతావరణం ఎలా ఉంది?", "యూట్యూబ్ తెరువు", "సమయం ఎంత?", "భారతదేశ రాజధాని ఏది?"],
    "en": ["What is the weather today?", "Open YouTube"],
}


def tts_hindi(text):
    from kokoro import KPipeline
    pipe = tts_hindi.pipe = getattr(tts_hindi, "pipe", None) or KPipeline(lang_code="h", repo_id="hexgrad/Kokoro-82M")
    a = np.concatenate([np.asarray(x, np.float32) for _, _, x in pipe(text, voice="hf_alpha") if x is not None])
    return a, 24000


def tts_telugu(text):
    import torch
    from transformers import AutoTokenizer, VitsModel
    if not hasattr(tts_telugu, "m"):
        tts_telugu.tok = AutoTokenizer.from_pretrained("facebook/mms-tts-tel")
        tts_telugu.m = VitsModel.from_pretrained("facebook/mms-tts-tel").eval()
    with torch.no_grad():
        wav = tts_telugu.m(**tts_telugu.tok(text, return_tensors="pt")).waveform[0].numpy()
    return wav.astype(np.float32), tts_telugu.m.config.sampling_rate


def tts_english(text):
    from kokoro import KPipeline
    pipe = tts_english.pipe = getattr(tts_english, "pipe", None) or KPipeline(lang_code="b", repo_id="hexgrad/Kokoro-82M")
    a = np.concatenate([np.asarray(x, np.float32) for _, _, x in pipe(text, voice="bm_george") if x is not None])
    return a, 24000


TTS = {"hi": tts_hindi, "te": tts_telugu, "en": tts_english}


def main():
    from faster_whisper import WhisperModel
    ears = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4)
    print("=== voices + ears (language detection and transcription) ===")
    for lang, items in SENTENCES.items():
        for i, text in enumerate(items):
            t = time.time(); audio, sr = TTS[lang](text); tts_s = time.time() - t
            sf.write(os.path.join(OUT, f"{lang}_{i}.wav"), audio, sr)
            a16 = resample_poly(audio, 16000, sr).astype(np.float32)
            t = time.time()
            segs, info = ears.transcribe(a16, beam_size=1, without_timestamps=True)
            heard = " ".join(s.text for s in segs).strip()
            probs = dict(info.all_language_probs or [])
            best = max(("en", "hi", "te"), key=lambda l: probs.get(l, 0))
            print(f"[{lang}] said {text!r}\n      voice {tts_s:.1f}s | ears {time.time() - t:.1f}s | detected {best}"
                  f" ({probs.get(best, 0):.2f}) | heard {heard!r}", flush=True)

    print("\n=== brain: same-language replies (gemma3:4b) ===")
    system = ("You are Olvis, a polite voice assistant. Reply in the SAME language and script as the user "
              "(Telugu in Telugu script, Hindi in Devanagari, English in English). One or two short sentences.")
    for lang in ("te", "hi"):
        q = SENTENCES[lang][3]
        t = time.time()
        r = httpx.post("http://127.0.0.1:11434/api/chat", timeout=300, json={
            "model": "gemma3:4b", "stream": False, "keep_alive": "10m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": q}],
            "options": {"num_ctx": 2048, "num_predict": 80}}).json()
        reply = r["message"]["content"].strip()
        print(f"[{lang}] Q {q!r}\n      A {reply!r}  ({time.time() - t:.1f}s)", flush=True)
        audio, sr = TTS[lang](reply)
        sf.write(os.path.join(OUT, f"reply_{lang}.wav"), audio, sr)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
