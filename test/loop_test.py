import time, httpx
from openjarvis.core.config import load_config
from openjarvis.speech._discovery import get_speech_backend
from openjarvis.speech.kokoro_tts import KokoroTTSBackend
from openjarvis.speech.voice_io import play_wav
cfg = load_config(); tts = KokoroTTSBackend(); stt = get_speech_backend(cfg)
q = tts.synthesize("What is the capital of France?", voice_id="af_heart").audio   # pretend user voice
t=time.time(); heard = stt.transcribe(q, format="wav", language="en").text; t1=time.time()-t
t=time.time(); r = httpx.post("http://127.0.0.1:11434/api/chat", json={"model":"llama3.2:3b","stream":False,
  "messages":[{"role":"system","content":"You are Jarvis, a concise voice assistant. Answer in one sentence."},{"role":"user","content":heard}]}, timeout=120).json()["message"]["content"]; t2=time.time()-t
t=time.time(); a = tts.synthesize(r, voice_id=cfg.speech.voice_id).audio; t3=time.time()-t
play_wav(a)
print(f"heard: {heard!r} ({t1:.1f}s)\nbrain: {r!r} ({t2:.1f}s)\nvoice synth: {t3:.1f}s")
