import time
from openjarvis.core.config import load_config
from openjarvis.speech._discovery import get_speech_backend
from openjarvis.speech.kokoro_tts import KokoroTTSBackend
from openjarvis.speech.voice_io import play_wav
cfg = load_config()
t=time.time(); tts = KokoroTTSBackend()
r = tts.synthesize("Good evening. Jarvis voice systems are online.", voice_id=cfg.speech.voice_id)
print(f"TTS ok: {len(r.audio)} bytes in {time.time()-t:.1f}s")
play_wav(r.audio); print("played on speakers")
t=time.time(); stt = get_speech_backend(cfg); print("STT backend:", type(stt).__name__)
res = stt.transcribe(r.audio, format="wav", language="en")
print(f"Whisper heard: {res.text!r} in {time.time()-t:.1f}s")
