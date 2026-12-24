import time, httpx, json
from faster_whisper import WhisperModel
from openjarvis.speech.kokoro_tts import KokoroTTSBackend
SYS="You are Olvis, a voice assistant. Answer in one or two short sentences."
Q="Give me a quick tip to stay focused while studying."
def brain(model, ctx):
    t=time.time(); first=None; out=""
    with httpx.stream("POST","http://127.0.0.1:11434/api/chat",json={"model":model,"stream":True,"options":{"num_ctx":ctx},
        "messages":[{"role":"system","content":SYS},{"role":"user","content":Q}]},timeout=300) as r:
        for line in r.iter_lines():
            if not line: continue
            d=json.loads(line); c=d.get("message",{}).get("content","")
            if c and first is None: first=time.time()-t
            out+=c
    return first, time.time()-t, out
for m in ["llama3.2:3b","llama3.2:1b"]:
    brain(m,4096)  # warm load
    f,tot,o=brain(m,4096); print(f"BRAIN {m}: first word {f:.1f}s, full {tot:.1f}s -> {o!r}")
tts=KokoroTTSBackend(); tts.synthesize("Warm up.", voice_id="bm_george")
t=time.time(); a=tts.synthesize("Try studying in short blocks of twenty five minutes.", voice_id="bm_george").audio; print(f"VOICE kokoro one sentence: {time.time()-t:.1f}s")
open("q.wav","wb").write(a)
for size in ["base","base.en","tiny.en"]:
    m=WhisperModel(size, device="cpu", compute_type="int8"); list(m.transcribe("q.wav")[0])
    t=time.time(); txt="".join(s.text for s in m.transcribe("q.wav", language="en", beam_size=1)[0]); print(f"EARS {size}: {time.time()-t:.1f}s -> {txt!r}")
