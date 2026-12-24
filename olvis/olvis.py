"""Olvis: an always-listening voice assistant for this laptop. Say "Hey Olvis".

The microphone audio and the brain stay on this laptop; reply text goes to Microsoft's voice service:
  ears   faster-whisper (base.en for the wake word and English), lang.py for Telugu
  brain  Ollama (gemma3:4b by default) + actions.py for things it can do
  voice  Microsoft Shruti (online); Kokoro / Meta MMS as offline fallback

Runs hidden with a tray icon (right-click it to pause or quit). Log: olvis.log
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG_PATH = HERE / "olvis.log"

# pythonw has no console: send stray prints/warnings to the log instead of crashing.
if sys.stdout is None or sys.stderr is None:
    _log_stream = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _log_stream
    sys.stderr = sys.stderr or _log_stream

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # models are already downloaded
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

import collections
import ctypes
import datetime as dt
import difflib
import wave
import json
import logging
import queue
import re
import socket
import subprocess
import threading
import time
import warnings

import httpx
import numpy as np
import sounddevice as sd

warnings.filterwarnings("ignore")
logging.basicConfig(
    filename=LOG_PATH, level=logging.INFO, encoding="utf-8",
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("olvis")
for _noisy in ("faster_whisper", "httpx", "httpcore", "huggingface_hub"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

sys.path.insert(0, str(HERE))
from actions import Actions, SETTINGS as ACTION_SETTINGS  # noqa: E402
from overlay import Overlay  # noqa: E402
import lang as L  # noqa: E402  (Telugu / Hindi support)

ORB = Overlay()   # on-screen listening / thinking / speaking indicator

# ---------------------------------------------------------------- settings
NAME = "Olvis"
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_EXE = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Ollama" / "ollama.exe"
MODEL = os.environ.get("OLVIS_MODEL", "gemma3:4b")   # one brain for every language, so only one model sits in RAM
VOICE = os.environ.get("OLVIS_VOICE", "af_heart")    # offline fallback only (female); online voice is Shruti
VOICE_SPEED = float(os.environ.get("OLVIS_SPEED", "1.1"))
SR = 16000
BLOCK = 480                     # 30 ms of audio per block
BLOCKS_PER_SEC = SR / BLOCK
FOLLOW_UP_SECONDS = 5           # after answering, listen this long without the wake word
FORGET_AFTER_SECONDS = 300      # start a fresh conversation after 5 quiet minutes

# How Whisper tends to hear "Hey Olvis"
WAKE_RE = re.compile(
    r"\b(?:hey|hay|hi|hello|okay|ok|a|yo)[\s,.!]*"
    r"(?:olvis|olvus|olvi|elvis|alvis|alvys|olivis|olivus|olives|olvies|all ?vis|ol ?vis|"
    r"all this|all is|all fish|olvas|ovis|elvas|overs|"
    r"elvez|albus|olbis|orvis|holvis|oldis|olvish|alvez|elvish)\b",
    re.I,
)
# Real "Hey Olvis" clips were loud (RMS 700-1500) and clear (confidence > -1.0); false wakes from faint
# background speech were RMS 26-260 and confidence < -1.1 (measured on clips/, 2026-12-22)
WAKE_MIN_LEVEL = 200
WAKE_MIN_LOGPROB = -1.1
GREETINGS = {"hey", "hay", "hi", "hello", "hail", "ok", "okay", "a", "ay", "eh", "he", "yo", "hell", "ale", "oh"}


def is_wake(text: str):
    """Return the index (in words) where the request starts if text begins with 'Hey Olvis', else None."""
    if WAKE_RE.search(text[:80]):
        return "regex"
    words = re.sub(r"[^a-z ]", " ", text.lower()).split()
    if not words:
        return None
    # name said first ("Olvis, open YouTube"), or greeting + name ("Hail, Olvis")
    starts = [0, 1] if words[0] in GREETINGS else [0]
    for s in starts:
        for n in (1, 2):                      # name may be split: "all this", "ol vis"
            cand = "".join(words[s:s + n])
            if len(cand) >= 4 and difflib.SequenceMatcher(None, cand, "olvis").ratio() >= 0.75:
                return s + n
    return None


def strip_wake(text: str, wake) -> str:
    """Remove the wake phrase, keep what was asked after it."""
    if wake == "regex":
        m = WAKE_RE.search(text[:80])
        rest = text[m.end():]
    else:
        rest = " ".join(text.split()[wake:])
    return rest.strip(" ,.!?")


CLIPS = HERE / "clips"


def save_clip(audio: np.ndarray, heard: str) -> None:
    """Keep the last 20 wake attempts (on this laptop only) to tune wake-word matching."""
    try:
        CLIPS.mkdir(exist_ok=True)
        name = dt.datetime.now().strftime("%H%M%S") + "_" + re.sub(r"[^a-z]+", "-", heard.lower())[:40] + ".wav"
        with wave.open(str(CLIPS / name), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(audio.tobytes())
        for old in sorted(CLIPS.glob("*.wav"), key=lambda p: p.stat().st_mtime)[:-20]:
            old.unlink()
    except Exception:
        log.exception("could not save clip")


STOP_RE = re.compile(
    r"(?:ok(?:ay)?[ ,]*)?(?:no(?: thanks?)?|nothing|nevermind|never mind|that's all|that is all|"
    r"stop|cancel|goodbye|bye|thanks?|thank you)(?: olvis)?",
    re.I,
)
FILLERS = {"i", "mm", "mmm", "hmm", "mm-hmm", "uh", "um", "uh-huh", "oh", "ah", "so", "and", "the",
           "a", "yeah", "okay", "ok", "huh", "hahaha", "haha", "he", "she", "it", "you", "we", "they", "right"}
# A follow-up (said without "Hey Olvis") must start like a request, so background
# chatter, videos and other people's calls don't get answered.
REQUEST_STARTS = {
    "what", "what's", "whats", "who", "who's", "when", "where", "where's", "why", "how", "how's", "which",
    "is", "are", "am", "was", "can", "could", "will", "would", "do", "does", "did", "should", "shall", "may",
    "tell", "open", "play", "search", "google", "set", "remind", "turn", "take", "lock", "show", "find",
    "give", "explain", "define", "translate", "close", "pause", "resume", "stop", "next", "skip", "previous",
    "mute", "unmute", "volume", "increase", "decrease", "raise", "lower", "launch", "start", "go", "read",
    "help", "and", "also", "then", "what about", "make", "write", "spell", "calculate", "convert", "list",
    "please", "olvis", "yes", "yeah", "no", "sure", "my", "i'm", "im", "let's", "lets", "bring", "check",
}
MAX_FOLLOW_UPS = 3


def looks_like_request(text: str, follow_up: bool) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or all(w in FILLERS for w in words):
        return False
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.9:   # e.g. Korean/Telugu script
        return False
    if not follow_up:
        return True          # right after "Hey Olvis" the user is clearly talking to Olvis
    if len(words) > 30 or STOP_RE.fullmatch(text.strip(" ,.!?")):
        return len(words) <= 30
    return words[0] in REQUEST_STARTS


def other_app_using_mic() -> bool:
    """True while another desktop app (Zoom, Discord, a browser call...) has the mic open."""
    import winreg
    base = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone\NonPackaged"
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, base) as root:
            for i in range(winreg.QueryInfoKey(root)[0]):
                name = winreg.EnumKey(root, i)
                if name.lower().endswith(("python.exe", "pythonw.exe")):
                    continue
                with winreg.OpenKey(root, name) as k:
                    try:
                        if winreg.QueryValueEx(k, "LastUsedTimeStop")[0] == 0:
                            return True
                    except OSError:
                        pass
    except OSError:
        pass
    return False


def polite_goodbye(said: str) -> str:
    import random
    s = said.lower()
    if "thank" in s:
        return random.choice(["You're welcome!", "Happy to help!", "Anytime!", "You're very welcome."])
    if "bye" in s:
        return random.choice(["Bye! Just say Hey Olvis whenever you need me.", "Goodbye! Talk soon."])
    if any(w in s for w in ("never", "cancel", "stop")):
        return "No problem."
    return random.choice(["Alright, I'm here if you need me.", "Sounds good. Just call me if you need anything."])


YES_RE = re.compile(r"\b(yes|yeah|yep|sure|do it|confirm|go ahead|correct)\b", re.I)


SMALL_TALK_EN = [
    (r"^(how are you|how're you|how are you doing|how's it going)\b", "I'm good, thanks! How are you?"),
    (r"^(what are you doing|what's up|whats up|wassup)\b", "Nothing much, just waiting for you! What do you need?"),
    (r"^(thank you|thanks|thank u)\b", "Anytime! Tell me if you need anything else."),
    (r"^(what's your name|what is your name|who are you)\b", f"I'm {NAME}, your personal assistant."),
    (r"^(hi|hello|hey)$", "Hi! What can I do for you?"),
    (r"^good morning\b", "Good morning! What's the plan today?"),
    (r"^good night\b", "Good night, sleep well!"),
    (r"^(bye|goodbye|see you)\b", "Bye, talk soon!"),
]


def small_talk_en(request: str):
    """Instant replies for everyday English small talk (short requests only), no brain wait."""
    text = request.lower().strip(" ,.!?")
    if len(text.split()) > 6:
        return None
    for pat, reply in SMALL_TALK_EN:
        if re.search(pat, text):
            return reply
    return None


def system_prompt(extra: str = "") -> str:
    """extra (the language rule) goes before the clock, so Ollama can reuse the cached prompt start."""
    now = dt.datetime.now()
    return (
        f"You are {NAME}, a sweet, friendly voice assistant on the user's laptop. Replies are spoken: one or "
        "two short sentences, plain words, no lists or emojis. Opening apps, sites, timers and reminders is "
        "done by another system; if asked, suggest saying 'open YouTube'." + extra +
        f" Now: {now:%a %d %b %Y, %I:%M %p}."
    )


# Reminders/timers fire on background threads; they are queued here and spoken by the
# main loop between listens, so two things never use the speakers at once.
ANNOUNCEMENTS: "queue.Queue[str]" = queue.Queue()
ANNOUNCE = object()
# Typing a request into this file makes Olvis act on it as if spoken (used for testing).
INBOX = HERE / "inbox.txt"


def popup(title: str, text: str) -> None:
    """Always-on-top Windows message box, shown without blocking Olvis."""
    def show():
        ctypes.windll.user32.MessageBoxW(0, text, title, 0x40 | 0x40000 | 0x1000)  # info, topmost, system-modal
    threading.Thread(target=show, daemon=True).start()


# ---------------------------------------------------------------- audio in
class Mic:
    """Continuous 16 kHz mono capture into a queue; can be muted while Olvis speaks."""

    def __init__(self) -> None:
        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.enabled = True
        self.noise = 200.0
        self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="int16",
                                     blocksize=BLOCK, callback=self._cb)

    def _cb(self, indata, frames, t, status) -> None:
        if self.enabled:
            self.q.put(indata[:, 0].copy())

    def start(self) -> None:
        self.stream.start()
        # Learn the room's background noise for a second.
        levels = []
        end = time.time() + 1.0
        while time.time() < end:
            try:
                levels.append(_rms(self.q.get(timeout=0.5)))
            except queue.Empty:
                pass
        if levels:
            self.noise = float(np.median(levels))
        log.info("mic started, noise floor %.0f", self.noise)

    def flush(self) -> None:
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass

    def speech_level(self) -> float:
        return max(120.0, self.noise * 4.0)

    def capture(self, start_timeout: float | None, end_silence: float, max_seconds: float):
        """Wait for speech (forever if start_timeout is None), then record until a pause.

        Returns int16 audio, or None if nobody spoke in time / it was just a click."""
        pre_roll = collections.deque(maxlen=int(0.3 * BLOCKS_PER_SEC))
        frames: list[np.ndarray] = []
        speaking = False
        quiet_blocks = 0
        waited = 0.0
        while True:
            if PAUSED.is_set() or STOPPING.is_set():
                return None
            if not speaking and (not ANNOUNCEMENTS.empty() or INBOX.exists()):
                return ANNOUNCE   # a reminder/timer (or typed test command) is waiting
            try:
                block = self.q.get(timeout=0.5)
            except queue.Empty:
                if start_timeout is not None and not speaking:
                    waited += 0.5
                    if waited >= start_timeout:
                        return None
                continue
            level = _rms(block)
            self.loudest = max(getattr(self, "loudest", 0.0), level)
            if time.time() - getattr(self, "_level_logged", 0) > 30:
                log.info("mic level check: loudest %.0f in last 30s, noise %.0f, speech starts at %.0f",
                         self.loudest, self.noise, self.speech_level())
                self.loudest, self._level_logged = 0.0, time.time()
            if not speaking:
                if level > self.speech_level():
                    speaking = True
                    frames = list(pre_roll) + [block]
                    quiet_blocks = 0
                else:
                    self.noise = 0.98 * self.noise + 0.02 * level   # follow slow room changes
                    pre_roll.append(block)
                    waited += 1 / BLOCKS_PER_SEC
                    if start_timeout is not None and waited >= start_timeout:
                        return None
                continue
            frames.append(block)
            quiet_blocks = quiet_blocks + 1 if level < self.speech_level() * 0.7 else 0
            if quiet_blocks >= end_silence * BLOCKS_PER_SEC or len(frames) >= max_seconds * BLOCKS_PER_SEC:
                break
        audio = np.concatenate(frames)
        if len(audio) < 0.35 * SR:
            return None
        return audio


def _rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))


# ---------------------------------------------------------------- audio out
class Speaker:
    """Speaks sentences in order: the next sentence is synthesized while the current one plays."""

    RATE = 24000

    def __init__(self) -> None:
        self.pipe = None   # Kokoro, loaded only if the online voice is unreachable
        self.text_q: queue.Queue[tuple[str, str]] = queue.Queue()
        self.voices = L.Voices()
        self.audio_q: queue.Queue[np.ndarray | None] = queue.Queue()
        self.pending = 0
        self.lock = threading.Lock()
        self.idle = threading.Event()
        self.idle.set()
        threading.Thread(target=self._synth_loop, daemon=True).start()
        threading.Thread(target=self._play_loop, daemon=True).start()

    def warm_up(self) -> None:
        if self.voices.synth("Ready.", "en") is None:   # offline: load the local voice now
            self._kokoro("Ready.")

    def _kokoro(self, text: str):
        if self.pipe is None:
            from kokoro import KPipeline
            self.pipe = KPipeline(lang_code="b" if VOICE[0] == "b" else "a", repo_id="hexgrad/Kokoro-82M")
        chunks = [np.asarray(a, dtype=np.float32)
                  for _, _, a in self.pipe(text, voice=VOICE, speed=VOICE_SPEED) if a is not None]
        return np.concatenate(chunks) if chunks else None

    def say(self, text: str, lang: str = "en") -> None:
        text = _speakable(text) if lang == "en" else L.speakable(text, lang)
        if not text:
            return
        with self.lock:
            self.pending += 1
            self.idle.clear()
        self.text_q.put((text, lang))

    def wait(self) -> None:
        self.idle.wait()

    def _synth_loop(self) -> None:
        while True:
            text, lang = self.text_q.get()
            try:
                if lang == "en":   # same girl voice as Telugu (Shruti); local Kokoro voice if offline
                    audio = self.voices.synth(text, "en")
                    self.audio_q.put(audio if audio is not None else self._kokoro(text))
                else:
                    self.audio_q.put(self.voices.synth(text, lang))
            except Exception:
                log.exception("speech synthesis failed")
                self.audio_q.put(None)

    def _play_loop(self) -> None:
        while True:
            audio = self.audio_q.get()
            try:
                if audio is not None and len(audio):
                    if ORB.state is not None:
                        ORB.set("speaking")
                    sd.play(audio, self.RATE)
                    sd.wait()
            except Exception:
                log.exception("playback failed")
            with self.lock:
                self.pending -= 1
                if self.pending <= 0:
                    self.pending = 0
                    self.idle.set()


def _speakable(text: str) -> str:
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*_#`>|~]+", " ", text)
    text = re.sub(r"[^\w\s.,!?;:'\"()%$&/+-]", " ", text)   # drop emojis and symbols
    return re.sub(r"\s+", " ", text).strip()


def chime(high: bool = True) -> None:
    """Short 'I'm listening' (rising) or 'done listening' (falling) tone."""
    rate = 24000
    t = np.linspace(0, 0.09, int(rate * 0.09), endpoint=False)
    f1, f2 = (660, 990) if high else (880, 587)
    tone = np.concatenate([np.sin(2 * np.pi * f1 * t), np.sin(2 * np.pi * f2 * t)])
    fade = np.minimum(1, np.minimum(np.arange(len(tone)), np.arange(len(tone))[::-1]) / 300)
    try:
        sd.play((0.25 * tone * fade).astype(np.float32), rate)
        sd.wait()
    except Exception:
        log.exception("chime failed")


# ---------------------------------------------------------------- brain
def ensure_ollama() -> None:
    """Start Ollama if it isn't running, and load the model so the first answer is quick."""
    for attempt in range(60):
        try:
            httpx.get(f"{OLLAMA_URL}/api/version", timeout=2)
            break
        except Exception:
            if attempt == 0 and OLLAMA_EXE.exists():
                log.info("starting ollama serve")
                subprocess.Popen([str(OLLAMA_EXE), "serve"], creationflags=0x08000000)
            time.sleep(1)
    try:
        httpx.post(f"{OLLAMA_URL}/api/generate",
                   json={"model": MODEL, "prompt": "", "keep_alive": "60m", "options": {"num_ctx": 2048}}, timeout=120)
        log.info("model %s loaded", MODEL)
    except Exception:
        log.exception("could not preload model")


SENTENCE_END = re.compile(r"(?<=[.!?\u0964])\s+")   # \u0964 = Hindi full stop (danda)


ENGLISH_ACTION = re.compile(r"\b(youtube|open|play|weather|time|remind|reminder|timer|volume|search|google|chrome|spotify|music)\b", re.I)


def ollama_once(model: str, system: str, user: str, keep_alive: str = "60m") -> str:
    r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=120, json={
        "model": model, "stream": False, "keep_alive": keep_alive,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"num_ctx": 2048, "temperature": 0.2, "num_predict": 80}})
    r.raise_for_status()
    return r.json()["message"]["content"].strip().strip('"')


def think_and_speak(history: list[dict], speaker: Speaker, lang: str = "en") -> str:
    """Stream the reply from Ollama and speak each sentence as soon as it is complete."""
    if lang == "te":   # short prompt: the long English one costs ~9 s of reading on this CPU
        system = f"You are {NAME}, a sweet voice assistant. One or two short spoken sentences, no lists." + L.reply_rule(lang)
    else:
        system = system_prompt(L.reply_rule(lang))
    messages = [{"role": "system", "content": system}] + history
    model = L.BRAIN[lang] or MODEL
    buffer, full = "", ""
    with httpx.stream(
        "POST", f"{OLLAMA_URL}/api/chat", timeout=120,
        json={"model": model, "messages": messages, "stream": True, "keep_alive": "60m",
              "options": {"num_ctx": 2048, "temperature": 0.6, "num_predict": 90}},
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            piece = data.get("message", {}).get("content", "")
            buffer += piece
            full += piece
            parts = SENTENCE_END.split(buffer)
            for sentence in parts[:-1]:
                speaker.say(sentence, lang)
            buffer = parts[-1]
            if data.get("done"):
                break
    speaker.say(buffer, lang)
    return full.strip()


# ---------------------------------------------------------------- assistant
PAUSED = threading.Event()
STOPPING = threading.Event()


class Olvis:
    def __init__(self) -> None:
        from faster_whisper import WhisperModel
        log.info("loading models")
        self.ears = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=6)
        self.speaker = Speaker()
        self.lang_ears = L.Ears()
        self.lang_ears.warm_up()
        self.last_logprob = 0.0
        self.speaker.warm_up()
        ensure_ollama()
        self.mic = Mic()
        self.actions = Actions(say=self._say_async, confirm=self._confirm)
        self.history: list[dict] = []
        self.last_talk = 0.0

    # -- helpers
    def hear(self, audio: np.ndarray, hint: str = NAME) -> str:
        segments, _ = self.ears.transcribe(
            audio.astype(np.float32) / 32768.0, language="en", beam_size=1,
            condition_on_previous_text=False, without_timestamps=True,
            hotwords=hint,   # tells Whisper the name exists; it otherwise hears "all this"/"Elvis"
        )
        segments = [s for s in segments if s.no_speech_prob < 0.6]
        self.last_logprob = float(np.mean([s.avg_logprob for s in segments])) if segments else -9.0
        return " ".join(s.text for s in segments).strip()

    def language_of(self, audio: np.ndarray, english_text: str) -> tuple[str, str]:
        """(text, lang). Confident English skips detection so English replies stay fast."""
        short = len((english_text or "").split()) <= 6
        # short Telugu phrases fool the English ears ("ఏం చేస్తున్నావ్" -> "I'm Justin now", -0.45), so a short
        # request must be very clear to skip the language check
        if english_text and (self.last_logprob > -0.3 or (self.last_logprob > -0.45 and not short)):
            return english_text, "en"
        if self.last_logprob > -1.1 and ENGLISH_ACTION.search(english_text or ""):
            return english_text, "en"   # accented English command, e.g. "YouTube open": don't send it to Hindi
        f32 = audio.astype(np.float32) / 32768.0
        lang, conf = self.lang_ears.detect(f32, english_unsure=self.last_logprob < -0.7)
        log.info("language: %s (%.2f, English confidence %.2f)", lang, conf, self.last_logprob)
        if lang == "en":
            if short and self.last_logprob < -0.3:
                # the detector also hears Telugu small talk as English: look for everyday Telugu words instead
                te_text = self.lang_ears.transcribe(f32, "te")
                if L.looks_telugu(te_text):
                    log.info("language: te (Telugu words found despite English guess)")
                    return te_text, "te"
            return english_text, "en"
        return self.lang_ears.transcribe(f32, lang), lang

    def speak_now(self, text: str, lang: str = "en") -> None:
        """Speak and wait, with the mic muted so Olvis doesn't hear itself."""
        self.mic.enabled = False
        try:
            self.speaker.say(text, lang)
            self.speaker.wait()
        finally:
            time.sleep(0.15)
            self.mic.flush()
            self.mic.enabled = True

    def _say_async(self, text: str) -> None:   # called by timer threads
        log.info("timer fired: %r", text)
        popup(f"{NAME} reminder", text)
        ANNOUNCEMENTS.put(text)

    def deliver_announcements(self) -> None:
        """Speak queued reminders and run typed test commands (main thread only)."""
        while not ANNOUNCEMENTS.empty():
            text = ANNOUNCEMENTS.get()
            self.mic.enabled = False
            ORB.set("speaking")
            chime(True)
            try:
                self.speak_now(text)
            finally:
                ORB.set(None)
            log.info("announced: %r", text)
        if INBOX.exists():
            try:
                request = INBOX.read_text(encoding="utf-8-sig").strip()
            finally:
                INBOX.unlink(missing_ok=True)
            if request:
                log.info("typed request: %r", request)
                self.answer(request)

    def capture(self, **kw):
        """Mic capture that pauses to deliver reminders, then keeps waiting."""
        while True:
            audio = self.mic.capture(**kw)
            if audio is not ANNOUNCE:
                return audio
            self.deliver_announcements()

    def _confirm(self, question: str) -> bool:
        self.speak_now(question)
        ORB.set("listening")
        audio = self.capture(start_timeout=6, end_silence=0.9, max_seconds=5)
        ORB.set("thinking")
        answer = self.hear(audio) if audio is not None else ""
        log.info("confirm answer: %r", answer)
        return bool(YES_RE.search(answer))

    def listen_for_request(self, timeout: float) -> tuple[str, str]:
        audio = self.capture(start_timeout=timeout, end_silence=1.1, max_seconds=20)
        if audio is None:
            return "", "en"
        text = self.hear(audio)
        wake = is_wake(text)
        if wake is not None:   # "Hey Olvis" said again inside a follow-up
            text = strip_wake(text, wake)
        text, lang = self.language_of(audio, text.strip(" ,.!?"))
        return text.strip(" ,.!?"), lang

    # -- main flow
    def run(self) -> None:
        self.mic.start()
        self.speak_now(f"{NAME} is ready.")
        log.info("ready, listening for wake word")
        while not STOPPING.is_set():
            if PAUSED.is_set():
                time.sleep(0.3)
                continue
            audio = self.capture(start_timeout=None, end_silence=0.45, max_seconds=6)
            if audio is None:
                continue
            heard = self.hear(audio, hint=f"Hey {NAME}")
            wake = is_wake(heard)
            if wake is not None:
                save_clip(audio, heard)   # only wake attempts are kept, never other conversation
            if wake is None:
                log.info("heard speech without wake word (%.1fs, peak %.0f)",   # text not logged
                         len(audio) / SR, float(np.abs(audio).max()))
                continue
            level = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
            if level < WAKE_MIN_LEVEL or self.last_logprob < WAKE_MIN_LOGPROB:
                # faint background speech (a video, people nearby) that Whisper guessed was "Hey Olvis"
                log.info("ignored unclear wake (level %.0f, confidence %.2f)", level, self.last_logprob)
                continue
            log.info("wake: %r (level %.0f, confidence %.2f)", heard, level, self.last_logprob)
            request = strip_wake(heard, wake)
            try:
                self.conversation(request, audio)
            except Exception:
                log.exception("conversation failed")
                self.speak_now("Sorry, something went wrong.")
            finally:
                ORB.set(None)   # hide the orb: asleep until the next "Hey Olvis"

    def conversation(self, request: str, wake_audio: np.ndarray | None = None) -> None:
        lang = "en"
        if time.time() - self.last_talk > FORGET_AFTER_SECONDS:
            self.history = []
        if not request:
            ORB.set("listening")
            self.mic.enabled = False
            chime(True)
            self.mic.flush()
            self.mic.enabled = True
            request, lang = self.listen_for_request(timeout=6)
            if lang == "en" and not looks_like_request(request, follow_up=False) or not request.strip():
                log.info("no clear request after wake word: %r", request)
                chime(False)
                return
        elif wake_audio is not None and len(request.split()) >= 1:
            ORB.set("thinking")
            request, lang = self.language_of(wake_audio, request)   # request said in the same breath
        # One "Hey Olvis" = one request. Afterwards Olvis goes back to waiting for the
        # wake word (no follow-up listening), as Pri asked.
        log.info("request (%s): %r", lang, request)
        ORB.set("thinking")
        if lang == "en" and STOP_RE.fullmatch(request.strip(" ,.!?")):
            self.speak_now(polite_goodbye(request))
        elif lang == "en":
            self.answer(request)
        else:
            self.answer_in(request, lang)
            self.last_talk = time.time()
        ORB.set(None)
        chime(False)
        log.info("back to sleep, waiting for wake word")

    def answer(self, request: str) -> None:
        reply = None
        try:
            reply = small_talk_en(request) or self.actions.handle(request)
        except Exception:
            log.exception("action failed")
            reply = "Sorry, I couldn't do that."
        if reply:
            # Setting for people more comfortable in Telugu: time, date and weather are always spoken in Telugu.
            telugu = L.info_telugu(reply) if ACTION_SETTINGS.get("time_weather_in_telugu") else None
            reply = telugu or reply
            log.info("action reply: %r", reply)
            self.speak_now(reply, "te" if telugu else "en")
            self.history += [{"role": "user", "content": request},
                             {"role": "assistant", "content": reply}]
        else:
            self.history.append({"role": "user", "content": request})
            self.mic.enabled = False
            try:
                text = think_and_speak(self.history, self.speaker)
                self.speaker.wait()
                log.info("brain reply: %r", text)
                self.history.append({"role": "assistant", "content": text})
            except Exception:
                log.exception("brain failed")
                self.history.pop()
                self.speaker.say("Sorry, my brain isn't responding right now.")
                self.speaker.wait()
            finally:
                time.sleep(0.15)
                self.mic.flush()
                self.mic.enabled = True
        self.history = self.history[-6:]   # short memory keeps replies fast on this CPU


def _answer_in(self, request: str, lang: str) -> None:
    """Hindi/Telugu: understand the command in English for actions, otherwise let the brain reply."""
    name = L.NAMES[lang]
    reply, direct = None, None
    try:
        direct = L.small_talk(request) if lang == "te" else None   # "ఏం చేస్తున్నావ్": instant, no brain
        if direct:
            pass
        elif L.is_command(request):        # a computer command: translate, run it, reply in the user's language
            english = ollama_once(L.BRAIN[lang] or MODEL, L.TRANSLATE_PROMPT.format(src=name), request)
            if re.search("\u0906\u091c|\u0c08 ?\u0c30\u0c4b\u0c1c\u0c41|\u0c07\u0c35\u0c3e\u0c33", request):   # aaj / eeroju / ivaala = today
                english = re.sub(r"\btomorrow\b", "today", english, flags=re.I)
            log.info("%s command -> %r", name, english)
            reply = self.actions.handle(english) if english else None
        # a question (or a command Olvis can't do) falls through to think_and_speak below, which streams:
        # the first sentence is spoken while the rest is still being written
    except Exception:
        log.exception("%s request failed", name)
    self.mic.enabled = False
    try:
        if direct:
            self.speaker.say(direct, lang)
            text = direct
        elif reply:
            try:
                said = (L.quick_telugu(reply) if lang == "te" else None) or ollama_once(L.BRAIN[lang] or MODEL, L.REPLY_PROMPT.format(dst=name, script=L.SCRIPT[lang]), reply)
            except Exception:
                said, lang = reply, "en"
            self.speaker.say(said, lang)
            text = said
        else:
            self.history.append({"role": "user", "content": request})
            text = think_and_speak(self.history, self.speaker, lang)
            self.history.pop()
        self.speaker.wait()
        log.info("%s reply: %r", name, text)
        self.history += [{"role": "user", "content": request}, {"role": "assistant", "content": text}]
        self.history = self.history[-6:]
    except Exception:
        log.exception("brain failed (%s)", name)
        self.speaker.say("Sorry, my brain isn't responding right now.")
        self.speaker.wait()
    finally:
        time.sleep(0.15)
        self.mic.flush()
        self.mic.enabled = True


Olvis.answer_in = _answer_in


# ---------------------------------------------------------------- tray icon
def run_tray(olvis_thread: threading.Thread) -> None:
    import pystray
    from PIL import Image, ImageDraw

    def icon_image(paused: bool) -> Image.Image:
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((4, 4, 60, 60), fill=(120, 120, 120) if paused else (37, 99, 235))
        d.ellipse((20, 20, 44, 44), outline="white", width=6)
        return img

    def toggle_pause(icon, item):
        if PAUSED.is_set():
            PAUSED.clear()
        else:
            PAUSED.set()
        icon.icon = icon_image(PAUSED.is_set())
        icon.title = f"{NAME}: paused" if PAUSED.is_set() else f'{NAME}: say "Hey {NAME}"'

    def open_log(icon, item):
        os.startfile(LOG_PATH)

    def quit_app(icon, item):
        STOPPING.set()
        icon.stop()

    icon = pystray.Icon(
        NAME, icon_image(False), f'{NAME}: say "Hey {NAME}"',
        menu=pystray.Menu(
            pystray.MenuItem(lambda item: "Resume listening" if PAUSED.is_set() else "Pause listening",
                             toggle_pause),
            pystray.MenuItem("Open log", open_log),
            pystray.MenuItem(f"Quit {NAME}", quit_app),
        ),
    )
    icon.run()


def main() -> None:
    # Only one Olvis at a time.
    lock = socket.socket()
    try:
        lock.bind(("127.0.0.1", 47391))
    except OSError:
        log.info("another Olvis is already running; exiting")
        return
    log.info("starting %s (model %s, voice %s)", NAME, MODEL, VOICE)

    def worker():
        try:
            Olvis().run()
        except Exception:
            log.exception("Olvis crashed")
        finally:
            STOPPING.set()

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    if "--no-tray" in sys.argv:
        t.join()
    else:
        run_tray(t)
    log.info("stopped")
    os._exit(0)


if __name__ == "__main__":
    main()
