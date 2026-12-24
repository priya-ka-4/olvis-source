"""Telugu / Hindi support for Olvis: language detection, ears, voices and prompts.

English keeps the fast path (base.en ears, Kokoro British voice, llama3.2:3b).
Hindi:  ears Whisper small (multilingual), voice Kokoro hf_alpha, brain gemma3:4b.
Telugu: ears whisper-telugu-small (IIT Madras, converted to int8), voice Meta MMS, brain gemma3:4b.
Models load the first time each language is used, so English start-up stays the same.
"""
from __future__ import annotations

import logging
import re
import threading
import unicodedata
from pathlib import Path

import numpy as np

log = logging.getLogger("olvis")

LANGS = ("en", "te")            # Hindi switched off for now (Pri, 2026-12-22); add "hi" back to re-enable
NAMES = {"en": "English", "hi": "Hindi", "te": "Telugu"}
SCRIPT = {"hi": "Devanagari script", "en": "English",
          # kept short on purpose: every prompt word costs ~25 ms on this CPU, and gemma3 can't reuse a cached prompt
          "te": ("casual Hyderabadi Telugu in Telugu script, with a few English words in "
                 "English letters where people in Hyderabad would naturally use them. Answer exactly what was asked. "
                 "Warm and friendly, never formal or old-style Telugu, no emojis")}
BRAIN = {"en": None, "hi": None, "te": None}       # None = Olvis's one model (gemma3:4b)
TELUGU_EARS = Path(__file__).resolve().parent.parent / "models" / "whisper-telugu-small-ct2"
SHRUTI = "te-IN-ShrutiNeural"   # Microsoft female Telugu voice (Pri chose it 2026-12-22)
FAST_INDIC_SHARE = 0.6          # whisper base Telugu share above this is trusted without whisper small
MIN_CONFIDENCE = 0.5            # below this, treat the request as English


class Ears:
    """Detects en / hi / te and transcribes Hindi and Telugu. English is left to Olvis's base.en model."""

    def __init__(self) -> None:
        self._small = None
        self._base = None
        self._telugu = None
        self._lock = threading.Lock()

    def _load_small(self):
        if self._small is None:
            from faster_whisper import WhisperModel
            log.info("loading multilingual ears (whisper small)")
            self._small = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=6)
        return self._small

    def _load_base(self):
        if self._base is None:
            from faster_whisper import WhisperModel
            self._base = WhisperModel("base", device="cpu", compute_type="int8", cpu_threads=6)
        return self._base

    def _load_telugu(self):
        if self._telugu is None:
            from faster_whisper import WhisperModel
            log.info("loading Telugu ears")
            self._telugu = WhisperModel(str(TELUGU_EARS), device="cpu", compute_type="int8", cpu_threads=6)
        return self._telugu

    def warm_up(self) -> None:
        def load():
            self._load_base(); self._load_small(); self._load_telugu()
        threading.Thread(target=load, daemon=True).start()

    def detect(self, audio_f32: np.ndarray, english_unsure: bool = False) -> tuple[str, float]:
        """Most likely of en/hi/te and its probability (renormalised over the three).
        english_unsure: the English model could not make sense of the audio, so a short
        Hindi/Telugu phrase with a modest score is preferred over a weak English guess."""
        with self._lock:
            # fast check first (whisper base, ~0.7 s): trust it only when it clearly hears an Indian language;
            # otherwise ask the more accurate whisper small (~2 s), which base sometimes overrules wrongly
            _, _, probs = self._load_base().detect_language(audio_f32)
            p = {k: v for k, v in probs if k in LANGS}
            total = sum(p.values()) or 1.0
            indic = max((k for k in LANGS if k != "en"), key=lambda k: p.get(k, 0.0))
            if p.get(indic, 0.0) / total > FAST_INDIC_SHARE:
                return indic, p[indic] / total
            _, _, probs = self._load_small().detect_language(audio_f32)
        p = {k: v for k, v in probs if k in LANGS}
        total = sum(p.values()) or 1.0
        share = {k: p.get(k, 0.0) / total for k in LANGS}
        best = max(LANGS, key=share.get)
        indic = max((k for k in LANGS if k != "en"), key=share.get)
        if best == "en" and english_unsure and share["en"] < 0.7 and share[indic] > 0.25:
            return indic, share[indic]
        if best != "en" and share[best] < MIN_CONFIDENCE:
            return "en", share["en"]
        return best, share[best]

    def transcribe(self, audio_f32: np.ndarray, lang: str) -> str:
        with self._lock:
            model = self._load_telugu() if lang == "te" else self._load_small()
            segs, _ = model.transcribe(audio_f32, language=lang, beam_size=1, without_timestamps=True,
                                       condition_on_previous_text=False)
            return " ".join(s.text for s in segs if s.no_speech_prob < 0.6).strip()


class Voices:
    """Hindi (Kokoro) and Telugu (MMS) text-to-speech at 24 kHz, loaded on first use."""

    RATE = 24000

    def __init__(self) -> None:
        self._hi = None
        self._te = None

    def synth(self, text: str, lang: str, speed: float = 1.0) -> np.ndarray | None:
        if lang == "hi":
            if self._hi is None:
                from kokoro import KPipeline
                self._hi = KPipeline(lang_code="h", repo_id="hexgrad/Kokoro-82M")
            chunks = [np.asarray(a, np.float32) for _, _, a in self._hi(text, voice="hf_alpha", speed=speed)
                      if a is not None]
            return np.concatenate(chunks) if chunks else None
        if lang == "en":                                # same voice in English; None -> caller uses offline voice
            try:
                return self._shruti(text)
            except Exception as e:
                logging.getLogger("olvis").warning("Shruti voice failed (%s), using offline English voice", e)
                return None
        if lang == "te":
            try:
                return self._shruti(text)
            except Exception as e:                      # offline or Microsoft unreachable: local voice
                logging.getLogger("olvis").warning("Shruti voice failed (%s), using offline Telugu voice", e)
                return self._mms(_mms_text(text))
        return None

    def _shruti(self, text: str) -> np.ndarray:
        """Microsoft's Telugu neural voice (needs internet; only the reply text is sent)."""
        import asyncio, io
        import edge_tts
        import soundfile as sf

        async def fetch() -> bytes:
            out = bytearray()
            async for chunk in edge_tts.Communicate(text, SHRUTI, rate="+5%").stream():
                if chunk["type"] == "audio":
                    out += chunk["data"]
            return bytes(out)

        data = asyncio.run(asyncio.wait_for(fetch(), timeout=8))
        wav, rate = sf.read(io.BytesIO(data), dtype="float32")
        if rate != self.RATE:
            from scipy.signal import resample_poly
            wav = resample_poly(wav, self.RATE, rate).astype(np.float32)
        return wav

    def _mms(self, text: str) -> np.ndarray | None:
        if not text:
            return None
        import torch
        from scipy.signal import resample_poly
        if self._te is None:
            from transformers import AutoTokenizer, VitsModel
            self._te = (AutoTokenizer.from_pretrained("facebook/mms-tts-tel"),
                        VitsModel.from_pretrained("facebook/mms-tts-tel").eval())
        tok, model = self._te
        with torch.no_grad():
            wav = model(**tok(text, return_tensors="pt")).waveform[0].numpy()
        return resample_poly(wav, self.RATE, model.config.sampling_rate).astype(np.float32)

        return None


_TE_UNITS = ["సున్నా", "ఒకటి", "రెండు", "మూడు", "నాలుగు", "ఐదు", "ఆరు", "ఏడు", "ఎనిమిది", "తొమ్మిది",
             "పది", "పదకొండు", "పన్నెండు", "పదమూడు", "పధ్నాలుగు", "పదిహేను", "పదహారు", "పదిహేడు", "పద్దెనిమిది",
             "పందొమ్మిది"]
_TE_TENS = {2: "ఇరవై", 3: "ముప్పై", 4: "నలభై", 5: "యాభై", 6: "అరవై", 7: "డెబ్బై", 8: "ఎనభై", 9: "తొంభై"}


def _te_number(n: int) -> str:
    if n < 20:
        return _TE_UNITS[n]
    if n < 100:
        return _TE_TENS[n // 10] + ("" if n % 10 == 0 else " " + _TE_UNITS[n % 10])
    if n < 1000:
        head = "వంద" if n // 100 == 1 else _TE_UNITS[n // 100] + " వందల"
        return head + ("" if n % 100 == 0 else " " + _te_number(n % 100))
    return " ".join(_TE_UNITS[int(d)] for d in str(n))          # long numbers digit by digit


def _te_digits(text: str) -> str:
    """The Telugu voice can't read digits, so 5:45 -> ఐదు గంటల నలభై ఐదు నిమిషాలు, 72 -> డెబ్బై రెండు."""
    text = re.sub(r"\b(\d{1,2}):(\d{2})\b",
                  lambda m: _te_number(int(m[1])) + (" గంటలు" if m[2] == "00"
                                                     else " గంటల " + _te_number(int(m[2])) + " నిమిషాలు"), text)
    text = text.replace("%", " శాతం").replace("°F", " డిగ్రీలు").replace("°C", " డిగ్రీలు").replace("°", " డిగ్రీలు")
    return re.sub(r"\d+", lambda m: _te_number(int(m[0])), text)


def _mms_text(text: str) -> str:
    """The offline Telugu voice only knows Telugu letters: numbers become words, English is dropped."""
    text = _te_digits(text)
    text = "".join(c if "\u0c00" <= c <= "\u0c7f" or c in " ,.?!\u200c\u200d'-" else " " for c in text)
    return re.sub(r"\s+", " ", text).strip()


def speakable(text: str, lang: str = "hi") -> str:
    """Strip links, markdown and emojis but keep every letter and vowel sign of Indian scripts."""
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*_#`>|~]+", " ", text)
    if lang == "te":
        # Telugu + English letters, digits and punctuation; drop stray other-script words the model slips in
        text = "".join(c if "\u0c00" <= c <= "\u0c7f" or c.isascii() or c in "\u200c\u200d°" else " " for c in text)
        text = re.sub(r"[^\w\s\u0c00-\u0c7f.,!?:'%°-]", " ", text)
    else:
        text = "".join(c if unicodedata.category(c)[0] in "LMNZP" or c in "%$&/+-" else " " for c in text)
    return re.sub(r"\s+", " ", text).strip()


def reply_rule(lang: str) -> str:
    if lang == "en":
        return " The user is speaking English now: reply in English."
    if lang == "te":
        return f" Reply in {SCRIPT['te']}. Ignore 'Hey Olvis' at the start."
    return (f" The user is speaking {NAMES[lang]}. Reply ONLY in {NAMES[lang]}, written in {SCRIPT[lang]}, "
            "never in any other language or script. The transcript may start with the wake words "
            "'Hey Olvis' written in that script: ignore them.")


# Words that mean the user wants the computer to DO something (Hindi, Telugu, and English loanwords
# as Whisper writes them in either script). Anything else is answered as a question.
COMMAND_WORDS = re.compile("|".join([
    # weather / time / date
    "मौसम", "मोसम", "बारिश", "तापमान", "समय", "टाइम", "बजे", "बज", "तारीख", "दिनांक",
    "వాతావరణ", "వర్షం", "ఉష్ణోగ్రత", "సమయ", "టైం", "టైమ్", "గంటలు", "తేదీ", "వెదర్", "వెథర్", "టెంపరేచర్", "డేట్",
    # open / play / search
    "खोल", "चला", "बजाओ", "सर्च", "ढूंढ", "खोजो", "गाना",
    "తెరువ", "తెరవ", "ఓపెన్", "ప్లే", "పెట్టు", "వెతుకు", "సెర్చ్", "పాట",
    "यूट्यूब", "युट्यूब", "క్రోమ్", "यूट्यूब", "యూట్యూబ్", "యుట్యూబ్", "गूगल", "గూగుల్", "क्रोम",
    # timers / reminders / volume / media / screen
    "याद", "टाइमर", "अलार्म", "आवाज़", "आवाज", "वॉल्यूम", "रोको", "अगला", "स्क्रीनशॉट", "लॉक", "बंद",
    "గుర్తు", "రిమైండ", "టైమర్", "మ్యూజిక్", "సాంగ్", "స్పాటిఫై", "అలారం", "సౌండ్", "వాల్యూమ్", "ఆపు", "తర్వాత", "స్క్రీన్\u200cషాట్", "స్క్రీన్", "లాక్",
    r"\b(?:open|play|youtube|google|chrome|timer|remind|weather|time|volume|screenshot|lock)\b",
]), re.I)


def is_command(text: str) -> bool:
    return bool(COMMAND_WORDS.search(text))


ANSWER_RULE = ("You are Olvis, a friendly voice assistant. Reply in {src}, written in {script}, in one or two "
               "short sentences that will be spoken aloud: no lists, markdown or emojis. Answer the question "
               "itself; never just repeat it. Ignore wake words like 'Hey Olvis'.")
TRANSLATE_PROMPT = ("Translate the user's {src} voice command into short, plain English, as a command a person "
                    "would say to a voice assistant (e.g. 'open YouTube', 'what's the weather tomorrow', "
                    "'remind me in 10 minutes to drink water'). Ignore any wake words like 'Hey Olvis'. "
                    "Output only the English command.")
REPLY_PROMPT = ("Translate this short assistant reply into {dst}, written in {script}. Keep every number "
                "and time as digits exactly as given (e.g. 5:45, 72). "
                "Output only the translation.")


# Instant Telugu-English replies for Olvis's common action replies: no brain call, so no wait.
_QUICK_TE = [
    (r"Opening (.+?)\.?$", r"సరే, \1 open చేస్తున్నా."),
    (r"Here's YouTube for (.+?)\.?$", r"సరే, YouTube లో \1 పెడుతున్నా."),
    (r"Searching for (.+?)\.?$", r"\1 కోసం search చేస్తున్నా."),
    (r"Timer set for (.+?)\.?$", r"\1 కి timer పెట్టిన."),
    (r"Okay, I'll remind you in (.+?) to (.+?)\.?$", r"సరే, \1 లో \2 అని remind చేస్తా."),
    (r"Volume up\.?$", "Volume పెంచిన."),
    (r"Volume down\.?$", "Volume తగ్గించిన."),
    (r"Volume at maximum\.?$", "Volume full చేసిన."),
    (r"Done\.?$", "అయిపోయింది!"),
    (r"Next\.?$", "Next song."),
    (r"Previous\.?$", "Previous song."),
    (r"Locking\.?$", "Lock చేస్తున్నా."),
    (r"Okay, cancelled\.?$", "సరే, cancel చేసిన."),
    (r"Okay\.?$", "సరే."),
    (r"Screenshot saved.*", "Screenshot తీసిన, Pictures folder లో save అయింది."),
]


# Time, date and weather in everyday Telugu, straight from Olvis's English reply: no brain call, so no wait.
_WEATHER_TE = {
    "clear": "ఆకాశం clear గా ఉంది", "mostly clear": "ఆకాశం దాదాపు clear గా ఉంది",
    "partly cloudy": "కొంచెం మబ్బుగా ఉంది", "cloudy": "మబ్బుగా ఉంది", "foggy": "పొగమంచు ఉంది",
    "light drizzle": "సన్నగా తుంపర పడుతుంది", "drizzly": "తుంపర పడుతుంది", "heavy drizzle": "తుంపర గట్టిగా పడుతుంది",
    "light rain": "చిన్న వర్షం పడుతుంది", "rainy": "వర్షం పడుతుంది", "heavy rain": "పెద్ద వర్షం పడుతుంది",
    "freezing rain": "మంచు వర్షం పడుతుంది", "light snow": "కొంచెం మంచు పడుతుంది", "snowy": "మంచు పడుతుంది",
    "heavy snow": "మంచు బాగా పడుతుంది", "snow grains": "మంచు పడుతుంది", "light showers": "చిన్న జల్లులు పడుతున్నాయి",
    "showers": "జల్లులు పడుతున్నాయి", "heavy showers": "పెద్ద జల్లులు పడుతున్నాయి", "snow showers": "మంచు పడుతుంది",
    "heavy snow showers": "మంచు బాగా పడుతుంది", "thunderstorms": "ఉరుములతో వర్షం పడుతుంది",
    "thunderstorms with hail": "ఉరుములు, వడగళ్ల వర్షం పడుతుంది", "severe thunderstorms": "ఉరుములతో పెద్ద వర్షం పడుతుంది",
    "mixed": "వాతావరణం మారుతూ ఉంది",
}
_DAYS_TE = {"Monday": "సోమవారం", "Tuesday": "మంగళవారం", "Wednesday": "బుధవారం", "Thursday": "గురువారం",
            "Friday": "శుక్రవారం", "Saturday": "శనివారం", "Sunday": "ఆదివారం"}


def _part_of_day_te(hour: int) -> str:
    """0-23 -> the Telugu word people say before the time."""
    if hour < 4 or hour >= 19:
        return "రాత్రి"
    return "ఉదయం" if hour < 12 else "మధ్యాహ్నం" if hour < 16 else "సాయంత్రం"


def info_telugu(reply: str) -> str | None:
    """Telugu version of a time, date or weather reply; None for anything else."""
    r = reply.strip()
    m = re.match(r"It's (\d+):(\d+) (AM|PM)\.?$", r)
    if m:
        h = int(m[1])
        return f"ఇప్పుడు టైమ్ {_part_of_day_te(h % 12 + (12 if m[3] == 'PM' else 0))} {h}:{m[2]}."
    m = re.match(r"Today is (\w+), (\w+) (\d+)\.?$", r)
    if m and m[1] in _DAYS_TE:
        return f"ఈరోజు {_DAYS_TE[m[1]]}, {m[2]} {m[3]}."
    m = re.match(r"In (.+?) it's (-?\d+) degrees and (.+?), feels like (-?\d+)\. Today's high is (-?\d+) "
                 r"with a (\d+) percent chance of rain\.?$", r)
    if m and m[3] in _WEATHER_TE:
        feels = "" if m[2] == m[4] else f" కానీ {m[4]} డిగ్రీల లాగా అనిపిస్తుంది."
        return (f"{m[1]} లో ఇప్పుడు {m[2]} డిగ్రీలు, {_WEATHER_TE[m[3]]}.{feels} "
                f"ఈరోజు ఎక్కువలో ఎక్కువ {m[5]} డిగ్రీలు, వర్షం పడే ఛాన్స్ {m[6]}%.")
    m = re.match(r"Tomorrow in (.+?): (.+?), high of (-?\d+) and low of (-?\d+) degrees, "
                 r"with a (\d+) percent chance of rain\.?$", r)
    if m:
        return (f"రేపు {m[1]} లో ఎక్కువలో ఎక్కువ {m[3]} డిగ్రీలు, తక్కువలో తక్కువ {m[4]} డిగ్రీలు. "
                f"వర్షం పడే ఛాన్స్ {m[5]}%.")
    return None


def quick_telugu(reply: str) -> str | None:
    """Telugu-English version of a common action reply, or None (then the brain translates it)."""
    info = info_telugu(reply)
    if info:
        return info
    for pat, rep in _QUICK_TE:
        m = re.match(pat, reply.strip(), re.I)
        if m:
            out = m.expand(rep)
            return re.sub(r"\b0(\d):", r"\1:", out)     # 05:45 -> 5:45
    return None


# Instant replies for everyday Telugu small talk (short requests only), so "ఏం చేస్తున్నావ్" doesn't wait on the brain.
_SMALL_TALK_TE = [
    (r"ఏం చేస్తున్న|ఏమి చేస్తున్న|ఏం జేస్తున్న", "ఏం లేదు, నీ కోసమే wait చేస్తున్నా! చెప్పు, ఏం కావాలి?"),
    (r"ఎలా ఉన్న|ఎట్లున్న|ఎట్లా ఉన్న|ఎలాగున్న|బాగున్నావా|బాగున్నవా", "నేను బాగున్నా, thanks! నువ్వు ఎట్లున్నవ్?"),
    (r"థాంక్|థ్యాంక్|ధన్యవాద|థాంక్యూ", "అయ్యో, it's okay! ఇంకేమైనా కావాలంటే చెప్పు."),
    (r"నీ పేరు|నువ్వు ఎవరు|నువ్వెవరు", "నా పేరు Olvis, నీ personal assistant ని."),
    (r"గుడ్ ?మార్నింగ్", "Good morning! ఈరోజు ఏం plan?"),
    (r"గుడ్ ?నైట్", "Good night, బాగా పడుకో!"),
    (r"^\W*(బై|బాయ్)\W*$", "Bye, మళ్లీ కలుద్దాం!"),
    (r"^\W*(హాయ్|హలో|హెలో|హాయి)\W*$", "హాయ్! చెప్పు, ఏం చేయాలి?"),
]
_WAKE_TE = re.compile(r"^\W*(హే|హాయ్|హలో)?\s*(ఓల్విస్|ఆల్విస్|ఒల్విస్|ఎల్విస్|ఆల్వీస్|ఓల్వీస్|ఆల్వేస్|ఓల్వేస్)\W*")


def small_talk(request: str) -> str | None:
    text = _WAKE_TE.sub("", request.strip())
    if len(text.split()) > 5:
        return None
    for pat, reply in _SMALL_TALK_TE:
        if re.search(pat, text):
            return reply
    return None


# Everyday Telugu words that the Telugu ears don't produce when they transliterate English speech
_TELUGU_WORDS = re.compile("|".join([
    "ఏం", "ఏంటి", "ఏమి", "ఎలా", "ఎట్ల", "ఎక్కడ", "ఎందుకు", "ఎప్పుడు", "ఎవరు", "ఏది", "ఎంత",
    "చేస్తున్న", "చేయ", "చెయ్", "చెప్పు", "చెప్ప", "ఉన్నా", "ఉంది", "ఉందా", "ఉంటు", "కావాలి", "లేదు",
    "నాకు", "నీకు", "నువ్వు", "నేను", "మీరు", "నా ", "నీ ", "ఇప్పుడు", "ఈరోజు", "రేపు", "నిన్న",
    "బాగు", "పెట్టు", "చూడు", "చూపించు", "తెరువు", "ఆపు", "వెళ్ళ", "అవును", "సరే", "కొంచెం", "ఇంకా",
    "గురించి", "వాతావరణ", "సమయం", "అయ్యింది", "పాట", "కోసం", "జోక్",
]))


def looks_telugu(text: str) -> bool:
    return bool(text and _TELUGU_WORDS.search(text + " "))
