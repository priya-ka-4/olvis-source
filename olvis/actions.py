"""Things Olvis can do on this laptop, matched from what you say.

Each handler returns the sentence Olvis should speak, or None if the
request is not an action (then the brain answers it as a question).
Deliberately limited: nothing here deletes files or runs arbitrary
commands, and power actions ask for confirmation first.
"""
from __future__ import annotations

import ctypes
import datetime as dt
import os
import re
import subprocess
import threading
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Callable, Optional

HOME = Path.home()

SITES = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "email": "https://mail.google.com",
    "mail": "https://mail.google.com",
    "outlook": "https://outlook.live.com",
    "google drive": "https://drive.google.com",
    "drive": "https://drive.google.com",
    "google calendar": "https://calendar.google.com",
    "calendar": "https://calendar.google.com",
    "google maps": "https://maps.google.com",
    "maps": "https://maps.google.com",
    "github": "https://github.com",
    "linkedin": "https://www.linkedin.com",
    "linked in": "https://www.linkedin.com",
    "indeed": "https://www.indeed.com",
    "handshake": "https://app.joinhandshake.com",
    "netflix": "https://www.netflix.com",
    "amazon": "https://www.amazon.com",
    "whatsapp": "https://web.whatsapp.com",
    "chatgpt": "https://chatgpt.com",
    "chat gpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "clod": "https://claude.ai",
    "claude ai": "https://claude.ai",
    "instagram": "https://www.instagram.com",
    "facebook": "https://www.facebook.com",
    "twitter": "https://x.com",
    "reddit": "https://www.reddit.com",
    "spotify web": "https://open.spotify.com",
    "news": "https://news.google.com",
    "weather": "https://www.google.com/search?q=weather",
    "canvas": "https://canvas.instructure.com",
}

APPS = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "paint": ["mspaint.exe"],
    "file explorer": ["explorer.exe"],
    "explorer": ["explorer.exe"],
    "files": ["explorer.exe"],
    "task manager": ["taskmgr.exe"],
    "settings": ["cmd", "/c", "start", "", "ms-settings:"],
    "camera": ["cmd", "/c", "start", "", "microsoft.windows.camera:"],
    "clock": ["cmd", "/c", "start", "", "ms-clock:"],
    "alarms": ["cmd", "/c", "start", "", "ms-clock:"],
    "store": ["cmd", "/c", "start", "", "ms-windows-store:"],
    "microsoft store": ["cmd", "/c", "start", "", "ms-windows-store:"],
    "chrome": ["cmd", "/c", "start", "", "chrome"],
    "google chrome": ["cmd", "/c", "start", "", "chrome"],
    "edge": ["cmd", "/c", "start", "", "msedge"],
    "microsoft edge": ["cmd", "/c", "start", "", "msedge"],
    "word": ["cmd", "/c", "start", "", "winword"],
    "excel": ["cmd", "/c", "start", "", "excel"],
    "powerpoint": ["cmd", "/c", "start", "", "powerpnt"],
    "outlook app": ["cmd", "/c", "start", "", "outlook"],
    "spotify": ["cmd", "/c", "start", "", "spotify:"],
    "vs code": ["cmd", "/c", "start", "", "code"],
    "visual studio code": ["cmd", "/c", "start", "", "code"],
    "pycharm": ["cmd", "/c", "start", "", "pycharm64"],
    "teams": ["cmd", "/c", "start", "", "msteams:"],
    "terminal": ["cmd", "/c", "start", "", "wt"],
    "powershell": ["cmd", "/c", "start", "", "powershell"],
    "windows powershell": ["cmd", "/c", "start", "", "powershell"],
    "power shell": ["cmd", "/c", "start", "", "powershell"],
    "windows power shell": ["cmd", "/c", "start", "", "powershell"],
    "control panel": ["control.exe"],
    "command prompt": ["cmd", "/c", "start", "", "cmd"],
    "snipping tool": ["cmd", "/c", "start", "", "ms-screenclip:"],
}

FOLDERS = {
    "downloads": HOME / "Downloads",
    "documents": HOME / "Documents",
    "desktop": HOME / "Desktop",
    "pictures": HOME / "Pictures",
    "photos": HOME / "Pictures",
    "music": HOME / "Music",
    "videos": HOME / "Videos",
    "home": HOME,
}

_NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
    "forty five": 45, "forty-five": 45, "sixty": 60, "half an": 0.5,
}

# Media / volume virtual keys
_VK = {"vol_up": 0xAF, "vol_down": 0xAE, "mute": 0xAD, "play_pause": 0xB3,
       "next": 0xB0, "prev": 0xB1}


def _press(vk: int, times: int = 1) -> None:
    for _ in range(times):
        ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
        ctypes.windll.user32.keybd_event(vk, 0, 2, 0)


def _to_number(word: str) -> Optional[float]:
    word = word.strip().lower()
    try:
        return float(word)
    except ValueError:
        return _NUM_WORDS.get(word)


def _launch(cmd: list[str]) -> None:
    subprocess.Popen(cmd, shell=False, creationflags=0x08000000)  # no console window


# Actions whose result is something on screen (pointless to see while locked)
VISIBLE = {"_youtube", "_search", "_folder", "_open"}


def is_locked() -> bool:
    """True when Windows is showing the lock screen."""
    try:
        import ctypes.wintypes
        user32 = ctypes.windll.user32
        hdesk = user32.OpenInputDesktop(0, False, 0x0100)  # DESKTOP_SWITCHDESKTOP
        if not hdesk:
            return True
        user32.CloseDesktop(hdesk)
        buf = ctypes.create_unicode_buffer(256)
        pid = ctypes.wintypes.DWORD()
        user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), ctypes.byref(pid))
        out = subprocess.run(["tasklist", "/fi", f"PID eq {pid.value}", "/fo", "csv", "/nh"],
                             capture_output=True, text=True, creationflags=0x08000000).stdout
        return "LockApp.exe" in out
    except Exception:
        return False


SETTINGS_PATH = Path(__file__).resolve().parent / "settings.json"


def _load_settings() -> dict:
    try:
        import json
        return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


SETTINGS = _load_settings()


def _save_settings() -> None:
    import json
    SETTINGS_PATH.write_text(json.dumps(SETTINGS, indent=2), encoding="utf-8")


def _geocode(name: str) -> Optional[dict]:
    """City name -> {name, lat, lon} via Open-Meteo's free geocoder."""
    import httpx
    name = name.strip(" .")
    parts = [p.strip() for p in re.split(r",| in ", name) if p.strip()]
    try:
        res = httpx.get("https://geocoding-api.open-meteo.com/v1/search", timeout=10,
                        params={"name": parts[0], "count": 10, "language": "en"}).json().get("results", [])
    except Exception:
        return None
    if not res:
        return None
    if len(parts) > 1:   # prefer a match on state / country ("Dallas, Texas")
        hint = parts[1].lower()
        res = [r for r in res if hint in (r.get("admin1", "") + " " + r.get("country", "")).lower()] or res
    r = res[0]
    return {"name": r["name"], "lat": r["latitude"], "lon": r["longitude"],
            "region": r.get("admin1", ""), "country": r.get("country", "")}


def _wmo(code: int) -> str:
    """Open-Meteo weather code -> words."""
    table = {0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "cloudy", 45: "foggy", 48: "foggy",
             51: "light drizzle", 53: "drizzly", 55: "heavy drizzle", 61: "light rain", 63: "rainy",
             65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow", 73: "snowy",
             75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers", 82: "heavy showers",
             85: "snow showers", 86: "heavy snow showers", 95: "thunderstorms", 96: "thunderstorms with hail",
             99: "severe thunderstorms"}
    return table.get(code, "mixed")


class Actions:
    """Matches a spoken request to an action and runs it."""

    def __init__(self, say: Callable[[str], None], confirm: Callable[[str], bool]):
        self.say = say            # speak asynchronously (used by timers)
        self.confirm = confirm    # ask a yes/no question, return the answer

    def handle(self, text: str) -> Optional[str]:
        q = re.sub(r"[^\w\s'.:-]", " ", text.lower())
        q = re.sub(r"\s+", " ", q).strip(" .")
        q = re.sub(r"^(please |can you |could you |would you |will you |i want you to |i want to )+", "", q)
        q = re.sub(r" (please|for me)$", "", q)
        # "go to chrome and open chatgpt link" -> "open chatgpt"
        q = re.sub(r"\b(?:go to|open|use) (?:google )?(?:chrome|edge|the browser|browser) and (?:open|go to)\b", "open", q)
        q = re.sub(r" (?:in|on|using|with) (?:google )?(?:chrome|edge|the browser|browser)$", "", q)
        q = re.sub(r" (?:link|website|web site|site|page|web page)$", "", q)
        q = re.sub(r" (please|for me)$", "", q)
        for fn in (self._location, self._weather, self._time, self._timer, self._reminder,
                   self._volume, self._media, self._youtube, self._search, self._folder,
                   self._open, self._screenshot, self._lock, self._power):
            reply = fn(q)
            if reply:
                if fn.__name__ in VISIBLE and is_locked():
                    reply += " Your laptop is locked, so you'll see it after you unlock."
                return reply
        return None

    # ---- weather (Open-Meteo: free, no account; only your city name is sent) ----
    def _location(self, q):
        m = re.search(r"^(?:my city is|i live in|i am in|i'm in|set my (?:city|location) to|my location is) (.+)$", q)
        if not m:
            return None
        place = _geocode(m.group(1))
        if not place:
            return f"I couldn't find {m.group(1)}. Try saying the city and state."
        SETTINGS["city"] = place
        _save_settings()
        return f"Got it, I'll use {place['name']} for weather."

    def _weather(self, q):
        if not re.search(r"\b(weather|temperature|forecast|rain|raining|snow|snowing|umbrella|hot outside|cold outside|how hot|how cold|degrees)\b", q):
            return None
        place = None
        m = re.search(r"\b(?:in|at|for) ([a-z][a-z .'-]+?)(?: today| tomorrow| right now| now| this week)?$", q)
        if m and m.group(1) not in ("today", "tomorrow", "now", "the week", "this week"):
            place = _geocode(m.group(1))
        place = place or SETTINGS.get("city")
        if not place:
            return "Which city are you in? Say, for example, my city is Dallas, Texas."
        try:
            import httpx
            r = httpx.get("https://api.open-meteo.com/v1/forecast", timeout=10, params={
                "latitude": place["lat"], "longitude": place["lon"],
                "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
                "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "timezone": "auto",
                "forecast_days": 2}).json()
        except Exception:
            return "I couldn't reach the weather service. Check your internet connection."
        cur, day = r["current"], r["daily"]
        i = 1 if "tomorrow" in q else 0
        if i == 1:
            return (f"Tomorrow in {place['name']}: {_wmo(day['weather_code'][1])}, "
                    f"high of {round(day['temperature_2m_max'][1])} and low of {round(day['temperature_2m_min'][1])} degrees, "
                    f"with a {day['precipitation_probability_max'][1]} percent chance of rain.")
        return (f"In {place['name']} it's {round(cur['temperature_2m'])} degrees and {_wmo(cur['weather_code'])}, "
                f"feels like {round(cur['apparent_temperature'])}. Today's high is {round(day['temperature_2m_max'][0])} "
                f"with a {day['precipitation_probability_max'][0]} percent chance of rain.")

    # ---- information -------------------------------------------------
    def _time(self, q):
        now = dt.datetime.now()
        if re.search(r"\bwhat(?:'s| is)? the time\b|\bwhat time is it\b|\btell me the time\b", q):
            return f"It's {now:%I:%M %p}".replace(" 0", " ")
        if re.search(r"\bwhat(?:'s| is)? (?:the |today's )?date\b|\bwhat day is (?:it|today)\b", q):
            return f"Today is {now:%A, %B} {now.day}."
        return None

    # ---- timers & reminders -----------------------------------------
    def _parse_duration(self, q):
        m = re.search(r"(\d+(?:\.\d+)?|[a-z]+(?:[ -][a-z]+)?) (second|sec|minute|min|hour)s?", q)
        if not m:
            return None
        word = m.group(1)
        n = _to_number(word)
        if n is None:
            # e.g. "for five" was captured: use just the last word
            word = word.split()[-1]
            n = _to_number(word)
        if n is None:
            return None
        unit = {"sec": "second", "min": "minute"}.get(m.group(2), m.group(2))
        secs = n * (1 if unit == "second" else 60 if unit == "minute" else 3600)
        return secs, f"{word} {unit}{'' if n == 1 else 's'}"

    def _timer(self, q):
        if "timer" not in q:
            return None
        d = self._parse_duration(q)
        if not d:
            return "How long should the timer be? Say, for example, set a timer for five minutes."
        secs, phrase = d
        threading.Timer(secs, lambda: self.say(f"Your {phrase} timer is done.")).start()
        return f"Timer set for {phrase}."

    def _reminder(self, q):
        m = re.search(r"remind me (?:in )?(.+?) to (.+)|remind me to (.+?) in (.+)", q)
        if not m:
            return None
        when, what = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
        d = self._parse_duration(when)
        if not d:
            return "I can do reminders in minutes or hours, like remind me in ten minutes to call mom."
        secs, phrase = d
        what = what.replace(" my ", " your ")
        threading.Timer(secs, lambda: self.say(f"Reminder: {what}.")).start()
        return f"Okay, I'll remind you in {phrase} to {what}."

    # ---- sound & media ----------------------------------------------
    def _volume(self, q):
        if re.search(r"\b(unmute|mute)\b", q) and "volume" not in q or q in ("mute", "unmute"):
            _press(_VK["mute"])
            return "Done."
        if "volume" in q or "louder" in q or "quieter" in q or "softer" in q:
            if re.search(r"\b(up|louder|increase|raise|higher)\b", q):
                _press(_VK["vol_up"], 5)
                return "Volume up."
            if re.search(r"\b(down|quieter|softer|decrease|lower|reduce)\b", q):
                _press(_VK["vol_down"], 5)
                return "Volume down."
            if "max" in q or "full" in q:
                _press(_VK["vol_up"], 50)
                return "Volume at maximum."
        return None

    def _media(self, q):
        if re.fullmatch(r"(pause|stop|resume|play)( the)?( music| song| video| media)?", q):
            _press(_VK["play_pause"])
            return "Done."
        if re.fullmatch(r"(next|skip)( song| track| video)?", q):
            _press(_VK["next"])
            return "Next."
        if re.fullmatch(r"(previous|last|go back)( song| track| video)?", q):
            _press(_VK["prev"])
            return "Previous."
        return None

    # ---- web ----------------------------------------------------------
    def _youtube(self, q):
        m = re.search(r"(?:play|search for|search|find|look up|show me) (.+?) (?:on|in) youtube$", q) \
            or re.search(r"(?:search|open) youtube (?:for|and search for|and search) (.+)$", q) \
            or re.search(r"^youtube (.+)$", q) \
            or re.search(r"^play (?!the music$|music$)(.+)$", q)
        if not m:
            return None
        term = m.group(1)
        webbrowser.open("https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(term))
        return f"Here's YouTube for {term}."

    def _search(self, q):
        m = re.search(r"^(?:search|google|look up|search google|search the web)(?: for| about)? (.+)$", q)
        if not m:
            return None
        term = m.group(1)
        webbrowser.open("https://www.google.com/search?q=" + urllib.parse.quote_plus(term))
        return f"Searching for {term}."

    # ---- apps, sites, folders ----------------------------------------
    def _folder(self, q):
        m = re.search(r"^(?:open|show|show me|go to)(?: my| the)? (\w+)(?: folder)?$", q)
        if m and m.group(1) in FOLDERS and m.group(1) != "home" or (m and q.endswith("home folder")):
            os.startfile(FOLDERS[m.group(1)])
            return f"Opening {m.group(1)}."
        return None

    def _open(self, q):
        m = re.search(r"^(?:open|launch|start|run|go to|take me to|bring up)(?: up)?(?: the| my)? (.+?)(?: app| application| website| site| page| for me)?$", q)
        if not m:
            return None
        target = m.group(1).strip()
        if target in APPS:
            _launch(APPS[target])
            return f"Opening {target}."
        if target in SITES:
            webbrowser.open(SITES[target])
            return f"Opening {target}."
        dm = re.fullmatch(r"([a-z0-9-]+(?:\.[a-z0-9-]+)*)\s?(?:dot|\.)\s?(com|org|net|edu|io|ai|gov|in|co)", target)
        if dm:
            url = f"https://{dm.group(1)}.{dm.group(2)}"
            webbrowser.open(url)
            return f"Opening {dm.group(1)} dot {dm.group(2)}."
        return f"I don't know how to open {target} yet. I'll search for it instead." if self._search_fallback(target) else None

    def _search_fallback(self, target):
        webbrowser.open("https://www.google.com/search?q=" + urllib.parse.quote_plus(target))
        return True

    def _screenshot(self, q):
        if not re.search(r"\b(screenshot|screen shot|capture (?:the|my) screen)\b", q):
            return None
        from PIL import ImageGrab
        folder = HOME / "Pictures" / "Screenshots"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"Olvis {dt.datetime.now():%Y-%m-%d %H-%M-%S}.png"
        ImageGrab.grab(all_screens=True).save(path)
        return "Screenshot saved in your Pictures, Screenshots folder."

    # ---- system -------------------------------------------------------
    def _lock(self, q):
        if re.search(r"\block (?:the |my )?(?:screen|computer|laptop|pc)\b|^lock$", q):
            ctypes.windll.user32.LockWorkStation()
            return "Locking."
        return None

    def _power(self, q):
        m = re.search(r"\b(shut ?down|turn off|restart|reboot|sleep|log ?out|sign out)\b(?: (?:the |my )?(?:computer|laptop|pc|system))?$", q)
        if not m:
            return None
        verb = m.group(1).replace(" ", "")
        if not self.confirm(f"Do you really want me to {m.group(1)} the laptop? Say yes or no."):
            return "Okay, cancelled."
        if verb in ("shutdown", "turnoff"):
            _launch(["shutdown", "/s", "/t", "5"])
        elif verb in ("restart", "reboot"):
            _launch(["shutdown", "/r", "/t", "5"])
        elif verb == "sleep":
            _launch(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"])
        else:
            _launch(["shutdown", "/l"])
        return "Okay."
