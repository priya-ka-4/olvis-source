"""Time, date and weather are spoken in Telugu when the setting is on; everything else is unchanged."""
import re, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "olvis"))
import actions, lang as L, olvis as O

def ask(q, on):
    """Run the real Olvis.answer() with a fake voice; returns (spoken text, language)."""
    actions.SETTINGS["time_weather_in_telugu"] = on
    said = []
    o = types.SimpleNamespace(actions=A, history=[], speak_now=lambda t, lang="en": said.append((t, lang)))
    O.Olvis.answer(o, q)
    return said[0]

actions._launch = lambda c: None
actions._press = lambda vk, times=1: None
actions.threading = types.SimpleNamespace(Timer=lambda s, f: types.SimpleNamespace(start=lambda: None))
actions.webbrowser.open = lambda u: None
actions._save_settings = lambda: None
A = actions.Actions(say=print, confirm=lambda q: False)

for q in ["what time is it", "what's the date", "what's the weather", "will it rain tomorrow"]:
    te, en = ask(q, True), ask(q, False)
    print(q, "\n   on: ", te, "\n   off:", en)
    assert te[1] == "te" and re.search("[\u0c00-\u0c7f]", te[0]) and en[1] == "en"
for q in ["open youtube", "set a timer for five minutes", "volume up", "how are you"]:
    assert ask(q, True) == ask(q, False) and ask(q, True)[1] == "en", q

for h, m, ap, part in [(12, "05", "AM", "రాత్రి"), (6, "42", "AM", "ఉదయం"), (12, "00", "PM", "మధ్యాహ్నం"),
                       (5, "30", "PM", "సాయంత్రం"), (9, "15", "PM", "రాత్రి")]:
    assert f"{part} {h}:{m}" in L.info_telugu(f"It's {h}:{m} {ap}")
words = {actions._wmo(c) for c in range(100)}
assert words <= set(L._WEATHER_TE), words - set(L._WEATHER_TE)
assert "-3" in L.info_telugu("In Oslo it's -3 degrees and snowy, feels like -9. Today's high is 0 with a 80 percent chance of rain.")
assert L.info_telugu("Which city are you in? Say, for example, my city is Dallas, Texas.") is None
assert L.quick_telugu("Opening youtube.") and L.quick_telugu("Volume up.")
print("all passed")
