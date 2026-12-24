import sys; import os as _os; sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "olvis"))
import actions, webbrowser, os
opened=[]
webbrowser.open=lambda u: opened.append(("web",u))
actions._launch=lambda c: opened.append(("app",c))
actions._save_settings=lambda: None
a=actions.Actions(say=print, confirm=lambda q: False)
print("locked now:", actions.is_locked())
for t in ["can you go to chrome and open chat GPT link for me","Can you open Windows PowerShell?","open the clod","open chatgpt in chrome",
          "what's the weather","what's the weather in London","will it rain tomorrow in London","Set a timer for five minutes","open weather"]:
    opened.clear(); print(f"{t!r:55} -> {a.handle(t)!r} {opened}")
