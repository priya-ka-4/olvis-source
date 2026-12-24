import sys; import os as _os; sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "olvis"))
import actions, webbrowser, os
opened=[]
webbrowser.open=lambda u: opened.append(("web",u))
actions._launch=lambda c: opened.append(("app",c))
actions._press=lambda vk,times=1: opened.append(("key",hex(vk),times))
os.startfile=lambda p: opened.append(("folder",str(p)))
actions.threading.Timer=lambda s,f: type("T",(),{"start":lambda self: opened.append(("timer",s))})()
a=actions.Actions(say=print, confirm=lambda q: False)
tests=["Open YouTube.","Can you open Gmail please?","Search for best pizza near me","Play lo-fi music on YouTube","play despacito",
"Open notepad","open my downloads folder","What time is it?","what's the date","Set a timer for five minutes","Remind me in 10 minutes to call mom",
"Turn the volume up","mute","pause","next song","Take a screenshot","Shut down the laptop","open amazon.com","open spotify",
"What is the capital of France?","Tell me a joke","How do I cook pasta?","show me how to tie a tie","open the zoom app"]
for t in tests:
    opened.clear()
    if "screenshot" in t: print(f"{t!r:45} -> (skipped real screenshot)"); continue
    r=a.handle(t); print(f"{t!r:45} -> {r!r} {opened}")
