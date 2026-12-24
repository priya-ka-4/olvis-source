"""A small Siri-style orb near the bottom of the screen showing what Olvis is doing.

States: "listening" (blue pulse), "thinking" (purple spinner), "speaking" (green bounce), None (hidden).
Runs its own Tk thread; call Overlay.set(state) from anywhere. The window never takes focus
and clicks pass through it.
"""
from __future__ import annotations

import ctypes
import math
import queue
import threading

STYLES = {
    "listening": ("#2563eb", "#93c5fd", "Listening…"),
    "thinking": ("#7c3aed", "#c4b5fd", "Thinking…"),
    "speaking": ("#059669", "#6ee7b7", "Speaking…"),
}
SIZE_W, SIZE_H = 170, 150
KEY = "#010203"            # transparent background colour


class Overlay:
    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue()
        self.state = None
        threading.Thread(target=self._run, daemon=True).start()

    def set(self, state: str | None) -> None:
        if state != self.state:
            self.state = state
            self._q.put(state)

    # ---------------------------------------------------------------- Tk thread
    def _run(self) -> None:
        import tkinter as tk
        root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-transparentcolor", KEY)
        root.configure(bg=KEY)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{SIZE_W}x{SIZE_H}+{(sw - SIZE_W) // 2}+{sh - SIZE_H - 70}")
        canvas = tk.Canvas(root, width=SIZE_W, height=SIZE_H, bg=KEY, highlightthickness=0)
        canvas.pack()
        root.withdraw()
        root.update_idletasks()
        self._no_focus_click_through(root)
        state = {"name": None, "t": 0}

        def draw():
            canvas.delete("all")
            name = state["name"]
            if name:
                main, light, label = STYLES[name]
                t = state["t"]
                cx, cy, r = SIZE_W // 2, 58, 34
                if name == "listening":                       # breathing glow rings
                    for k in range(3):
                        phase = (t / 30 + k / 3) % 1
                        rr = r + 6 + phase * 20
                        canvas.create_oval(cx - rr, cy - rr, cx + rr, cy + rr, outline=light,
                                           width=max(1, int(4 * (1 - phase))))
                    rr = r + 2 * math.sin(t / 6)
                    canvas.create_oval(cx - rr, cy - rr, cx + rr, cy + rr, fill=main, outline="")
                elif name == "thinking":                      # spinning arc
                    canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=main, outline="")
                    canvas.create_arc(cx - r - 8, cy - r - 8, cx + r + 8, cy + r + 8, start=-t * 9 % 360,
                                      extent=110, style="arc", outline=light, width=5)
                else:                                         # speaking: bouncing bars
                    canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=main, outline="")
                    for k in range(5):
                        h = 6 + 14 * abs(math.sin(t / 4 + k * 0.9))
                        x = cx - 20 + k * 10
                        canvas.create_line(x, cy - h, x, cy + h, fill="white", width=5, capstyle="round")
                if name != "speaking":
                    canvas.create_text(cx, cy, text="O", fill="white", font=("Segoe UI", 22, "bold"))
                canvas.create_rectangle(cx - 52, 112, cx + 52, 136, fill="#1f2937", outline="")
                canvas.create_text(cx, 124, text=label, fill="white", font=("Segoe UI", 10, "bold"))

        def tick():
            try:
                while True:
                    new = self._q.get_nowait()
                    state["name"] = new
                    if new:
                        root.deiconify()
                        root.attributes("-topmost", True)
                    else:
                        root.withdraw()
            except queue.Empty:
                pass
            if state["name"]:
                state["t"] += 1
                draw()
            root.after(40, tick)

        tick()
        root.mainloop()

    @staticmethod
    def _no_focus_click_through(root) -> None:
        """Never steal keyboard focus, no taskbar button, clicks go to the window underneath."""
        try:
            GWL_EXSTYLE = -20
            WS_EX_LAYERED, WS_EX_TRANSPARENT = 0x80000, 0x20
            WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE = 0x80, 0x08000000
            hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(
                hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
        except Exception:
            pass


if __name__ == "__main__":     # quick visual demo: python overlay.py
    import time
    o = Overlay()
    for s in ("listening", "thinking", "speaking", None):
        o.set(s)
        time.sleep(3)
