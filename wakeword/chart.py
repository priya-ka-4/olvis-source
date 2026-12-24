"""Plot the detection vs false-alarm trade-off for both wake-word methods (static PNG)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
r = json.loads((ROOT / "results.json").read_text())
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
n_pos = len(r["trained"]["pos_scores"])

sweep = sorted(r["sweep"], key=lambda p: p["fa_per_hour"])
fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
ax.plot([p["fa_per_hour"] for p in sweep], [p["recall"] * 100 for p in sweep],
        color=BLUE, lw=2, marker="o", ms=4, label="Trained model (all thresholds)", zorder=3)
t = r["trained"]
ax.plot(t["fa_per_hour_librispeech"], t["recall_pri"] * 100, "o", ms=10, color=BLUE,
        mec="white", mew=2, zorder=4)
ax.annotate(f"Trained, threshold {r['threshold']}\n{t['recall_pri']*100:.0f}% caught, {t['fa_per_hour_librispeech']:.1f} false/h",
            (t["fa_per_hour_librispeech"], t["recall_pri"] * 100), xytext=(12, -28), textcoords="offset points",
            color=INK, fontsize=9)
w = r["whisper"]
ax.plot(w["fa_per_hour_librispeech"], w["recall_pri"] * 100, "s", ms=10, color=ORANGE,
        mec="white", mew=2, label="Whisper + name hint (current Olvis)", zorder=4)
ax.annotate(f"Whisper (current)\n{w['recall_pri']*100:.0f}% caught, {w['fa_per_hour_librispeech']:.1f} false/h",
            (w["fa_per_hour_librispeech"], w["recall_pri"] * 100), xytext=(12, 8), textcoords="offset points",
            color=INK, fontsize=9)

ax.set_xlabel("False wake-ups per hour of other people's speech (LibriSpeech test, 20 unseen speakers)", color=INK2, fontsize=9)
ax.set_ylabel(f"\"Hey Olvis\" caught on Pri's voice (% of {n_pos})", color=INK2, fontsize=9)
ax.set_title("Wake-word trade-off: up-left is better", color=INK, fontsize=12, loc="left")
ax.set_ylim(-3, 103)
ax.set_xlim(left=-0.5)
ax.grid(color=GRID, lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=INK2, labelsize=8)
ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
fig.tight_layout()
fig.savefig(ROOT / "results.png")
print("saved", ROOT / "results.png")
