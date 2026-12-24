"""Chart for the clean re-test: recall on Pri's clean test clips vs false wake-ups/hour (static PNG)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
r = json.loads((ROOT / "results_v2.json").read_text())
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
for key, color, label in (("trained_v1", AQUA, "Trained v1 (AI voices only)"),
                          ("trained_v2", BLUE, "Trained v2 (+ 32 of Pri's recordings)")):
    pts = sorted(r[key]["sweep"], key=lambda p: (p["fa_per_hour"], p["recall"]))
    ax.plot([p["fa_per_hour"] for p in pts], [p["recall"] * 100 for p in pts], color=color, lw=2,
            marker="o", ms=4, label=label, zorder=3)
w = r["whisper"]
ax.plot(w["fa_per_hour"], w["recall"] * 100, "s", ms=10, color=ORANGE, mec="white", mew=2,
        label="Whisper + name hint (current Olvis)", zorder=4)
ax.annotate(f"Whisper: {w['recall']*100:.0f}% caught, {w['fa_per_hour']:.1f} false/h\n~13 min CPU per hour of listening",
            (w["fa_per_hour"], w["recall"] * 100), xytext=(-20, 26), textcoords="offset points", color=INK, fontsize=9)
v2 = next(p for p in r["trained_v2"]["sweep"] if abs(p["thr"] - 0.98) < 1e-6)
ax.annotate(f"v2 at threshold 0.98: {v2['recall']*100:.0f}% caught, {v2['fa_per_hour']:.1f} false/h\n<1 min CPU per hour of listening",
            (v2["fa_per_hour"], v2["recall"] * 100), xytext=(30, -42), textcoords="offset points", color=INK, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xlabel(f"False wake-ups per hour of other people's speech (LibriSpeech, {r['libri_hours']} h, 20 unseen speakers)",
              color=INK2, fontsize=9)
ax.set_ylabel(f"\"Hey Olvis\" caught: Pri's clean test clips (% of {r['n_pos']})", color=INK2, fontsize=9)
ax.set_title("Wake-word re-test on clean recordings: up-left is better", color=INK, fontsize=12, loc="left")
ax.set_xlim(-0.3, 12); ax.set_ylim(-3, 103)
ax.grid(color=GRID, lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=INK2, labelsize=8)
ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
fig.text(0.01, 0.005, "Small test: 15 clips, so each clip = 7%. Threshold 0.98 was picked after seeing these results.",
         color=INK2, fontsize=7.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(ROOT / "results_v2.png")
print("saved")
