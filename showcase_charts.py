"""Charts for the Olvis showcase README. All numbers are measured results from the project (2026-12-22)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "olvis-showcase/assets/"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, TEXT, TEXT2, GRID = "#b8b8b8", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID, "figure.dpi": 150})


def clean(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# 1. Speed: before vs after optimization ------------------------------------------------
rows = [("Olvis start-up", 45, 9), ("Telugu answer\n(AI time to first sentence)", 11.1, 4.5),
        ("English answer\n(AI time to first sentence)", 5.8, 4.0), ("Telugu language check", 2.1, 1.6)]
fig, ax = plt.subplots(figsize=(8, 4.2))
y = np.arange(len(rows))[::-1]
h = 0.36
for i, (label, before, after) in enumerate(rows):
    ax.barh(y[i] + h / 2 + 0.02, before, h, color=GREY, label="Before" if i == 0 else None)
    ax.barh(y[i] - h / 2 - 0.02, after, h, color=BLUE, label="After" if i == 0 else None)
    ax.text(before + 0.5, y[i] + h / 2 + 0.02, f"{before:g} s", va="center", color=TEXT2, fontsize=10)
    ax.text(after + 0.5, y[i] - h / 2 - 0.02, f"{after:g} s  ({before / after:.1f}x faster)", va="center",
            color=TEXT, fontsize=10, fontweight="bold")
ax.set_yticks(y, [r[0] for r in rows])
ax.set_xlabel("seconds (lower is better)")
ax.set_xlim(0, 56)
clean(ax)
ax.legend(frameon=False, loc="lower right")
ax.set_title("Latency before and after optimization", loc="left", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT + "latency.png")
plt.close(fig)

# 2. Wake word: Whisper vs trained model (clean test set, Pri's voice) -----------------
r = json.load(open("wakeword/results_v2.json"))
v2 = next(s for s in r["trained_v2"]["sweep"] if abs(s["thr"] - 0.98) < 1e-6)
names = ["Whisper base.en\n+ hotword", "Trained model v1\n(AI voices only)", "Trained model v2\n(+ my recordings)"]
recall = [r["whisper"]["recall"] * 100, r["trained_v1"]["at_threshold"]["recall"] * 100, v2["recall"] * 100]
fa = [r["whisper"]["fa_per_hour"], r["trained_v1"]["at_threshold"]["fa_per_hour"], v2["fa_per_hour"]]
cpu = [r["whisper"]["cpu_sec_per_audio_hour"], r["trained_cpu_sec_per_audio_hour"], r["trained_cpu_sec_per_audio_hour"]]
cols = [ORANGE, GREY, BLUE]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, vals, title, fmt in ((axs[0], recall, "Wake words caught (%)\nhigher is better", "{:.0f}%"),
                             (axs[1], fa, "False wake-ups per hour\nlower is better", "{:.1f}"),
                             (axs[2], cpu, "CPU seconds per hour listening\nlower is better", "{:.0f}")):
    b = ax.bar(range(3), vals, color=cols, width=0.62)
    for rect, v in zip(b, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(), fmt.format(v), ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.set_xticks(range(3), names, fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylim(0, max(vals) * 1.2)
    clean(ax, "y")
fig.suptitle("Custom wake-word model vs Whisper (15 clean recordings + 2.8 h of LibriSpeech)", x=0.01, ha="left",
             fontsize=13, fontweight="bold")
fig.text(0.01, -0.02, "v2 shown at threshold 0.98 (chosen after seeing the test set; the pre-registered 0.999 caught 20%). "
         "False wake-ups measured on 2.8 h of LibriSpeech test speech.", fontsize=8.5, color=TEXT2)
fig.tight_layout()
fig.savefig(OUT + "wake_word.png", bbox_inches="tight")
plt.close(fig)

# 3. False-wake filter: loudness vs recognition confidence ------------------------------
real = [(913, -0.47), (914, -0.24), (1556, -0.13), (1458, -0.11), (1163, -0.86), (1025, -0.94), (727, -0.50), (990, -0.96),
        (1185, -0.51), (946, -1.07), (1305, -0.21), (1043, -0.70), (397, -0.60), (477, -0.96), (460, -0.45)]
false = [(203, -1.13), (785, -1.27), (791, -1.41), (261, -1.61), (88, -1.13), (189, -1.04), (348, -1.34), (92, -1.13),
         (71, -1.22), (26, -1.40), (77, -1.63), (81, -1.04), (62, -1.18), (81, -1.66), (57, -1.42), (68, -1.16),
         (76, -1.19), (68, -1.06), (52, -1.76), (80, -1.36), (71, -1.58), (56, -1.30), (34, -1.39), (80, -1.12)]
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.axvspan(10, 200, color="#f4f4f4", zorder=0)
ax.axhspan(-2, -1.1, color="#f4f4f4", zorder=0)
ax.scatter(*zip(*false), s=60, color=ORANGE, edgecolor="white", lw=1.5, label="Background speech (ignored)", zorder=3)
ax.scatter(*zip(*real), s=60, color=BLUE, edgecolor="white", lw=1.5, label="Real \"Hey Olvis\" (accepted)", zorder=3)
ax.axvline(200, color=TEXT2, lw=1, ls="--")
ax.axhline(-1.1, color=TEXT2, lw=1, ls="--")
ax.text(22, -1.93, "ignored zone: too quiet or too unclear", color=TEXT2, fontsize=9)
ax.set_xscale("log")
ax.set_xlim(20, 2500)
ax.set_ylim(-2, 0)
ax.set_xlabel("loudness of the clip (RMS, log scale)")
ax.set_ylabel("Whisper confidence (avg log-prob)")
clean(ax, "both")
ax.legend(frameon=False, loc="upper left", fontsize=9.5)
ax.set_title("Filtering false wake-ups from background audio", loc="left", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT + "false_wakes.png")
plt.close(fig)

# 4. Language detection: speed vs accuracy -------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
labels = ["Whisper small", "Whisper base", "Two-stage\n(base, then small)"]
acc = [37, 35, 38]
tms = [2.1, 0.7, 1.6]
cols = [GREY, GREY, BLUE]
for ax, vals, title, fmt, lim in ((axs[0], acc, "Correct language (of 39 clips)", "{}/39", 45),
                                  (axs[1], tms, "Seconds per Telugu request", "{:.1f} s", 2.6)):
    b = ax.bar(range(3), vals, color=cols, width=0.6)
    for rect, v in zip(b, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(), fmt.format(v), ha="center", va="bottom",
                fontweight="bold", fontsize=10)
    ax.set_xticks(range(3), labels, fontsize=9)
    ax.set_ylim(0, lim)
    ax.set_title(title, loc="left", fontsize=11)
    clean(ax, "y")
fig.suptitle("Telugu / English language detection", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT + "language_detection.png")
plt.close(fig)

# 5. What "Hey Olvis" looks like: spectrogram ----------------------------------------
audio = np.load("wakeword/data/synth/pos_test.npz")["arr_0"].astype(np.float32) / 32768
fig, ax = plt.subplots(figsize=(8, 3.2))
Pxx, freqs, bins, im = ax.specgram(audio, NFFT=512, Fs=16000, noverlap=384, cmap="Blues", vmin=-120, vmax=-30)
ax.set_ylim(0, 8000)
ax.set_xlabel("time (s)")
ax.set_ylabel("frequency (Hz)")
ax.set_title("\"Hey Olvis\" as the wake-word model sees it (spectrogram, synthetic voice)", loc="left", fontsize=12,
             fontweight="bold")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for x, word in ((0.45, "Hey"), (0.9, "Ol"), (1.3, "vis")):
    ax.text(x, 7350, word, ha="center", fontsize=11, fontweight="bold", color=TEXT,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
cb = fig.colorbar(im, ax=ax, pad=0.01)
cb.set_label("power (dB)", color=TEXT2)
fig.tight_layout()
fig.savefig(OUT + "spectrogram.png")
plt.close(fig)
print("ok")
