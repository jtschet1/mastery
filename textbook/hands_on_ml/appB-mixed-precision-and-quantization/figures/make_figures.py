"""Figures for the Appendix B (Mixed Precision and Quantization) flashcards.
Written by Claude, not the author.

Run: .venv/bin/python textbook/hands_on_ml/appB-mixed-precision-and-quantization/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

INK, BLUE, RED, GRAY = COLORS["ink"], COLORS["blue"], COLORS["red"], COLORS["gray"]
ORANGE, GREEN, SKY = COLORS["orange"], COLORS["green"], COLORS["sky"]

# 1. Bit layouts of the float formats: sign | exponent | fraction.
fig, ax = plt.subplots(figsize=(9.4, 4.3))
ax.axis("off")
formats = [("float32", 8, 23, "±1.4 × 10⁻⁴⁵ … ±3.4 × 10³⁸"), ("float16", 5, 10, "±6.0 × 10⁻⁸ … ±65,504"),
           ("bfloat16", 8, 7, "±9.2 × 10⁻⁴¹ … ±3.4 × 10³⁸"), ("fp8 E4M3", 4, 3, "")]
for row, (name, e, f, rng) in enumerate(formats):
    y = 3 - row
    ax.text(-0.6, y + 0.3, name, ha="right", va="center", fontsize=12, color=INK, fontweight="bold")
    for start, width, color, label in ((0, 1, RED, "S"), (1, e, ORANGE, f"exponent: {e}" if e > 5 else f"E: {e}"),
                                      (1 + e, f, SKY, f"fraction: {f}" if f > 5 else f"F: {f}")):
        ax.add_patch(Rectangle((start, y), width, 0.6, fc=color, ec="white", lw=1.5, alpha=0.85))
        ax.text(start + width / 2, y + 0.3, label, ha="center", va="center", fontsize=10.5, color=INK)
    for bit in range(1, 1 + e + f):
        ax.plot([bit, bit], [y, y + 0.6], color="white", lw=0.5)
    if rng:
        ax.text(1 + e + f + 0.5, y + 0.3, rng, ha="left", va="center", fontsize=10, color=GRAY)
ax.text(16, -0.55, "S = sign bit, E = exponent bits, F = fraction bits.  More exponent bits: wider range.  More fraction bits: finer precision.",
        ha="center", fontsize=10.5, color=INK)
ax.set_xlim(-5.5, 43), ax.set_ylim(-0.8, 3.9)
ax.set_title("Float formats differ only in how the bits are split (one cell = one bit)")
save(fig, "float_bit_layouts")

# 2. Positive ranges on a log axis: underflow below, overflow above.
fig, ax = plt.subplots(figsize=(8.6, 3.6))
ranges = [("float16", 6.0e-8, 65504, ORANGE), ("bfloat16", 9.2e-41, 3.4e38, GREEN), ("float32", 1.4e-45, 3.4e38, BLUE)]
for i, (name, lo, hi, color) in enumerate(ranges):
    ax.barh(i, np.log10(hi) - np.log10(lo), left=np.log10(lo), height=0.5, color=color, alpha=0.85)
ax.set_yticks(range(3), [r[0] for r in ranges])
ax.text(np.log10(6e-8) - 0.7, 0, "below 6 × 10⁻⁸:\nunderflow to 0", ha="right", va="center", fontsize=9.5, color=INK)
ax.text(np.log10(65504) + 0.7, 0, "above 65,504:\noverflow to infinity", ha="left", va="center", fontsize=9.5, color=INK)
ax.set_xlim(-47, 41)
ax.set_xticks(range(-40, 41, 10), [f"10{str(k).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}" for k in range(-40, 41, 10)])
ax.set_xlabel("Positive values the format can represent (log scale)")
ax.set_title("Dynamic range: smallest to largest positive value")
ax.grid(axis="y", visible=False)
save(fig, "float_ranges")

# 3. Spacing of representable values near 123: 7 fraction bits versus 10.
fig, axes = plt.subplots(2, 1, figsize=(8.6, 3.9), sharex=True)
target = 123.045
for ax, (name, step, color) in zip(axes, (("bfloat16 (7 fraction bits): step 0.5", 0.5, GREEN),
                                           ("float16 (10 fraction bits): step 0.0625", 0.0625, ORANGE))):
    ticks = np.arange(122.5, 123.75 + 1e-9, step)
    ax.hlines(0, 122.45, 123.8, color=GRAY, lw=1)
    ax.vlines(ticks, -0.25, 0.25, color=color, lw=1.8)
    nearest = ticks[np.argmin(np.abs(ticks - target))]
    ax.plot([target], [0.62], "v", color=RED, ms=9)
    ax.text(target + 0.02, 0.62, "123 + 0.045 = 123.045", va="center", fontsize=10, color=RED)
    ax.plot([nearest], [0], "o", color=INK, ms=8)
    ax.text(nearest, -0.75, f"stored as {nearest:.4f}".rstrip("0").rstrip("."), ha="center", va="center", fontsize=10, color=INK)
    ax.set_title(name, fontsize=11, loc="left")
    ax.set_ylim(-1.1, 1.0), ax.set_yticks([]), ax.grid(False)
    ax.spines["left"].set_visible(False)
axes[1].set_xlabel("Value (each tick is a number the format can store)")
axes[1].set_xlim(122.45, 123.8)
fig.tight_layout()
save(fig, "float_spacing")

# 4. Mixed-precision training: one iteration as a loop.
fig, ax = plt.subplots(figsize=(9.8, 4.6))
ax.axis("off")
boxes = {"w32": (1.6, 3.6, "Primary weights\n32-bit", BLUE), "w16": (6.1, 3.6, "Copy of weights\n16-bit", ORANGE),
         "loss": (10.6, 3.6, "Activations, loss\n16-bit", ORANGE), "g16": (10.6, 0.9, "Scaled gradients\n16-bit", ORANGE),
         "g32": (6.1, 0.9, "True gradients\n32-bit", BLUE), "opt": (1.6, 0.9, "Optimizer step\n32-bit", BLUE)}
BW, BH = 2.5, 1.05
for x, y, text, color in boxes.values():
    ax.add_patch(FancyBboxPatch((x - BW / 2, y - BH / 2), BW, BH, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="white", ec=color, lw=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=10.5, color=INK, linespacing=1.4)
steps = [("w32", "w16", "1. copy\nto 16 bits", "h"), ("w16", "loss", "2. forward\npass", "h"),
         ("loss", "g16", "3. scale loss up,\nbackpropagate", "v"), ("g16", "g32", "4. to 32 bits,\nscale down", "h"),
         ("g32", "opt", "5. update", "h"), ("opt", "w32", "new weights", "v")]
for a, b, label, kind in steps:
    (xa, ya), (xb, yb) = boxes[a][:2], boxes[b][:2]
    if kind == "h":
        d = 1 if xb > xa else -1
        start, end, tx, ty, ha = (xa + d * BW / 2, ya), (xb - d * BW / 2, yb), (xa + xb) / 2, ya + 0.5, "center"
    else:
        d = 1 if yb > ya else -1
        start, end = (xa, ya + d * BH / 2), (xb, yb - d * BH / 2)
        tx, ty, ha = (xa + 0.15, (ya + yb) / 2, "left") if xa < 5 else (xa - 0.15, (ya + yb) / 2, "right")
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.6, mutation_scale=15))
    ax.text(tx, ty, label, ha=ha, va="center", fontsize=10, color=INK, linespacing=1.3)
ax.set_xlim(0, 12.2), ax.set_ylim(0.1, 4.6)
ax.set_title("One iteration of mixed-precision training (blue: 32-bit, orange: 16-bit)")
save(fig, "mixed_precision_loop")

# 5. Asymmetric linear quantization: floats in [-0.1, 0.6] onto bytes 0..255.
a, b = -0.1, 0.6
s = (b - a) / 255
z = -round(a / s)
fig, ax = plt.subplots(figsize=(8.8, 3.9))
ax.axis("off")
fx = lambda w: (w - a) / (b - a) * 10          # both lines share one horizontal scale
ax.hlines([2.4, 0.6], 0, 10, color=INK, lw=2)
for w in (-0.1, 0.0, 0.1, 0.6):
    q = round(w / s) + z
    x = fx(w)
    hot = w == 0.0
    ax.annotate("", xy=(x, 0.72), xytext=(x, 2.28),
                arrowprops=dict(arrowstyle="-|>", color=RED if hot else GRAY, lw=1.8 if hot else 1.3, mutation_scale=13))
    ax.vlines(x, 2.3, 2.5, color=INK), ax.vlines(x, 0.5, 0.7, color=INK)
    ax.text(x, 2.72, f"{w:g}", ha="center", fontsize=11, color=RED if hot else INK)
    ax.text(x, 0.12, f"{q}", ha="center", fontsize=11, color=RED if hot else INK)
ax.text(-0.3, 2.4, "float w", ha="right", va="center", fontsize=11, color=BLUE)
ax.text(-0.3, 0.6, "byte q", ha="right", va="center", fontsize=11, color=BLUE)
ax.text(fx(-0.1), 3.15, "a = min", ha="center", fontsize=10, color=GRAY)
ax.text(fx(0.6), 3.15, "b = max", ha="center", fontsize=10, color=GRAY)
ax.text(fx(0.0) + 0.15, 1.5, f"zero point z = {z}:\nthe byte that means 0.0", ha="left", va="center", fontsize=10, color=RED)
ax.text(6.2, 1.5, f"scale s = (b − a) / 255 ≈ {s:.6f}\n= float distance between\n   two consecutive bytes", ha="left", va="center",
        fontsize=10, color=INK, linespacing=1.4)
ax.set_xlim(-1.4, 10.6), ax.set_ylim(-0.1, 3.5)
ax.set_title("Asymmetric 8-bit quantization: q = round(w / s) + z")
save(fig, "quantization_number_line")

# 6. Symmetric wastes half the integers on all-positive values (e.g., after ReLU).
fig, ax = plt.subplots(figsize=(8.8, 3.4))
ax.axis("off")
ax.add_patch(Rectangle((-127, 2), 127, 0.6, fc="#E5E7EB", ec=GRAY, hatch="///", lw=1))
ax.add_patch(Rectangle((0, 2), 127, 0.6, fc=ORANGE, ec=GRAY, alpha=0.85, lw=1))
ax.add_patch(Rectangle((-127, 0.4), 254, 0.6, fc=GREEN, ec=GRAY, alpha=0.85, lw=1))
ax.text(-63.5, 2.3, "−127 … −1: never used", ha="center", va="center", fontsize=10.5, color=INK)
ax.text(63.5, 2.3, "0 … 127 cover [0, 6]", ha="center", va="center", fontsize=10.5, color=INK)
ax.text(0, 0.7, "0 … 255 cover [0, 6]", ha="center", va="center", fontsize=10.5, color=INK)
ax.text(-131, 2.3, "Symmetric\n(signed bytes)", ha="right", va="center", fontsize=10.5, color=INK)
ax.text(-131, 0.7, "Asymmetric\n(unsigned bytes)", ha="right", va="center", fontsize=10.5, color=INK)
ax.text(131, 2.3, "step = 6 / 127\n≈ 0.047", ha="left", va="center", fontsize=10.5, color=INK)
ax.text(131, 0.7, "step = 6 / 255\n≈ 0.024", ha="left", va="center", fontsize=10.5, color=INK)
ax.set_xlim(-185, 175), ax.set_ylim(0, 3.1)
ax.set_title("Quantizing values in [0, 6] (such as ReLU outputs) to 8 bits")
save(fig, "symmetric_vs_asymmetric")

# 7. Straight-through estimator: staircase forward, identity backward.
w = np.linspace(-1, 1, 2001)
step = 0.25
fq = step * np.round(w / step)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.7))
a1.plot(w, w, color=GRAY, ls="--", lw=1.4, label="identity (no quantization)")
a1.plot(w, fq, color=BLUE, label="fake quantization")
a1.set_xlabel("weight w"), a1.set_ylabel("value used by the model")
a1.set_title("Forward pass: round to the grid")
a1.legend(loc="upper left")
a2.plot(w, np.zeros_like(w), color=BLUE, label="true gradient of rounding: 0")
a2.plot(w, np.ones_like(w), color=RED, label="straight-through estimator: 1")
a2.set_ylim(-0.4, 1.6), a2.set_yticks([0, 1])
a2.set_xlabel("weight w"), a2.set_ylabel("∂(output) / ∂w used in backprop")
a2.set_title("Backward pass: pretend it was the identity")
a2.legend(loc="center left", bbox_to_anchor=(0.02, 0.5))
fig.tight_layout()
save(fig, "straight_through_estimator")

# 8. NF4: 16 levels at normal quantiles versus 16 evenly spaced levels.
NF4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
       -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
       0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
       0.7229568362236023, 1.0]                 # the lookup table used by the bitsandbytes library
x = np.linspace(-1.05, 1.05, 400)
fig, ax = plt.subplots(figsize=(8.6, 3.9))
ax.fill_between(x, np.exp(-0.5 * (x / 0.4) ** 2), color=SKY, alpha=0.35, lw=0)
ax.text(0, 0.55, "typical distribution of weights\n(bell-shaped, centered on 0)", ha="center", va="center", fontsize=10, color=INK)
ax.vlines(NF4, -0.32, -0.08, color=RED, lw=2.2)
ax.vlines(np.linspace(-1, 1, 16), -0.72, -0.48, color=GRAY, lw=2.2)
ax.text(-1.08, -0.2, "NF4", ha="right", va="center", fontsize=10.5, color=RED)
ax.text(-1.08, -0.6, "linear", ha="right", va="center", fontsize=10.5, color=GRAY)
ax.set_yticks([]), ax.grid(False), ax.spines["left"].set_visible(False)
ax.set_xlim(-1.3, 1.1), ax.set_ylim(-0.85, 1.1)
ax.set_xlabel("Weight value (scaled to the range −1 to +1)")
ax.set_title("The 16 values of a 4-bit code: NF4 packs them where the weights are")
save(fig, "nf4_levels")
