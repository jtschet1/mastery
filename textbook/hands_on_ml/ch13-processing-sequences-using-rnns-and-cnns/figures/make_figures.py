"""Figures for the chapter 13 flashcards (written by Claude, not the book's figures).

Run: .venv/bin/python textbook/hands_on_ml/ch13-processing-sequences-using-rnns-and-cnns/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle

INK = COLORS["ink"]
LIGHT = {"blue": "#DCEBF7", "orange": "#FBEBC8", "green": "#D5F0E6", "red": "#F8DCCB",
         "purple": "#F3DDE9", "gray": "#ECEEF1"}


def canvas(w, h, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, cx, cy, w, h, text, color="blue", fs=10, **kw):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=LIGHT[color], ec=COLORS[color], lw=1.5, zorder=3, **kw))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=4)


def op(ax, cx, cy, sym, r=0.27, color="ink"):
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=COLORS[color], lw=1.5, zorder=3))
    ax.text(cx, cy, sym, ha="center", va="center", fontsize=12, zorder=4, color=COLORS[color])


def arrow(ax, p, q, color=INK, lw=1.5, ls="-", head=True, z=2):
    ax.annotate("", xy=q, xytext=p, zorder=z,
                arrowprops=dict(arrowstyle="-|>" if head else "-", color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=12))


# 1. A recurrent neuron and the same neuron unrolled through time ---------------------------
fig, ax = canvas(12, 4.6, (7.6, 3.0))
box(ax, 1.5, 2.3, 1.3, 0.9, "cell")
arrow(ax, (1.5, 0.7), (1.5, 1.85))
arrow(ax, (1.5, 2.75), (1.5, 3.9))
ax.text(1.5, 0.4, "x(t)", ha="center", fontsize=11)
ax.text(1.5, 4.05, "ŷ(t)", ha="center", fontsize=11)
# feedback loop
ax.plot([1.5, 2.75, 2.75], [3.35, 3.35, 2.3], color=COLORS["red"], lw=1.5, zorder=1)
arrow(ax, (2.75, 2.3), (2.15, 2.3), color=COLORS["red"])
ax.text(2.95, 2.9, "ŷ(t−1)", color=COLORS["red"], fontsize=9.5, va="center")
ax.text(4.45, 2.3, "=", fontsize=18, ha="center", va="center")
labels = ["t − 2", "t − 1", "t"]
for k, lab in enumerate(labels):
    cx = 6.2 + 2.3 * k
    box(ax, cx, 2.3, 1.3, 0.9, "cell")
    arrow(ax, (cx, 0.7), (cx, 1.85))
    arrow(ax, (cx, 2.75), (cx, 3.9))
    ax.text(cx, 0.4, f"x({lab})", ha="center", fontsize=10.5)
    ax.text(cx, 4.05, f"ŷ({lab})", ha="center", fontsize=10.5)
    if k:
        arrow(ax, (cx - 2.3 + 0.65, 2.3), (cx - 0.65, 2.3), color=COLORS["red"])
arrow(ax, (5.0, 2.3), (5.55, 2.3), color=COLORS["red"])
ax.text(8.5, 4.5, "same cell, same weights, drawn once per time step", ha="center", fontsize=9.5,
        color=COLORS["gray"], va="center")
ax.text(1.5, 4.5, "one recurrent cell", ha="center", fontsize=9.5, color=COLORS["gray"], va="center")
save(fig, "rnn_unrolled")


# 2. The four input/output patterns ---------------------------------------------------------
def pattern(ax, title, ins, outs, colors, in_label="x", note=None):
    n = len(ins)
    ax.set_xlim(-0.7, n - 0.3)
    ax.set_ylim(-1.25, 1.75)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11, pad=4)
    for k in range(n):
        box(ax, k, 0, 0.62, 0.5, "", color=colors[k])
        if k:
            arrow(ax, (k - 1 + 0.33, 0), (k - 0.33, 0))
        if ins[k]:
            arrow(ax, (k, -0.85), (k, -0.28), color=COLORS["blue"])
            ax.text(k, -1.12, in_label if isinstance(in_label, str) else in_label[k], ha="center",
                    fontsize=9.5, color=COLORS["blue"])
        if outs[k] == 1:
            arrow(ax, (k, 0.28), (k, 0.9), color=COLORS["red"])
            ax.text(k, 1.0, "ŷ", ha="center", fontsize=10, color=COLORS["red"])
        elif outs[k] == -1:
            arrow(ax, (k, 0.28), (k, 0.9), color="#C3C8CF", ls=":")
            ax.text(k, 1.0, "ignored", ha="center", fontsize=7.5, color=COLORS["gray"])
    if note:
        ax.text((n - 1) / 2, 1.5, note, ha="center", fontsize=8.5, color=COLORS["gray"])


fig, axs = plt.subplots(2, 2, figsize=(7.6, 4.6))
pattern(axs[0, 0], "Sequence-to-sequence", [1] * 4, [1] * 4, ["blue"] * 4)
pattern(axs[0, 1], "Sequence-to-vector", [1] * 4, [-1, -1, -1, 1], ["blue"] * 4)
pattern(axs[1, 0], "Vector-to-sequence", [1] * 4, [1] * 4, ["blue"] * 4, in_label="v",
        note="same vector v fed at every step")
pattern(axs[1, 1], "Encoder-decoder", [1, 1, 1, 0, 0], [0, 0, 0, 1, 1],
        ["blue", "blue", "blue", "orange", "orange"], note="encoder (blue) then decoder (orange)")
fig.subplots_adjust(hspace=0.35, wspace=0.1)
save(fig, "seq_patterns")


# 3. Backpropagation through time -------------------------------------------------------------
fig, ax = canvas(12.4, 5.4, (7.6, 3.4))
for k in range(5):
    cx = 1.3 + 2.3 * k
    box(ax, cx, 1.9, 1.3, 0.85, "cell")
    ax.text(cx, 0.35, f"X({k})", ha="center", fontsize=10.5)
    arrow(ax, (cx - 0.12, 0.65), (cx - 0.12, 1.47), color=COLORS["gray"], ls="--")
    used = k >= 2
    ax.text(cx, 3.75, f"Ŷ({k})", ha="center", va="center", fontsize=10.5,
            color=INK if used else COLORS["gray"])
    arrow(ax, (cx - 0.12, 2.33), (cx - 0.12, 3.45), color=COLORS["gray"], ls="--")
    if used:
        arrow(ax, (cx + 0.12, 3.45), (cx + 0.12, 2.33), color=COLORS["red"])
        arrow(ax, (cx, 4.75), (cx, 4.05), color=COLORS["red"])
    if k:
        arrow(ax, (cx - 2.3 + 0.65, 2.02), (cx - 0.65, 2.02), color=COLORS["gray"], ls="--")
        arrow(ax, (cx - 0.65, 1.78), (cx - 2.3 + 0.65, 1.78), color=COLORS["red"])
box(ax, 1.3 + 2.3 * 3, 5.0, 6.0, 0.5, "loss computed on Ŷ(2), Ŷ(3), Ŷ(4) only", color="red", fs=10)
ax.text(1.3 + 1.15, 4.6, "Ŷ(0), Ŷ(1) not in the loss:\nno gradient through them", ha="center", va="center",
        fontsize=8.8, color=COLORS["gray"])
ax.plot([0.2, 0.9], [5.15, 5.15], color=COLORS["gray"], ls="--", lw=1.5)
ax.text(1.0, 5.15, "forward pass", va="center", fontsize=9, color=COLORS["gray"])
ax.plot([0.2, 0.9], [-0.15, -0.15], color=COLORS["red"], lw=1.5, clip_on=False)
ax.text(1.0, -0.15, "gradients flowing backward (every cell shares W and b, so their gradients add up)",
        va="center", fontsize=9, color=COLORS["red"])
save(fig, "bptt")


# 4. Differencing removes seasonality and trend ----------------------------------------------
rng = np.random.default_rng(3)
t = np.arange(84)
weekly = np.array([1.0, 1.05, 1.08, 1.06, 1.0, 0.55, 0.4])[t % 7]
series = 700 * weekly - 2.2 * t + rng.normal(0, 14, t.size)
fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.4), sharex=True)
axs[0].plot(t, series, marker=".", ms=4, label="series y(t)")
axs[0].plot(t[7:], series[:-7], ls=":", color=COLORS["orange"], label="lagged by 7 days: y(t − 7)")
axs[0].set_ylabel("riders (thousands)")
axs[0].set_title("A series with a weekly pattern and a downward trend (synthetic)")
axs[0].legend(loc="upper right", ncol=2, fontsize=9)
axs[0].set_ylim(50, 980)
d = series[7:] - series[:-7]
axs[1].plot(t[7:], d, marker=".", ms=4, color=COLORS["green"])
axs[1].axhline(-2.2 * 7, color=COLORS["red"], ls="--", lw=1.2)
axs[1].text(84.5, -2.2 * 7, "≈ −15: the trend\nbecame a constant", color=COLORS["red"], fontsize=8.5,
            va="center")
axs[1].set_ylim(-120, 120)
axs[1].set_ylabel("y(t) − y(t − 7)")
axs[1].set_xlabel("day t")
axs[1].set_title("7-day difference: the weekly pattern is gone")
fig.tight_layout()
save(fig, "differencing")


# 5. Chopping a series into training windows ---------------------------------------------------
fig, ax = canvas(12.6, 5.0, (7.4, 3.1))
vals = list(range(9))
for k, v in enumerate(vals):
    ax.add_patch(Rectangle((3.2 + k, 4.0), 1, 0.7, fc="white", ec="#9CA3AF", lw=1.2))
    ax.text(3.7 + k, 4.35, f"y{v}", ha="center", va="center", fontsize=10)
ax.text(3.0, 4.35, "time series", ha="right", va="center", fontsize=10)
for r in range(4):
    y = 3.0 - 0.8 * r
    ax.text(3.0, y + 0.3, f"window {r + 1}", ha="right", va="center", fontsize=10)
    for k in range(4):
        ax.add_patch(Rectangle((3.2 + r + k, y), 1, 0.6, fc=LIGHT["blue"], ec=COLORS["blue"], lw=1.2))
        ax.text(3.7 + r + k, y + 0.3, f"y{r + k}", ha="center", va="center", fontsize=9.5)
    ax.add_patch(Rectangle((3.2 + r + 4, y), 1, 0.6, fc=LIGHT["red"], ec=COLORS["red"], lw=1.2))
    ax.text(3.7 + r + 4, y + 0.3, f"y{r + 4}", ha="center", va="center", fontsize=9.5)
ax.add_patch(Rectangle((0.3, -0.25), 0.5, 0.4, fc=LIGHT["blue"], ec=COLORS["blue"], lw=1.2, clip_on=False))
ax.text(0.95, -0.05, "inputs (window of 4 values)", va="center", fontsize=9.5)
ax.add_patch(Rectangle((6.3, -0.25), 0.5, 0.4, fc=LIGHT["red"], ec=COLORS["red"], lw=1.2, clip_on=False))
ax.text(6.95, -0.05, "target (the next value)", va="center", fontsize=9.5)
save(fig, "sliding_windows")


# 6. Forecasting one step at a time: errors compound -------------------------------------------
w = 2 * np.pi / 7
tt = np.arange(0, 43)
truth = np.sin(w * tt)
hist = 14
fc = list(truth[:hist + 1])
a = 2 * np.cos(w) * 0.96          # a one-step model that is 4% off
for k in range(hist + 1, tt.size):
    fc.append(a * fc[-1] - fc[-2])
fc = np.array(fc)
fig, ax = plt.subplots(figsize=(7.0, 3.5))
ax.plot(tt, truth, color=COLORS["blue"], marker=".", ms=4, label="actual values")
ax.plot(tt[hist:], fc[hist:], color=COLORS["red"], marker=".", ms=4, ls="--",
        label="forecast fed back as input, step after step")
ax.axvline(hist, color=COLORS["gray"], lw=1, ls=":")
ax.text(hist - 0.5, 1.42, "known past", ha="right", fontsize=9.5, color=COLORS["gray"])
ax.text(hist + 0.5, 1.42, "forecast horizon", ha="left", fontsize=9.5, color=COLORS["gray"])
ax.set_ylim(-1.7, 1.7)
ax.set_xlabel("time step")
ax.set_ylabel("value")
ax.set_title("A slightly wrong one-step model drifts as its errors accumulate (synthetic)")
ax.legend(loc="lower left", fontsize=9)
fig.tight_layout()
save(fig, "autoregressive_drift")


# 7. tanh saturates, ReLU does not -------------------------------------------------------------
z = np.linspace(-4, 4, 400)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(z, np.tanh(z), label="tanh(z): saturates at −1 and +1")
ax.plot(z, np.maximum(0, z), label="ReLU(z): unbounded above", color=COLORS["red"])
ax.plot(z, 1 / (1 + np.exp(-z)), label="sigmoid σ(z): between 0 and 1 (gates)", color=COLORS["green"], ls="--")
ax.axhline(1, color=COLORS["gray"], lw=0.8, ls=":")
ax.axhline(-1, color=COLORS["gray"], lw=0.8, ls=":")
ax.set_ylim(-1.5, 4.2)
ax.set_xlabel("z (weighted sum going into the activation)")
ax.set_ylabel("activation")
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
save(fig, "tanh_vs_relu")


# 8. LSTM cell ----------------------------------------------------------------------------------
fig, ax = canvas(13.0, 7.2, (7.8, 4.5))
ax.add_patch(FancyBboxPatch((1.6, 0.8), 10.0, 5.9, boxstyle="round,pad=0.02,rounding_size=0.25",
                            fc="#FAFAFB", ec="#9CA3AF", lw=1.3, zorder=0))
CY, HY, LY = 5.9, 1.5, 2.9          # long-term line, short-term bus, layer row
xf, xi, xg, xo = 3.3, 5.3, 6.9, 9.3
# long-term state line
arrow(ax, (0.2, CY), (xf - 0.27, CY), color=COLORS["purple"], lw=2)
arrow(ax, (xf + 0.27, CY), (6.1 - 0.27, CY), color=COLORS["purple"], lw=2)
arrow(ax, (6.1 + 0.27, CY), (12.8, CY), color=COLORS["purple"], lw=2)
ax.text(0.2, CY + 0.3, "c(t−1)", fontsize=10.5, color=COLORS["purple"])
ax.text(12.8, CY + 0.3, "c(t)", fontsize=10.5, color=COLORS["purple"], ha="right")
ax.text(8.4, CY + 0.3, "long-term state", fontsize=9.5, color=COLORS["purple"], ha="center")
op(ax, xf, CY, "×")
op(ax, 6.1, CY, "+")
# short-term bus
ax.plot([0.2, xo], [HY, HY], color=COLORS["blue"], lw=2, zorder=1)
ax.text(0.2, HY + 0.25, "h(t−1)", fontsize=10.5, color=COLORS["blue"])
ax.plot([2.4, 2.4], [0.1, HY], color=INK, lw=1.5, zorder=1)
ax.text(2.4, -0.3, "x(t)", ha="center", fontsize=10.5)
for x, lab, col in [(xf, "σ", "green"), (xi, "σ", "green"), (xg, "tanh", "orange"), (xo, "σ", "green")]:
    arrow(ax, (x, HY), (x, LY - 0.35), color=COLORS["blue"])
    box(ax, x, LY, 1.0, 0.7, lab, color=col, fs=11)
ax.text(xf - 0.62, LY + 0.65, "f(t)", fontsize=10, ha="right")
ax.text(xi - 0.62, LY + 0.65, "i(t)", fontsize=10, ha="right")
ax.text(xg + 0.12, LY + 0.65, "g(t)", fontsize=10, ha="left")
ax.text(xo - 0.62, LY + 0.65, "o(t)", fontsize=10, ha="right")
ax.text(xf, LY - 0.62, "forget gate", fontsize=8.5, ha="center", va="top", color=COLORS["green"],
        bbox=dict(fc="#FAFAFB", ec="none", pad=1), zorder=5)
ax.text(xi, LY - 0.62, "input gate", fontsize=8.5, ha="center", va="top", color=COLORS["green"],
        bbox=dict(fc="#FAFAFB", ec="none", pad=1), zorder=5)
ax.text(xg, LY - 0.62, "main layer", fontsize=8.5, ha="center", va="top", color="#A56A00",
        bbox=dict(fc="#FAFAFB", ec="none", pad=1), zorder=5)
ax.text(xo, LY - 0.62, "output gate", fontsize=8.5, ha="center", va="top", color=COLORS["green"],
        bbox=dict(fc="#FAFAFB", ec="none", pad=1), zorder=5)
# forget
arrow(ax, (xf, LY + 0.35), (xf, CY - 0.27))
# input gate x main layer
op(ax, 6.1, 4.4, "×")
ax.plot([xi, xi, 6.1 - 0.27], [LY + 0.35, 4.4, 4.4], color=INK, lw=1.5, zorder=1)
ax.plot([xg, xg, 6.1 + 0.27], [LY + 0.35, 4.4, 4.4], color=INK, lw=1.5, zorder=1)
arrow(ax, (6.1, 4.67), (6.1, CY - 0.27))
# output path
xt = 10.9
ax.plot([xt, xt], [CY, 4.95], color=COLORS["purple"], lw=1.5, zorder=1)
box(ax, xt, 4.6, 1.0, 0.6, "tanh", color="orange", fs=10.5)
op(ax, xt, LY, "×")
arrow(ax, (xt, 4.3), (xt, LY + 0.27), color=COLORS["purple"])
arrow(ax, (xo + 0.5, LY), (xt - 0.27, LY))
ax.plot([xt, xt], [LY - 0.27, HY], color=COLORS["blue"], lw=2, zorder=1)
arrow(ax, (xt, HY), (12.8, HY), color=COLORS["blue"], lw=2)
ax.text(12.8, HY + 0.25, "h(t) = y(t)", fontsize=10.5, color=COLORS["blue"], ha="right")
ax.text(12.8, HY - 0.5, "short-term state", fontsize=9.5, color=COLORS["blue"], ha="right")
ax.text(xf + 0.4, CY - 0.55, "erase", fontsize=8.5, color=COLORS["gray"])
ax.text(6.1 + 0.4, CY - 0.55, "add new memories", fontsize=8.5, color=COLORS["gray"])
save(fig, "lstm_cell")


# 9. A strided 1D convolution shortens the sequence ---------------------------------------------
fig, ax = canvas(13.2, 4.6, (7.6, 2.9))
n_in = 12
for k in range(n_in):
    ax.add_patch(Rectangle((1.9 + 0.9 * k, 0.5), 0.8, 0.7, fc="white", ec="#9CA3AF", lw=1.2))
    ax.text(2.3 + 0.9 * k, 0.85, str(k), ha="center", va="center", fontsize=10)
ax.text(1.7, 0.85, "input\nsteps", ha="right", va="center", fontsize=9.5)
cols = ["blue", "orange", "green", "purple", "red"]
for j in range(5):
    x0 = 1.9 + 0.9 * (2 * j)
    yb = 1.4 + 0.22 * (j % 2)
    ax.plot([x0 + 0.05, x0 + 0.9 * 4 - 0.15], [yb, yb], color=COLORS[cols[j]], lw=3, solid_capstyle="butt")
    cx = x0 + 0.9 * 2 - 0.05
    arrow(ax, (cx, yb + 0.05), (cx, 2.75), color=COLORS[cols[j]])
    box(ax, cx, 3.1, 0.9, 0.7, str(j), color=cols[j], fs=10)
    ax.text(cx, 3.75, f"sees {2 * j}–{2 * j + 3}", ha="center", fontsize=8.5, color=COLORS[cols[j]])
ax.text(1.7, 3.1, "output\nsteps", ha="right", va="center", fontsize=9.5)
ax.text(6.6, 4.4, "kernel size 4, stride 2, no padding: 12 input steps become 5 output steps",
        ha="center", fontsize=10)
save(fig, "conv1d_downsampling")


# 10. WaveNet: stacked dilated causal convolutions ----------------------------------------------
fig, ax = canvas(17.6, 6.6, (7.8, 3.5))
n = 16
ys = [0.6, 1.9, 3.2, 4.5, 5.8]
dil = [1, 2, 4, 8]
names = ["inputs", "dilation 1", "dilation 2", "dilation 4", "dilation 8"]
field = [1, 2, 4, 8, 16]
xs = [3.0 + 0.9 * k for k in range(n)]
# which nodes feed the last output
active = [set() for _ in ys]
active[4] = {n - 1}
for L in range(4, 0, -1):
    for k in active[L]:
        active[L - 1] |= {k, k - dil[L - 1]}
for L in range(4):
    for k in range(n):
        for src in (k, k - dil[L]):
            if src < 0:
                continue
            on = k in active[L + 1]
            ax.plot([xs[src], xs[k]], [ys[L], ys[L + 1]], color=COLORS["red"] if on else "#D5D9DE",
                    lw=1.6 if on else 0.8, zorder=2 if on else 1)
for L, y in enumerate(ys):
    for k in range(n):
        on = k in active[L]
        ax.add_patch(Circle((xs[k], y), 0.2, fc=COLORS["red"] if on else "white",
                            ec=COLORS["red"] if on else "#9CA3AF", lw=1.2, zorder=3))
    ax.text(2.5, y, names[L], ha="right", va="center", fontsize=9.5)
    if L:
        ax.text(xs[-1] + 0.45, y, f"sees {field[L]}", ha="left", va="center", fontsize=9, color=COLORS["red"])
ax.text(xs[0], -0.25, "oldest", ha="center", fontsize=9, color=COLORS["gray"])
ax.text(xs[-1], -0.25, "now", ha="center", fontsize=9, color=COLORS["gray"])
ax.text((xs[0] + xs[-1]) / 2, -0.25, "time →", ha="center", fontsize=9, color=COLORS["gray"])
save(fig, "wavenet_dilation")
