"""Figures for the chapter 9 flashcards (written by Claude, not from the book).

Run with the repo's .venv:
    .venv/bin/python textbook/hands_on_ml/ch09-introduction-to-artificial-neural-networks/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

C = COLORS


def blank(figsize, xlim, ylim):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def node(ax, x, y, label="", r=0.32, color=None, fontsize=11):
    color = color or C["blue"]
    ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=color, linewidth=2, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=fontsize, zorder=4)


def arrow(ax, p, q, color=None, rad=0.0, shrink=0.34, style="-|>", ls="-", lw=1.6, scale=13):
    """Arrow from p to q, stopping `shrink` data units short of each end."""
    p, q = np.array(p, float), np.array(q, float)
    d = (q - p) / np.linalg.norm(q - p)
    ax.add_patch(FancyArrowPatch(p + shrink * d, q - shrink * d, arrowstyle=style, mutation_scale=scale,
                                 connectionstyle=f"arc3,rad={rad}", color=color or C["gray"],
                                 linewidth=lw, linestyle=ls, zorder=2, shrinkA=0, shrinkB=0))


def box(ax, x, y, w, h, label, color, fontsize=10.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor="white", edgecolor=color, linewidth=2, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=fontsize, zorder=4)


# 1. A threshold logic unit --------------------------------------------------
fig, ax = blank((7.6, 3.3), (-0.6, 11.2), (-0.3, 4.0))
ys = [3.2, 2.0, 0.8]
for i, y in enumerate(ys, 1):
    node(ax, 0.3, y, f"x{i}", color=C["gray"])
    arrow(ax, (0.3, y), (3.5, 2.0), shrink=0.5)
    ax.text(1.75, y + (2.0 - y) * 0.42 + 0.26, f"w{i}", ha="center", fontsize=11, color=C["blue"])
box(ax, 4.3, 2.0, 2.3, 1.2, "weighted sum\nz = w·x + b", C["blue"], 10.5)
ax.text(4.3, 0.45, "bias b", ha="center", color=C["blue"], fontsize=11)
arrow(ax, (4.3, 0.75), (4.3, 1.4), color=C["blue"], shrink=0.03)
arrow(ax, (5.45, 2.0), (6.55, 2.0), shrink=0.08)
box(ax, 7.7, 2.0, 2.3, 1.2, "step function\nstep(z)", C["orange"], 10.5)
arrow(ax, (8.85, 2.0), (9.85, 2.0), shrink=0.08)
ax.text(9.95, 2.0, "output\n0 or 1", ha="left", va="center", fontsize=11)
ax.text(4.3, 3.1, "1. linear part", ha="center", color=C["blue"], fontsize=10.5)
ax.text(7.7, 3.1, "2. threshold", ha="center", color=C["orange"], fontsize=10.5)
save(fig, "tlu")

# 2. XOR built from the original (McCulloch-Pitts) neurons --------------------
fig, ax = blank((7.4, 4.3), (-1.8, 9.8), (-2.5, 4.2))
A, B, H1, H2, OUT = (0, 3), (0, 0), (4, 3), (4, 0), (8, 1.5)
node(ax, *A, "A", color=C["gray"], fontsize=13)
node(ax, *B, "B", color=C["gray"], fontsize=13)
node(ax, *H1, "", color=C["blue"])
node(ax, *H2, "", color=C["blue"])
node(ax, *OUT, "", color=C["green"])
for src, dst in [(A, H1), (B, H2), (H1, OUT), (H2, OUT)]:      # two connections each
    arrow(ax, src, dst, rad=0.13, color=C["ink"])
    arrow(ax, src, dst, rad=-0.13, color=C["ink"])
for src, dst in [(B, H1), (A, H2)]:                             # inhibitory, ending in a dot
    arrow(ax, src, dst, color=C["red"], ls="--", style="-")
    d = (np.array(dst) - src) / np.linalg.norm(np.array(dst) - src)
    ax.scatter(*(np.array(dst) - 0.45 * d), s=45, color=C["red"], zorder=5)
ax.text(4, 3.75, "A ∧ ¬B", ha="center", fontsize=12, color=C["blue"])
ax.text(4, -0.85, "¬A ∧ B", ha="center", fontsize=12, color=C["blue"])
ax.text(8, 2.2, "A ⊕ B", ha="center", fontsize=12, color=C["green"])
ax.text(8, 0.55, "(OR of the two)", ha="center", fontsize=10, color=C["green"])
ax.plot([-1.0, -0.3], [-1.55, -1.55], color=C["ink"], lw=1.6)
ax.text(-0.15, -1.55, "excitatory connection", va="center", fontsize=9.5)
ax.plot([3.3, 4.0], [-1.55, -1.55], color=C["red"], lw=1.6, ls="--")
ax.scatter([4.0], [-1.55], s=45, color=C["red"])
ax.text(4.2, -1.55, "inhibitory connection (blocks firing)", va="center", fontsize=9.5, color=C["red"])
ax.text(4.0, -2.15, "A neuron fires when at least 2 of its excitatory inputs are active and no inhibitory one is.",
        ha="center", va="center", fontsize=9.5)
save(fig, "xor_network")

# 3. Linear separability: AND vs XOR -----------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
pts = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
for ax, title, labels in [(axes[0], "AND: one straight line works", [0, 0, 0, 1]),
                          (axes[1], "XOR: no straight line works", [0, 1, 1, 0])]:
    for (x, y), lab in zip(pts, labels):
        ax.scatter(x, y, s=170, marker="o" if lab else "s", color=C["blue"] if lab else C["orange"],
                   zorder=3, edgecolor="white")
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(-0.5, 1.5)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xlabel("input A"); ax.set_ylabel("input B")
    ax.set_title(title)
    ax.set_aspect("equal")
axes[0].plot([0.2, 1.5], [1.5, 0.2], color=C["green"], lw=2)
axes[0].text(1.47, 0.42, "A + B = 1.5", color=C["green"], fontsize=9.5, ha="right", va="top", rotation=-45,
             rotation_mode="anchor")
for xs_, ys_ in [([-0.5, 1.5], [0.5, 0.5]), ([0.5, 0.5], [-0.5, 1.5]), ([-0.2, 1.2], [1.2, -0.2])]:
    axes[1].plot(xs_, ys_, color=C["gray"], lw=1.3, ls=":")
axes[0].scatter([], [], s=90, marker="o", color=C["blue"], label="output 1")
axes[0].scatter([], [], s=90, marker="s", color=C["orange"], label="output 0")
axes[0].legend(loc="lower left", fontsize=9, handletextpad=0.2, borderpad=0.1)
fig.tight_layout()
save(fig, "linear_separability")

# 4. MLP architecture ---------------------------------------------------------
fig, ax = blank((7.2, 3.9), (-1.4, 9.6), (-1.1, 4.6))
ins = [(0.5, 2.6), (0.5, 0.9)]
hid = [(4, 3.6), (4, 2.4), (4, 1.2), (4, 0.0)]
outs = [(7.5, 3.0), (7.5, 1.8), (7.5, 0.6)]
for p in ins:
    for q in hid:
        arrow(ax, p, q, lw=1.0, scale=8, color="#9CA3AF")
for p in hid:
    for q in outs:
        arrow(ax, p, q, lw=1.0, scale=8, color="#9CA3AF")
for i, p in enumerate(ins, 1):
    node(ax, *p, f"x{i}", color=C["gray"])
for p in hid:
    node(ax, *p, "", color=C["blue"])
for i, p in enumerate(outs, 1):
    node(ax, *p, "", color=C["green"])
    arrow(ax, p, (p[0] + 1.3, p[1]), shrink=0.36, color=C["green"])
    ax.text(p[0] + 1.05, p[1], f"ŷ{i}", va="center", fontsize=11)
ax.text(0.5, 4.3, "input layer\n(just passes x on)", ha="center", va="center", fontsize=10, color=C["gray"])
ax.text(4, 4.42, "hidden layer", ha="center", va="center", fontsize=10.5, color=C["blue"])
ax.text(7.5, 4.3, "output layer", ha="center", va="center", fontsize=10.5, color=C["green"])
ax.text(4, -0.8, "every neuron is connected to every neuron of the previous layer (dense layers);\n"
        "the signal only flows left to right (feedforward)", ha="center", va="center", fontsize=9.5)
save(fig, "mlp_architecture")

# 5. Activation functions and their derivatives --------------------------------
z = np.linspace(-4, 4, 801)
sig = 1 / (1 + np.exp(-z))
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5))
ax = axes[0]
ax.plot(z, (z >= 0).astype(float), color=C["gray"], ls="--", label="step")
ax.plot(z, sig, color=C["blue"], label="sigmoid")
ax.plot(z, np.tanh(z), color=C["green"], label="tanh")
ax.plot(z, np.maximum(0, z), color=C["red"], label="ReLU")
ax.set_ylim(-1.3, 2.2); ax.set_xlabel("z"); ax.set_title("Activation functions")
ax.legend(loc="upper left", fontsize=9)
ax = axes[1]
ax.plot(z, np.zeros_like(z), color=C["gray"], ls="--", label="step: 0 everywhere")
ax.plot(z, sig * (1 - sig), color=C["blue"], label="sigmoid: at most 0.25")
ax.plot(z, 1 - np.tanh(z) ** 2, color=C["green"], label="tanh: at most 1")
zr = np.where(z > 0, 1.0, 0.0)
ax.plot(z[z < 0], zr[z < 0], color=C["red"], label="ReLU: 0 or 1")
ax.plot(z[z > 0], zr[z > 0], color=C["red"])
ax.set_ylim(-0.15, 1.9); ax.set_xlabel("z"); ax.set_title("Their derivatives (slopes)")
ax.legend(loc="upper left", fontsize=8.5)
fig.tight_layout()
save(fig, "activation_functions")

# 6. Gradient descent with three learning rates --------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.1), sharey=True)
xs = np.linspace(-2.6, 2.6, 200)
for ax, eta, title, col in [(axes[0], 0.05, "too small: slow", C["blue"]),
                            (axes[1], 0.3, "good: converges fast", C["green"]),
                            (axes[2], 1.08, "too large: diverges", C["red"])]:
    ax.plot(xs, xs ** 2, color=C["gray"], lw=1.5)
    x = -1.0 if eta > 1 else -2.0
    path = [x]
    for _ in range(6):
        x = x - eta * 2 * x              # gradient of x² is 2x
        path.append(x)
    path = np.array(path)
    ax.plot(path, path ** 2, "o-", color=col, ms=5, lw=1.3)
    ax.set_title(f"η = {eta}\n{title}", fontsize=10.5)
    ax.set_xlabel("parameter θ")
    ax.set_xlim(-2.9, 2.9); ax.set_ylim(-0.4, 7)
axes[0].set_ylabel("cost")
fig.tight_layout()
save(fig, "gradient_descent_learning_rate")

# 7. One backpropagation step ---------------------------------------------------
fig, ax = blank((7.6, 3.6), (-0.2, 11.4), (-1.3, 3.9))
xs_b = [0.9, 3.3, 5.7, 8.1, 10.3]
labels = ["mini-batch\nX", "hidden\nlayer", "output\nlayer", "loss\nfunction", "error"]
cols = [C["gray"], C["blue"], C["blue"], C["orange"], C["orange"]]
for x, lab, col in zip(xs_b, labels, cols):
    box(ax, x, 2.4, 1.75, 1.1, lab, col, 10)
for a, b in zip(xs_b[:-1], xs_b[1:]):
    arrow(ax, (a + 0.88, 2.65), (b - 0.88, 2.65), shrink=0.08, color=C["green"], lw=2)
    arrow(ax, (b - 0.88, 2.15), (a + 0.88, 2.15), shrink=0.08, color=C["red"], lw=2) if a > 1 else None
ax.text(5.6, 3.55, "1. forward pass: compute and keep every layer's output", ha="center", color=C["green"], fontsize=10.5)
ax.text(5.6, 1.3, "2. backward pass: the chain rule, layer by layer, gives each\nparameter's gradient (its share of the error)",
        ha="center", va="center", color=C["red"], fontsize=10.5)
arrow(ax, (5.6, 0.85), (5.6, 0.3), shrink=0.03, color=C["purple"])
box(ax, 5.6, -0.15, 10.6, 0.8, "3. gradient descent step:  w ← w − η × gradient,  for every weight and bias", C["purple"], 9.8)
ax.text(5.6, -0.95, "then repeat with the next mini-batch", ha="center", fontsize=9.5, color=C["gray"])
save(fig, "backprop_steps")

# 8. MSE vs MAE vs Huber ----------------------------------------------------------
e = np.linspace(-4, 4, 401)
delta = 1.0
huber = np.where(np.abs(e) <= delta, 0.5 * e ** 2, delta * (np.abs(e) - 0.5 * delta))
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(e, 0.5 * e ** 2, color=C["blue"], label="squared error (½ e²): outliers dominate")
ax.plot(e, np.abs(e), color=C["orange"], label="absolute error |e|: kink at 0")
ax.plot(e, huber, color=C["green"], lw=3, label="Huber (δ = 1): quadratic inside, linear outside")
ax.axvspan(-delta, delta, color=C["green"], alpha=0.08)
ax.text(0, 4.3, "|e| < δ", ha="center", color=C["green"], fontsize=10)
ax.set_ylim(0, 6.5); ax.set_xlabel("error e = prediction − target"); ax.set_ylabel("loss for one instance")
ax.legend(loc="upper center", fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
save(fig, "huber_loss")

# 9. Learning rate finder -----------------------------------------------------------
lr = np.logspace(-5, 1, 400)
u = np.log10(lr)
loss = 2.3 - 1.6 / (1 + np.exp(-2.2 * (u + 2.6))) + np.where(u > -0.5, 9 * (u + 0.5) ** 2, 0)
rng = np.random.default_rng(0)
loss = loss + rng.normal(0, 0.025, loss.size)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.semilogx(lr, loss, color=C["blue"])
turn, pick = 10 ** -0.5, 10 ** -1.5
ax.axvline(turn, color=C["red"], ls="--", lw=1.5)
ax.axvline(pick, color=C["green"], ls="--", lw=1.5)
ax.text(turn * 1.15, 3.6, "turning point:\nloss starts\nto climb", color=C["red"], fontsize=9.5, va="top")
ax.text(pick * 0.87, 3.6, "pick about\n10× lower", color=C["green"], fontsize=9.5, va="top", ha="right")
ax.set_ylim(0.4, 3.8)
ax.set_xlabel("learning rate (log scale), multiplied by a constant every iteration")
ax.set_ylabel("training loss")
save(fig, "lr_finder")

# 10. Early stopping -----------------------------------------------------------------
ep = np.arange(1, 61)
train = 0.12 + 0.75 * np.exp(-ep / 9)
valid = 0.27 + 0.68 * np.exp(-ep / 8) + 0.000055 * np.maximum(ep - 18, 0) ** 2
best = int(ep[np.argmin(valid)])
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(ep, train, color=C["blue"], label="training loss")
ax.plot(ep, valid, color=C["orange"], label="validation loss")
ax.axvline(best, color=C["green"], ls="--", lw=1.5)
ax.scatter([best], [valid.min()], color=C["green"], zorder=4, s=50)
ax.text(best + 1.5, 0.78, "best model:\nvalidation loss at its minimum", color=C["green"], fontsize=9.5, va="top")
ax.axvspan(best, best + 10, color=C["gray"], alpha=0.10)
ax.text(best + 5, 0.03, "patience\n(10 epochs)", ha="center", fontsize=9, color=C["gray"])
ax.annotate("validation loss rising while\ntraining loss still falls: overfitting", xy=(52, valid[51]), xytext=(34, 0.52),
            fontsize=9.5, arrowprops=dict(arrowstyle="->", color=C["ink"]))
ax.set_ylim(0, 0.9); ax.set_xlabel("epoch"); ax.set_ylabel("loss")
ax.legend(loc="upper right", fontsize=9)
save(fig, "early_stopping")

# 11. Label smoothing -----------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
k = np.arange(10)
hard = np.zeros(10); hard[3] = 1
soft = np.full(10, 0.1 / 9); soft[3] = 0.9
for ax, vals, title in [(axes[0], hard, "One-hot target (class 3)"), (axes[1], soft, "Smoothed target")]:
    ax.bar(k, vals, color=[C["blue"] if i == 3 else C["sky"] for i in k])
    ax.set_xticks(k); ax.set_xlabel("class"); ax.set_title(title); ax.set_ylim(0, 1.15)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("target probability")
axes[0].text(3, 1.03, "1", ha="center", fontsize=10)
axes[1].text(3, 0.93, "0.9", ha="center", fontsize=10)
axes[1].text(6.5, 0.12, "0.1 / 9 ≈ 0.011 each", ha="center", fontsize=9.5)
fig.tight_layout()
save(fig, "label_smoothing")
