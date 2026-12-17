"""Figures for the Chapter 11 flashcards (Training Deep Neural Networks).

Run with the repo's .venv:
    .venv/bin/python textbook/hands_on_ml/ch11-training-deep-neural-networks/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from math import erf
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch

C = COLORS


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---------------------------------------------------------------- sigmoid saturation
def sigmoid_saturation():
    z = np.linspace(-8, 8, 400)
    s = sigmoid(z)
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    ax.axvspan(-8, -4, color=C["red"], alpha=0.10)
    ax.axvspan(4, 8, color=C["red"], alpha=0.10)
    ax.plot(z, s, color=C["blue"], label="sigmoid σ(z)")
    ax.plot(z, s * (1 - s), color=C["orange"], ls="--", label="its derivative σ′(z)")
    ax.text(-6, 0.52, "saturated:\nslope ≈ 0", ha="center", color=C["red"])
    ax.text(6, 0.52, "saturated:\nslope ≈ 0", ha="center", color=C["red"])
    ax.annotate("largest slope is only 0.25", xy=(0, 0.25), xytext=(-3.6, 0.82),
                ha="center", arrowprops=dict(arrowstyle="->", color=C["gray"]))
    ax.set_xlabel("z (weighted sum of the neuron's inputs)")
    ax.set_ylabel("output")
    ax.set_xlim(-8, 8)
    ax.set_ylim(-0.05, 1.12)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.17), ncol=2)
    save(fig, "sigmoid_saturation")


# ---------------------------------------------------------------- ReLU family
def relu_variants():
    z = np.linspace(-4, 3, 400)
    relu = np.maximum(0, z)
    leaky = np.maximum(0.2 * z, z)
    elu = np.where(z < 0, np.exp(z) - 1, z)
    selu = 1.0507 * np.where(z < 0, 1.6733 * (np.exp(z) - 1), z)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.axhline(0, color="#9CA3AF", lw=0.8)
    ax.axvline(0, color="#9CA3AF", lw=0.8)
    ax.plot(z, relu, color=C["ink"], label="ReLU: max(0, z)")
    ax.plot(z, leaky, color=C["blue"], ls="--", label="leaky ReLU (α = 0.2)")
    ax.plot(z, elu, color=C["orange"], label="ELU (α = 1)")
    ax.plot(z, selu, color=C["green"], ls="-.", label="SELU")
    ax.annotate("ReLU: output 0 and slope 0\n(a neuron stuck here is dead)", xy=(-2.6, 0),
                xytext=(-3.9, 1.6), arrowprops=dict(arrowstyle="->", color=C["gray"]), fontsize=10)
    ax.set_xlabel("z")
    ax.set_ylabel("activation")
    ax.set_xlim(-4, 3)
    ax.set_ylim(-2, 3.2)
    ax.legend(loc="lower right")
    save(fig, "relu_variants")


def smooth_activations():
    z = np.linspace(-4, 3, 500)
    phi = np.array([0.5 * (1 + erf(v / np.sqrt(2))) for v in z])
    gelu = z * phi
    swish = z * sigmoid(z)
    mish = z * np.tanh(np.log1p(np.exp(z)))
    relu2 = np.maximum(0, z) ** 2
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.axhline(0, color="#9CA3AF", lw=0.8)
    ax.axvline(0, color="#9CA3AF", lw=0.8)
    ax.plot(z, np.maximum(0, z), color=C["gray"], lw=1.2, ls=":", label="ReLU (for reference)")
    ax.plot(z, gelu, color=C["blue"], label="GELU: z Φ(z)")
    ax.plot(z, swish, color=C["orange"], ls="--", label="Swish: z σ(z)")
    ax.plot(z, mish, color=C["green"], ls="-.", label="Mish: z tanh(softplus(z))")
    ax.plot(z, relu2, color=C["purple"], lw=1.6, label="ReLU²: max(0, z)²")
    ax.annotate("small dip below 0:\nnot monotonic, not convex", xy=(-1.0, -0.2), xytext=(-3.9, 1.3),
                arrowprops=dict(arrowstyle="->", color=C["gray"]), fontsize=10)
    ax.set_xlabel("z")
    ax.set_ylabel("activation")
    ax.set_xlim(-4, 3)
    ax.set_ylim(-0.6, 3.2)
    ax.legend(loc="upper left", bbox_to_anchor=(0.30, 1.0), fontsize=9)
    save(fig, "smooth_activations")


# ---------------------------------------------------------------- BN vs LN
def batchnorm_vs_layernorm():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
    n_inst, n_feat = 4, 5
    for ax, title, mode in zip(axes, ["Batch norm: one mean and variance\nper feature, across the batch",
                                      "Layer norm: one mean and variance\nper instance, across its features"],
                               ["bn", "ln"]):
        for i in range(n_inst):
            for j in range(n_feat):
                hot = (j == 1) if mode == "bn" else (i == 1)
                ax.add_patch(Rectangle((j, n_inst - 1 - i), 1, 1, facecolor=C["sky"] if hot else "white",
                                       edgecolor="#9CA3AF", lw=1))
        if mode == "bn":
            ax.add_patch(Rectangle((1, 0), 1, n_inst, fill=False, edgecolor=C["blue"], lw=2.5))
        else:
            ax.add_patch(Rectangle((0, n_inst - 2), n_feat, 1, fill=False, edgecolor=C["blue"], lw=2.5))
        ax.set_xlim(-0.1, n_feat + 0.1)
        ax.set_ylim(-0.1, n_inst + 0.1)
        ax.set_aspect("equal")
        ax.set_xticks(np.arange(n_feat) + 0.5)
        ax.set_xticklabels([f"f{j + 1}" for j in range(n_feat)])
        ax.set_yticks(np.arange(n_inst) + 0.5)
        ax.set_yticklabels([f"x{n_inst - i}" for i in range(n_inst)])
        ax.set_xlabel("features")
        ax.set_ylabel("instances in the batch")
        ax.set_title(title, fontsize=10.5)
        ax.grid(False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    save(fig, "batchnorm_vs_layernorm")


# ---------------------------------------------------------------- gradient clipping
def clip_norm_vs_value():
    g = np.array([1.0, 3.0])
    by_value = np.clip(g, -1, 1)
    by_norm = g / np.linalg.norm(g)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color=C["gray"], lw=1, ls=":")
    ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, edgecolor=C["gray"], lw=1, ls="--"))
    for v, col in [(g, C["ink"]), (by_value, C["red"]), (by_norm, C["blue"])]:
        ax.add_patch(FancyArrowPatch((0, 0), tuple(v), arrowstyle="-|>", mutation_scale=16, color=col, lw=2.2))
    ax.text(1.08, 3.0, "original gradient (1, 3)\nnorm ≈ 3.16", color=C["ink"], va="center")
    ax.text(1.12, 1.05, "clipped by value to ±1: (1, 1)\ndirection changed", color=C["red"], va="center")
    ax.text(-0.25, 1.22, "clipped by norm\nto 1: (0.32, 0.95)\nsame direction", color=C["blue"], va="bottom", ha="right")
    ax.text(-1.12, -0.75, "dashed square:\neach component within ±1", color=C["gray"], fontsize=9, va="center", ha="right")
    ax.text(-1.12, 0.2, "dotted circle: norm = 1", color=C["gray"], fontsize=9, va="center", ha="right")
    ax.set_xlim(-3.9, 4.0)
    ax.set_ylim(-1.3, 3.6)
    ax.set_aspect("equal")
    ax.set_xlabel("gradient component 1")
    ax.set_ylabel("gradient component 2")
    save(fig, "clip_norm_vs_value")


# ---------------------------------------------------------------- transfer learning
def box(ax, x, y, w, h, text, fc, ec=None, fs=10, tc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=fc, edgecolor=ec or C["gray"], lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc or C["ink"])


def transfer_learning():
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    names = ["Input layer", "Hidden 1", "Hidden 2", "Hidden 3", "Hidden 4", "Output layer"]
    for k, name in enumerate(names):
        box(ax, 0.3, 0.25 + k * 0.62, 2.3, 0.46, name, "#F3F4F6")
    ax.text(1.45, 4.15, "Model A (trained on task A)", ha="center", fontsize=11)
    cols = ["#F3F4F6", C["sky"], C["sky"], C["sky"], "#FBE3B5", "#F6C9A8"]
    labels = ["Input layer", "Hidden 1  (reused, frozen)", "Hidden 2  (reused, frozen)",
              "Hidden 3  (reused, frozen)", "Hidden 4  (reused, trainable)", "New output layer  (trainable)"]
    for k, (name, col) in enumerate(zip(labels, cols)):
        box(ax, 4.0, 0.25 + k * 0.62, 3.4, 0.46, name, col)
    ax.text(5.7, 4.15, "Model B (new, similar task B)", ha="center", fontsize=11)
    for k in (1, 2, 3, 4):
        y = 0.25 + k * 0.62 + 0.23
        ax.add_patch(FancyArrowPatch((2.65, y), (3.95, y), arrowstyle="-|>", mutation_scale=13, color=C["blue"], lw=1.6))
    ax.text(3.3, 0.5, "arrows:\ncopy weights", ha="center", va="center", color=C["blue"], fontsize=9.5)
    ax.text(3.3, 3.58, "not\nreused", ha="center", va="center", color=C["red"], fontsize=9.5)
    ax.set_xlim(0, 7.7)
    ax.set_ylim(0, 4.45)
    ax.axis("off")
    save(fig, "transfer_learning")


# ---------------------------------------------------------------- optimizer paths
def bowl(theta):
    return 0.5 * (theta[0] ** 2 + 20 * theta[1] ** 2)


def bowl_grad(theta):
    return np.array([theta[0], 20 * theta[1]])


def contours(ax):
    x = np.linspace(-11, 2.5, 200)
    y = np.linspace(-3.4, 3.4, 200)
    X, Y = np.meshgrid(x, y)
    ax.contour(X, Y, 0.5 * (X ** 2 + 20 * Y ** 2), levels=[1, 5, 15, 35, 65, 100], colors="#D1D5DB", linewidths=1)
    ax.plot(0, 0, marker="*", color=C["ink"], ms=14, zorder=5)
    ax.set_xlabel("θ₁ (gentle slope)")
    ax.set_ylabel("θ₂ (steep slope)")
    ax.grid(False)


def momentum_vs_gd():
    start = np.array([-10.0, 2.5])
    eta, n = 0.02, 40
    th = start.copy()
    gd = [th.copy()]
    for _ in range(n):
        th = th - eta * bowl_grad(th)
        gd.append(th.copy())
    th, m = start.copy(), np.zeros(2)
    mom = [th.copy()]
    for _ in range(n):
        m = 0.9 * m - eta * bowl_grad(th)
        th = th + m
        mom.append(th.copy())
    gd, mom = np.array(gd), np.array(mom)
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    contours(ax)
    ax.plot(gd[:, 0], gd[:, 1], "o-", color=C["blue"], ms=3.5, lw=1.5, label="gradient descent")
    ax.plot(mom[:, 0], mom[:, 1], "o-", color=C["orange"], ms=3.5, lw=1.5, label="momentum (β = 0.9)")
    ax.annotate("after 40 steps", xy=gd[-1], xytext=(-7.6, -2.6), color=C["blue"],
                arrowprops=dict(arrowstyle="->", color=C["blue"]))
    ax.annotate("overshoots,\nthen comes back", xy=(1.9, 0.0), xytext=(-1.6, 2.2), color=C["orange"],
                arrowprops=dict(arrowstyle="->", color=C["orange"]), ha="center")
    ax.set_title("Same learning rate, same 40 steps, on an elongated bowl")
    ax.legend(loc="lower right")
    save(fig, "momentum_vs_gd")


def adagrad_vs_gd():
    start = np.array([-10.0, 2.5])
    th = start.copy()
    gd = [th.copy()]
    for _ in range(60):
        th = th - 0.04 * bowl_grad(th)
        gd.append(th.copy())
    th, s = start.copy(), np.zeros(2)
    ada = [th.copy()]
    for _ in range(60):
        g = bowl_grad(th)
        s = s + g * g
        th = th - 1.0 * g / np.sqrt(s + 1e-10)
        ada.append(th.copy())
    gd, ada = np.array(gd), np.array(ada)
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    contours(ax)
    ax.plot(gd[:, 0], gd[:, 1], "o-", color=C["blue"], ms=3.5, lw=1.5, label="gradient descent")
    ax.plot(ada[:, 0], ada[:, 1], "o-", color=C["green"], ms=3.5, lw=1.5, label="AdaGrad")
    ax.annotate("drops down the steep side first,\nthen crawls along the valley", xy=(-8.0, 0.1),
                xytext=(-10.6, -2.9), color=C["blue"], arrowprops=dict(arrowstyle="->", color=C["blue"]))
    ax.annotate("steep direction scaled down:\nheads more directly at the optimum", xy=tuple(ada[2]),
                xytext=(-6.0, 2.45), color=C["green"], arrowprops=dict(arrowstyle="->", color=C["green"]))
    ax.legend(loc="lower right")
    save(fig, "adagrad_vs_gd")


# ---------------------------------------------------------------- learning rate
def learning_rate_curves():
    e = np.linspace(0, 30, 300)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.plot(e[e < 9], 1.0 + 0.02 * np.exp(0.55 * e[e < 9]), color=C["red"], label="η far too high: diverges")
    ax.plot(e, 0.12 + 0.88 * np.exp(-0.05 * e), color=C["purple"], label="η too low: slow")
    ax.plot(e, 0.30 + 0.70 * np.exp(-0.6 * e) + 0.02 * np.sin(3 * e) * (e > 4), color=C["orange"],
            label="η a bit high: fast start, then bounces")
    ax.plot(e, 0.10 + 0.90 * np.exp(-0.18 * e), color=C["blue"], label="good constant η")
    ax.plot(e, 0.07 + 0.93 * np.exp(-0.45 * e), color=C["green"], ls="--", label="start high, then reduce η")
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss")
    ax.set_ylim(0, 2.0)
    ax.set_xlim(0, 30)
    ax.legend(loc="upper right", fontsize=9)
    save(fig, "learning_rate_curves")


def lr_schedules():
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0))
    t = np.linspace(0, 20, 400)
    ax = axes[0, 0]
    ax.plot(t, 0.05 * 0.9 ** t, color=C["orange"])
    ax.plot(t, 0.001 + 0.5 * (0.05 - 0.001) * (1 + np.cos(np.pi * t / 20)), color=C["blue"])
    ax.set_title("Exponential vs. cosine annealing")
    ax.text(8.2, 0.040, "cosine annealing", color=C["blue"], fontsize=9)
    ax.text(0.6, 0.012, "exponential\n(gamma = 0.9)", color=C["orange"], fontsize=9)
    ax = axes[0, 1]
    tt = np.linspace(0, 14, 700)
    lr = np.zeros_like(tt)
    start, T = 0, 2
    for i, v in enumerate(tt):
        while v >= start + T:
            start, T = start + T, T * 2
        lr[i] = 0.001 + 0.5 * (0.05 - 0.001) * (1 + np.cos(np.pi * (v - start) / T))
    ax.plot(tt, lr, color=C["blue"])
    ax.set_title("Cosine annealing with warm restarts")
    ax.text(13.6, 0.040, "each round\ntwice as long", fontsize=9, color=C["gray"], ha="right")
    ax = axes[1, 0]
    ep = np.arange(0, 12)
    fac = np.minimum(ep, 3) / 3 * 0.9 + 0.1
    ax.step(ep, 0.05 * fac, where="post", color=C["green"])
    ax.set_title("Linear warmup over 3 epochs")
    ax.text(4.5, 0.02, "10%, 40%, 70%,\nthen 100% of η", fontsize=9, color=C["gray"])
    ax.set_ylim(0, 0.056)
    ax = axes[1, 1]
    x = np.array([0, 9, 18, 20])
    ax.plot(x, [0.005, 0.05, 0.005, 0.00005], color=C["blue"], label="learning rate")
    ax.set_title("1cycle")
    ax2 = ax.twinx()
    ax2.plot(x, [0.95, 0.85, 0.95, 0.95], color=C["red"], ls="--", label="momentum")
    ax2.set_ylim(0.8, 1.0)
    ax2.set_ylabel("momentum", color=C["red"])
    ax2.tick_params(axis="y", colors=C["red"])
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    for a in axes.flat:
        a.set_xlabel("epoch")
        a.set_ylabel("learning rate")
    ax.set_ylabel("learning rate (solid)", color=C["blue"])
    ax2.set_ylabel("momentum (dashed)", color=C["red"])
    fig.tight_layout()
    save(fig, "lr_schedules")


# ---------------------------------------------------------------- dropout
def dropout_network():
    rng = np.random.default_rng(3)
    sizes = [4, 5, 5, 2]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
    for ax, title, drop in zip(axes, ["Training step: each neuron dropped\nwith probability p (here p = 0.4)",
                                      "After training: nothing is dropped"], [True, False]):
        pos, alive = [], []
        for li, n in enumerate(sizes):
            ys = np.linspace(0, 4, n) if n > 1 else [2]
            ys = np.linspace(0.6, 3.4, n) if n == 2 else ys
            pos.append([(li * 1.6, y) for y in ys])
            if drop and li < len(sizes) - 1:
                a = rng.random(n) > 0.4
                if not a.any():
                    a[0] = True
            else:
                a = np.ones(n, bool)
            alive.append(a)
        for li in range(len(sizes) - 1):
            for i, p in enumerate(pos[li]):
                for k, q in enumerate(pos[li + 1]):
                    on = alive[li][i] and alive[li + 1][k]
                    ax.plot([p[0], q[0]], [p[1], q[1]], color="#9CA3AF" if on else "#E5E7EB",
                            lw=0.9 if on else 0.7, ls="-" if on else ":", zorder=1)
        for li in range(len(sizes)):
            for i, p in enumerate(pos[li]):
                on = alive[li][i]
                ax.scatter(*p, s=330, facecolor=(C["sky"] if on else "white"), edgecolor=(C["blue"] if on else C["red"]),
                           lw=1.6, zorder=2)
                if not on:
                    ax.text(p[0], p[1], "×", ha="center", va="center", color=C["red"], fontsize=13, zorder=3)
        for li, name in enumerate(["inputs", "hidden 1", "hidden 2", "outputs\n(never dropped)"]):
            ax.text(li * 1.6, -0.55, name, ha="center", va="top", fontsize=9)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(-0.6, 5.5)
        ax.set_ylim(-1.3, 4.5)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "dropout_network")


if __name__ == "__main__":
    sigmoid_saturation()
    relu_variants()
    smooth_activations()
    batchnorm_vs_layernorm()
    clip_norm_vs_value()
    transfer_learning()
    momentum_vs_gd()
    adagrad_vs_gd()
    learning_rate_curves()
    lr_schedules()
    dropout_network()
