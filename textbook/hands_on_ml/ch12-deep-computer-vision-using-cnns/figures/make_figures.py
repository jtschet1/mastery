"""Figures for the Chapter 12 flashcards (Deep Computer Vision Using CNNs).

Run with the repo's .venv:
    .venv/bin/python textbook/hands_on_ml/ch12-deep-computer-vision-using-cnns/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch

C = COLORS
LIGHT = "#F3F4F6"


def grid(ax, x0, y0, values, cell=1.0, fc="white", highlight=None, hl_color=None, fs=10, tc=None):
    """Draw a matrix of numbers with its top-left corner at (x0, y0)."""
    rows, cols = values.shape
    for i in range(rows):
        for j in range(cols):
            hot = highlight is not None and highlight(i, j)
            ax.add_patch(Rectangle((x0 + j * cell, y0 - (i + 1) * cell), cell, cell,
                                   facecolor=(hl_color or C["sky"]) if hot else fc, edgecolor="#9CA3AF", lw=1))
            v = values[i, j]
            if v is not None:
                ax.text(x0 + (j + 0.5) * cell, y0 - (i + 0.5) * cell, str(v), ha="center", va="center",
                        fontsize=fs, color=tc or C["ink"])


def arrow(ax, p, q, color=None, lw=1.6, style="-|>", ms=13, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color or C["gray"], lw=lw, ls=ls))


def box(ax, x, y, w, h, text, fc=LIGHT, ec=None, fs=10, tc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=fc, edgecolor=ec or C["gray"], lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc or C["ink"])


def clean(ax):
    ax.set_aspect("equal")
    ax.axis("off")


# ---------------------------------------------------------------- convolution
def convolution_window():
    img = np.array([[0, 0, 1, 0, 0],
                    [0, 0, 1, 0, 0],
                    [0, 0, 1, 1, 1],
                    [0, 0, 1, 0, 0],
                    [0, 0, 1, 0, 0]], dtype=object)
    ker = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=object)
    out = np.empty((3, 3), dtype=object)
    for i in range(3):
        for j in range(3):
            out[i, j] = int(sum(img[i + u, j + v] * ker[u, v] for u in range(3) for v in range(3)))
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    grid(ax, 0, 5, img, highlight=lambda i, j: i < 3 and 1 <= j < 4)
    ax.add_patch(Rectangle((1, 2), 3, 3, fill=False, edgecolor=C["blue"], lw=2.5))
    ax.text(2.5, 5.25, "input (5 × 5)", ha="center", fontsize=11)
    ax.text(2.5, -0.35, "blue square: receptive field\nof the highlighted output", ha="center", va="top", fontsize=9.5,
            color=C["blue"])
    ax.text(5.75, 2.5, "∗", ha="center", va="center", fontsize=20)
    grid(ax, 6.5, 4, ker, fc="#FDF1D6")
    ax.text(8, 4.25, "filter (3 × 3)", ha="center", fontsize=11)
    ax.text(8, 0.65, "vertical-line\ndetector", ha="center", va="top", fontsize=9.5, color=C["gray"])
    ax.text(10.25, 2.5, "=", ha="center", va="center", fontsize=20)
    grid(ax, 11, 4, out, highlight=lambda i, j: i == 0 and j == 1, hl_color=C["sky"])
    ax.add_patch(Rectangle((12, 3), 1, 1, fill=False, edgecolor=C["blue"], lw=2.5))
    ax.text(12.5, 4.25, "feature map (3 × 3)", ha="center", fontsize=11)
    ax.text(12.5, 0.65, "3 = 1×1 + 1×1 + 1×1\n(everything else × 0)", ha="center", va="top", fontsize=9.5, color=C["blue"])
    ax.set_xlim(-0.2, 14.6)
    ax.set_ylim(-1.3, 5.7)
    clean(ax)
    save(fig, "convolution_window")


# ---------------------------------------------------------------- padding and stride
def padding_stride():
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.4))
    n, k = 9, 3
    cases = [("No padding (\"valid\"), stride 1: output = 9 − 3 + 1 = 7", 0, 1),
             ("Zero padding of 1 on each side (\"same\"), stride 1: output = 9", 1, 1),
             ("Zero padding of 1, stride 2: output = ⌊(9 + 2 − 3) / 2⌋ + 1 = 5", 1, 2)]
    for ax, (title, p, s) in zip(axes, cases):
        for j in range(-p, n + p):
            pad = j < 0 or j >= n
            ax.add_patch(Rectangle((j, 0), 1, 1, facecolor="white" if not pad else "#FDE2D2",
                                   edgecolor="#9CA3AF", lw=1, ls="--" if pad else "-"))
            ax.text(j + 0.5, 0.5, "0" if pad else "x", ha="center", va="center", fontsize=9,
                    color=C["red"] if pad else C["gray"])
        n_out = (n + 2 * p - k) // s + 1
        for o in range(n_out):
            left = -p + o * s
            cx = left + k / 2
            hot = o == 1
            ax.add_patch(Rectangle((cx - 0.4, 2.0), 0.8, 0.8, facecolor=C["sky"] if hot else LIGHT,
                                   edgecolor=C["blue"] if hot else "#9CA3AF", lw=1.6 if hot else 1))
            if hot:
                ax.add_patch(Rectangle((left, 0), k, 1, fill=False, edgecolor=C["blue"], lw=2.5))
                for d in (0.5, 1.5, 2.5):
                    ax.plot([left + d, cx], [1, 2.0], color=C["blue"], lw=1)
        ax.text(-1.6, 0.5, "input", ha="right", va="center", fontsize=9.5)
        ax.text(-1.6, 2.4, "output", ha="right", va="center", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.set_xlim(-3.6, n + 1.6)
        ax.set_ylim(-0.2, 3.0)
        clean(ax)
    fig.tight_layout()
    save(fig, "padding_stride")


# ---------------------------------------------------------------- max pooling
def max_pooling():
    x = np.array([[1, 5, 2, 0], [3, 2, 1, 4], [7, 0, 3, 3], [2, 6, 1, 8]], dtype=object)
    out = np.array([[5, 4], [7, 8]], dtype=object)
    cols = {(0, 0): "#CFE8F7", (0, 1): "#FBE3B5", (1, 0): "#CDEBDD", (1, 1): "#F3D3E3"}
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    for i in range(4):
        for j in range(4):
            ax.add_patch(Rectangle((j, 3 - i), 1, 1, facecolor=cols[(i // 2, j // 2)], edgecolor="#9CA3AF", lw=1))
            is_max = x[i, j] == out[i // 2, j // 2]
            ax.text(j + 0.5, 3.5 - i, str(x[i, j]), ha="center", va="center", fontsize=12,
                    fontweight="bold" if is_max else "normal", color=C["ink"] if is_max else C["gray"])
    ax.text(2, 4.25, "input feature map (4 × 4)", ha="center", fontsize=11)
    arrow(ax, (4.4, 2), (6.1, 2))
    ax.text(5.25, 2.3, "max of each\n2 × 2 window", ha="center", va="bottom", fontsize=9.5)
    ax.text(5.25, 1.7, "stride 2", ha="center", va="top", fontsize=9.5, color=C["gray"])
    for i in range(2):
        for j in range(2):
            ax.add_patch(Rectangle((6.5 + j, 2 - i), 1, 1, facecolor=cols[(i, j)], edgecolor="#9CA3AF", lw=1))
            ax.text(7 + j, 2.5 - i, str(out[i, j]), ha="center", va="center", fontsize=12, fontweight="bold")
    ax.text(7.5, 3.25, "output (2 × 2)", ha="center", fontsize=11)
    ax.text(7.5, 0.75, "75% of the values\nare dropped", ha="center", va="top", fontsize=9.5, color=C["gray"])
    ax.set_xlim(-0.2, 9.4)
    ax.set_ylim(-0.3, 4.7)
    clean(ax)
    save(fig, "max_pooling")


# ---------------------------------------------------------------- typical CNN
def cnn_architecture():
    fig, ax = plt.subplots(figsize=(7.8, 3.4))
    blocks = [("Input\nimage", 2.6, 0.35, LIGHT), ("Conv\n+ReLU", 2.6, 0.5, C["sky"]), ("Pool", 1.9, 0.5, "#FBE3B5"),
              ("Conv\n+ReLU", 1.9, 0.75, C["sky"]), ("Conv\n+ReLU", 1.9, 0.75, C["sky"]), ("Pool", 1.3, 0.75, "#FBE3B5"),
              ("Conv\n+ReLU", 1.3, 1.0, C["sky"]), ("Pool", 0.8, 1.0, "#FBE3B5")]
    x = 0.3
    for name, h, w, col in blocks:
        ax.add_patch(Rectangle((x, 1.6 - h / 2), w, h, facecolor=col, edgecolor=C["gray"], lw=1.2))
        ax.text(x + w / 2, 1.6 - h / 2 - 0.12, name, ha="center", va="top", fontsize=8.5)
        x += w + 0.5
    conv_end = x
    for name, h in [("Dense\n+ReLU", 1.6), ("Dense\n+ReLU", 1.2), ("Output\n(softmax)", 0.7)]:
        ax.add_patch(Rectangle((x, 1.6 - h / 2), 0.3, h, facecolor="#CDEBDD", edgecolor=C["gray"], lw=1.2))
        ax.text(x + 0.15, 1.6 - h / 2 - 0.12, name, ha="center", va="top", fontsize=8.5)
        x += 1.35
    ax.annotate("", xy=(conv_end - 0.6, 3.45), xytext=(0.3, 3.45), arrowprops=dict(arrowstyle="->", color=C["gray"]))
    ax.text(0.3, 3.55, "feature maps get smaller (box height) but more numerous (box width)",
            va="bottom", fontsize=9.5, color=C["gray"])
    ax.text(conv_end + 1.25, 2.6, "fully connected\nlayers on top", ha="center", va="bottom", fontsize=9.5, color=C["gray"])
    ax.set_xlim(0, x)
    ax.set_ylim(-0.5, 4.0)
    clean(ax)
    save(fig, "cnn_architecture")

# ---------------------------------------------------------------- stacked 3x3 receptive field
def receptive_field_stack():
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    def row(y, n, x0, hot, label):
        for j in range(n):
            ax.add_patch(Rectangle((x0 + j, y), 1, 0.8, facecolor=C["sky"] if j in hot else "white",
                                   edgecolor="#9CA3AF", lw=1))
        ax.text(x0 - 0.3, y + 0.4, label, ha="right", va="center", fontsize=10)
    row(0, 9, 0, range(2, 7), "input")
    row(2, 7, 1, range(2, 5), "after 1st 3 × 3 layer")
    row(4, 5, 2, [2], "after 2nd 3 × 3 layer")
    for j in (3, 4, 5):
        for d in (-1, 0, 1):
            ax.plot([j + 0.5 + d, j + 0.5], [0.8, 2], color=C["blue"], lw=0.9)
        ax.plot([j + 0.5, 4.5], [2.8, 4], color=C["blue"], lw=1.2)
    ax.annotate("", xy=(2, -0.35), xytext=(7, -0.35), arrowprops=dict(arrowstyle="<->", color=C["blue"]))
    ax.text(4.5, -0.5, "this one neuron depends on 5 input pixels (5 × 5 in 2D)", ha="center", va="top",
            color=C["blue"], fontsize=10)
    ax.set_xlim(-4.6, 9.3)
    ax.set_ylim(-1.2, 5.0)
    ax.axis("off")
    save(fig, "receptive_field_stack")


# ---------------------------------------------------------------- inception module
def inception_module():
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    w = 2.0
    xs = [0.1, 2.5, 4.9, 7.3]
    box(ax, 3.4, 0.1, 3.2, 0.55, "Input (previous layer)")
    lower = [None, "1 × 1 conv\n(bottleneck)", "1 × 1 conv\n(bottleneck)", "3 × 3 max pool"]
    upper = ["1 × 1 conv", "3 × 3 conv", "5 × 5 conv", "1 × 1 conv"]
    upper_col = [C["sky"], C["sky"], C["sky"], "#FBE3B5"]
    for x, lo, up, col in zip(xs, lower, upper, upper_col):
        cx = x + w / 2
        if lo:
            box(ax, x, 1.3, w, 0.7, lo, fc="#CDEBDD" if "pool" in lo else "#FBE3B5", fs=9.5)
            arrow(ax, (5.0, 0.67), (cx, 1.28))
            arrow(ax, (cx, 2.02), (cx, 2.58))
        else:
            ax.plot([3.38, cx, cx], [0.375, 0.375, 2.4], color=C["gray"], lw=1.6)
            arrow(ax, (cx, 2.3), (cx, 2.58))
        box(ax, x, 2.6, w, 0.6, up, fc=col, fs=9.5)
        arrow(ax, (cx, 3.22), (5.0, 3.83))
    box(ax, 2.6, 3.85, 4.8, 0.55, "Depth concatenation (stack all the feature maps)")
    ax.text(0.1, 4.75, "Every layer uses stride 1 and \"same\" padding, so all outputs have the same height and width.",
            fontsize=9, color=C["gray"], va="center")
    ax.set_xlim(0, 9.5)
    ax.set_ylim(0, 4.95)
    ax.axis("off")
    save(fig, "inception_module")

# ---------------------------------------------------------------- residual unit
def residual_unit():
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    box(ax, 2.6, 0.1, 1.8, 0.5, "input x")
    box(ax, 1.7, 1.1, 3.6, 0.55, "3 × 3 conv + batch norm + ReLU", fc=C["sky"], fs=9.5)
    box(ax, 1.7, 2.0, 3.6, 0.55, "3 × 3 conv + batch norm", fc=C["sky"], fs=9.5)
    ax.add_patch(plt.Circle((3.5, 3.05), 0.22, facecolor="white", edgecolor=C["ink"], lw=1.4))
    ax.text(3.5, 3.05, "+", ha="center", va="center", fontsize=14)
    box(ax, 2.8, 3.6, 1.4, 0.45, "ReLU", fc="#FBE3B5")
    arrow(ax, (3.5, 0.62), (3.5, 1.08))
    arrow(ax, (3.5, 1.67), (3.5, 1.98))
    arrow(ax, (3.5, 2.57), (3.5, 2.81))
    arrow(ax, (3.5, 3.28), (3.5, 3.58))
    ax.plot([3.5, 6.0, 6.0], [0.85, 0.85, 3.05], color=C["red"], lw=2)
    arrow(ax, (6.0, 3.05), (3.74, 3.05), color=C["red"], lw=2)
    ax.text(6.15, 1.95, "skip connection:\nx is carried over\nunchanged", color=C["red"], va="center", fontsize=10)
    ax.plot([1.5, 1.4, 1.4, 1.5], [1.1, 1.1, 2.55, 2.55], color=C["blue"], lw=1.4)
    ax.text(1.25, 1.82, "f(x)", ha="right", va="center", fontsize=12, color=C["blue"])
    ax.text(3.1, 3.05, "f(x) + x", ha="right", va="center", fontsize=11)
    ax.text(4.5, 3.82, "the two layers only need to learn\nthe residual f(x) = h(x) − x", fontsize=9.5, color=C["gray"], va="center")
    ax.set_xlim(0.3, 8.4)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    save(fig, "residual_unit")

# ---------------------------------------------------------------- separable convolution
def separable_conv():
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    def stack(x, y, n, col, label=None):
        for k in range(n):
            ax.add_patch(Rectangle((x + 0.14 * k, y - 0.14 * k), 0.9, 0.9, facecolor=col, edgecolor=C["gray"], lw=1))
        if label:
            ax.text(x + 0.45 + 0.07 * (n - 1), y - 0.14 * (n - 1) - 0.15, label, ha="center", va="top", fontsize=9)
    ax.text(0.1, 5.0, "Regular 3 × 3 convolution", fontsize=11)
    stack(0.3, 3.7, 3, LIGHT, "3 input channels")
    arrow(ax, (1.9, 4.0), (3.7, 4.0))
    ax.text(2.8, 4.1, "each filter is\n3 × 3 × 3", ha="center", va="bottom", fontsize=9)
    stack(4.0, 3.7, 4, C["sky"], "4 output maps")
    ax.text(5.9, 4.0, "weights: 3 × 3 × 3 × 4 = 108\nspatial and cross-channel\npatterns learned jointly", va="center", fontsize=9.5)
    ax.text(0.1, 2.3, "Depthwise separable convolution", fontsize=11)
    stack(0.3, 0.7, 3, LIGHT, "3 input channels")
    arrow(ax, (1.9, 1.0), (3.7, 1.0))
    ax.text(2.8, 1.1, "depthwise: one\n3 × 3 filter\nper channel", ha="center", va="bottom", fontsize=9)
    stack(4.0, 0.7, 3, "#FBE3B5", "3 maps")
    arrow(ax, (5.5, 1.0), (7.3, 1.0))
    ax.text(6.4, 1.1, "pointwise:\n1 × 1 conv\nmixes channels", ha="center", va="bottom", fontsize=9)
    stack(7.6, 0.7, 4, C["sky"], "4 output maps")
    ax.text(9.4, 1.0, "weights:\n3 × 3 × 3 + 3 × 4\n= 39", va="center", fontsize=9.5)
    ax.set_xlim(0, 11.6)
    ax.set_ylim(-0.3, 5.4)
    ax.axis("off")
    save(fig, "separable_conv")

# ---------------------------------------------------------------- IoU and GIoU
def iou_giou():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5))
    ax = axes[0]
    T = (1, 1, 4, 3)
    P = (3, 2, 4, 3)
    ax.add_patch(Rectangle(T[:2], T[2], T[3], facecolor=C["sky"], alpha=0.45, edgecolor=C["blue"], lw=2))
    ax.add_patch(Rectangle(P[:2], P[2], P[3], facecolor=C["orange"], alpha=0.35, edgecolor=C["orange"], lw=2))
    ax.add_patch(Rectangle((3, 2), 2, 2, facecolor=C["green"], alpha=0.75, edgecolor=C["ink"], lw=1.2))
    ax.text(1.2, 1.2, "target T", color=C["blue"], fontsize=10)
    ax.text(6.8, 4.65, "prediction P", color="#8A5A00", fontsize=10, ha="right")
    ax.text(4, 3, "P ∩ T", ha="center", va="center", fontsize=10, color="white")
    ax.set_title("IoU = overlap / union = 4 / 20 = 0.2", fontsize=10.5)
    ax.set_xlim(0.3, 7.7)
    ax.set_ylim(0.3, 5.7)
    clean(ax)
    ax = axes[1]
    ax.add_patch(Rectangle((1, 1), 2, 2, facecolor=C["sky"], alpha=0.45, edgecolor=C["blue"], lw=2))
    ax.add_patch(Rectangle((5, 3), 2, 2, facecolor=C["orange"], alpha=0.35, edgecolor=C["orange"], lw=2))
    ax.add_patch(Rectangle((1, 1), 6, 4, fill=False, edgecolor=C["red"], lw=1.6, ls="--"))
    ax.text(2, 2, "T", ha="center", va="center", color=C["blue"], fontsize=11)
    ax.text(6, 4, "P", ha="center", va="center", color="#8A5A00", fontsize=11)
    ax.text(4, 3, "S: smallest box\nholding both", ha="center", va="center", color=C["red"], fontsize=9.5)
    ax.set_title("No overlap: IoU = 0, but\nGIoU = 0 − (24 − 8) / 24 ≈ −0.67", fontsize=10.5)
    ax.set_xlim(0.3, 7.7)
    ax.set_ylim(0.3, 5.7)
    clean(ax)
    fig.tight_layout()
    save(fig, "iou_giou")


# ---------------------------------------------------------------- NMS
def non_max_suppression():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5))
    # (x, y, w, h), score, kept, label position, label alignment
    boxes = [((0.7, 1.3, 2.4, 2.4), 0.92, True, (0.8, 1.38), ("left", "bottom")),
             ((1.2, 1.8, 2.4, 2.4), 0.71, False, (3.6, 4.26), ("right", "bottom")),
             ((0.3, 0.8, 2.4, 2.4), 0.55, False, (0.3, 0.74), ("left", "top")),
             ((5.1, 1.4, 2.2, 2.2), 0.85, True, (5.2, 3.52), ("left", "top")),
             ((5.6, 0.9, 2.2, 2.2), 0.64, False, (7.8, 0.84), ("right", "top")),
             ((3.95, 3.5, 0.9, 0.8), 0.08, False, (4.4, 4.36), ("center", "bottom"))]
    for ax, title, after in zip(axes, ["Raw detections with objectness scores",
                                       "After the score threshold and NMS"], [False, True]):
        for cx, r in [(1.9, 1.1), (6.2, 1.0)]:
            ax.add_patch(plt.Circle((cx, 2.5), r, facecolor="#F3D3E3", edgecolor=C["purple"], lw=1))
        for (x, y, w, h), score, keep, lp, (ha, va) in boxes:
            if after and not keep:
                continue
            ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=C["blue"] if keep else C["gray"],
                                   lw=2.4 if keep else 1.3, ls="-" if keep else "--"))
            ax.text(lp[0], lp[1], f"{score:.2f}", ha=ha, va=va, fontsize=9.5, color=C["blue"] if keep else C["gray"])
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(0, 8.2)
        ax.set_ylim(0.2, 4.9)
        clean(ax)
    fig.tight_layout()
    save(fig, "non_max_suppression")

# ---------------------------------------------------------------- average precision
def average_precision():
    recall = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    precision = np.array([1.0, 0.90, 0.96, 0.93, 0.88, 0.90, 0.80, 0.70, 0.55, 0.40, 0.20])
    interp = np.array([precision[i:].max() for i in range(len(precision))])
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.plot(recall, precision, "o-", color=C["blue"], label="precision/recall curve")
    ax.step(recall, interp, where="pre", color=C["red"], ls="--", lw=1.8,
            label="max precision at recall ≥ r")
    ax.plot(recall, interp, "s", color=C["red"], ms=4.5)
    ax.annotate("90% precision at 10% recall, but 96% at 20%:\ncount 96% for the 10% level too", xy=(0.1, 0.96),
                xytext=(0.25, 0.42), fontsize=9.5, arrowprops=dict(arrowstyle="->", color=C["gray"]))
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.02, 1.02)
    ax.set_title(f"AP = mean of the 11 dashed values = {interp.mean():.2f}", fontsize=11)
    ax.legend(loc="lower left")
    save(fig, "average_precision")


# ---------------------------------------------------------------- transposed convolution
def transposed_conv():
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    a = np.array([[1, 2], [3, 4]], dtype=object)
    grid(ax, 0, 3.5, a, fc=C["sky"], fs=11)
    ax.text(1, 3.75, "input (2 × 2)", ha="center", fontsize=10.5)
    arrow(ax, (2.4, 2.5), (4.6, 2.5))
    ax.text(3.5, 2.65, "stride 2:\ninsert zeros", ha="center", va="bottom", fontsize=9)
    st = np.array([[1, 0, 2], [0, 0, 0], [3, 0, 4]], dtype=object)
    grid(ax, 5, 4, st, highlight=lambda i, j: st[i, j] != 0, fs=11)
    ax.text(6.5, 4.25, "stretched (3 × 3)", ha="center", fontsize=10.5)
    arrow(ax, (8.4, 2.5), (10.6, 2.5))
    ax.text(9.5, 2.65, "regular\nconvolution\n(with padding)", ha="center", va="bottom", fontsize=9)
    out = np.full((4, 4), None, dtype=object)
    grid(ax, 11, 4.5, out, fc="#CDEBDD")
    ax.text(13, 4.75, "output (4 × 4)", ha="center", fontsize=10.5)
    ax.text(13, 0.3, "larger than the input:\nlearned upsampling", ha="center", va="top", fontsize=9.5, color=C["gray"])
    ax.set_xlim(-0.3, 15.3)
    ax.set_ylim(-0.6, 5.2)
    clean(ax)
    save(fig, "transposed_conv")

# ---------------------------------------------------------------- FCN skip connections
def fcn_upsampling():
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    sizes = [("image", 2.4, LIGHT), ("1/8", 1.5, C["sky"]), ("1/16", 1.0, C["sky"]), ("1/32", 0.6, C["sky"])]
    x, centers = 0.2, []
    for name, s, col in sizes:
        ax.add_patch(Rectangle((x, 2.6 - s / 2), s * 0.55, s, facecolor=col, edgecolor=C["gray"], lw=1.2))
        ax.text(x + s * 0.275, 2.6 + s / 2 + 0.08, name, ha="center", va="bottom", fontsize=9.5)
        centers.append((x + s * 0.275, 2.6 - s / 2))
        x += s * 0.55 + 0.6
    cnn_end = x - 0.6
    ax.text(cnn_end / 2 + 0.3, 4.75, "CNN: resolution shrinks\n(overall stride 32)", ha="center", va="center", fontsize=10)
    ups = [("×2", 1.0), ("×2", 1.5), ("×8", 2.4)]
    x = cnn_end + 1.3
    up_start = x
    ups_x = []
    for name, s in ups:
        ax.add_patch(Rectangle((x, 2.6 - s / 2), s * 0.55, s, facecolor="#CDEBDD", edgecolor=C["gray"], lw=1.2))
        ax.text(x + s * 0.275, 2.6 + s / 2 + 0.08, "up " + name, ha="center", va="bottom", fontsize=9.5)
        ups_x.append(x + s * 0.275)
        x += s * 0.55 + 0.9
    ax.text((up_start + x - 0.9) / 2, 4.75, "transposed convolutions:\nresolution restored (up = upsample)", ha="center", va="center", fontsize=10)
    arrow(ax, (cnn_end + 0.1, 2.6), (up_start - 0.08, 2.6))
    for (cx, cy), ux, depth, s in [(centers[2], ups_x[0], 0.9, 1.0), (centers[1], ups_x[1], 0.5, 1.5)]:
        ax.plot([cx, cx, ux], [cy, depth, depth], color=C["red"], lw=1.8)
        arrow(ax, (ux, depth), (ux, 2.6 - s / 2 - 0.02), color=C["red"], lw=1.8)
    ax.text((x - 0.9) / 2, 0.25, "skip connections: add a lower layer's higher-resolution output", ha="center",
            color=C["red"], fontsize=9.5, va="top")
    ax.set_xlim(0, x - 0.7)
    ax.set_ylim(-0.3, 5.2)
    ax.axis("off")
    save(fig, "fcn_upsampling")

# ---------------------------------------------------------------- SE block
def se_block():
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    box(ax, 0.1, 1.0, 2.2, 0.9, "feature maps\n(256 channels)", fc=C["sky"], fs=8.8)
    box(ax, 2.9, 2.5, 2.0, 0.9, "global\naverage pool", fc="#CDEBDD", fs=8.8)
    box(ax, 5.4, 2.5, 2.2, 0.9, "dense + ReLU\n(squeeze to 16)", fc="#FBE3B5", fs=8.8)
    box(ax, 8.1, 2.5, 2.6, 0.9, "dense + sigmoid\n(256 scores in 0-1)", fc="#FBE3B5", fs=8.8)
    ax.add_patch(plt.Circle((9.4, 1.45), 0.24, facecolor="white", edgecolor=C["ink"], lw=1.4))
    ax.text(9.4, 1.45, "×", ha="center", va="center", fontsize=13)
    box(ax, 10.4, 1.0, 2.2, 0.9, "recalibrated\nfeature maps", fc=C["sky"], fs=8.8)
    ax.plot([1.2, 1.2, 2.7], [1.92, 2.95, 2.95], color=C["gray"], lw=1.6)
    arrow(ax, (2.6, 2.95), (2.88, 2.95))
    arrow(ax, (4.92, 2.95), (5.38, 2.95))
    arrow(ax, (7.62, 2.95), (8.08, 2.95))
    arrow(ax, (9.4, 2.48), (9.4, 1.71))
    arrow(ax, (2.32, 1.45), (9.14, 1.45))
    arrow(ax, (9.66, 1.45), (10.38, 1.45))
    ax.text(5.7, 1.3, "each feature map is multiplied by its score", ha="center", va="top", fontsize=9.5, color=C["gray"])
    ax.text(6.35, 3.85, "SE block: looks only along the depth (channel) dimension", ha="center", fontsize=10)
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0.6, 4.2)
    ax.axis("off")
    save(fig, "se_block")

if __name__ == "__main__":
    convolution_window()
    padding_stride()
    max_pooling()
    cnn_architecture()
    receptive_field_stack()
    inception_module()
    residual_unit()
    separable_conv()
    iou_giou()
    non_max_suppression()
    average_precision()
    transposed_conv()
    fcn_upsampling()
    se_block()
