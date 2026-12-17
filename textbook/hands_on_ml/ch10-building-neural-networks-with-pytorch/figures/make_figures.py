"""Figures for the chapter 10 flashcards (written by Claude, not from the book).

Run with the repo's .venv:
    .venv/bin/python textbook/hands_on_ml/ch10-building-neural-networks-with-pytorch/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

C = COLORS


def blank(figsize, xlim, ylim):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, label, color, fontsize=10, fill="white", ls="-"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=fill, edgecolor=color, linewidth=2, linestyle=ls, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=fontsize, zorder=4)


def arrow(ax, p, q, color=None, rad=0.0, ls="-", lw=1.8, scale=13):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=scale, connectionstyle=f"arc3,rad={rad}",
                                 color=color or C["gray"], linewidth=lw, linestyle=ls, zorder=2,
                                 shrinkA=0, shrinkB=0))


# 1. Computation graph: forward values, backward gradients ----------------------
fig, ax = blank((7.8, 4.2), (-0.3, 12.6), (-1.9, 4.9))
box(ax, 1.4, 3.6, 2.8, 0.9, "w = 1.0\nleaf, requires_grad", C["blue"], 9.5)
box(ax, 1.4, 2.2, 2.8, 0.9, "x = 2.0\nconstant (data)", C["gray"], 9.5)
box(ax, 1.4, 0.6, 2.8, 0.9, "b = 0.5\nleaf, requires_grad", C["blue"], 9.5)
box(ax, 5.0, 2.9, 2.0, 0.9, "multiply\nw × x = 2.0", C["orange"], 9.5)
box(ax, 7.7, 1.9, 1.5, 0.9, "add\nz = 2.5", C["orange"], 9.5)
box(ax, 10.5, 1.9, 2.0, 0.9, "(z − 1.5)²\nloss = 1.0", C["orange"], 9.5)
for p_, q_ in [((2.8, 3.6), (4.0, 3.1)), ((2.8, 2.2), (4.0, 2.7)), ((6.0, 2.8), (6.95, 2.1)),
               ((2.8, 0.6), (6.95, 1.7)), ((8.45, 2.05), (9.5, 2.05))]:
    arrow(ax, p_, q_, color=C["green"])
arrow(ax, (9.5, 1.6), (8.45, 1.6), color=C["red"], ls="--")
arrow(ax, (7.1, 1.4), (2.8, 0.25), color=C["red"], ls="--")
arrow(ax, (7.3, 2.4), (6.0, 3.25), color=C["red"], ls="--")
arrow(ax, (4.0, 3.45), (2.8, 3.95), color=C["red"], ls="--")
ax.text(8.97, 1.05, "d loss/dz = 2", color=C["red"], fontsize=9.5, ha="center")
ax.text(6.95, 3.1, "× 1", color=C["red"], fontsize=9.5, ha="center")
ax.text(3.45, 4.0, "× x", color=C["red"], fontsize=9.5, ha="center")
ax.text(5.1, 0.35, "× 1", color=C["red"], fontsize=9.5, ha="center")
ax.text(1.4, 4.4, "w.grad = 2 × 1 × 2 = 4", color=C["red"], fontsize=10, ha="center")
ax.text(1.4, -0.3, "b.grad = 2 × 1 = 2", color=C["red"], fontsize=10, ha="center")
ax.text(11.0, 3.35, "loss.backward()\nstarts here", color=C["red"], fontsize=9.5, ha="center")
arrow(ax, (10.95, 3.0), (10.65, 2.45), color=C["red"], ls="--", lw=1.3, scale=10)
ax.plot([0.2, 1.0], [-1.0, -1.0], color=C["green"], lw=2)
ax.text(1.15, -1.0, "forward pass: computes the values; the graph is recorded as it runs", va="center", fontsize=9.5,
        color=C["green"])
ax.plot([0.2, 1.0], [-1.6, -1.6], color=C["red"], lw=2, ls="--")
ax.text(1.15, -1.6, "backward pass: multiplies local derivatives back to each leaf (chain rule)", va="center",
        fontsize=9.5, color=C["red"])
save(fig, "computation_graph")

# 2. The training loop as a cycle -----------------------------------------------
fig, ax = blank((7.8, 4.3), (-0.1, 12.9), (-0.6, 6.4))
steps = [
    (2.1, 5.2, "1. next mini-batch from\nthe data loader, moved\nto the model's device", C["gray"]),
    (6.4, 5.2, "2. forward pass\npredictions =\nmodel(inputs)", C["green"]),
    (10.7, 5.2, "3. loss\ncriterion(predictions,\ntargets)", C["orange"]),
    (10.7, 1.6, "4. backward pass\nloss.backward() fills\nevery parameter's .grad", C["red"]),
    (6.4, 1.6, "5. optimizer step\nparameters move\nagainst their gradients", C["purple"]),
    (2.1, 1.6, "6. zero the gradients\nso the next batch\nstarts from scratch", C["blue"]),
]
for x, y, lab, col in steps:
    box(ax, x, y, 3.8, 1.6, lab, col, 9.5)
arrow(ax, (4.0, 5.2), (4.5, 5.2)); arrow(ax, (8.3, 5.2), (8.8, 5.2))
arrow(ax, (10.7, 4.4), (10.7, 2.4))
arrow(ax, (8.8, 1.6), (8.3, 1.6)); arrow(ax, (4.5, 1.6), (4.0, 1.6))
arrow(ax, (2.1, 2.4), (2.1, 4.4))
ax.text(6.4, 3.4, "repeat for every mini-batch;\none pass over the data = one epoch", ha="center", va="center",
        fontsize=10, color=C["ink"])
ax.text(6.4, -0.2, "Call model.train() once before the loop.", ha="center", va="center", fontsize=9.5, color=C["gray"])
save(fig, "training_loop")

# 3. Forgetting to zero the gradients ---------------------------------------------
lr, n = 0.1, 60
x_ok, x_bad, g_acc = [5.0], [5.0], 0.0
for _ in range(n):
    x_ok.append(x_ok[-1] - lr * 2 * x_ok[-1])      # fresh gradient 2x each time
    g_acc += 2 * x_bad[-1]                          # .grad keeps the sum of all past gradients
    x_bad.append(x_bad[-1] - lr * g_acc)
fig, ax = plt.subplots(figsize=(6.6, 3.6))
ax.plot(x_bad, color=C["red"], label="gradients never zeroed: each step uses the sum of all past gradients")
ax.plot(x_ok, color=C["green"], label="gradients zeroed after every step")
ax.axhline(0, color=C["gray"], lw=1.2, ls=":", label="the minimum, x = 0")
ax.set_xlabel("training iteration (minimizing f(x) = x² with learning rate 0.1)")
ax.set_ylabel("x")
ax.set_ylim(-6.5, 9.5)
ax.legend(loc="upper right", fontsize=8.5)
save(fig, "gradient_accumulation")

# 4. Dataset -> DataLoader -> mini-batches ------------------------------------------
fig, ax = blank((7.6, 3.6), (-0.3, 12.6), (-0.9, 5.3))
def cells(ax, x0, y, idx, color, w=0.72):
    for k, i in enumerate(idx):
        ax.add_patch(Rectangle((x0 + k * w, y - 0.33), w * 0.92, 0.66, facecolor="white", edgecolor=color, lw=1.6))
        ax.text(x0 + k * w + w * 0.46, y, str(i), ha="center", va="center", fontsize=10)
order = [7, 2, 9, 0, 5, 3, 8, 1, 6, 4]
ax.text(-0.2, 4.9, "Dataset: knows its length and returns sample i (inputs and target) on request",
        fontsize=10, color=C["gray"], va="center")
cells(ax, 0.0, 4.1, range(10), C["gray"])
ax.text(7.5, 4.1, "10 samples, indices 0 to 9", fontsize=9.5, va="center")
arrow(ax, (3.6, 3.65), (3.6, 3.05))
ax.text(3.85, 3.35, "DataLoader with shuffle=True: a new random order every epoch", fontsize=10, va="center",
        color=C["blue"])
cells(ax, 0.0, 2.55, order, C["blue"])
arrow(ax, (3.6, 2.1), (3.6, 1.5))
ax.text(3.85, 1.8, "cut into mini-batches of batch_size = 4", fontsize=10, va="center", color=C["green"])
cells(ax, 0.0, 0.95, order[:4], C["green"])
cells(ax, 3.6, 0.95, order[4:8], C["green"])
cells(ax, 7.2, 0.95, order[8:], C["green"])
for x, lab in [(1.44, "batch 1"), (5.04, "batch 2"), (7.92, "batch 3 (smaller)")]:
    ax.text(x, 0.2, lab, ha="center", fontsize=9.5, color=C["green"])
ax.text(6.0, -0.6, "Each batch is delivered as stacked tensors: inputs of shape [4, n_features], targets of shape [4, 1].",
        ha="center", fontsize=9.3)
save(fig, "dataloader_batches")

# 5. Wide & Deep ----------------------------------------------------------------------
fig, ax = blank((7.8, 3.4), (-0.3, 12.9), (-0.7, 4.6))
box(ax, 0.9, 2.0, 1.8, 1.0, "inputs X\n8 features", C["gray"], 8.8)
box(ax, 3.7, 3.3, 2.2, 1.0, "Linear 8 → 50\n+ ReLU", C["blue"], 8.8)
box(ax, 6.5, 3.3, 2.2, 1.0, "Linear 50 → 40\n+ ReLU", C["blue"], 8.8)
box(ax, 9.0, 2.0, 1.9, 1.0, "concatenate\n8 + 40 = 48", C["orange"], 8.8)
box(ax, 11.6, 2.0, 2.2, 1.0, "output layer\nLinear 48 → 1", C["green"], 8.8)
arrow(ax, (1.8, 2.4), (2.6, 3.1), color=C["blue"])
arrow(ax, (4.8, 3.3), (5.4, 3.3), color=C["blue"])
arrow(ax, (7.6, 3.1), (8.3, 2.5), color=C["blue"])
arrow(ax, (1.8, 1.8), (8.05, 1.8), color=C["red"])
arrow(ax, (9.95, 2.0), (10.5, 2.0))
ax.text(5.1, 4.2, "deep path: learns complex patterns", ha="center", color=C["blue"], fontsize=10)
ax.text(4.9, 1.2, "wide (short) path: the raw inputs skip the stack, for simple rules", ha="center",
        color=C["red"], fontsize=10)
ax.text(6.3, 0.1, "Not a single chain of layers, so it needs a custom module whose forward() does the wiring.",
        ha="center", fontsize=9.5)
save(fig, "wide_and_deep")

# 6. Auxiliary output -------------------------------------------------------------------
fig, ax = blank((7.8, 3.5), (-0.3, 12.9), (-1.0, 4.6))
box(ax, 1.0, 3.4, 1.9, 0.9, "deep inputs", C["gray"], 9.5)
box(ax, 1.0, 1.4, 1.9, 0.9, "wide inputs", C["gray"], 9.5)
box(ax, 3.8, 3.4, 2.0, 0.9, "deep stack\n(40 outputs)", C["blue"], 9.5)
box(ax, 6.3, 1.4, 1.9, 0.9, "concatenate", C["orange"], 9.5)
box(ax, 9.0, 1.4, 2.5, 0.9, "main output", C["green"], 9.5)
box(ax, 9.0, 3.4, 2.5, 0.9, "auxiliary output\nLinear 40 → 1", C["purple"], 9.5, ls="--")
arrow(ax, (1.95, 3.4), (2.8, 3.4))
arrow(ax, (4.8, 3.4), (7.75, 3.4), color=C["purple"])
arrow(ax, (4.5, 2.95), (5.8, 1.85), color=C["blue"])
arrow(ax, (1.95, 1.4), (5.35, 1.4))
arrow(ax, (7.25, 1.4), (7.75, 1.4))
arrow(ax, (10.25, 1.4), (10.8, 1.4)); arrow(ax, (10.25, 3.4), (10.8, 3.4), color=C["purple"])
ax.text(10.9, 1.4, "main loss", va="center", fontsize=10, color=C["green"])
ax.text(10.9, 3.4, "auxiliary\nloss", va="center", fontsize=10, color=C["purple"])
ax.text(6.3, 0.0, "loss minimized = 0.8 × main loss + 0.2 × auxiliary loss", ha="center", fontsize=10.5)
ax.text(6.3, -0.65, "The auxiliary output is ignored when evaluating or predicting.", ha="center", fontsize=9.5,
        color=C["gray"])
save(fig, "auxiliary_output")

# 7. Logits vs probabilities ---------------------------------------------------------------
logits = np.array([1.2, -0.8, 3.1, 0.3, 2.2])
probs = np.exp(logits) / np.exp(logits).sum()
names = [f"class {i}" for i in range(5)]
cols = [C["blue"] if i == logits.argmax() else C["sky"] for i in range(5)]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
axes[0].bar(names, logits, color=cols)
axes[0].axhline(0, color=C["gray"], lw=1)
axes[0].set_title("Logits: what the model outputs")
axes[0].set_ylabel("raw score (any real number)")
axes[0].set_ylim(-1.5, 3.9)
for i, v in enumerate(logits):
    axes[0].text(i, v + (0.12 if v > 0 else -0.42), f"{v:.1f}", ha="center", fontsize=9)
axes[1].bar(names, probs, color=cols)
axes[1].set_title("After softmax: probabilities")
axes[1].set_ylabel("probability (they sum to 1)")
axes[1].set_ylim(0, 0.82)
for i, v in enumerate(probs):
    axes[1].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
for ax in axes:
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", labelsize=8.5)
fig.tight_layout()
save(fig, "logits_vs_probabilities")

# 8. Shapes through Linear(100, 200) ----------------------------------------------------------
fig, ax = blank((7.8, 3.4), (-0.3, 12.9), (-0.9, 4.0))
box(ax, 1.4, 2.2, 2.9, 1.4, "input\nshape [32, 100]\n(batch, features)", C["gray"], 9.5)
box(ax, 6.3, 2.2, 4.0, 2.4, "Linear(100, 200)\n200 neurons\nweight: shape [200, 100]\n(one row per neuron)\nbias: shape [200]",
    C["blue"], 9.5)
box(ax, 11.2, 2.2, 2.9, 1.4, "output\nshape [32, 200]\n(batch, neurons)", C["green"], 9.5)
arrow(ax, (2.9, 2.2), (4.25, 2.2)); arrow(ax, (8.35, 2.2), (9.7, 2.2))
ax.text(6.3, 0.35, "output = input @ weight.T + bias", ha="center", fontsize=10.5, family="DejaVu Sans Mono")
ax.text(6.3, -0.45, "Only the last dimension changes (100 → 200); all leading dimensions pass through.",
        ha="center", fontsize=9.5)
save(fig, "linear_shapes")

# 9. Sampling a learning rate: uniform vs log-uniform --------------------------------------------
rng = np.random.default_rng(42)
lo, hi, n = 1e-5, 1e-1, 4000
uni = rng.uniform(lo, hi, n)
logu = 10 ** rng.uniform(np.log10(lo), np.log10(hi), n)
bins = np.logspace(-5, -1, 21)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
for ax, vals, title, col in [(axes[0], uni, "Uniform sampling", C["orange"]),
                             (axes[1], logu, "Log-uniform sampling (log=True)", C["blue"])]:
    ax.hist(vals, bins=bins, color=col)
    ax.set_xscale("log")
    ax.set_xlabel("sampled learning rate")
    ax.set_title(title)
axes[0].set_ylabel("number of samples (of 4,000)")
axes[0].text(0.04, 0.95, f"{(uni >= 1e-2).mean():.0%} of samples fall\nbetween 0.01 and 0.1;\ntiny values are\nalmost never tried",
             fontsize=9, va="top", transform=axes[0].transAxes)
axes[1].text(0.04, 0.95, "every scale (each power of 10)\nis tried equally often", fontsize=9, va="top",
             transform=axes[1].transAxes)
fig.tight_layout()
save(fig, "log_uniform_sampling")
