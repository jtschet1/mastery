"""Figures for the Appendix A (Autodiff) flashcards. Written by Claude, not the author.

Run: .venv/bin/python textbook/hands_on_ml/appA-autodiff/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.patches import FancyBboxPatch

INK, BLUE, RED, GRAY = COLORS["ink"], COLORS["blue"], COLORS["red"], COLORS["gray"]

# The graph of f(x, y) = x²y + y + 2, with the book's node names (Figure A-3).
POS = {"n1": (1.2, 0.6), "n2": (4.6, 0.6), "n3": (8.0, 0.6),
       "n4": (1.2, 2.4), "n6": (6.3, 2.4), "n5": (2.8, 4.2), "n7": (4.4, 6.0)}
OPS = {"n1": "x", "n2": "y", "n3": "2", "n4": "n1 × n1", "n5": "n4 × n2", "n6": "n2 + n3", "n7": "n5 + n6"}
EDGES = [("n1", "n4"), ("n2", "n5"), ("n4", "n5"), ("n2", "n6"), ("n3", "n6"), ("n5", "n7"), ("n6", "n7")]
W, H = 2.15, 0.95


def graph(title, values, grads=None, reverse=False, note=None):
    """Draw the graph; values go inside each box, grads (red) beside it."""
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    ax.set_xlim(-0.6, 10.4), ax.set_ylim(-1.3, 7.1)
    ax.axis("off")
    for a, b in EDGES:
        (xa, ya), (xb, yb) = POS[a], POS[b]
        start, end = (xa, ya + H / 2), (xb, yb - H / 2)
        if reverse:
            start, end = end, start
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="-|>", color=RED if reverse else GRAY, lw=1.6,
                                    shrinkA=2, shrinkB=2, mutation_scale=15))
    for n, (x, y) in POS.items():
        leaf = n in ("n1", "n2", "n3")
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.02,rounding_size=0.14",
                                    fc="#E8F1FA" if leaf else "white", ec=BLUE, lw=1.6))
        ax.text(x, y + 0.2, f"{n}:  {OPS[n]}", ha="center", va="center", fontsize=11, color=INK)
        ax.text(x, y - 0.22, values[n], ha="center", va="center", fontsize=11.5, color=BLUE, fontweight="bold")
        if grads and leaf:
            ax.text(x, y - H / 2 - 0.42, grads[n], ha="center", va="center", fontsize=10.5, color=RED, linespacing=1.3)
        elif grads:
            ax.text(x + W / 2 + 0.12, y, grads[n], ha="left", va="center", fontsize=10.5, color=RED,
                    bbox=dict(fc="white", ec="none", pad=1.5))
    ax.text(POS["n7"][0], 6.85, "output f", ha="center", fontsize=11, color=GRAY)
    ax.text(4.4, -1.15 if grads else -0.3, "inputs (leaf nodes)", ha="center", fontsize=11, color=GRAY)
    if note:
        ax.text(7.0, 5.1, note, ha="left", va="center", fontsize=10.5, color=INK, linespacing=1.5)
    ax.set_title(title)
    return fig


VALUES = {"n1": "= 3", "n2": "= 4", "n3": "= 2", "n4": "= 9", "n5": "= 36", "n6": "= 6", "n7": "= 42"}

# 1. A computation graph, evaluated by a forward pass.
save(graph("Computation graph of f(x, y) = x²y + y + 2, evaluated at x = 3, y = 4", VALUES,
           note="Each node is one simple\noperation. Arrows show which\nvalues feed which operation.\nValues are computed bottom-up\n(the forward pass)."),
     "computation_graph")

# 2. Forward-mode autodiff with dual numbers: one pass gives f and ∂f/∂x.
DUAL = {"n1": "= 3 + 1ε", "n2": "= 4 + 0ε", "n3": "= 2 + 0ε", "n4": "= 9 + 6ε", "n5": "= 36 + 24ε",
        "n6": "= 6 + 0ε", "n7": "= 42 + 24ε"}
save(graph("Forward mode with dual numbers: evaluate f(3 + ε, 4)", DUAL,
           note="Result 42 + 24ε:\n  f(3, 4) = 42\n  ∂f/∂x(3, 4) = 24\nFor ∂f/∂y, run again\nwith y = 4 + ε."),
     "dual_numbers_forward")

# 3. Reverse-mode autodiff: the reverse pass, gradients flowing from the output down.
GRADS = {"n7": "∂f/∂n7 = 1", "n5": "∂f/∂n5 = 1 × 1 = 1", "n6": "∂f/∂n6 = 1 × 1 = 1",
         "n4": "∂f/∂n4 = 1 × n2 = 4", "n3": "∂f/∂n3 = 1 × 1\n= 1",
         "n2": "∂f/∂y = 1 × n4 + 1 × 1\n= 10", "n1": "∂f/∂x = 4 × (n1 + n1)\n= 24"}
fig = graph("Reverse pass: ∂f/∂node = ∂f/∂parent × ∂parent/∂node", VALUES, GRADS, reverse=True)
fig.axes[0].text(7.0, 5.0, "Blue: values kept from the forward pass\nRed: gradients, computed top-down",
                 ha="left", va="center", fontsize=10.5, color=INK, linespacing=1.5)
save(fig, "reverse_mode_graph")

# 4. Cost of a full gradient as the number of inputs grows.
n = np.logspace(0, 6, 200)
fig, ax = plt.subplots()
ax.loglog(n, n + 1, color=COLORS["orange"], label="Finite differences: n + 1 evaluations (approximate)")
ax.loglog(n, n, color=BLUE, ls="--", label="Forward mode: n passes (exact)")
ax.loglog(n, np.full_like(n, 2), color=COLORS["green"], label="Reverse mode: 2 passes (exact)")
ax.set_xlabel("Number of inputs n (parameters)")
ax.set_ylabel("Passes through the graph")
ax.set_title("Passes needed for the full gradient of one output (a loss)")
ax.set_ylim(0.6, 3e7)
ax.legend(loc="upper left")
save(fig, "passes_vs_inputs")

# 5. Finite differences: the secant slope approximates the tangent slope.
h = lambda x: 4 * x**2 + 6          # f(x, 4) = 4x² + 6, so the true slope at x = 3 is 24
x = np.linspace(2.2, 4.6, 200)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
a1.plot(x, h(x), color=INK, label="f(x, 4) = 4x² + 6")
a1.plot(x, h(3) + 24 * (x - 3), color=COLORS["green"], label="tangent at x = 3: slope 24")
for eps, color in ((1.2, COLORS["orange"]), (0.5, RED)):
    slope = (h(3 + eps) - h(3)) / eps
    a1.plot(x, h(3) + slope * (x - 3), color=color, ls="--", lw=1.5, label=f"secant, ε = {eps}: slope {slope:.1f}")
    a1.plot([3 + eps], [h(3 + eps)], "o", color=color, ms=6)
a1.plot([3], [h(3)], "o", color=INK, ms=6)
a1.set_xlabel("x"), a1.set_ylabel("f(x, 4)")
a1.set_title("Shrinking ε turns the secant into the tangent")
a1.legend(loc="upper left", fontsize=9)

eps = np.logspace(-15, -1, 141)
f = lambda x, y: x**2 * y + y + 2
err = np.abs((f(3 + eps, 4.0) - f(3.0, 4.0)) / eps - 24)
a2.loglog(eps, np.maximum(err, 1e-13), color=BLUE)
a2.axvline(1e-5, color=GRAY, ls=":", lw=1.3)
a2.text(2e-5, 1.5e-7, "book's ε = 10⁻⁵\nerror ≈ 4 × 10⁻⁵", fontsize=9.5, color=GRAY, va="center")
a2.text(2e-15, 1e-7, "ε too small:\nrounding error\ndominates", fontsize=9.5, color=INK, va="center")
a2.text(3e-9, 2e-1, "ε too large: the secant\nmisses the curvature", fontsize=9.5, color=INK, va="center")
a2.set_xlabel("ε"), a2.set_ylabel("|estimate − 24|")
a2.set_title("Error of the estimate of ∂f/∂x(3, 4)")
fig.tight_layout()
save(fig, "finite_difference")
