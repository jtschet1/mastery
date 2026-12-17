"""Figures for the chapter 5 flashcards (decision trees).

Run: .venv/bin/python textbook/hands_on_ml/ch05-decision-trees/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch
from sklearn.datasets import load_iris, make_moons
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

C = COLORS
LIGHT = {"blue": "#D6E9F5", "orange": "#FBEBC2", "green": "#CDEDE3", "gray": "#EEF0F2"}


def box(ax, x, y, text, color, w=2.6, h=1.25, fs=9.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=LIGHT[color], ec=C[color] if color != "gray" else C["gray"], lw=1.5))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, label=None, side="left"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=C["ink"], lw=1.3))
    if label:
        dx = -0.25 if side == "left" else 0.25
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + 0.05, label, fontsize=9.5,
                ha="right" if side == "left" else "left", va="center", color=C["ink"])


def blank(ax):
    ax.axis("off")
    ax.grid(False)


# 1. Anatomy of the iris tree (book Figure 5-1, redrawn) -----------------------------------
fig, ax = plt.subplots(figsize=(7.4, 4.6))
blank(ax)
ax.set_xlim(0, 10.4), ax.set_ylim(0, 6.4)
box(ax, 5.0, 5.5, "petal length ≤ 2.45 cm?\nsamples = 150\nvalue = [50, 50, 50]\ngini = 0.667", "gray", w=3.0, h=1.5)
box(ax, 2.6, 3.2, "samples = 50\nvalue = [50, 0, 0]\ngini = 0.0\nclass = setosa", "orange", h=1.5)
box(ax, 7.2, 3.2, "petal width ≤ 1.75 cm?\nsamples = 100\nvalue = [0, 50, 50]\ngini = 0.5", "gray", w=3.0, h=1.5)
box(ax, 5.2, 0.85, "samples = 54\nvalue = [0, 49, 5]\ngini = 0.168\nclass = versicolor", "green", h=1.5)
box(ax, 9.0, 0.85, "samples = 46\nvalue = [0, 1, 45]\ngini = 0.043\nclass = virginica", "blue", h=1.5)
arrow(ax, 4.3, 4.72, 2.9, 3.98, "yes", "left")
arrow(ax, 5.7, 4.72, 6.9, 3.98, "no", "right")
arrow(ax, 6.6, 2.42, 5.5, 1.63, "yes", "left")
arrow(ax, 7.8, 2.42, 8.8, 1.63, "no", "right")
ax.text(0.1, 5.5, "depth 0\nroot node", fontsize=10, color=C["gray"], va="center")
ax.text(0.1, 3.2, "depth 1", fontsize=10, color=C["gray"], va="center")
ax.text(0.1, 0.85, "depth 2", fontsize=10, color=C["gray"], va="center")
ax.text(2.6, 2.3, "leaf node (pure)", fontsize=9.5, color=C["orange"], ha="center", va="top")
ax.text(9.0, 3.2, "split\nnode", fontsize=9.5, color=C["gray"], ha="left", va="center")
ax.set_title("A depth-2 decision tree trained on the iris petals")
save(fig, "tree_anatomy")

# 2. The same tree's decision boundaries ---------------------------------------------------
iris = load_iris(as_frame=True)
X_iris = iris.data[["petal length (cm)", "petal width (cm)"]].values
y_iris = iris.target.values
fig, ax = plt.subplots(figsize=(6.8, 3.9))
names = ["setosa", "versicolor", "virginica"]
cols = [C["orange"], C["green"], C["blue"]]
marks = ["o", "s", "^"]
ax.fill_betweenx([0, 3], 0, 2.45, color=LIGHT["orange"], zorder=0)
ax.fill_between([2.45, 7.5], 0, 1.75, color=LIGHT["green"], zorder=0)
ax.fill_between([2.45, 7.5], 1.75, 3, color=LIGHT["blue"], zorder=0)
for k in range(3):
    ax.scatter(*X_iris[y_iris == k].T, s=16, color=cols[k], marker=marks[k], label=names[k], zorder=3)
ax.plot([2.45, 2.45], [0, 3], color=C["ink"], lw=2.5)
ax.plot([2.45, 7.5], [1.75, 1.75], color=C["ink"], lw=2, ls="--")
ax.text(2.35, 2.75, "depth 0:\npetal length = 2.45", ha="right", va="top", fontsize=9.5)
ax.text(2.6, 1.82, "depth 1:\npetal width = 1.75", ha="left", va="bottom", fontsize=9.5)
ax.plot(5, 1.5, marker="*", ms=15, color=C["red"], zorder=5)
ax.plot(6, 1.5, marker="*", ms=15, color=C["red"], zorder=5)
ax.annotate("both stars get the same\nprobabilities: [0, 0.907, 0.093]", xy=(5.5, 1.42), xytext=(4.6, 0.25),
            fontsize=9.5, ha="left", arrowprops=dict(arrowstyle="-", color=C["red"], lw=1))
ax.set_xlim(0, 7.5), ax.set_ylim(0, 3)
ax.set_xlabel("petal length (cm)"), ax.set_ylabel("petal width (cm)")
ax.grid(False)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
ax.set_title("Each split adds an axis-aligned boundary; each leaf is a rectangle")
save(fig, "tree_decision_boundaries")

# 3. Gini impurity and entropy for a two-class node -----------------------------------------
p = np.linspace(0.0005, 0.9995, 400)
gini = 1 - p**2 - (1 - p)**2
ent = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
fig, ax = plt.subplots()
ax.plot(p, gini, color=C["blue"], label="Gini impurity  1 − p² − (1 − p)²")
ax.plot(p, ent, color=C["orange"], label="entropy  −p log₂ p − (1 − p) log₂(1 − p)")
ax.plot([0.5, 0.5], [0.5, 1.0], "o", color=C["ink"], ms=5)
ax.text(0.5, 0.41, "max 0.5", ha="center", fontsize=10)
ax.text(0.5, 1.04, "max 1.0", ha="center", fontsize=10)
ax.text(0.5, 0.1, "pure node (p = 0 or p = 1):\nboth measures are 0", ha="center", va="center", fontsize=10)
ax.set_xlabel("p = fraction of the node's instances in class 1")
ax.set_ylabel("impurity")
ax.set_ylim(-0.03, 1.48)
ax.legend(loc="upper center", ncol=1, fontsize=9.5)
ax.set_title("Two impurity measures for a node with two classes")
save(fig, "gini_vs_entropy")

# 4. CART trying every threshold on a 5-instance node (book exercise 2's example) ----------
labels = ["A", "B", "A", "A", "A"]


def g(seq):
    if not seq:
        return 0.0
    fr = np.array([seq.count("A"), seq.count("B")]) / len(seq)
    return 1 - (fr**2).sum()


costs = [len(labels[:i]) / 5 * g(labels[:i]) + len(labels[i:]) / 5 * g(labels[i:]) for i in range(1, 5)]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 4.3), gridspec_kw={"height_ratios": [1, 1.9]})
blank(a1)
a1.set_xlim(0.3, 5.7), a1.set_ylim(-0.75, 1.15)
for i, lab in enumerate(labels):
    a1.scatter(i + 1, 0, s=620, color=LIGHT["blue"] if lab == "A" else LIGHT["orange"],
               edgecolor=C["blue"] if lab == "A" else C["orange"], lw=1.8)
    a1.text(i + 1, 0, lab, ha="center", va="center", fontsize=13)
for i in range(1, 5):
    a1.plot([i + 0.5] * 2, [-0.5, 0.5], color=C["gray"], ls=":" if i != 2 else "-", lw=1.5 if i != 2 else 2.5)
a1.text(3, 0.82, "parent node: 4 A, 1 B, sorted by feature value   (gini = 0.32)", ha="center", fontsize=10.5)
a1.text(3, -0.72, "best split: A B | A A A, with J = 2/5 × 0.5 + 3/5 × 0 = 0.2", ha="center", va="top", fontsize=10.5)
bars = a2.bar([1.5, 2.5, 3.5, 4.5], costs, width=0.5, color=[C["gray"], C["green"], C["gray"], C["gray"]])
for x, c in zip([1.5, 2.5, 3.5, 4.5], costs):
    a2.text(x, c - 0.012, f"{c:.3f}", ha="center", va="top", fontsize=10.5, color="white")
a2.axhline(0.32, color=C["red"], ls="--", lw=1.3)
a2.text(5.68, 0.327, "parent's gini 0.32", color=C["red"], ha="right", va="bottom", fontsize=9.5)
a2.set_xlim(0.3, 5.7), a2.set_ylim(0, 0.39)
a2.set_xticks([1.5, 2.5, 3.5, 4.5])
a2.set_xticklabels(["A | B A A A", "A B | A A A", "A B A | A A", "A B A A | A"])
a2.set_ylabel("cost J of the split")
a2.grid(axis="x", visible=False)
fig.subplots_adjust(hspace=0.3)
save(fig, "cart_split_search")

# 5. Regularization on the moons dataset (book Figure 5-3) ---------------------------------
X_m, y_m = make_moons(n_samples=150, noise=0.2, random_state=42)
X_t, y_t = make_moons(n_samples=1000, noise=0.2, random_state=43)
t1 = DecisionTreeClassifier(random_state=42).fit(X_m, y_m)
t2 = DecisionTreeClassifier(min_samples_leaf=5, random_state=42).fit(X_m, y_m)
cmap = ListedColormap([LIGHT["orange"], LIGHT["blue"]])


def boundary(ax, clf, X, y, lims):
    xx, yy = np.meshgrid(np.linspace(lims[0], lims[1], 400), np.linspace(lims[2], lims[3], 400))
    zz = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], cmap=cmap)
    ax.contour(xx, yy, zz, levels=[0.5], colors=[C["ink"]], linewidths=1)
    ax.scatter(*X[y == 0].T, s=13, color=C["orange"], marker="o")
    ax.scatter(*X[y == 1].T, s=13, color=C["blue"], marker="^")
    ax.grid(False)
    ax.set_xlim(lims[0], lims[1]), ax.set_ylim(lims[2], lims[3])
    ax.set_xlabel("x₁")


lims = (-1.5, 2.4, -1.0, 1.5)
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5), sharey=True)
for ax, clf, title in zip(axes, (t1, t2), ("No restrictions", "min_samples_leaf = 5")):
    boundary(ax, clf, X_m, y_m, lims)
    ax.set_title(f"{title}\ntrain accuracy {clf.score(X_m, y_m):.1%}, test accuracy {clf.score(X_t, y_t):.1%}",
                 fontsize=10.5)
axes[0].set_ylabel("x₂")
fig.tight_layout()
save(fig, "regularization_moons")

# 6. Regression trees: piecewise-constant predictions (book Figure 5-5) --------------------
rng = np.random.default_rng(seed=42)
X_q = rng.random((200, 1)) - 0.5
y_q = X_q[:, 0] ** 2 + 0.025 * rng.standard_normal(200)
xs = np.linspace(-0.5, 0.5, 1000).reshape(-1, 1)
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
for ax, depth in zip(axes, (2, 3)):
    reg = DecisionTreeRegressor(max_depth=depth, random_state=42).fit(X_q, y_q)
    ax.scatter(X_q, y_q, s=8, color=C["sky"])
    ax.plot(xs, reg.predict(xs), color=C["red"], lw=2.2, label="prediction ŷ")
    for th in reg.tree_.threshold[reg.tree_.feature >= 0]:
        ax.axvline(th, color=C["gray"], ls=":", lw=1.1)
    ax.set_title(f"max_depth = {depth}: {reg.get_n_leaves()} leaves, {reg.get_n_leaves()} flat steps", fontsize=10.5)
    ax.set_xlabel("x₁")
    ax.grid(False)
axes[0].set_ylabel("y")
axes[0].legend(loc="upper center")
fig.tight_layout()
save(fig, "regression_tree_steps")

# 7. Regression trees overfit too (book Figure 5-6) ----------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
for ax, kw, title in zip(axes, ({}, {"min_samples_leaf": 10}), ("No restrictions", "min_samples_leaf = 10")):
    reg = DecisionTreeRegressor(random_state=42, **kw).fit(X_q, y_q)
    ax.scatter(X_q, y_q, s=8, color=C["sky"])
    ax.plot(xs, reg.predict(xs), color=C["red"], lw=1.4)
    ax.set_title(f"{title}: {reg.get_n_leaves()} leaves", fontsize=10.5)
    ax.set_xlabel("x₁")
    ax.grid(False)
axes[0].set_ylabel("y")
fig.tight_layout()
save(fig, "regression_tree_overfit")

# 8. Sensitivity to axis orientation (book Figure 5-7) -------------------------------------
rng = np.random.default_rng(6)
X_sq = rng.random((100, 2)) - 0.5
y_sq = (X_sq[:, 0] > 0).astype(int)
ang = np.pi / 4
R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
X_rot = X_sq @ R
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True)
for ax, X, title in zip(axes, (X_sq, X_rot), ("Boundary parallel to an axis", "Same data rotated by 45°")):
    clf = DecisionTreeClassifier(random_state=42).fit(X, y_sq)
    boundary(ax, clf, X, y_sq, (-0.75, 0.75, -0.75, 0.75))
    ax.set_title(f"{title}\n{clf.get_n_leaves()} leaves", fontsize=10.5)
    ax.set_aspect("equal")
axes[0].set_ylabel("x₂")
fig.tight_layout()
save(fig, "axis_orientation")

# 9. High variance: two trees from two halves of the same dataset --------------------------
X_big, y_big = make_moons(n_samples=300, noise=0.25, random_state=42)
idx = np.random.default_rng(1).permutation(300)
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5), sharey=True)
for ax, part, title in zip(axes, (idx[:150], idx[150:]), ("Tree trained on half A", "Tree trained on half B")):
    clf = DecisionTreeClassifier(random_state=42).fit(X_big[part], y_big[part])
    boundary(ax, clf, X_big[part], y_big[part], (-1.8, 2.8, -1.3, 1.8))
    ax.set_title(title, fontsize=10.5)
axes[0].set_ylabel("x₂")
fig.suptitle("Same distribution, different samples: very different trees", fontsize=11.5, y=1.0)
fig.tight_layout()
save(fig, "high_variance")

# 10. Depth grows with log2 of the number of leaves ----------------------------------------
fig, ax = plt.subplots(figsize=(6.6, 3.6))
blank(ax)
ax.set_xlim(-2.6, 16.5), ax.set_ylim(-0.9, 4.6)
for d in range(5):
    n = 2 ** d
    xs_ = [(i + 0.5) * 16 / n for i in range(n)]
    for i, x in enumerate(xs_):
        if d < 4:
            for cx in ((2 * i + 0.5) * 16 / (2 * n), (2 * i + 1.5) * 16 / (2 * n)):
                ax.plot([x, cx], [4 - d, 3 - d], color=C["gray"], lw=1)
        ax.scatter(x, 4 - d, s=70 if d < 4 else 55, color=C["blue"] if d < 4 else C["green"], zorder=3)
    ax.text(-2.5, 4 - d, f"depth {d}", fontsize=9.5, va="center", ha="left", color=C["gray"])
ax.text(7, -0.75, "16 leaves = 2⁴, so depth = log₂(16) = 4.  One million leaves ≈ 2²⁰, so depth ≈ 20.",
        ha="center", fontsize=10.5)
ax.set_title("A balanced binary tree: each level doubles the number of nodes")
save(fig, "balanced_tree_depth")
