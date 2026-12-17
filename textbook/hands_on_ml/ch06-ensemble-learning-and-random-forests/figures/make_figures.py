"""Figures for the chapter 6 flashcards (ensemble learning and random forests).

Run: .venv/bin/python textbook/hands_on_ml/ch06-ensemble-learning-and-random-forests/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch
from scipy.stats import binom
from sklearn.datasets import make_moons
from sklearn.ensemble import BaggingClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

C = COLORS
LIGHT = {"blue": "#D6E9F5", "orange": "#FBEBC2", "green": "#CDEDE3", "gray": "#EEF0F2", "red": "#F8D9C8",
         "purple": "#F3DCE8"}


def box(ax, x, y, text, color, w=2.4, h=0.9, fs=10):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=LIGHT[color], ec=C[color], lw=1.5))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.3)


def arrow(ax, x0, y0, x1, y1, color=None, lw=1.3):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color or C["ink"], lw=lw))


def blank(ax):
    ax.axis("off")
    ax.grid(False)


# 1. Law of large numbers + majority-vote probability ---------------------------------------
rng = np.random.default_rng(42)
tosses = (rng.random((10000, 10)) < 0.51).astype(int)
ratio = tosses.cumsum(axis=0) / np.arange(1, 10001).reshape(-1, 1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 3.5))
a1.plot(np.arange(1, 10001), ratio, lw=0.9)
a1.axhline(0.51, color=C["ink"], ls="--", lw=1.5, label="51% (true probability)", zorder=5)
a1.axhline(0.50, color=C["ink"], lw=1.2, label="50%", zorder=5)
a1.legend(loc="lower right", fontsize=9.5)
a1.set_xscale("log")
a1.set_xlim(10, 10000), a1.set_ylim(0.42, 0.58)
a1.set_xlabel("number of coin tosses"), a1.set_ylabel("ratio of heads so far")
a1.set_title("10 series of tosses of a 51% coin", fontsize=11)
ns = np.unique(np.logspace(0, 4.001, 200).astype(int) | 1)  # odd numbers: no ties
pm = [1 - binom.cdf(n // 2, n, 0.51) for n in ns]
a2.plot(ns, pm, color=C["blue"])
for n, (tx, ty) in ((1001, (25, 0.76)), (10001, (180, 0.93))):
    v = 1 - binom.cdf(n // 2, n, 0.51)
    a2.plot(n, v, "o", color=C["red"])
    a2.text(tx, ty, f"{n - 1:,} voters:\nabout {v:.0%}", fontsize=10, ha="left")
a2.set_xscale("log")
a2.set_ylim(0.48, 1.02)
a2.set_xlabel("number of independent voters, each 51% accurate")
a2.set_ylabel("P(majority is right)")
a2.set_title("Majority vote of independent voters", fontsize=11)
fig.tight_layout()
save(fig, "law_of_large_numbers")

# 2. Hard versus soft voting on one instance ------------------------------------------------
probs = np.array([[0.95, 0.05], [0.45, 0.55], [0.45, 0.55]])
fig, ax = plt.subplots(figsize=(7.2, 3.6))
x = np.arange(4)
vals0 = list(probs[:, 0]) + [probs[:, 0].mean()]
vals1 = list(probs[:, 1]) + [probs[:, 1].mean()]
b0 = ax.bar(x - 0.19, vals0, 0.36, color=C["orange"], label="P(class 0)")
b1 = ax.bar(x + 0.19, vals1, 0.36, color=C["blue"], label="P(class 1)")
for xi, v0, v1 in zip(x, vals0, vals1):
    ax.text(xi - 0.19, v0 + 0.02, f"{v0:.2f}", ha="center", fontsize=10)
    ax.text(xi + 0.19, v1 + 0.02, f"{v1:.2f}", ha="center", fontsize=10)
ax.axvline(2.5, color=C["gray"], ls=":", lw=1.5)
ax.set_xticks(x)
ax.set_xticklabels(["classifier A\nvotes 0", "classifier B\nvotes 1", "classifier C\nvotes 1", "average of\nA, B, C"])
ax.set_ylim(0, 1.3)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_ylabel("estimated probability")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.36, 1.0))
ax.text(1.0, 0.78, "hard voting: 2 votes to 1\n→ class 1", ha="center", fontsize=10.5, color=C["blue"])
ax.text(3.0, 0.78, "soft voting:\n0.62 > 0.38\n→ class 0", ha="center", fontsize=10.5, color="#9A6A00")
save(fig, "hard_vs_soft_voting")

# 3. Bagging versus pasting: how the training subsets are drawn -----------------------------
fig, ax = plt.subplots(figsize=(7.6, 4.0))
blank(ax)
ax.set_xlim(0, 11), ax.set_ylim(0, 6.2)
palette = [C["blue"], C["orange"], C["green"], C["red"], C["purple"], C["sky"], C["yellow"], C["gray"]]


def row(ax, x0, y, ids, size=0.52):
    for j, i in enumerate(ids):
        ax.add_patch(FancyBboxPatch((x0 + j * size, y - size / 2), size * 0.86, size * 0.86,
                                    boxstyle="round,pad=0.01,rounding_size=0.06", fc=palette[i], ec="white", lw=1))
        ax.text(x0 + j * size + size * 0.43, y - size / 2 + size * 0.43, str(i + 1), ha="center", va="center",
                fontsize=10, color="white" if i not in (6,) else C["ink"], fontweight="bold")


ax.text(5.5, 5.95, "training set (8 instances)", ha="center", fontsize=11)
row(ax, 5.5 - 4 * 0.52, 5.3, range(8))
ax.text(2.75, 4.2, "Bagging: draw WITH replacement", ha="center", fontsize=11, color=C["blue"])
ax.text(8.25, 4.2, "Pasting: draw WITHOUT replacement", ha="center", fontsize=11, color=C["green"])
bag = [[0, 0, 2, 4, 4, 7], [1, 2, 2, 3, 5, 6], [0, 3, 5, 5, 5, 7]]
paste = [[0, 2, 3, 4, 6, 7], [1, 2, 3, 5, 6, 7], [0, 1, 3, 4, 5, 7]]
for r, (b, p_) in enumerate(zip(bag, paste)):
    y = 3.45 - r * 0.85
    ax.text(0.15, y, f"predictor {r + 1}", fontsize=10, va="center")
    row(ax, 1.75, y, b)
    row(ax, 6.9, y, p_)
arrow(ax, 4.2, 4.85, 3.0, 4.5)
arrow(ax, 6.8, 4.85, 8.0, 4.5)
ax.text(2.75, 0.4, "duplicates within one sample;\nsome instances left out (out-of-bag)", ha="center", fontsize=10)
ax.text(8.25, 0.4, "no duplicates within one sample;\ninstances still repeat across predictors", ha="center",
        fontsize=10)
ax.plot([5.5, 5.5], [0.0, 4.4], color=C["gray"], ls=":", lw=1.2)
save(fig, "bagging_vs_pasting")

# 4. Single tree versus bagging ensemble on moons (book Figure 6-5) -------------------------
X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
bag_clf = BaggingClassifier(DecisionTreeClassifier(), n_estimators=500, max_samples=100, n_jobs=-1,
                            random_state=42).fit(X_train, y_train)
cmap = ListedColormap([LIGHT["orange"], LIGHT["blue"]])
lims = (-1.6, 2.6, -1.1, 1.6)
fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.6), sharey=True)
for ax, clf, title in zip(axes, (tree, bag_clf), ("One decision tree", "Bagging: 500 trees, 100 instances each")):
    xx, yy = np.meshgrid(np.linspace(lims[0], lims[1], 300), np.linspace(lims[2], lims[3], 300))
    zz = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], cmap=cmap)
    ax.contour(xx, yy, zz, levels=[0.5], colors=[C["ink"]], linewidths=1)
    ax.scatter(*X_train[y_train == 0].T, s=9, color=C["orange"], marker="o")
    ax.scatter(*X_train[y_train == 1].T, s=9, color=C["blue"], marker="^")
    ax.set_xlim(lims[0], lims[1]), ax.set_ylim(lims[2], lims[3])
    ax.grid(False)
    ax.set_xlabel("x₁")
    ax.set_title(f"{title}\ntest accuracy {clf.score(X_test, y_test):.1%}", fontsize=10.5)
axes[0].set_ylabel("x₂")
fig.tight_layout()
save(fig, "tree_vs_bagging")

# 5. Out-of-bag fraction ---------------------------------------------------------------------
m = np.unique(np.logspace(0, 3, 200).astype(int))
fig, ax = plt.subplots()
ax.plot(m, (1 - 1 / m) ** m, color=C["blue"], label="(1 − 1/m)ᵐ = chance an instance is never drawn")
ax.axhline(np.exp(-1), color=C["red"], ls="--", lw=1.3)
ax.text(1000, np.exp(-1) + 0.012, "1/e ≈ 0.37 (out-of-bag)", ha="right", color=C["red"], fontsize=10)
ax.text(1000, 0.15, "so about 63% of the distinct\ninstances are sampled", ha="right", fontsize=10)
ax.set_xscale("log")
ax.set_ylim(0, 0.5)
ax.set_xlabel("m = training set size = number of draws with replacement")
ax.set_ylabel("fraction never sampled")
ax.legend(loc="upper left")
save(fig, "oob_fraction")

# 6. AdaBoost: predictor weight as a function of its weighted error rate ---------------------
r = np.linspace(0.01, 0.99, 400)
fig, ax = plt.subplots()
ax.plot(r, np.log((1 - r) / r), color=C["blue"], label="η = 1")
ax.plot(r, 0.5 * np.log((1 - r) / r), color=C["orange"], label="η = 0.5")
ax.axhline(0, color=C["ink"], lw=1)
ax.plot(0.5, 0, "o", color=C["ink"])
ax.annotate("random guessing (r = 0.5):\nweight 0", xy=(0.5, 0), xytext=(0.53, 1.6), fontsize=10,
            arrowprops=dict(arrowstyle="-|>", color=C["ink"], lw=1))
ax.text(0.03, -3.2, "accurate predictor:\nlarge positive weight", fontsize=10, ha="left", color=C["gray"])
ax.annotate("", xy=(0.02, 3.6), xytext=(0.1, -2.2), arrowprops=dict(arrowstyle="-|>", color=C["gray"], lw=1))
ax.text(0.9, -3.0, "worse than random:\nnegative weight", fontsize=10, ha="right", va="top", color=C["gray"])
ax.set_xlabel("weighted error rate rⱼ of the predictor")
ax.set_ylabel("predictor weight αⱼ")
ax.set_title("αⱼ = η × log((1 − rⱼ) / rⱼ)")
ax.legend(loc="upper right")
save(fig, "adaboost_predictor_weight")

# 7. AdaBoost loop as a block diagram ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.8, 3.6))
blank(ax)
ax.set_xlim(0, 14.2), ax.set_ylim(0, 5.2)
for k, xk in enumerate((2, 7, 12)):
    box(ax, xk, 4.2, f"instance weights\nround {k + 1}", "orange", w=3.0)
    box(ax, xk, 2.4, f"train predictor {k + 1}\non weighted data", "blue", w=3.0)
    box(ax, xk, 0.7, f"error rate r{'₁₂₃'[k]}, then\npredictor weight α{'₁₂₃'[k]}", "green", w=3.0)
    arrow(ax, xk, 3.72, xk, 2.9)
    arrow(ax, xk, 1.92, xk, 1.2)
    if k < 2:
        arrow(ax, xk + 1.6, 2.6, xk + 3.4, 3.95, color=C["red"], lw=1.6)
        ax.text(xk + 2.5, 2.35, "boost the\nweights of\nmisclassified\ninstances", ha="center", va="top", fontsize=9, color=C["red"])
ax.text(2, 4.95, "all equal: 1/m", ha="center", fontsize=9.5, color=C["gray"])
save(fig, "adaboost_loop")

# 8. Gradient boosting: each tree fits the previous residuals (book Figure 6-9) --------------
m_ = 100
rng = np.random.default_rng(seed=42)
Xg = rng.random((m_, 1)) - 0.5
yg = 3 * Xg[:, 0] ** 2 + 0.05 * rng.standard_normal(m_)
t1 = DecisionTreeRegressor(max_depth=2, random_state=42).fit(Xg, yg)
y2 = yg - t1.predict(Xg)
t2 = DecisionTreeRegressor(max_depth=2, random_state=43).fit(Xg, y2)
y3 = y2 - t2.predict(Xg)
t3 = DecisionTreeRegressor(max_depth=2, random_state=44).fit(Xg, y3)
xs = np.linspace(-0.5, 0.5, 500).reshape(-1, 1)
fig, axes = plt.subplots(3, 2, figsize=(7.8, 6.6), sharex=True)
rows = [(yg, [t1], "tree 1 fits y", "ensemble = h₁"),
        (y2, [t1, t2], "tree 2 fits residuals y − h₁", "ensemble = h₁ + h₂"),
        (y3, [t1, t2, t3], "tree 3 fits residuals y − h₁ − h₂", "ensemble = h₁ + h₂ + h₃")]
for (al, ar), (target, trees, tl, tr) in zip(axes, rows):
    al.scatter(Xg, target, s=7, color=C["sky"] if target is yg else C["purple"])
    al.plot(xs, trees[-1].predict(xs), color=C["green"], lw=2)
    al.set_title(tl, fontsize=10.5)
    al.set_ylabel("y" if target is yg else "residual")
    ar.scatter(Xg, yg, s=7, color=C["sky"])
    ar.plot(xs, sum(t.predict(xs) for t in trees), color=C["red"], lw=2)
    ar.set_title(tr, fontsize=10.5)
    ar.set_ylabel("y")
    al.grid(False), ar.grid(False)
axes[2, 0].set_xlabel("x₁"), axes[2, 1].set_xlabel("x₁")
fig.tight_layout()
save(fig, "gradient_boosting_residuals")

# 9. Gradient boosting: validation error versus number of trees, two learning rates ----------
rng = np.random.default_rng(7)
Xb = rng.random((300, 1)) - 0.5
yb = 3 * Xb[:, 0] ** 2 + 0.05 * rng.standard_normal(300)
Xb_tr, Xb_val, yb_tr, yb_val = train_test_split(Xb, yb, test_size=0.5, random_state=42)
fig, ax = plt.subplots(figsize=(6.8, 3.8))
for lr, col in ((1.0, C["orange"]), (0.05, C["blue"])):
    g = GradientBoostingRegressor(max_depth=2, n_estimators=300, learning_rate=lr, random_state=42).fit(Xb_tr, yb_tr)
    tr_err = [np.mean((p - yb_tr) ** 2) for p in g.staged_predict(Xb_tr)]
    val_err = [np.mean((p - yb_val) ** 2) for p in g.staged_predict(Xb_val)]
    n = np.arange(1, 301)
    ax.plot(n, val_err, color=col, label=f"learning rate {lr}: validation")
    ax.plot(n, tr_err, color=col, ls=":", lw=1.6, label=f"learning rate {lr}: training")
    best = int(np.argmin(val_err))
    ax.plot(best + 1, val_err[best], "o", color=col, ms=7, mec=C["ink"])
ax.set_xscale("log")
ax.set_ylim(0, 0.012)
ax.set_xlabel("number of trees in the ensemble")
ax.set_ylabel("MSE (mean squared error)")
ax.set_title("Circles mark the lowest validation error: where early stopping aims", fontsize=10.5)
ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
save(fig, "gbrt_trees_and_learning_rate")

# 10. Stacking: predictions flow through a blender; how the blender's training set is built --
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
blank(a1), blank(a2)
a1.set_xlim(0, 9), a1.set_ylim(0, 7)
box(a1, 4.5, 0.6, "new instance", "gray", w=3.0, h=0.8)
for xk, name, pred, col in ((1.5, "predictor 1", "3.1", "blue"), (4.5, "predictor 2", "2.7", "blue"), (7.5, "predictor 3", "2.9", "blue")):
    box(a1, xk, 2.6, name, col, w=2.5, h=0.8)
    arrow(a1, 4.5, 1.05, xk, 2.15)
    arrow(a1, xk, 3.05, 4.5 + (xk - 4.5) * 0.25, 4.25)
    a1.text(xk + (0.25 if xk >= 4.5 else -0.25), 3.55, pred, ha="left" if xk >= 4.5 else "right", fontsize=10.5, color=C["blue"])
box(a1, 4.5, 4.7, "blender\n(meta learner)", "green", w=3.2, h=0.95)
arrow(a1, 4.5, 5.22, 4.5, 6.0)
a1.text(4.5, 6.4, "final prediction 3.0", ha="center", fontsize=11)
a1.set_title("Predicting", fontsize=11)
a2.set_xlim(0, 11), a2.set_ylim(0, 7)
box(a2, 2.0, 5.9, "training set\n(features, targets)", "gray", w=3.4, h=1.0)
box(a2, 2.0, 3.5, "cross_val_predict()\non each base predictor", "blue", w=3.6, h=1.0)
arrow(a2, 2.0, 5.35, 2.0, 4.05)
box(a2, 7.7, 3.5, "blending training set:\none column of out-of-sample\npredictions per predictor\n+ the original targets", "orange", w=5.2, h=1.9)
arrow(a2, 3.85, 3.5, 5.05, 3.5)
arrow(a2, 3.75, 5.9, 7.7, 4.5)
a2.text(6.6, 5.6, "targets copied", fontsize=9.5, color=C["gray"])
box(a2, 7.7, 0.9, "train the blender", "green", w=3.6, h=0.85)
arrow(a2, 7.7, 2.5, 7.7, 1.37)
arrow(a2, 5.85, 0.9, 3.85, 0.9)
box(a2, 2.0, 0.9, "finally: retrain base\npredictors on full set", "blue", w=3.6, h=1.0)
a2.set_title("Training the blender", fontsize=11)
fig.tight_layout()
save(fig, "stacking")

# 11. Random forest feature importances on iris (numbers from the book) ----------------------
names = ["sepal width", "sepal length", "petal width", "petal length"]
vals = [0.02, 0.11, 0.42, 0.44]
fig, ax = plt.subplots(figsize=(6.2, 2.9))
ax.barh(names, vals, color=[C["gray"], C["gray"], C["blue"], C["blue"]], height=0.6)
for i, v in enumerate(vals):
    ax.text(v + 0.008, i, f"{v:.2f}", va="center", fontsize=10.5)
ax.set_xlim(0, 0.52)
ax.set_xlabel("feature importance (the four sum to 1)")
ax.grid(axis="y", visible=False)
ax.set_title("Iris: a random forest's feature importances", fontsize=11)
save(fig, "feature_importance_iris")
