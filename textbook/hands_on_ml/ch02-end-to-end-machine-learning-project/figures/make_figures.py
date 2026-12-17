"""Figures for the chapter 2 flashcards. Run with the repo's .venv:
.venv/bin/python textbook/hands_on_ml/ch02-end-to-end-machine-learning-project/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle
from sklearn.model_selection import train_test_split

C = COLORS
rng = np.random.default_rng(42)
housing = pd.read_csv(Path(__file__).resolve().parents[1] / "datasets" / "housing" / "housing.csv")


def box(ax, x, y, w, h, text, color, fontsize=10, textcolor="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=textcolor, fontsize=fontsize)


def arrow(ax, xy_from, xy_to, color=None):
    ax.annotate("", xy=xy_to, xytext=xy_from, arrowprops=dict(arrowstyle="-|>", color=color or C["ink"], lw=1.6))


def blank(ax, xlim, ylim):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")


# 1. RMSE vs MAE on five errors -----------------------------------------------------
errors = np.array([1, 1, 1, 1, 10.0])
mae, rmse = np.abs(errors).mean(), np.sqrt((errors ** 2).mean())
fig, ax = plt.subplots(figsize=(6.6, 3.6))
ax.bar(range(1, 6), errors, color=[C["blue"]] * 4 + [C["red"]], width=0.6)
ax.axhline(mae, color=C["green"], ls="--"); ax.axhline(rmse, color=C["orange"], ls="--")
ax.text(0.45, mae + 0.2, f"MAE = {mae:.1f}", color=C["green"], fontsize=11, va="bottom")
ax.text(0.45, rmse + 0.2, f"RMSE ≈ {rmse:.2f}", color=C["orange"], fontsize=11, va="bottom")
ax.annotate("one outlier", (5, 10), (3.55, 9.3), fontsize=10, arrowprops=dict(arrowstyle="->", color=C["ink"]))
ax.set_xlabel("instance"); ax.set_ylabel("absolute error |ŷ − y|")
ax.set_xlim(0.4, 5.6); ax.set_ylim(0, 11); ax.grid(axis="x", visible=False); ax.set_axisbelow(True)
save(fig, "rmse_vs_mae")

# 2. Euclidean vs Manhattan distance ---------------------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 4.0))
ax.plot([0, 4], [0, 3], color=C["orange"], lw=2.5, label="ℓ₂ (Euclidean): √(4² + 3²) = 5")
ax.plot([0, 4, 4], [0, 0, 3], color=C["blue"], lw=2.5, label="ℓ₁ (Manhattan): |4| + |3| = 7")
ax.plot([0, 4], [0, 0], color=C["green"], lw=7, alpha=0.4, label="ℓ∞ (largest component): 4", solid_capstyle="butt")
ax.scatter([0, 4], [0, 3], color=C["ink"], zorder=5, s=45)
ax.text(-0.1, -0.15, "origin", ha="right", va="top", fontsize=10); ax.text(4.1, 3.1, "v = (4, 3)", fontsize=10)
ax.text(2, -0.15, "4", ha="center", va="top", color=C["blue"]); ax.text(4.12, 1.5, "3", va="center", color=C["blue"])
ax.set_xlim(-1, 5.6); ax.set_ylim(-0.8, 5.6); ax.set_aspect("equal")
ax.set_xticks(range(0, 6)); ax.set_yticks(range(0, 6)); ax.legend(loc="upper left", fontsize=9.5)
ax.set_xlabel("v₁"); ax.set_ylabel("v₂")
save(fig, "norms")

# 3. Standard deviation and the 68-95-99.7 rule -----------------------------------------
xs = np.linspace(-4, 4, 500); pdf = np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi)
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.plot(xs, pdf, color=C["ink"])
for k, col, alpha in [(3, C["sky"], 0.35), (2, C["sky"], 0.6), (1, C["blue"], 0.75)]:
    m = np.abs(xs) <= k
    ax.fill_between(xs[m], pdf[m], color=col, alpha=alpha, lw=0)
for k, y, pct in [(1, 0.17, "68%"), (2, 0.07, "95%"), (3, 0.018, "99.7%")]:
    ax.annotate("", xy=(k, y), xytext=(-k, y), arrowprops=dict(arrowstyle="<->", color=C["ink"], lw=1.2))
    ax.text(0, y + 0.006, pct, ha="center", va="bottom", fontsize=10.5)
ax.set_xticks(range(-3, 4)); ax.set_xticklabels(["μ−3σ", "μ−2σ", "μ−σ", "μ", "μ+σ", "μ+2σ", "μ+3σ"])
ax.set_yticks([]); ax.set_ylabel("how common a value is"); ax.set_ylim(0, 0.43); ax.grid(visible=False)
ax.set_xlabel("feature value (bell-shaped, i.e. normal or Gaussian, distribution)")
save(fig, "standard_deviation_bell")

# 4. Stratified vs purely random test sets (real housing data) --------------------------
housing["income_cat"] = pd.cut(housing["median_income"], bins=[0., 1.5, 3.0, 4.5, 6., np.inf], labels=[1, 2, 3, 4, 5])
def props(df):
    return (df["income_cat"].value_counts() / len(df)).sort_index() * 100
_, strat_test = train_test_split(housing, test_size=0.2, stratify=housing["income_cat"], random_state=42)
_, rand_test = train_test_split(housing, test_size=0.2, random_state=42)
overall = props(housing)
err_s = (props(strat_test) / overall - 1) * 100; err_r = (props(rand_test) / overall - 1) * 100
fig, (a, b) = plt.subplots(1, 2, figsize=(8.8, 3.6))
a.bar(overall.index.astype(int), overall.values, color=C["gray"], width=0.6)
for i, v in zip(overall.index.astype(int), overall.values):
    a.text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9.5)
a.set_title("Whole dataset: 5 income strata"); a.set_xlabel("income category (stratum)")
a.set_ylabel("share of districts (%)"); a.set_ylim(0, 40); a.grid(axis="x", visible=False); a.set_axisbelow(True)
w = 0.38; cats = np.arange(1, 6)
b.bar(cats - w / 2, err_r.values, w, color=C["orange"], label="purely random test set")
b.bar(cats + w / 2, err_s.values, w, color=C["blue"], label="stratified test set")
b.axhline(0, color=C["ink"], lw=1)
b.set_title("Test set's error in each stratum's share"); b.set_xlabel("income category (stratum)")
b.set_ylabel("relative error (%)"); b.legend(loc="upper center", fontsize=9.5); b.grid(axis="x", visible=False)
b.set_ylim(-5, 11); b.set_axisbelow(True)
fig.tight_layout()
save(fig, "stratified_sampling")

# 5. Correlation coefficient examples -------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.9))
n = 250; x = rng.normal(0, 1, n)
xz = (x - x.mean()) / x.std()
def corr_xy(r):
    """A variable whose correlation with x is exactly r."""
    e = rng.normal(0, 1, n); e = e - e.mean(); e = e - (e @ xz) / n * xz; e = e / e.std()
    return r * xz + np.sqrt(1 - r ** 2) * e
u = rng.uniform(-1, 1, n); t = rng.uniform(0, 2 * np.pi, n)
panels = [(x, corr_xy(0.9), "strong positive"), (x, corr_xy(-0.6), "moderate negative"), (x, corr_xy(0.0), "no relationship"),
          (x, 3 * x, "steep line"), (x, 0.3 * x, "shallow line: same r"), (u, u ** 2 + rng.normal(0, 0.05, n), "nonlinear: r misses it")]
for ax, (px, py, name) in zip(axes.ravel(), panels):
    r = np.corrcoef(px, py)[0, 1]
    ax.scatter(px, py, s=8, color=C["blue"], alpha=0.7)
    ax.set_title(f"r = {r:.2f}  ({name})", fontsize=10.5)
    ax.set_xticks([]); ax.set_yticks([])
    if name in ("steep line", "shallow line: same r"):
        ax.set_ylim(-9, 9)
fig.tight_layout()
save(fig, "correlation_examples")

# 6. Ordinal vs one-hot encoding --------------------------------------------------------
cats5 = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
rows = ["NEAR BAY", "<1H OCEAN", "INLAND", "NEAR OCEAN"]
fig, ax = plt.subplots(figsize=(8.8, 3.3)); blank(ax, (0, 12.6), (0, 5.4))
ax.text(1.0, 5.1, "ocean_proximity", ha="center", fontsize=10, fontweight="bold")
ax.text(3.1, 5.1, "ordinal", ha="center", fontsize=10, fontweight="bold")
ax.text(8.6, 5.1, "one-hot: one binary column per category", ha="center", fontsize=10, fontweight="bold")
for j, c in enumerate(cats5):
    ax.text(5.0 + j * 1.8, 4.45, c, ha="center", fontsize=8.5, color=C["gray"])
for i, r in enumerate(rows):
    y = 3.6 - i * 0.95
    ax.text(1.0, y, r, ha="center", va="center", fontsize=10)
    ax.add_patch(Rectangle((2.65, y - 0.35), 0.9, 0.7, facecolor=C["orange"], alpha=0.35, edgecolor="none"))
    ax.text(3.1, y, str(cats5.index(r)), ha="center", va="center", fontsize=11)
    for j, c in enumerate(cats5):
        hot = c == r
        ax.add_patch(Rectangle((5.0 + j * 1.8 - 0.75, y - 0.35), 1.5, 0.7, facecolor=C["blue"] if hot else "#EEF1F4", edgecolor="white"))
        ax.text(5.0 + j * 1.8, y, "1" if hot else "0", ha="center", va="center", fontsize=11, color="white" if hot else C["gray"])
save(fig, "one_hot_encoding")

# 7. Min-max scaling vs standardization with one outlier ----------------------------------
income = np.clip(rng.gamma(4, 1.0, 300), 0.5, 15); with_outlier = np.append(income, 100.0)
minmax = (with_outlier - with_outlier.min()) / (with_outlier.max() - with_outlier.min())
standard = (with_outlier - with_outlier.mean()) / with_outlier.std()
fig, axes = plt.subplots(3, 1, figsize=(7.4, 4.6))
for ax, vals, title in zip(axes, (with_outlier, minmax, standard),
                           ("Raw median income: usual values 0–15, one erroneous value of 100",
                            "Min-max scaled, (x − min) / (max − min): the outlier lands on 1, the rest are crushed below 0.15",
                            "Standardized, (x − μ) / σ: no fixed range, the usual values keep a usable spread")):
    jitter = rng.uniform(-0.3, 0.3, vals.size)
    ax.scatter(vals[:-1], jitter[:-1], s=7, color=C["blue"], alpha=0.6)
    ax.scatter(vals[-1:], [0], s=60, color=C["red"], marker="X", zorder=5)
    ax.set_yticks([]); ax.set_ylim(-0.6, 0.6); ax.set_title(title, fontsize=9.5, loc="left"); ax.grid(axis="y", visible=False)
axes[2].set_xlim(-2, 19); axes[2].annotate(f"outlier at ≈ +{standard[-1]:.0f} standard deviations", (standard[-1], 0), (9.0, 0.25), fontsize=9,
                                           arrowprops=dict(arrowstyle="->", color=C["ink"]))
fig.tight_layout()
save(fig, "minmax_vs_standardization")

# 8. Log transform of a heavy-tailed feature (real population column) ----------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
a.hist(housing["population"], bins=50, color=C["blue"]); b.hist(np.log(housing["population"]), bins=50, color=C["green"])
a.set_title("population: heavy tail to the right"); b.set_title("log(population): close to bell-shaped")
a.set_xlabel("population"); b.set_xlabel("log of population"); a.set_ylabel("number of districts")
a.set_axisbelow(True); b.set_axisbelow(True)
fig.tight_layout()
save(fig, "log_transform")

# 9. Gaussian RBF similarity ---------------------------------------------------------------
ages = np.linspace(0, 52, 400)
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.plot(ages, np.exp(-0.1 * (ages - 35) ** 2), color=C["blue"], label="γ = 0.10 (narrow: decays fast)")
ax.plot(ages, np.exp(-0.03 * (ages - 35) ** 2), color=C["orange"], ls="--", label="γ = 0.03 (wide: decays slowly)")
ax.axvline(35, color=C["gray"], ls=":", lw=1.5); ax.text(35.6, 1.03, "fixed point: 35", fontsize=10, color=C["gray"])
ax.set_xlabel("housing median age x"); ax.set_ylabel("similarity = exp(−γ (x − 35)²)")
ax.set_ylim(0, 1.12); ax.set_xlim(0, 52); ax.legend(loc="upper left", fontsize=9.5)
save(fig, "gaussian_rbf")

# 10. Pipeline: fit vs predict ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.0, 3.7)); blank(ax, (0, 12), (0, 5.3))
for y, label, data, calls, col in [(3.5, "pipeline.fit(X_train, y_train)", "training\ndata", ("fit_transform()", "fit_transform()", "fit()"), C["blue"]),
                                   (0.9, "pipeline.predict(X_new)", "new\ndata", ("transform()", "transform()", "predict()"), C["green"])]:
    ax.text(0, y + 1.25, label, fontsize=10.5, fontweight="bold", color=col)
    box(ax, 0, y, 1.5, 0.9, data, "#EEF1F4", textcolor=C["ink"])
    for i, (name, call) in enumerate(zip(("SimpleImputer", "StandardScaler", "model\n(final estimator)"), calls)):
        x0 = 2.4 + i * 3.1
        arrow(ax, (x0 - 0.8, y + 0.45), (x0 - 0.05, y + 0.45))
        box(ax, x0, y, 2.2, 0.9, name, col if i < 2 else C["orange"], textcolor="white" if i < 2 else C["ink"])
        ax.text(x0 + 1.1, y - 0.3, call, ha="center", fontsize=9.5, color=C["gray"], family="monospace")
    arrow(ax, (10.85, y + 0.45), (11.5, y + 0.45)) if y < 2 else None
ax.text(11.55, 1.35, "ŷ", fontsize=13, va="center")
ax.text(6.0, 2.75, "the statistics learned from the training data (medians, means, standard deviations) are reused, never re-learned",
        ha="center", fontsize=9, color=C["gray"])
save(fig, "pipeline_fit_predict")

# 11. k-fold cross-validation ------------------------------------------------------------------
k = 5
fig, ax = plt.subplots(figsize=(7.6, 3.6)); blank(ax, (-1.6, 12.2), (-0.9, 5.9))
for i in range(k):
    y = 4.6 - i
    ax.text(-0.2, y + 0.35, f"round {i + 1}", ha="right", va="center", fontsize=10)
    for j in range(k):
        val = i == j
        ax.add_patch(Rectangle((j * 1.7, y), 1.62, 0.7, facecolor=C["orange"] if val else C["blue"], edgecolor="none"))
        ax.text(j * 1.7 + 0.81, y + 0.35, "validate" if val else "train", ha="center", va="center", fontsize=9.5,
                color=C["ink"] if val else "white")
    ax.text(8.8, y + 0.35, f"→ score {i + 1}", va="center", fontsize=10)
for j in range(k):
    ax.text(j * 1.7 + 0.81, 5.5, f"fold {j + 1}", ha="center", fontsize=9.5, color=C["gray"])
ax.text(4.25, -0.55, "the training set, split into k = 5 nonoverlapping folds", ha="center", fontsize=10, color=C["gray"])
ax.text(10.6, 2.95, "mean and\nstandard\ndeviation\nof the k\nscores", ha="left", va="center", fontsize=9.5, color=C["gray"])
save(fig, "kfold_cross_validation")

# 12. Grid search vs randomized search --------------------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 4.0))
g = np.array([0.2, 0.5, 0.8]); gx, gy = np.meshgrid(g, g)
px = np.array([0.08, 0.19, 0.31, 0.40, 0.52, 0.61, 0.72, 0.83, 0.93])
py = np.array([0.55, 0.14, 0.87, 0.36, 0.70, 0.07, 0.46, 0.94, 0.25])
for ax, xs_, ys_, title in [(a, gx.ravel(), gy.ravel(), "Grid search: 9 runs,\n3 distinct values of each hyperparameter"),
                            (b, px, py, "Randomized search: 9 runs,\n9 distinct values of each hyperparameter")]:
    ax.scatter(xs_, ys_, s=60, color=C["blue"], zorder=4)
    for v in np.unique(xs_):
        ax.plot([v, v], [-0.08, -0.02], color=C["red"], lw=2.5)
    for v in np.unique(ys_):
        ax.plot([-0.08, -0.02], [v, v], color=C["red"], lw=2.5)
    ax.set_xlim(-0.1, 1.02); ax.set_ylim(-0.1, 1.02); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=10.5); ax.set_xlabel("hyperparameter A"); ax.set_ylabel("hyperparameter B")
fig.text(0.5, 0.015, "red ticks = the distinct values tried for each hyperparameter", ha="center", fontsize=10, color=C["red"])
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "grid_vs_random_search")
