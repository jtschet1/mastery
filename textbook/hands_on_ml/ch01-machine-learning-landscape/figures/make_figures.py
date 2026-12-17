"""Figures for the chapter 1 flashcards. Run with the repo's .venv:
.venv/bin/python textbook/hands_on_ml/ch01-machine-learning-landscape/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.linear_model import LinearRegression, Ridge

C = COLORS
rng = np.random.default_rng(42)

def box(ax, x, y, w, h, text, color, fontsize=10, textcolor="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=textcolor, fontsize=fontsize)

def arrow(ax, xy_from, xy_to, color=None, rad=0.0):
    ax.annotate("", xy=xy_to, xytext=xy_from,
                arrowprops=dict(arrowstyle="-|>", color=color or C["ink"], lw=1.6,
                                connectionstyle=f"arc3,rad={rad}"))

def blank(ax, xlim, ylim):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")

# 1. Classification vs regression ------------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.6))
ham = rng.normal([2.0, 2.2], 0.55, (25, 2))
spam = rng.normal([4.2, 4.3], 0.55, (25, 2))
a.scatter(*ham.T, color=C["blue"], marker="o", s=28, label="class: ham")
a.scatter(*spam.T, color=C["red"], marker="^", s=32, label="class: spam")
a.plot([0.6, 5.6], [5.7, 0.8], color=C["ink"], ls="--", lw=1.5)
a.scatter([3.9], [3.3], marker="X", s=120, color=C["green"], zorder=5)
a.annotate("new instance:\nwhich class?", (3.9, 3.3), (5.5, 2.1), fontsize=10, ha="center",
           arrowprops=dict(arrowstyle="->", color=C["ink"]))
a.set_title("Classification: predict a class")
a.set_xlabel("feature 1"); a.set_ylabel("feature 2"); a.legend(loc="upper left")
a.set_xlim(0.3, 6.6); a.set_ylim(0.3, 6.6)
x = rng.uniform(0.5, 9.5, 30)
y = 9 - 0.7 * x + rng.normal(0, 0.7, 30)
b.scatter(x, y, color=C["blue"], s=28, label="training instances")
m = LinearRegression().fit(x[:, None], y)
xs = np.array([0, 10.0])
b.plot(xs, m.predict(xs[:, None]), color=C["orange"], label="model")
xn = 6.0; yn = m.predict([[xn]])[0]
b.plot([xn, xn], [0, yn], color=C["green"], ls=":"); b.plot([0, xn], [yn, yn], color=C["green"], ls=":")
b.scatter([xn], [yn], marker="X", s=120, color=C["green"], zorder=5, label="predicted value")
b.set_title("Regression: predict a number")
b.set_xlabel("feature (e.g., mileage)"); b.set_ylabel("target (e.g., price)")
b.set_xlim(0, 10); b.set_ylim(0, 11); b.legend(loc="upper right")
fig.tight_layout()
save(fig, "classification_vs_regression")

# 2. Clustering and anomaly detection ---------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.6))
centers = [(2, 2), (5.5, 2.6), (3.6, 5.3)]
for (cx, cy), col, name in zip(centers, (C["blue"], C["orange"], C["green"]), ("cluster 1", "cluster 2", "cluster 3")):
    pts = rng.normal([cx, cy], 0.5, (22, 2))
    a.scatter(*pts.T, color=col, s=26, label=name)
a.set_title("Clustering: groups found without labels")
a.set_xlabel("feature 1"); a.set_ylabel("feature 2"); a.legend(loc="upper left")
a.set_xlim(0, 8.5); a.set_ylim(0.3, 7.3)
normal = rng.normal([4, 4], 0.75, (90, 2))
b.scatter(*normal.T, color=C["gray"], s=20, label="training instances (mostly normal)")
b.scatter([4.5], [3.6], marker="s", s=90, color=C["green"], zorder=5, label="new instance: normal")
b.scatter([7.3], [1.2], marker="X", s=130, color=C["red"], zorder=5, label="new instance: anomaly")
b.set_title("Anomaly detection: flag what looks unusual")
b.set_xlabel("feature 1"); b.set_ylabel("feature 2")
b.set_xlim(0.5, 8.5); b.set_ylim(0.3, 9.3); b.legend(loc="upper left", fontsize=9)
fig.tight_layout()
save(fig, "clustering_and_anomaly_detection")

# 3. Model-based vs instance-based prediction on the life satisfaction data ------
data = pd.read_csv(Path(__file__).resolve().parents[1] / "datasets" / "lifesat" / "lifesat.csv")
gdp = data["GDP per capita (USD)"].to_numpy(); sat = data["Life satisfaction"].to_numpy()
lin = LinearRegression().fit(gdp[:, None], sat)
pr = 33_442.8
nearest = np.argsort(np.abs(gdp - pr))[:3]
knn_pred = sat[nearest].mean(); lin_pred = lin.predict([[pr]])[0]
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.scatter(gdp / 1000, sat, color=C["blue"], s=30, label="training countries")
xs = np.array([23_500, 62_500.0])
ax.plot(xs / 1000, lin.predict(xs[:, None]), color=C["orange"],
        label=f"linear model: {lin.intercept_:.2f} + {lin.coef_[0] * 1e5:.2f}×10⁻⁵ × GDP")
ax.scatter(gdp[nearest] / 1000, sat[nearest], s=150, facecolor="none", edgecolor=C["red"], lw=2,
           label="3 nearest neighbors by GDP")
ax.axvline(pr / 1000, color=C["gray"], ls=":", lw=1.5)
ax.scatter([pr / 1000], [lin_pred], marker="X", s=130, color=C["orange"], zorder=6, edgecolor="white")
ax.scatter([pr / 1000], [knn_pred], marker="X", s=130, color=C["red"], zorder=6, edgecolor="white")
ax.annotate(f"model-based: {lin_pred:.2f}", (pr / 1000, lin_pred), (36.5, 4.75), fontsize=10, color=C["ink"],
            arrowprops=dict(arrowstyle="->", color=C["orange"]))
ax.annotate(f"k-nearest neighbors (k=3): {knn_pred:.2f}", (pr / 1000, knn_pred), (36.5, 4.3), fontsize=10,
            color=C["ink"], arrowprops=dict(arrowstyle="->", color=C["red"]))
ax.text(pr / 1000 - 0.4, 8.6, "Puerto Rico\n$33,442", ha="right", va="top", fontsize=10, color=C["gray"])
ax.set_xlabel("GDP per capita (thousand USD)"); ax.set_ylabel("Life satisfaction")
ax.set_xlim(23.5, 62.5); ax.set_ylim(4, 9); ax.legend(loc="upper right", fontsize=9)
save(fig, "model_vs_instance_based")

# 4. Cost function: distance between a line and the training examples -------------
fig, ax = plt.subplots(figsize=(6.8, 3.8))
keep = np.argsort(gdp)[::3]
gx, gy = gdp[keep] / 1000, sat[keep]
ax.scatter(gx, gy, color=C["blue"], s=34, zorder=4, label="training examples")
for (t0, t1, col, lab) in [(lin.intercept_, lin.coef_[0] * 1000, C["orange"], "best fit (lowest cost)"),
                           (8.2, -0.05, C["gray"], "a worse choice of θ₀, θ₁")]:
    ax.plot(xs / 1000, t0 + t1 * xs / 1000, color=col, label=lab, ls="-" if col == C["orange"] else "--")
for xi, yi in zip(gx, gy):
    ax.plot([xi, xi], [yi, lin.intercept_ + lin.coef_[0] * 1000 * xi], color=C["red"], lw=1.4)
ax.plot([], [], color=C["red"], lw=1.4, label="errors the cost function adds up")
ax.set_xlabel("GDP per capita (thousand USD)"); ax.set_ylabel("Life satisfaction")
ax.set_xlim(23.5, 62.5); ax.set_ylim(4, 9); ax.legend(loc="upper left", fontsize=9, ncol=2)
save(fig, "cost_function_residuals")

# 5. Underfitting, good fit, overfitting --------------------------------------------
def truth(x):
    return np.sin(1.4 * np.pi * x)

xr = np.linspace(0.03, 0.97, 12) + rng.uniform(-0.02, 0.02, 12)
yr = truth(xr) + rng.normal(0, 0.15, xr.size)
xt = rng.uniform(0.06, 0.94, 12); yt = truth(xt) + rng.normal(0, 0.15, xt.size)
grid = np.linspace(0.03, 0.97, 400)
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), sharey=True)
for ax, deg, title in zip(axes, (1, 3, 10), ("Underfitting\n(degree 1: too simple)", "Good fit\n(degree 3)",
                                              "Overfitting\n(degree 10: too complex)")):
    coefs = np.polyfit(xr, yr, deg)
    tr = np.sqrt(np.mean((np.polyval(coefs, xr) - yr) ** 2)); te = np.sqrt(np.mean((np.polyval(coefs, xt) - yt) ** 2))
    ax.scatter(xr, yr, color=C["blue"], s=28, label="training", zorder=3)
    ax.scatter(xt, yt, color=C["orange"], s=28, marker="s", label="new instances", zorder=3)
    ax.plot(grid, np.polyval(coefs, grid), color=C["ink"], lw=1.8)
    ax.set_ylim(-2.3, 2.4); ax.set_xlim(0, 1); ax.set_title(title, fontsize=11)
    ax.text(0.5, -2.15, f"training error {tr:.2f}\nerror on new data {te:.2f}", ha="center", va="bottom", fontsize=10)
    ax.set_xlabel("feature")
axes[0].set_ylabel("target"); axes[0].legend(loc="upper right", fontsize=9)
fig.tight_layout()
save(fig, "underfit_good_overfit")

# 6. Regularization ------------------------------------------------------------------
xa = rng.uniform(0, 10, 40); ya = 3 + 0.25 * xa + rng.normal(0, 1.0, 40)
idx = np.argsort(xa)[14:22]
x_few, y_few = xa[idx], ya[idx] + np.linspace(-1.0, 1.0, idx.size)
rest = np.setdiff1d(np.arange(40), idx)
plain = LinearRegression().fit(x_few[:, None], y_few)
ridge = Ridge(alpha=6).fit(x_few[:, None], y_few)
allm = LinearRegression().fit(xa[:, None], ya)
fig, ax = plt.subplots(figsize=(7.0, 3.9))
ax.scatter(x_few, y_few, color=C["blue"], s=40, label="training instances", zorder=4)
ax.scatter(xa[rest], ya[rest], color=C["orange"], marker="s", s=26, label="new instances (not seen in training)")
xs2 = np.array([0, 10.0])
ax.plot(xs2, plain.predict(xs2[:, None]), color=C["blue"], ls=":", label="no regularization (steep slope)")
ax.plot(xs2, ridge.predict(xs2[:, None]), color=C["green"], ls="--", label="regularized (slope kept small)")
ax.plot(xs2, allm.predict(xs2[:, None]), color=C["gray"], lw=1.5, label="model trained on all the data")
ax.set_xlabel("feature"); ax.set_ylabel("target"); ax.set_xlim(0, 10); ax.set_ylim(-6.5, 10)
ax.legend(loc="lower right", fontsize=9)
save(fig, "regularization")

# 7. Holdout validation -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.0, 3.7)); blank(ax, (0, 10), (0, 5))
ax.text(0, 4.75, "All the data", fontsize=10, color=C["gray"])
box(ax, 0, 3.9, 6.0, 0.7, "reduced training set", C["blue"])
box(ax, 6.1, 3.9, 1.8, 0.7, "validation set", C["orange"], textcolor=C["ink"])
box(ax, 8.1, 3.9, 1.9, 0.7, "test set", C["red"])
ax.annotate("", xy=(7.9, 3.75), xytext=(0, 3.75), arrowprops=dict(arrowstyle="<->", color=C["gray"]))
ax.text(3.95, 3.45, "full training set", ha="center", fontsize=10, color=C["gray"])
steps = ["1. Train each candidate model (different model types and hyperparameter\n    values) on the reduced training set.",
         "2. Evaluate each candidate on the validation set; keep the best one.",
         "3. Retrain the best model on the full training set (validation set included).",
         "4. Evaluate that final model once on the test set: the estimate of the generalization error."]
for i, s in enumerate(steps):
    ax.text(0, 2.75 - i * 0.78 - (0.12 if i else 0), s, fontsize=10, va="center")
save(fig, "holdout_validation")

# 8. Train-dev set --------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.4, 4.0)); blank(ax, (0, 10), (0, 5.2))
ax.text(0, 4.95, "Abundant data, not quite like production (web pictures)", fontsize=10, color=C["gray"])
ax.text(10, 4.95, "Scarce real data (app pictures)", fontsize=10, color=C["gray"], ha="right")
box(ax, 0, 4.0, 4.6, 0.7, "training set", C["blue"])
box(ax, 4.7, 4.0, 1.5, 0.7, "train-dev set", C["sky"], textcolor=C["ink"])
box(ax, 6.7, 4.0, 1.6, 0.7, "dev set", C["orange"], textcolor=C["ink"])
box(ax, 8.4, 4.0, 1.6, 0.7, "test set", C["red"])
ax.text(5.45, 3.7, "held out:\nnot trained on", ha="center", va="top", fontsize=9, color=C["gray"])
ax.text(7.5, 3.7, "(validation set)", ha="center", va="top", fontsize=9, color=C["gray"])
rows = [("Good on training set, poor on train-dev set", "overfitting the training set", C["blue"]),
        ("Good on train-dev set, poor on dev set", "data mismatch", C["orange"]),
        ("Good on train-dev set and on dev set", "evaluate once on the test set", C["red"])]
for i, (obs, verdict, col) in enumerate(rows):
    y = 2.35 - i * 0.85
    ax.text(0, y, obs, fontsize=10.5, va="center")
    arrow(ax, (5.2, y), (5.9, y))
    ax.text(6.05, y, verdict, fontsize=10.5, va="center", color=col, fontweight="bold")
save(fig, "train_dev_set")

# 9. Reinforcement learning loop ------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.0, 3.3)); blank(ax, (0, 10), (0, 4.6))
box(ax, 0.3, 1.5, 2.9, 1.5, "Agent\n(follows a policy)", C["blue"], fontsize=11)
box(ax, 6.8, 1.5, 2.9, 1.5, "Environment", C["green"], fontsize=11)
arrow(ax, (3.2, 2.9), (6.8, 2.9), rad=-0.35)
ax.text(5.0, 4.05, "2. selects and performs an action", ha="center", fontsize=10.5)
arrow(ax, (6.8, 1.6), (3.2, 1.6), rad=-0.35)
ax.text(5.0, 0.6, "1. observation   3. reward (or penalty)", ha="center", fontsize=10.5)
ax.text(5.0, 2.25, "4. update the policy\nto get more reward\nover time", ha="center", va="center", fontsize=10, color=C["gray"])
save(fig, "reinforcement_learning_loop")
