"""Figures for the chapter 4 flashcards (training linear models).

Run with the repo's .venv:
    .venv/bin/python textbook/hands_on_ml/ch04-training-models/figures/make_figures.py
Everything is computed from small synthetic datasets, like the chapter's own.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import warnings
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

INK = COLORS["ink"]


def quadratic_data(m=200, seed=42):
    """The chapter's nonlinear dataset: y = 0.5x² + x + 2 + Gaussian noise."""
    rng = np.random.default_rng(seed)
    X = 6 * rng.random((m, 1)) - 3
    y = 0.5 * X ** 2 + X + 2 + rng.standard_normal((m, 1))
    return X, y.ravel()


# 1. Learning rate too small / about right / too large on a 1-D bowl -----------
def learning_rate():
    cost = lambda t: t ** 2
    grad = lambda t: 2 * t
    ts = np.linspace(-3.2, 3.2, 200)
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.3), sharey=True)
    for ax, eta, title in zip(axes, (0.04, 0.3, 1.04),
                              ("η too small: tiny steps,\nmany iterations", "η about right:\nconverges in a few steps",
                               "η too large: overshoots\nand diverges")):
        ax.plot(ts, cost(ts), color=COLORS["gray"], linewidth=1.5)
        t, path = -2.6, [-2.6]
        for _ in range(7):
            t = t - eta * grad(t)
            path.append(t)
        path = np.array(path)
        ax.plot(path, cost(path), "-o", color=COLORS["red"], markersize=4.5, linewidth=1.3)
        ax.plot(path[:1], cost(path[:1]), "o", color=INK, markersize=6)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("parameter θ")
        ax.set_xlim(-3.3, 3.3)
        ax.set_ylim(-0.3, 10.5)
    axes[0].set_ylabel("cost")
    axes[0].text(-2.6, 7.6, "start", fontsize=9.5, ha="center")
    fig.tight_layout()
    save(fig, "learning_rate")


# 2. Non-convex cost: local minimum and plateau; convex bowl for comparison ----
def gd_pitfalls():
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.8, 3.4))
    t = np.linspace(-2.4, 4.6, 600)
    f = 0.9 * np.exp(-((t + 1.3) ** 2) / 0.5) * -1 + -2.2 * np.exp(-((t - 1.0) ** 2) / 0.6) + 2.4 + 0.25 * np.tanh(-(t - 2.6) * 3) * -1
    a.plot(t, f, color=COLORS["blue"])
    i_loc = np.argmin(np.where(t < -0.4, f, np.inf))
    i_glob = np.argmin(f)
    a.plot(t[i_loc], f[i_loc], "o", color=COLORS["orange"])
    a.plot(t[i_glob], f[i_glob], "o", color=COLORS["green"])
    a.annotate("local minimum", (t[i_loc], f[i_loc]), xytext=(-2.3, 0.75), fontsize=10,
               arrowprops=dict(arrowstyle="->", color=COLORS["gray"]))
    a.annotate("global minimum", (t[i_glob], f[i_glob]), xytext=(1.9, 0.15), fontsize=10,
               arrowprops=dict(arrowstyle="->", color=COLORS["gray"]))
    a.text(3.7, 2.85, "plateau:\nslope ≈ 0,\nvery slow", fontsize=10, ha="center", va="bottom")
    a.set_ylim(-0.5, 3.9)
    a.set_xlabel("parameter θ")
    a.set_ylabel("cost")
    a.set_title("Not convex: where you start matters")
    t2 = np.linspace(-3, 3, 200)
    b.plot(t2, 0.4 * t2 ** 2 + 0.3, color=COLORS["blue"])
    p, q = -2.4, 1.6
    b.plot([p, q], [0.4 * p ** 2 + 0.3, 0.4 * q ** 2 + 0.3], "--o", color=COLORS["red"], linewidth=1.5, markersize=5)
    b.text(0, 3.0, "segment between any two points\nnever dips below the curve", fontsize=10, ha="center", color=COLORS["red"])
    b.plot(0, 0.3, "o", color=COLORS["green"])
    b.annotate("the only minimum", (0, 0.3), xytext=(0.5, 0.0), fontsize=10, va="center")
    b.set_ylim(-0.5, 3.9)
    b.set_xlabel("parameter θ")
    b.set_title("Convex (MSE, log loss): one global minimum")
    fig.tight_layout()
    save(fig, "gd_pitfalls")


# 3. Paths of batch, mini-batch and stochastic GD in parameter space -----------
def gd_paths():
    rng = np.random.default_rng(42)
    m = 200
    X = 2 * rng.random((m, 1))
    y = 4 + 3 * X + rng.standard_normal((m, 1))
    Xb = np.c_[np.ones((m, 1)), X]
    best = np.linalg.lstsq(Xb, y, rcond=None)[0].ravel()
    start = np.array([[0.4], [0.6]])

    def run(batch, steps, eta, seed):
        r = np.random.default_rng(seed)
        theta, path = start.copy(), [start.ravel().copy()]
        for _ in range(steps):
            idx = np.arange(m) if batch == m else r.integers(0, m, batch)
            g = 2 / len(idx) * Xb[idx].T @ (Xb[idx] @ theta - y[idx])
            theta = theta - eta * g
            path.append(theta.ravel().copy())
        return np.array(path)

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    g0, g1 = np.meshgrid(np.linspace(0, 5.2, 120), np.linspace(0.2, 5.0, 120))
    mse = ((Xb @ np.vstack([g0.ravel(), g1.ravel()]) - y) ** 2).mean(axis=0).reshape(g0.shape)
    ax.contour(g0, g1, mse, levels=[1.0, 1.3, 2, 3.5, 6, 10, 15], colors="#D1D5DB", linewidths=1)
    for batch, steps, eta, colour, label, lw in [(1, 220, 0.05, COLORS["red"], "stochastic (1 instance per step)", 0.9),
                                                 (20, 160, 0.08, COLORS["green"], "mini-batch (20 instances per step)", 1.3),
                                                 (m, 400, 0.1, COLORS["blue"], "batch (all 200 instances per step)", 2.4)]:
        path = run(batch, steps, eta, seed=3)
        ax.plot(path[:, 0], path[:, 1], color=colour, linewidth=lw, label=label)
    ax.plot(*start.ravel(), "o", color=INK)
    ax.text(0.47, 0.42, "start", fontsize=10)
    ax.plot(*best, "*", color=COLORS["orange"], markersize=15, markeredgecolor=INK, zorder=5)
    ax.annotate("minimum", best, xytext=(4.25, 4.0), fontsize=10, arrowprops=dict(arrowstyle="->", color=COLORS["gray"]))
    ax.set_xlabel("θ₀ (bias term)")
    ax.set_ylabel("θ₁ (feature weight)")
    ax.set_xlim(0, 5.2)
    ax.set_ylim(0.2, 5.0)
    ax.legend(loc="lower right")
    ax.set_title("Gradient descent paths in parameter space")
    save(fig, "gd_paths")


# 4. Feature scaling: round bowl versus elongated bowl -------------------------
def feature_scaling():
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6))
    for ax, (a, b), eta, title in zip(axes, ((1.0, 1.0), (1.0, 0.04)), (0.25, 0.4),
                                      ("Features on the same scale:\nstraight to the minimum",
                                       "Feature 1 much smaller than feature 2:\nlong march down a flat valley")):
        g1, g2 = np.meshgrid(np.linspace(-3.2, 3.2, 200), np.linspace(-3.2, 3.2, 200))
        cost = a * g2 ** 2 + b * g1 ** 2
        ax.contour(g1, g2, cost, levels=[0.05, 0.2, 0.5, 1, 2, 4, 7, 10], colors="#C3C8D0", linewidths=1)
        theta, path = np.array([-2.8, 2.6]), []
        for _ in range(60):
            path.append(theta.copy())
            theta = theta - eta * np.array([2 * b * theta[0], 2 * a * theta[1]])
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], "-o", color=COLORS["red"], markersize=3, linewidth=1.2)
        ax.plot(0, 0, "*", color=COLORS["orange"], markersize=15, markeredgecolor=INK, zorder=5)
        ax.plot(*path[0], "o", color=INK)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("θ₁")
        ax.set_ylabel("θ₂")
        ax.set_aspect("equal")
    fig.tight_layout()
    save(fig, "feature_scaling")


# 5. Underfitting, good fit, overfitting ---------------------------------------
def poly_fits():
    X, y = quadratic_data(60, seed=3)
    xs = np.linspace(-3, 3, 400).reshape(-1, 1)
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    ax.plot(X, y, ".", color=COLORS["gray"], markersize=7, label="training instances")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for degree, colour, style, label in [(1, COLORS["red"], "--", "degree 1: underfits"),
                                             (2, COLORS["blue"], "-", "degree 2: about right"),
                                             (30, COLORS["green"], "-", "degree 30: overfits")]:
            model = make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler(), LinearRegression())
            model.fit(X, y)
            ax.plot(xs, model.predict(xs), color=colour, linestyle=style, linewidth=2 if degree < 30 else 1.3, label=label)
    ax.set_ylim(-1, 11)
    ax.set_xlim(-3, 3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper left")
    ax.set_title("Polynomial regression on quadratic data")
    save(fig, "poly_fits")


# 6. Learning curves: underfitting versus overfitting ---------------------------
def learning_curves():
    X, y = quadratic_data(200)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
    models = [(LinearRegression(), "Underfitting (straight line):\nboth curves plateau high and close"),
              (make_pipeline(PolynomialFeatures(10, include_bias=False), LinearRegression()),
               "Overfitting (degree 10):\nlow training error, and a gap")]
    for ax, (model, title) in zip(axes, models):
        sizes, tr, va = learning_curve(model, X, y, train_sizes=np.linspace(0.01, 1.0, 40), cv=5,
                                       scoring="neg_root_mean_squared_error")
        ax.plot(sizes, -tr.mean(axis=1), color=COLORS["red"], label="training error")
        ax.plot(sizes, -va.mean(axis=1), color=COLORS["blue"], label="validation error")
        ax.set_ylim(0, 2.6)
        ax.set_xlabel("training set size")
        ax.set_title(title, fontsize=10.5)
    axes[0].set_ylabel("RMSE")
    axes[0].legend(loc="lower right")
    axes[1].annotate("gap", (150, 0.97), xytext=(150, 1.5), ha="center", fontsize=10,
                     arrowprops=dict(arrowstyle="->", color=COLORS["gray"]))
    fig.tight_layout()
    save(fig, "learning_curves")


# 7. Bias/variance trade-off (schematic) ---------------------------------------
def bias_variance():
    c = np.linspace(0.3, 5, 300)
    bias, var, noise = 2.2 / c ** 1.3, 0.09 * c ** 2, np.full_like(c, 0.4)
    total = bias + var + noise
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.plot(c, bias, color=COLORS["blue"], linestyle="--", label="bias (wrong assumptions)")
    ax.plot(c, var, color=COLORS["orange"], linestyle="--", label="variance (sensitivity to the training set)")
    ax.plot(c, noise, color=COLORS["gray"], linestyle=":", label="irreducible error (noise)")
    ax.plot(c, total, color=INK, label="generalization error (their sum)")
    i = total.argmin()
    ax.plot(c[i], total[i], "o", color=COLORS["green"])
    ax.annotate("sweet spot", (c[i], total[i]), xytext=(c[i], total[i] + 1.0), ha="center", fontsize=10,
                arrowprops=dict(arrowstyle="->", color=COLORS["gray"]))
    ax.set_ylim(0, 4.1)
    ax.set_xlim(0.3, 5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("←  underfitting          model complexity          overfitting  →")
    ax.set_ylabel("error")
    ax.legend(loc="upper center", fontsize=9.5)
    ax.set_title("Bias/variance trade-off (schematic)")
    save(fig, "bias_variance")


# 8. Ridge shrinks weights, lasso zeroes them ----------------------------------
def ridge_vs_lasso():
    rng = np.random.default_rng(0)
    m = 100
    X = rng.standard_normal((m, 6))
    true_w = np.array([3.0, -2.0, 1.2, 0.0, 0.0, 0.0])
    y = X @ true_w + rng.standard_normal(m)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
    colours = [COLORS["blue"], COLORS["red"], COLORS["green"], COLORS["gray"], COLORS["gray"], COLORS["gray"]]
    r_alphas = np.logspace(-1, 4, 60)
    l_alphas = np.logspace(-2.5, 0.6, 60)
    r_w = np.array([Ridge(alpha=a).fit(X, y).coef_ for a in r_alphas])
    l_w = np.array([Lasso(alpha=a).fit(X, y).coef_ for a in l_alphas])
    for ax, alphas, w, title in [(axes[0], r_alphas, r_w, "Ridge (ℓ2): weights shrink smoothly,\nnever exactly zero"),
                                 (axes[1], l_alphas, l_w, "Lasso (ℓ1): weights hit exactly zero,\nleast useful first")]:
        for j in range(6):
            ax.plot(alphas, w[:, j], color=colours[j], linewidth=2 if j < 3 else 1.2)
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("regularization strength α (log scale)")
        ax.set_title(title, fontsize=10.5)
    axes[0].set_ylabel("feature weight")
    axes[0].text(0.13, 0.35, "3 useless features (gray)", fontsize=9.5, color=COLORS["gray"])
    fig.tight_layout()
    save(fig, "ridge_vs_lasso")


# 9. Early stopping -------------------------------------------------------------
def early_stopping():
    X, y = quadratic_data(100, seed=1)
    idx = np.random.default_rng(1).permutation(100)
    tr, va = idx[:50], idx[50:]
    prep = make_pipeline(PolynomialFeatures(90, include_bias=False), StandardScaler())
    Xt = np.c_[np.ones(50), prep.fit_transform(X[tr])]
    Xv = np.c_[np.ones(50), prep.transform(X[va])]
    theta = np.zeros(Xt.shape[1])
    eta, n_epochs = 0.005, 1500
    train_err, val_err = [], []
    for _ in range(n_epochs):  # batch gradient descent on the MSE
        theta -= eta * 2 / 50 * Xt.T @ (Xt @ theta - y[tr])
        train_err.append(np.sqrt(np.mean((Xt @ theta - y[tr]) ** 2)))
        val_err.append(np.sqrt(np.mean((Xv @ theta - y[va]) ** 2)))
    best = int(np.argmin(val_err))
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.plot(val_err, color=COLORS["blue"], label="validation error")
    ax.plot(train_err, color=COLORS["red"], linestyle="--", label="training error")
    ax.axvline(best, color=INK, linestyle=":", linewidth=1.5)
    ax.plot(best, val_err[best], "o", color=COLORS["green"], zorder=5)
    ax.annotate("validation minimum:\nstop (or roll back) here", (best, val_err[best]),
                xytext=(best + 130, 1.43), fontsize=10, arrowprops=dict(arrowstyle="->", color=COLORS["gray"]))
    ax.text(n_epochs * 0.98, 1.2, "past the minimum: training error keeps falling,\nvalidation error rises = overfitting",
            ha="right", va="bottom", fontsize=9.5)
    ax.set_ylim(0.8, 1.6)
    ax.set_xlim(0, n_epochs)
    ax.set_xlabel("epoch")
    ax.set_ylabel("RMSE")
    ax.legend(loc="upper right")
    ax.set_title("Early stopping (degree-90 polynomial, batch gradient descent)")
    save(fig, "early_stopping")


# 10. The logistic (sigmoid) function -------------------------------------------
def sigmoid():
    t = np.linspace(-8, 8, 400)
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.plot(t, 1 / (1 + np.exp(-t)), color=COLORS["blue"])
    ax.axhline(0.5, color=INK, linestyle=":", linewidth=1.2)
    ax.axvline(0, color=INK, linestyle=":", linewidth=1.2)
    ax.plot(0, 0.5, "o", color=INK)
    ax.text(0.4, 0.44, "σ(0) = 0.5: the decision boundary", fontsize=10, va="top")
    ax.text(-7.8, 0.12, "very negative score:\nprobability near 0", fontsize=10)
    ax.text(7.8, 0.78, "very positive score:\nprobability near 1", fontsize=10, ha="right")
    ax.set_xlabel("score t = θᵀx (the logit)")
    ax.set_ylabel("σ(t) = estimated probability")
    ax.set_xlim(-8, 8)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("Logistic function σ(t) = 1 / (1 + exp(−t))")
    save(fig, "sigmoid")


# 11. Log loss of one instance ---------------------------------------------------
def log_loss():
    p = np.linspace(0.004, 0.996, 400)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(p, -np.log(p), color=COLORS["blue"], label="positive instance (y = 1): −log(p̂)")
    ax.plot(p, -np.log(1 - p), color=COLORS["red"], linestyle="--", label="negative instance (y = 0): −log(1 − p̂)")
    ax.text(0.5, 3.6, "confidently wrong\n→ cost explodes", ha="center", fontsize=10)
    ax.annotate("", (0.03, 3.6), xytext=(0.3, 3.9), arrowprops=dict(arrowstyle="->", color=COLORS["gray"]))
    ax.annotate("", (0.97, 3.6), xytext=(0.7, 3.9), arrowprops=dict(arrowstyle="->", color=COLORS["gray"]))
    ax.set_xlabel("estimated probability p̂ of the positive class")
    ax.set_ylabel("cost of this instance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    ax.set_title("Log loss: cheap when right, very expensive when confidently wrong")
    save(fig, "log_loss")


# 12. Softmax: scores to probabilities -------------------------------------------
def softmax():
    names = ["setosa", "versicolor", "virginica"]
    s = np.array([-1.0, 2.0, 3.0])
    e = np.exp(s)
    p = e / e.sum()
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2))
    for ax, vals, title, fmt in [(axes[0], s, "1. Scores sₖ = θ⁽ᵏ⁾ᵀx", "{:.1f}"),
                                 (axes[1], e, "2. Exponentials exp(sₖ)", "{:.2f}"),
                                 (axes[2], p, "3. Divide by their sum (27.84)", "{:.1%}")]:
        bars = ax.bar(names, vals, color=[COLORS["sky"], COLORS["orange"], COLORS["green"]], width=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, max(v, 0), fmt.format(v), ha="center", va="bottom", fontsize=10)
        ax.set_title(title, fontsize=10.5)
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.tick_params(axis="x", labelsize=9.5)
        ax.set_ylim(min(vals.min() * 1.3, 0), vals.max() * 1.22)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "softmax")


learning_rate()
gd_pitfalls()
gd_paths()
feature_scaling()
poly_fits()
learning_curves()
bias_variance()
ridge_vs_lasso()
early_stopping()
sigmoid()
log_loss()
softmax()
