"""Figures for the chapter 7 flashcards (dimensionality reduction).

Run with the repo's .venv:
    .venv/bin/python textbook/hands_on_ml/ch07-dimensionality-reduction/figures/make_figures.py
The two MNIST figures use fetch_openml("mnist_784"), which Scikit-Learn caches
in ~/scikit_learn_data after the first download.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from sklearn.datasets import fetch_openml, make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import LocallyLinearEmbedding
from sklearn.random_projection import johnson_lindenstrauss_min_dim

rng = np.random.default_rng(42)


def curse_distance():
    """Average distance between two random points in a unit hypercube."""
    dims = [1, 2, 3, 10, 30, 100, 300, 1000, 3000, 10_000]
    means = []
    for n in dims:
        a, b = rng.random((2000, n)), rng.random((2000, n))
        means.append(np.linalg.norm(a - b, axis=1).mean())
    fig, ax = plt.subplots()
    grid = np.logspace(0, 6, 100)
    ax.plot(grid, np.sqrt(grid / 6), color=COLORS["gray"], ls="--", lw=1.5, label="√(n / 6)")
    ax.plot(dims, means, "o", color=COLORS["blue"], label="simulated average")
    ax.plot([1e6], [np.sqrt(1e6 / 6)], "s", color=COLORS["red"])
    ax.annotate("n = 1,000,000:\nabout 408", (1e6, 408.25), xytext=(2.5e3, 250),
                arrowprops=dict(arrowstyle="->", color=COLORS["ink"]), ha="center")
    ax.annotate("2D: 0.52\n3D: 0.66", (2.5, 0.6), xytext=(1.2, 12),
                arrowprops=dict(arrowstyle="->", color=COLORS["ink"]), ha="left")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("number of dimensions n (log scale)")
    ax.set_ylabel("average distance (log scale)")
    ax.set_title("Two random points in a unit hypercube drift apart as n grows")
    ax.legend(loc="lower right")
    save(fig, "curse_distance")


def orthogonal_projection():
    """Points near a line, projected perpendicularly onto it."""
    t = rng.normal(0, 1.6, 14)
    noise = rng.normal(0, 0.45, 14)
    u = np.array([np.cos(np.radians(25)), np.sin(np.radians(25))])
    v = np.array([-u[1], u[0]])
    pts = np.outer(t, u) + np.outer(noise, v)
    proj = np.outer(t, u)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    ax.plot(*(np.outer([-4.2, 4.2], u).T), color=COLORS["orange"], label="subspace (a line)")
    for p, q in zip(pts, proj):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=COLORS["gray"], ls=":", lw=1.2)
    ax.plot(pts[:, 0], pts[:, 1], "o", color=COLORS["blue"], label="original instances")
    ax.plot(proj[:, 0], proj[:, 1], "x", color=COLORS["red"], ms=7, mew=2, label="projections")
    ax.set_aspect("equal"); ax.set_xlim(-4.3, 4.3); ax.set_ylim(-3.6, 2.6)
    ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
    ax.set_title("2D data, perpendicular projection")
    ax.legend(loc="lower right", fontsize=9)
    ax = axes[1]
    ax.axhline(0, color=COLORS["orange"])
    ax.plot(t, np.zeros_like(t), "x", color=COLORS["red"], ms=7, mew=2)
    ax.set_ylim(-1, 1); ax.set_yticks([]); ax.set_xlim(-4.3, 4.3)
    ax.set_xlabel("z₁ (position along the line)")
    ax.set_title("New 1D dataset")
    ax.grid(False)
    fig.tight_layout()
    save(fig, "orthogonal_projection")


def swiss_roll():
    """Swiss roll: squashed by projection versus unrolled."""
    X, t = make_swiss_roll(n_samples=1500, noise=0.1, random_state=42)
    fig = plt.figure(figsize=(9.4, 3.3))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap="viridis", s=5)
    ax.view_init(10, -70)
    ax.set_xlabel("x₁", labelpad=-8); ax.set_ylabel("x₂", labelpad=-8); ax.set_zlabel("x₃", labelpad=-10)
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.set_title("Swiss roll (3D)")
    ax = fig.add_subplot(1, 3, 2)
    ax.scatter(X[:, 0], X[:, 1], c=t, cmap="viridis", s=5)
    ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
    ax.set_title("Project (drop x₃):\nlayers squashed together")
    ax = fig.add_subplot(1, 3, 3)
    ax.scatter(t, X[:, 1], c=t, cmap="viridis", s=5)
    ax.set_xlabel("z₁ (position along the roll)"); ax.set_ylabel("z₂")
    ax.set_title("Unroll the manifold:\nlayers kept apart")
    fig.tight_layout()
    save(fig, "swiss_roll_project_vs_unroll")


def pca_variance_axes():
    """One 2D cloud projected onto three candidate axes."""
    cov = np.array([[2.4, 1.3], [1.3, 0.9]])
    X = rng.multivariate_normal([0, 0], cov, 150)
    X -= X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X)
    c1, c2 = Vt[0], Vt[1]
    if c1[0] < 0:
        c1 = -c1
    if c2[1] < 0:
        c2 = -c2
    mid = (c1 + c2) / np.linalg.norm(c1 + c2)
    axes_def = [("c₁: first PC", c1, COLORS["blue"], "-"),
                ("in-between axis", mid, COLORS["orange"], "--"),
                ("c₂: second PC", c2, COLORS["red"], ":")]
    fig = plt.figure(figsize=(8.6, 3.8))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.15], hspace=1.0, wspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    ax.scatter(X[:, 0], X[:, 1], s=10, color=COLORS["gray"], alpha=0.6)
    for name, u, col, ls in axes_def:
        ax.plot([-3.6 * u[0], 3.6 * u[0]], [-3.6 * u[1], 3.6 * u[1]], color=col, ls=ls, label=name)
    ax.set_aspect("equal"); ax.set_xlim(-4, 4); ax.set_ylim(-3.2, 3.2)
    ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
    ax.set_title("Three candidate axes")
    ax.legend(loc="upper left", fontsize=9)
    for i, (name, u, col, ls) in enumerate(axes_def):
        a = fig.add_subplot(gs[i, 1])
        z = X @ u
        a.plot(z, np.zeros_like(z), "|", color=col, ms=14, mew=1)
        a.set_xlim(-4.2, 4.2); a.set_ylim(-1, 1); a.set_yticks([]); a.grid(False)
        a.set_title(f"projected onto {name.split(':')[0]}: variance = {z.var():.2f}", fontsize=10)
        if i == 2:
            a.set_xlabel("position along the axis")
    save(fig, "pca_variance_axes")


def mnist_figures():
    mnist = fetch_openml("mnist_784", as_frame=False)
    X_train = mnist.data[:60_000]
    pca = PCA().fit(X_train)
    cumsum = np.cumsum(pca.explained_variance_ratio_)
    d = int(np.argmax(cumsum >= 0.95)) + 1

    fig, ax = plt.subplots()
    ax.plot(np.arange(1, len(cumsum) + 1), cumsum, color=COLORS["blue"])
    ax.plot([d, d], [0, 0.95], color=COLORS["gray"], ls=":")
    ax.plot([0, d], [0.95, 0.95], color=COLORS["gray"], ls=":")
    ax.plot([d], [0.95], "o", color=COLORS["red"])
    ax.annotate(f"95% of the variance\nneeds d = {d}", (d, 0.95), xytext=(300, 0.62),
                arrowprops=dict(arrowstyle="->", color=COLORS["ink"]))
    ax.annotate("elbow: the curve\nstops growing fast", (60, cumsum[59]), xytext=(210, 0.3),
                arrowprops=dict(arrowstyle="->", color=COLORS["ink"]))
    ax.set_xlim(0, 784); ax.set_ylim(0, 1.02)
    ax.set_xlabel("number of dimensions d kept")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title("MNIST: explained variance versus number of dimensions")
    save(fig, "explained_variance_elbow")

    pca95 = PCA(n_components=0.95).fit(X_train)
    sample = X_train[[1, 3, 5, 7, 9, 11]]
    recovered = pca95.inverse_transform(pca95.transform(sample))
    fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.9))
    for j in range(6):
        for row, data in enumerate((sample, recovered)):
            ax = axes[row, j]
            ax.imshow(data[j].reshape(28, 28), cmap="binary")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
    axes[0, 0].set_ylabel("original\n784 features", rotation=0, ha="right", va="center")
    axes[1, 0].set_ylabel(f"recovered from\n{pca95.n_components_} features", rotation=0, ha="right", va="center")
    fig.suptitle("PCA compression keeping 95% of the variance, then inverse transform", fontsize=11)
    fig.tight_layout()
    save(fig, "pca_reconstruction")


def jl_min_dim():
    """Johnson-Lindenstrauss minimum dimension as a function of m and eps."""
    m = np.logspace(2, 7, 60)
    fig, ax = plt.subplots()
    for eps, col in [(0.1, COLORS["blue"]), (0.2, COLORS["orange"]), (0.5, COLORS["green"])]:
        ax.plot(m, johnson_lindenstrauss_min_dim(m, eps=eps), color=col, label=f"ε = {eps}")
    ax.plot([5000], [7300], "o", color=COLORS["red"])
    ax.annotate("m = 5,000, ε = 0.1:\nd ≥ 7,300", (5000, 7300), xytext=(3e4, 4300),
                arrowprops=dict(arrowstyle="->", color=COLORS["ink"]))
    ax.set_xscale("log")
    ax.set_xlabel("number of instances m (log scale)")
    ax.set_ylabel("minimum target dimensions d")
    ax.set_title("Johnson-Lindenstrauss minimum d: set by m and ε, not by n")
    ax.legend(loc="upper left")
    save(fig, "jl_min_dim")


def lle_figure():
    """LLE: local linear reconstruction, then the unrolled result."""
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
    # panel 1: a curled 1D manifold in 2D with one instance and its neighbours
    s = np.sqrt(np.linspace((1.5 * np.pi) ** 2, (4.2 * np.pi) ** 2, 34))  # roughly even spacing
    P = np.c_[s * np.cos(s), s * np.sin(s)] / 4
    i = 19
    nbrs = np.argsort(np.linalg.norm(P - P[i], axis=1))[1:5]
    ax = axes[0]
    ax.plot(P[:, 0], P[:, 1], "o", color=COLORS["gray"], ms=3.5, alpha=0.7)
    for j in nbrs:
        ax.plot([P[i, 0], P[j, 0]], [P[i, 1], P[j, 1]], color=COLORS["orange"], lw=1.5)
    ax.plot(P[nbrs, 0], P[nbrs, 1], "o", color=COLORS["orange"], ms=7, label="its k nearest neighbors")
    ax.plot(P[i, 0], P[i, 1], "o", color=COLORS["red"], ms=8, label="instance x⁽ⁱ⁾")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_ylim(P[:, 1].min() - 1.6, P[:, 1].max() + 0.3)
    ax.legend(loc="lower center", fontsize=8.5, ncol=1)
    ax.set_title("Step 1: weights rebuild x⁽ⁱ⁾\nfrom its neighbors", fontsize=10.5)
    # panel 2: same weights reused in the unrolled space
    z = s - s.min()
    ax = axes[1]
    ax.plot(z, np.zeros_like(z), "o", color=COLORS["gray"], ms=3.5, alpha=0.7)
    ax.plot(z[nbrs], np.zeros(4), "o", color=COLORS["orange"], ms=7)
    ax.plot(z[i], 0, "o", color=COLORS["red"], ms=8)
    ax.annotate("z⁽ⁱ⁾ placed so the same\nweights still rebuild it", (z[i], 0), xytext=(z[i], 0.55),
                ha="center", arrowprops=dict(arrowstyle="->", color=COLORS["ink"]), fontsize=9.5)
    ax.set_ylim(-1, 1); ax.set_yticks([]); ax.set_xticks([]); ax.grid(False)
    ax.set_xlabel("z₁ (low-dimensional coordinate)")
    ax.set_title("Step 2: weights fixed,\nfind low-dimensional positions", fontsize=10.5)
    # panel 3: real LLE output on the Swiss roll
    X, t = make_swiss_roll(n_samples=1000, noise=0.2, random_state=42)
    Z = LocallyLinearEmbedding(n_components=2, n_neighbors=10, random_state=42).fit_transform(X)
    ax = axes[2]
    ax.scatter(Z[:, 0], Z[:, 1], c=t, cmap="viridis", s=6)
    ax.set_xlabel("z₁"); ax.set_ylabel("z₂")
    ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.set_title("Result: Swiss roll unrolled by LLE\n(k = 10)", fontsize=10.5)
    fig.tight_layout()
    save(fig, "lle_steps")


def geodesic():
    """Straight-line distance versus distance along the neighbour graph."""
    s = np.linspace(1.5 * np.pi, 4.5 * np.pi, 46)
    P = np.c_[s * np.cos(s), s * np.sin(s)]
    a, b = 4, 35
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.plot(P[:, 0], P[:, 1], "-", color="#D1D5DB", lw=1.2, zorder=1)
    ax.plot(P[:, 0], P[:, 1], "o", color=COLORS["gray"], ms=4, zorder=2)
    ax.plot(P[a:b + 1, 0], P[a:b + 1, 1], "-", color=COLORS["blue"], lw=2.5, zorder=3,
            label="geodesic: shortest path through the\nnearest-neighbor graph (Isomap)")
    ax.plot([P[a, 0], P[b, 0]], [P[a, 1], P[b, 1]], "--", color=COLORS["red"], zorder=3,
            label="straight-line (Euclidean) distance (MDS)")
    ax.plot(P[[a, b], 0], P[[a, b], 1], "o", color=COLORS["ink"], ms=8, zorder=4)
    ax.text(P[a, 0] - 0.4, P[a, 1] + 0.9, "A", ha="right", fontsize=13)
    ax.text(P[b, 0] + 0.8, P[b, 1] - 0.4, "B", va="top", fontsize=13)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_ylim(P[:, 1].min() - 7.5, P[:, 1].max() + 1)
    ax.legend(loc="lower center", fontsize=9)
    ax.set_title("Close in space, far apart along the manifold")
    save(fig, "geodesic_vs_euclidean")


if __name__ == "__main__":
    curse_distance()
    orthogonal_projection()
    swiss_roll()
    pca_variance_axes()
    mnist_figures()
    jl_min_dim()
    lle_figure()
    geodesic()
