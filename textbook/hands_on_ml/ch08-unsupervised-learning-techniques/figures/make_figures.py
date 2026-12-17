"""Figures for the chapter 8 flashcards (unsupervised learning techniques).

Run with the repo's .venv:
    .venv/bin/python textbook/hands_on_ml/ch08-unsupervised-learning-techniques/figures/make_figures.py
The datasets are the synthetic ones the book uses (blobs, ellipsoidal blobs, moons).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Ellipse
from scipy.stats import norm
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

PALETTE = [COLORS[c] for c in ("blue", "orange", "green", "purple", "sky", "red")]


def blobs():
    """The book's five-blob dataset."""
    centers = np.array([[0.2, 2.3], [-1.5, 2.3], [-2.8, 1.8], [-2.8, 2.8], [-2.8, 1.3]])
    std = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
    X, _ = make_blobs(n_samples=2000, centers=centers, cluster_std=std, random_state=7)
    return X


def ellipses_data():
    """The book's three ellipsoidal clusters (weights 0.4, 0.4, 0.2)."""
    X1, _ = make_blobs(n_samples=1000, centers=((4, -4), (0, 0)), random_state=42)
    X1 = X1.dot(np.array([[0.374, 0.95], [0.732, 0.598]]))
    X2, _ = make_blobs(n_samples=250, centers=1, random_state=42)
    return np.r_[X1, X2 + [6, -8]]


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)


def kmeans_steps():
    """Assign / update alternation from a random start."""
    rng = np.random.default_rng(3)
    X, _ = make_blobs(n_samples=240, centers=[[-2, 0], [1.2, 1.6], [1.5, -1.6]],
                      cluster_std=0.6, random_state=1)
    cents = X[rng.choice(len(X), 3, replace=False)]
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 2.9))

    def draw(ax, labels, c, title, old=None):
        if labels is None:
            ax.scatter(X[:, 0], X[:, 1], s=8, color=COLORS["gray"], alpha=0.6)
        else:
            for j in range(3):
                ax.scatter(*X[labels == j].T, s=8, color=PALETTE[j], alpha=0.6)
        if old is not None:
            for j in range(3):
                ax.annotate("", xy=c[j], xytext=old[j],
                            arrowprops=dict(arrowstyle="->", color=COLORS["ink"], lw=1.4))
        for j in range(3):
            ax.scatter(*c[j], marker="X", s=150, color=PALETTE[j], edgecolor=COLORS["ink"], linewidth=1.3, zorder=5)
        ax.set_title(title, fontsize=10.5); bare(ax); ax.set_aspect("equal")

    assign = lambda c: np.linalg.norm(X[:, None] - c[None], axis=2).argmin(axis=1)
    update = lambda lab, c: np.array([X[lab == j].mean(axis=0) if (lab == j).any() else c[j] for j in range(3)])
    draw(axes[0], None, cents, "0. Random centroids (X)")
    lab = assign(cents)
    draw(axes[1], lab, cents, "1. Assign each instance\nto its closest centroid")
    new = update(lab, cents)
    draw(axes[2], lab, new, "2. Move each centroid to\nthe mean of its instances", old=cents)
    for _ in range(20):
        lab = assign(new); new = update(lab, new)
    draw(axes[3], lab, new, "Repeat 1 and 2 until the\ncentroids stop moving")
    fig.tight_layout()
    save(fig, "kmeans_steps")


def kmeans_choose_k():
    X = blobs()
    ks = range(2, 9)
    models = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X) for k in ks]
    inertias = [m.inertia_ for m in models]
    sil = [silhouette_score(X, m.labels_) for m in models]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    ax = axes[0]
    ax.plot(ks, inertias, "o-", color=COLORS["blue"])
    ax.annotate("elbow", (4, inertias[2]), xytext=(5, inertias[2] + 350),
                arrowprops=dict(arrowstyle="->", color=COLORS["ink"]))
    ax.set_xlabel("number of clusters k"); ax.set_ylabel("inertia")
    ax.set_title("Inertia always falls as k grows", fontsize=11)
    ax = axes[1]
    ax.plot(ks, sil, "o-", color=COLORS["orange"])
    ax.set_xlabel("number of clusters k"); ax.set_ylabel("silhouette score")
    ax.set_title("Silhouette score peaks at a good k", fontsize=11)
    fig.tight_layout()
    save(fig, "kmeans_choose_k")


def silhouette_ab():
    rng = np.random.default_rng(5)
    A = rng.normal([0, 0], 0.45, (14, 2))
    B = rng.normal([3.2, 0.4], 0.45, (14, 2))
    C = rng.normal([1.4, 3.3], 0.45, (14, 2))
    p = A[np.argmax(A[:, 0])]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for q in A:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=COLORS["blue"], lw=0.8, alpha=0.6)
    for q in B:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=COLORS["orange"], lw=0.8, alpha=0.6)
    ax.scatter(*A.T, color=COLORS["blue"], s=28, label="own cluster")
    ax.scatter(*B.T, color=COLORS["orange"], s=28, label="next closest cluster")
    ax.scatter(*C.T, color=COLORS["gray"], s=28, label="a farther cluster (ignored)")
    ax.scatter(*p, color=COLORS["red"], s=90, zorder=5, edgecolor=COLORS["ink"], label="the instance")
    ax.text(-0.9, -1.3, "a = mean distance to\nits own cluster", color=COLORS["blue"], ha="center", va="top")
    ax.text(3.6, -1.0, "b = mean distance to the\nnext closest cluster", color="#9A6A00", ha="center", va="top")
    ax.set_xlim(-3.2, 6.2); ax.set_ylim(-2.4, 4.6)
    ax.set_aspect("equal"); ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=9)
    ax.set_title("Silhouette coefficient = (b − a) / max(a, b)")
    save(fig, "silhouette_ab")


def gm_ellipses(ax, gm, color=COLORS["ink"]):
    for mean, cov in zip(gm.means_, gm.covariances_):
        vals, vecs = np.linalg.eigh(cov)
        angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        for nsig in (1, 2):
            ax.add_patch(Ellipse(mean, 2 * nsig * np.sqrt(vals[1]), 2 * nsig * np.sqrt(vals[0]), angle=angle,
                                 fill=False, edgecolor=color, lw=1.3))


def kmeans_vs_gmm():
    X = ellipses_data()
    km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
    gm = GaussianMixture(n_components=3, n_init=10, random_state=42).fit(X)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5), sharey=True)
    for ax, labels, title in [(axes[0], km.labels_, "k-means: assigns by distance to centroid,\nso it cuts the stretched clusters"),
                              (axes[1], gm.predict(X), "Gaussian mixture: learns each cluster's\nshape, size and orientation")]:
        for j in range(3):
            ax.scatter(*X[labels == j].T, s=5, color=PALETTE[j], alpha=0.6)
        ax.set_title(title, fontsize=10.5); ax.set_xlabel("x₁")
    axes[0].scatter(*km.cluster_centers_.T, marker="X", s=140, color="white", edgecolor=COLORS["ink"], linewidth=1.5, zorder=5)
    gm_ellipses(axes[1], gm)
    axes[0].set_ylabel("x₂")
    fig.tight_layout()
    save(fig, "kmeans_vs_gmm")


def dbscan_concepts():
    eps = 1.0
    core = np.array([[0, 0], [0.7, 0.25], [1.4, 0.1], [2.05, 0.4], [0.45, -0.6], [1.15, -0.55], [1.85, -0.4]])
    border = np.array([[2.9, 0.8], [-0.85, 0.3]])
    everyone = np.r_[core, border, [[4.6, -1.3]]]
    counts = (np.linalg.norm(everyone[:, None] - everyone[None], axis=2) <= eps).sum(axis=1)
    assert (counts[:len(core)] >= 4).all() and (counts[len(core):] < 4).all(), counts
    anomaly = np.array([[4.6, -1.3]])
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for p in core:
        ax.add_patch(Circle(p, eps, facecolor=COLORS["blue"], alpha=0.07, edgecolor="none"))
    ax.add_patch(Circle(core[3], eps, fill=False, edgecolor=COLORS["blue"], ls="--", lw=1.3))
    ax.add_patch(Circle(border[0], eps, fill=False, edgecolor=COLORS["orange"], ls="--", lw=1.3))
    ax.add_patch(Circle(anomaly[0], eps, fill=False, edgecolor=COLORS["red"], ls="--", lw=1.3))
    ax.scatter(*core.T, s=70, color=COLORS["blue"], zorder=4, label="core instance: at least min_samples = 4\ninstances within ε (itself included)")
    ax.scatter(*border.T, s=70, color=COLORS["orange"], zorder=4, label="not core, but within ε of a core\ninstance: joins that cluster")
    ax.scatter(*anomaly.T, s=90, marker="x", color=COLORS["red"], zorder=4, linewidths=2.5, label="not core, no core instance\nwithin ε: anomaly (label −1)")
    ax.annotate("", xy=anomaly[0] + [eps, 0], xytext=anomaly[0], arrowprops=dict(arrowstyle="<->", color=COLORS["ink"]))
    ax.text(anomaly[0][0] + eps / 2, anomaly[0][1] + 0.1, "ε", ha="center", fontsize=13)
    ax.set_xlim(-2.2, 6.2); ax.set_ylim(-2.6, 2.2); ax.set_aspect("equal"); ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), fontsize=9, ncol=1)
    ax.set_title("DBSCAN: dashed circles are ε-neighborhoods")
    save(fig, "dbscan_concepts")


def dbscan_eps():
    X, _ = make_moons(n_samples=1000, noise=0.05, random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2), sharey=True)
    for ax, eps in zip(axes, (0.05, 0.2)):
        db = DBSCAN(eps=eps, min_samples=5).fit(X)
        lab = db.labels_
        n_clusters = lab.max() + 1
        cmap = plt.get_cmap("tab10")
        for j in range(n_clusters):
            ax.scatter(*X[lab == j].T, s=8, color=cmap(j % 10))
        ax.scatter(*X[lab == -1].T, s=28, marker="x", color=COLORS["red"], linewidths=1.2)
        ax.set_title(f"eps = {eps}: {n_clusters} clusters, {(lab == -1).sum()} anomalies (red ×)", fontsize=10.5)
        ax.set_xlabel("x₁")
    axes[0].set_ylabel("x₂")
    fig.tight_layout()
    save(fig, "dbscan_eps")


def covariance_types():
    def ell(ax, mean, w, h, angle, col):
        ax.add_patch(Ellipse(mean, w, h, angle=angle, facecolor=col, alpha=0.25, edgecolor=col, lw=1.8))
        ax.plot(*mean, "+", color=col, ms=9, mew=2)
    specs = {
        '"spherical"\nround, any diameter': [((-2, 1.5), 1.6, 1.6, 0), ((1.6, 1.8), 3.0, 3.0, 0), ((0, -1.8), 2.2, 2.2, 0)],
        '"diag"\naxes parallel to coordinates': [((-2, 1.5), 2.6, 1.2, 0), ((1.8, 1.6), 1.2, 3.0, 0), ((0, -1.9), 3.4, 1.6, 0)],
        '"tied"\none shared shape': [((-2, 1.5), 3.0, 1.3, 35), ((1.8, 1.4), 3.0, 1.3, 35), ((0, -1.8), 3.0, 1.3, 35)],
        '"full" (default)\nany shape, size, orientation': [((-2, 1.5), 3.0, 1.0, 60), ((1.8, 1.6), 2.6, 2.0, -30), ((0, -1.8), 3.6, 1.2, 10)],
    }
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.0))
    for ax, (title, items) in zip(axes, specs.items()):
        for (mean, w, h, angle), col in zip(items, PALETTE):
            ell(ax, mean, w, h, angle, col)
        ax.set_xlim(-4, 4); ax.set_ylim(-4, 4); ax.set_aspect("equal"); bare(ax)
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    save(fig, "covariance_types")


def gmm_density_anomalies():
    X = ellipses_data()
    gm = GaussianMixture(n_components=3, n_init=10, random_state=42).fit(X)
    xx, yy = np.meshgrid(np.linspace(-6.5, 10, 300), np.linspace(-11.5, 6, 300))
    Z = -gm.score_samples(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    dens = gm.score_samples(X)
    anomalies = X[dens < np.percentile(dens, 2)]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.contourf(xx, yy, Z, norm=LogNorm(vmin=1.0, vmax=30.0), levels=np.logspace(0, 2, 12), cmap="Blues_r", alpha=0.75)
    ax.scatter(*X.T, s=3, color=COLORS["ink"], alpha=0.5)
    ax.scatter(*anomalies.T, marker="*", s=70, color=COLORS["red"], zorder=4, label="lowest 2% of densities: flagged as anomalies")
    ax.scatter(*gm.means_.T, marker="X", s=150, color="white", edgecolor=COLORS["ink"], linewidth=1.5, zorder=5, label="cluster means μ")
    ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.grid(False)
    ax.set_ylim(-11.5, 6)
    ax.legend(loc="lower left", fontsize=9, frameon=True, facecolor="white", framealpha=0.9)
    ax.set_title("Gaussian mixture density (darker = denser)")
    save(fig, "gmm_density_anomalies")


def em_responsibilities():
    x = np.linspace(-5, 8, 500)
    w1, w2 = 0.6, 0.4
    p1, p2 = w1 * norm.pdf(x, 0, 1.2), w2 * norm.pdf(x, 3.5, 1.0)
    r1 = p1 / (p1 + p2)
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    ax = axes[0]
    ax.plot(x, p1, color=COLORS["blue"], label="cluster 1: weight ϕ⁽¹⁾ × its Gaussian")
    ax.plot(x, p2, color=COLORS["orange"], label="cluster 2: weight ϕ⁽²⁾ × its Gaussian")
    ax.plot(x, p1 + p2, color=COLORS["gray"], ls="--", lw=1.5, label="mixture density (sum)")
    ax.set_ylabel("density"); ax.set_ylim(0, 0.33)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title("Expectation step: share out each instance between the clusters", fontsize=11)
    ax = axes[1]
    ax.plot(x, r1, color=COLORS["blue"], label="responsibility of cluster 1")
    ax.plot(x, 1 - r1, color=COLORS["orange"], label="responsibility of cluster 2")
    ax.axhline(0.5, color=COLORS["gray"], ls=":", lw=1)
    ax.set_xlabel("instance position x"); ax.set_ylabel("responsibility")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="center right", fontsize=8.5)
    fig.tight_layout()
    save(fig, "em_responsibilities")


def pdf_vs_likelihood():
    """The book's toy model: two Gaussians at -4 and +1 sharing a standard deviation theta."""
    xs = np.linspace(-6, 4, 501)   # the book's toy model lives on this range
    thetas = np.linspace(1, 2, 501)
    raw = lambda x, t: 2 * norm.pdf(x, 1.0, t) + norm.pdf(x, -4.0, t)
    f = lambda x, t: raw(x, t) / (raw(xs[:, None], np.atleast_1d(t)).sum(axis=0) * (xs[1] - xs[0]))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    ax = axes[0]
    y = np.array([f(x, 1.3)[0] for x in xs])
    ax.plot(xs, y, color=COLORS["blue"])
    mask = (xs >= -2) & (xs <= 2)
    ax.fill_between(xs[mask], y[mask], color=COLORS["blue"], alpha=0.25)
    ax.annotate("area = probability that\nx falls between −2 and 2", (-1.0, 0.03), xytext=(-5.9, 0.19),
                arrowprops=dict(arrowstyle="->", color=COLORS["ink"]), fontsize=9.5)
    ax.set_xlim(-6.2, 4.2); ax.set_ylim(0, 0.245)
    ax.set_xlabel("outcome x"); ax.set_ylabel("f(x; θ = 1.3)")
    ax.set_title("PDF: θ fixed, a function of x", fontsize=11)
    ax = axes[1]
    L = f(2.5, thetas)
    i = L.argmax()
    ax.plot(thetas, L, color=COLORS["orange"])
    ax.plot([thetas[i], thetas[i]], [L.min() - 0.004, L[i]], color=COLORS["red"], ls=":")
    ax.plot(thetas[i], L[i], "o", color=COLORS["red"])
    ax.annotate(f"maximum likelihood\nestimate θ̂ ≈ {thetas[i]:.2f}", (thetas[i], L[i]), xytext=(1.25, L[i] - 0.011),
                arrowprops=dict(arrowstyle="->", color=COLORS["ink"]), fontsize=9.5, va="top")
    ax.set_ylim(L.min() - 0.004, L[i] + 0.004)
    ax.set_xlabel("parameter θ"); ax.set_ylabel("ℒ(θ | x = 2.5)")
    ax.set_title("Likelihood: x fixed, a function of θ", fontsize=11)
    fig.tight_layout()
    save(fig, "pdf_vs_likelihood")


def bic_aic_vs_k():
    X = ellipses_data()
    ks = range(1, 9)
    gms = [GaussianMixture(n_components=k, n_init=10, random_state=42).fit(X) for k in ks]
    fig, ax = plt.subplots()
    ax.plot(ks, [g.bic(X) for g in gms], "o-", color=COLORS["blue"], label="BIC")
    ax.plot(ks, [g.aic(X) for g in gms], "s--", color=COLORS["orange"], label="AIC")
    best = gms[2].bic(X)
    ax.annotate("minimum: k = 3", (3, best), xytext=(3.6, best + 550),
                arrowprops=dict(arrowstyle="->", color=COLORS["ink"]))
    ax.set_xlabel("number of clusters k"); ax.set_ylabel("information criterion (lower is better)")
    ax.set_title("Choosing k for a Gaussian mixture")
    ax.legend(loc="upper center")
    save(fig, "bic_aic_vs_k")


def isolation_forest():
    rng = np.random.default_rng(11)
    X = np.r_[rng.normal(0, 0.8, (120, 2)), [[3.6, 3.2]]]
    lo, hi = np.array([-3.0, -3.0]), np.array([4.5, 4.5])

    def isolate(target, seed):
        r = np.random.default_rng(seed)
        idx = np.arange(len(X)); box_lo, box_hi = lo.copy(), hi.copy(); cuts = []
        while len(idx) > 1:
            pts = X[idx]
            f = r.integers(2)
            a, b = pts[:, f].min(), pts[:, f].max()
            if a == b:
                continue
            t = r.uniform(a, b)
            cuts.append((f, t, box_lo.copy(), box_hi.copy()))
            if X[target, f] < t:
                idx = idx[pts[:, f] < t]; box_hi[f] = t
            else:
                idx = idx[pts[:, f] >= t]; box_lo[f] = t
        return cuts

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7))
    inlier = int(np.argmin(np.linalg.norm(X[:-1], axis=1)))
    for ax, target, name, seed in [(axes[0], len(X) - 1, "Anomaly", 3), (axes[1], inlier, "Normal instance", 6)]:
        cuts = isolate(target, seed)
        ax.scatter(*X.T, s=8, color=COLORS["gray"], alpha=0.7)
        for f, t, blo, bhi in cuts:
            if f == 0:
                ax.plot([t, t], [blo[1], bhi[1]], color=COLORS["blue"], lw=1.1)
            else:
                ax.plot([blo[0], bhi[0]], [t, t], color=COLORS["blue"], lw=1.1)
        ax.scatter(*X[target], s=80, color=COLORS["red"], zorder=5, edgecolor=COLORS["ink"])
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); bare(ax); ax.set_aspect("equal")
        ax.set_title(f"{name}: isolated after {len(cuts)} random splits", fontsize=10.5)
    fig.tight_layout()
    save(fig, "isolation_forest")


if __name__ == "__main__":
    kmeans_steps()
    kmeans_choose_k()
    silhouette_ab()
    kmeans_vs_gmm()
    dbscan_concepts()
    dbscan_eps()
    covariance_types()
    gmm_density_anomalies()
    em_responsibilities()
    pdf_vs_likelihood()
    bic_aic_vs_k()
    isolation_forest()
