"""Figures for the chapter 3 flashcards (classification metrics).

Run with the repo's .venv:
    .venv/bin/python textbook/hands_on_ml/ch03-classification/figures/make_figures.py
The curves use synthetic classifier scores (two overlapping bell curves), not MNIST,
so the script runs in a second and needs no download.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch
from sklearn.metrics import precision_recall_curve, roc_curve, roc_auc_score

INK = COLORS["ink"]


def scores(n_neg, n_pos, seed=42, gap=2.0):
    """Synthetic decision scores: negatives around 0, positives around `gap`."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(n_neg, dtype=bool), np.ones(n_pos, dtype=bool)]
    s = np.r_[rng.normal(0.0, 1.0, n_neg), rng.normal(gap, 1.0, n_pos)]
    return y, s


# 1. k-fold cross-validation: which fold is held out in each round ------------
def kfold():
    k = 5
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    for r in range(k):
        for f in range(k):
            held = (f == r)
            ax.add_patch(Rectangle((f, k - 1 - r), 0.94, 0.72,
                                   facecolor=COLORS["orange"] if held else COLORS["sky"],
                                   edgecolor="white", alpha=1.0 if held else 0.55))
            ax.text(f + 0.47, k - 1 - r + 0.36, "evaluate" if held else "train",
                    ha="center", va="center", fontsize=10,
                    color=INK, fontweight="bold" if held else "normal")
        ax.text(-0.12, k - 1 - r + 0.36, f"Round {r + 1}", ha="right", va="center", fontsize=10.5)
        ax.text(k + 0.1, k - 1 - r + 0.36, f"→ score {r + 1}", ha="left", va="center", fontsize=10.5)
    for f in range(k):
        ax.text(f + 0.47, k + 0.02, f"Fold {f + 1}", ha="center", va="bottom", fontsize=10.5)
    ax.text(k / 2, -0.38, "Every instance is held out exactly once; the k scores are averaged.",
            ha="center", va="top", fontsize=10.5)
    ax.set_xlim(-1.25, k + 1.35)
    ax.set_ylim(-0.8, k + 0.5)
    ax.axis("off")
    ax.set_title("5-fold cross-validation of the training set")
    save(fig, "kfold")


# 2. The four cells of a binary confusion matrix ------------------------------
def confusion_matrix():
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    w = 1.5
    cells = [  # column, row, name, count, note, colour
        (0, 1, "True negatives (TN)", "53,892", "non-5s correctly rejected", COLORS["green"]),
        (1, 1, "False positives (FP)", "687", "non-5s flagged as 5s", COLORS["red"]),
        (0, 0, "False negatives (FN)", "1,891", "5s that were missed", COLORS["red"]),
        (1, 0, "True positives (TP)", "3,530", "5s correctly detected", COLORS["green"]),
    ]
    for c, y, name, count, note, colour in cells:
        x = c * w
        ax.add_patch(Rectangle((x, y), w - 0.04, 0.94, facecolor=colour, alpha=0.18, edgecolor=colour, linewidth=1.5))
        ax.text(x + w / 2, y + 0.72, name, ha="center", va="center", fontsize=10.5, fontweight="bold")
        ax.text(x + w / 2, y + 0.45, count, ha="center", va="center", fontsize=15)
        ax.text(x + w / 2, y + 0.18, note, ha="center", va="center", fontsize=9.5)
    ax.text(w / 2, 2.03, "Predicted: not 5", ha="center", va="bottom", fontsize=11)
    ax.text(1.5 * w, 2.03, "Predicted: 5", ha="center", va="bottom", fontsize=11)
    ax.text(-0.06, 1.47, "Actual:\nnot 5", ha="right", va="center", fontsize=11)
    ax.text(-0.06, 0.47, "Actual:\n5", ha="right", va="center", fontsize=11)
    ax.text(2 * w + 0.06, 0.47, "recall =\nTP / (TP + FN)\n= 65.1%", ha="left", va="center", fontsize=10, color=COLORS["blue"])
    ax.text(1.5 * w, -0.08, "precision = TP / (TP + FP) = 83.7%", ha="center", va="top", fontsize=10, color=COLORS["blue"])
    ax.set_xlim(-0.6, 2 * w + 0.95)
    ax.set_ylim(-0.3, 2.25)
    ax.axis("off")
    ax.set_title("Confusion matrix of the 5-detector (rows: actual, columns: predicted)")
    save(fig, "confusion_matrix")


# 3. Harmonic mean versus arithmetic mean -------------------------------------
def harmonic_mean():
    r = np.linspace(0.001, 1, 400)
    p = 1.0
    fig, ax = plt.subplots()
    ax.plot(r, (p + r) / 2, color=COLORS["gray"], linestyle="--", label="regular mean of precision and recall")
    ax.plot(r, 2 * p * r / (p + r), color=COLORS["blue"], label="harmonic mean (F1 score)")
    ax.plot([0.1, 0.1], [0.55, 2 * 0.1 / 1.1], "o", color=INK, markersize=5)
    ax.annotate("recall 10%: regular mean 0.55", (0.1, 0.55), xytext=(0.2, 0.42), fontsize=10,
                arrowprops=dict(arrowstyle="-", color=COLORS["gray"]))
    ax.annotate("recall 10%: F1 only 0.18", (0.1, 0.182), xytext=(0.2, 0.08), fontsize=10,
                arrowprops=dict(arrowstyle="-", color=COLORS["gray"]))
    ax.set_xlabel("recall (precision held at 100%)")
    ax.set_ylabel("combined score")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left")
    ax.set_title("The harmonic mean is dragged down by the lower value")
    save(fig, "harmonic_mean")


# 4. Instances ranked by score, with three thresholds (the book's Figure 3-4) --
def threshold_ranking():
    digits = [8, 7, 3, 9, 5, 2, 5, 5, 6, 5, 5, 5]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    for i, d in enumerate(digits):
        five = (d == 5)
        ax.add_patch(FancyBboxPatch((i + 0.08, 0.1), 0.84, 0.8, boxstyle="round,pad=0.02",
                                    facecolor=COLORS["blue"] if five else "white",
                                    edgecolor=COLORS["blue"] if five else COLORS["gray"], alpha=0.9 if five else 1))
        ax.text(i + 0.5, 0.5, str(d), ha="center", va="center", fontsize=15,
                color="white" if five else INK, fontweight="bold")
    ax.annotate("", xy=(12.3, -0.25), xytext=(-0.2, -0.25), arrowprops=dict(arrowstyle="->", color=INK))
    ax.text(6, -0.36, "decision score (low → high); everything right of the threshold is predicted positive",
            ha="center", va="top", fontsize=10)
    for x, top, label in [(5, 1.2, "low threshold\nprecision 6/8 = 75%\nrecall 6/6 = 100%"),
                          (7, 2.25, "middle threshold\nprecision 4/5 = 80%\nrecall 4/6 = 67%"),
                          (9, 1.2, "high threshold\nprecision 3/3 = 100%\nrecall 3/6 = 50%")]:
        ax.plot([x, x], [-0.05, top], color=COLORS["red"], linewidth=2)
        ax.text(x, top + 0.07, label, ha="center", va="bottom", fontsize=9.5, color=COLORS["red"])
    ax.set_xlim(-0.4, 12.5)
    ax.set_ylim(-0.75, 3.35)
    ax.axis("off")
    ax.set_title("Raising the threshold: precision goes up, recall goes down (blue = actual 5s)")
    save(fig, "threshold_ranking")


# 5. Precision and recall versus threshold, and precision versus recall -------
def precision_recall_tradeoff():
    y, s = scores(9000, 1000)
    prec, rec, thr = precision_recall_curve(y, s)
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.6))
    keep = (thr > -2) & (thr < 4.5)
    a.plot(thr[keep], prec[:-1][keep], color=COLORS["blue"], linestyle="--", label="precision")
    a.plot(thr[keep], rec[:-1][keep], color=COLORS["green"], label="recall")
    t = thr[(prec[:-1] >= 0.90).argmax()]
    a.axvline(t, color=INK, linestyle=":", linewidth=1.5)
    a.text(t + 0.1, 0.35, "lowest threshold\nwith 90% precision", fontsize=9.5)
    a.set_xlabel("decision threshold")
    a.set_ylabel("score")
    a.set_ylim(0, 1.02)
    a.legend(loc="center left")
    a.set_title("Both, as the threshold rises")
    b.plot(rec, prec, color=COLORS["blue"])
    i = (prec[:-1] >= 0.90).argmax()
    b.plot([rec[i]], [prec[i]], "o", color=INK)
    b.annotate("90% precision\ncosts recall", (rec[i], prec[i]), xytext=(0.12, 0.45), fontsize=9.5,
               arrowprops=dict(arrowstyle="-", color=COLORS["gray"]))
    b.text(0.97, 0.97, "ideal:\ntop right", ha="right", va="top", fontsize=9.5, color=COLORS["gray"])
    b.set_xlabel("recall")
    b.set_ylabel("precision")
    b.set_xlim(0, 1.02)
    b.set_ylim(0, 1.02)
    b.set_title("Precision/recall (PR) curve")
    fig.tight_layout()
    save(fig, "precision_recall_tradeoff")


# 6. ROC curve ----------------------------------------------------------------
def roc():
    y, s = scores(9000, 1000)
    fpr, tpr, _ = roc_curve(y, s)
    auc = roc_auc_score(y, s)
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.fill_between(fpr, tpr, color=COLORS["blue"], alpha=0.10)
    ax.plot(fpr, tpr, color=COLORS["blue"], label="classifier's ROC curve")
    ax.plot([0, 1], [0, 1], color=INK, linestyle=":", linewidth=1.5, label="random classifier (AUC 0.5)")
    ax.plot([0], [1], "o", color=COLORS["green"])
    ax.text(0.03, 0.985, "perfect classifier (AUC 1)", va="center", fontsize=9.5, color=COLORS["green"])
    ax.text(0.55, 0.42, f"shaded area = AUC = {auc:.2f}", fontsize=10, color=COLORS["blue"], ha="center")
    ax.annotate("high threshold", (fpr[5], tpr[5]), xytext=(0.12, 0.08), fontsize=9.5,
                arrowprops=dict(arrowstyle="->", color=COLORS["gray"]))
    ax.annotate("low threshold", (1, 1), xytext=(0.68, 0.84), fontsize=9.5,
                arrowprops=dict(arrowstyle="->", color=COLORS["gray"]))
    ax.set_xlabel("false positive rate = FP / (FP + TN)")
    ax.set_ylabel("true positive rate (recall)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0, 1.04)
    ax.legend(loc="lower right")
    ax.set_title("ROC curve: one point per threshold")
    save(fig, "roc_curve")


# 7. Same classifier, balanced versus rare positives: ROC barely moves, PR does
def roc_vs_pr():
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.7))
    for (n_neg, n_pos, label, colour, style) in [(20000, 20000, "50% positives", COLORS["gray"], "--"),
                                                 (39600, 400, "1% positives", COLORS["red"], "-")]:
        y, s = scores(n_neg, n_pos, seed=7)
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        a.plot(fpr, tpr, color=colour, linestyle=style, label=f"{label} (AUC {roc_auc_score(y, s):.2f})")
        b.plot(rec[:-1], prec[:-1], color=colour, linestyle=style, label=label)
    a.plot([0, 1], [0, 1], color=INK, linestyle=":", linewidth=1.2)
    a.set_xlabel("false positive rate")
    a.set_ylabel("true positive rate (recall)")
    a.set_title("ROC curve: looks the same")
    a.legend(loc="lower right")
    b.set_xlabel("recall")
    b.set_ylabel("precision")
    b.set_xlim(0, 1.02)
    b.set_ylim(0, 1.02)
    b.set_title("PR curve: exposes the false positives")
    b.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "roc_vs_pr_rare_positives")


# 8. One-versus-the-rest and one-versus-one for 4 classes ----------------------
def ovr_vs_ovo():
    classes = ["A", "B", "C", "D"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.6))

    def box(ax, x, y, text, colour):
        ax.add_patch(FancyBboxPatch((x, y), 1.9, 0.5, boxstyle="round,pad=0.03", facecolor=colour, alpha=0.2,
                                    edgecolor=colour))
        ax.text(x + 0.95, y + 0.25, text, ha="center", va="center", fontsize=10)

    for i, c in enumerate(classes):
        box(a, 0.05 + (i % 2) * 2.1, 2.3 - (i // 2) * 0.8, f"{c} vs not-{c}", COLORS["blue"])
    a.text(2.05, 0.95, "N = 4 classifiers, each trained on\nthe whole training set.\nPredict the class with the highest score.",
           ha="center", va="top", fontsize=10)
    a.set_title("One-versus-the-rest (OvR)")
    pairs = [(x, y) for i, x in enumerate(classes) for y in classes[i + 1:]]
    for i, (x, y) in enumerate(pairs):
        box(b, 0.05 + (i % 2) * 2.1, 2.6 - (i // 2) * 0.65, f"{x} vs {y}", COLORS["orange"])
    b.text(2.05, 0.95, "N × (N − 1) / 2 = 6 classifiers, each trained\nonly on its two classes' instances.\nPredict the class that wins the most duels.",
           ha="center", va="top", fontsize=10)
    b.set_title("One-versus-one (OvO)")
    for ax in (a, b):
        ax.set_xlim(-0.2, 4.3)
        ax.set_ylim(-0.1, 3.3)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "ovr_vs_ovo")


# 9. Raw counts versus row-normalized confusion matrix -------------------------
def cm_normalized():
    labels = ["3", "5", "8"]
    cm = np.array([[900, 40, 60], [45, 410, 45], [20, 30, 950]])
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 3.7))
    for ax, data, fmt, title in [(a, cm, "{:d}", "Raw counts"), (b, norm, "{:.0%}", 'Divided by row sums (normalize="true")')]:
        ax.imshow(data, cmap="Blues", vmin=0)
        for i in range(3):
            for j in range(3):
                v = data[i, j]
                ax.text(j, i, fmt.format(int(v) if fmt == "{:d}" else v), ha="center", va="center", fontsize=12,
                        color="white" if v > data.max() * 0.6 else INK)
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), labels)
        ax.set_xlabel("predicted class")
        ax.set_ylabel("actual class")
        ax.set_title(title)
        ax.grid(False)
    fig.text(0.5, 0.0, "The 5s' diagonal cell looks pale on the left because there are fewer 5s (500 vs 1,000);\n"
             "the right panel shows it is also the worst-classified class (82% correct).", ha="center", va="top", fontsize=10)
    fig.tight_layout()
    save(fig, "cm_normalized")


kfold()
confusion_matrix()
harmonic_mean()
threshold_ranking()
precision_recall_tradeoff()
roc()
roc_vs_pr()
ovr_vs_ovo()
cm_normalized()
