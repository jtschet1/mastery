"""Figures for the chapter 14 flashcards (written by Claude, not the book's figures).

Run: .venv/bin/python textbook/hands_on_ml/ch14-nlp-with-rnns-and-attention/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle

INK = COLORS["ink"]
GRAY = COLORS["gray"]
LIGHT = {"blue": "#DCEBF7", "orange": "#FBEBC8", "green": "#D5F0E6", "red": "#F8DCCB",
         "purple": "#F3DDE9", "gray": "#ECEEF1"}


def canvas(w, h, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, cx, cy, w, h, text, color="blue", fs=10, tc=None):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=LIGHT[color], ec=COLORS[color], lw=1.5, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=4, color=tc or INK)


def arrow(ax, p, q, color=INK, lw=1.5, ls="-", head=True, z=2):
    ax.annotate("", xy=q, xytext=p, zorder=z,
                arrowprops=dict(arrowstyle="-|>" if head else "-", color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=12))


def cells(ax, x0, y, chars, color, w=0.6, h=0.6, fs=10.5):
    for k, ch in enumerate(chars):
        ax.add_patch(Rectangle((x0 + k * w, y), w, h, fc=LIGHT[color], ec=COLORS[color], lw=1.1))
        ax.text(x0 + (k + 0.5) * w, y + h / 2, ch, ha="center", va="center", fontsize=fs, family="DejaVu Sans Mono")


# 1. Next-character targets are the inputs shifted by one ---------------------------------------
text = "to be or not to be".replace(" ", "_")
fig, ax = canvas(13.6, 3.6, (7.6, 2.3))
cells(ax, 2.4, 0.5, text[:-1], "blue")
cells(ax, 2.4, 2.2, text[1:], "red")
for k in range(len(text) - 1):
    arrow(ax, (2.7 + 0.6 * k, 1.15), (2.7 + 0.6 * k, 2.15), color=GRAY, lw=1)
ax.text(2.2, 0.8, "input window", ha="right", va="center", fontsize=10, color=COLORS["blue"])
ax.text(2.2, 2.5, "target", ha="right", va="center", fontsize=10, color=COLORS["red"])
ax.text(8.0, 3.2, "at every position the model must predict the character that comes next", ha="center",
        fontsize=9.5, color=GRAY)
ax.text(12.8, 0.8, "_ = space", fontsize=8.5, color=GRAY, va="center")
save(fig, "shifted_targets")


# 2. An embedding layer is a table lookup ---------------------------------------------------------
E = [["0.34", "0.13", "0.23"], ["…", "…", "…"], ["2.21", "−0.64", "0.46"],
     ["0.27", "0.53", "0.81"], ["…", "…", "…"]]
fig, ax = canvas(13.0, 5.2, (7.4, 3.0))
x0, y0, cw, chh = 4.2, 0.6, 1.25, 0.7
pick = {3: "orange", 2: "green"}
for r in range(5):
    y = y0 + (4 - r) * chh
    col = pick.get(r)
    for c in range(3):
        ax.add_patch(Rectangle((x0 + c * cw, y), cw, chh, fc=LIGHT[col] if col else "white",
                               ec=COLORS[col] if col else "#9CA3AF", lw=1.2, zorder=3 if col else 2))
        ax.text(x0 + (c + 0.5) * cw, y + chh / 2, E[r][c], ha="center", va="center", fontsize=10, zorder=4)
    ax.text(x0 - 0.2, y + chh / 2, f"row {r}", ha="right", va="center", fontsize=9.5, color=GRAY)
ax.text(x0 + 1.5 * cw, y0 + 5 * chh + 0.3, "embedding matrix (5 categories × 3 dimensions)", ha="center",
        fontsize=10)
ax.text(1.2, 3.75, "token IDs", ha="center", fontsize=10)
box(ax, 0.8, 3.05, 0.7, 0.7, "3", color="orange", fs=11)
box(ax, 1.6, 3.05, 0.7, 0.7, "2", color="green", fs=11)
arrow(ax, (0.8, 2.68), (x0 - 1.15, y0 + 1.5 * chh), color=COLORS["orange"])
arrow(ax, (1.6, 2.68), (x0 - 1.15, y0 + 2.5 * chh - 0.1), color=COLORS["green"])
ox = 9.1
ax.text(ox + 1.5 * cw, 3.75, "output: one vector per ID", ha="center", fontsize=10)
for i, r in enumerate([3, 2]):
    y = 2.7 - i * (chh + 0.15)
    for c in range(3):
        ax.add_patch(Rectangle((ox + c * cw, y), cw, chh, fc=LIGHT[pick[r]], ec=COLORS[pick[r]], lw=1.2))
        ax.text(ox + (c + 0.5) * cw, y + chh / 2, E[r][c], ha="center", va="center", fontsize=10)
    arrow(ax, (x0 + 3 * cw + 0.1, y0 + (4 - r) * chh + chh / 2), (ox - 0.1, y + chh / 2), color=COLORS[pick[r]])
save(fig, "embedding_lookup")


# 3. Word embeddings: directions can carry meaning (illustrative 2D sketch) ---------------------
pts = {"man": (1.0, 1.0), "woman": (1.7, 2.3), "king": (3.2, 1.4), "queen": (3.9, 2.7)}
fig, ax = plt.subplots(figsize=(6.0, 3.6))
for name, (x, y) in pts.items():
    ax.plot(x, y, "o", color=COLORS["blue"], ms=7)
    ax.text(x + 0.1, y - 0.22, name, fontsize=11)
for a, b in [("man", "woman"), ("king", "queen")]:
    ax.annotate("", xy=pts[b], xytext=pts[a], arrowprops=dict(arrowstyle="-|>", color=COLORS["red"], lw=1.8,
                                                              shrinkA=5, shrinkB=5))
for a, b in [("man", "king"), ("woman", "queen")]:
    ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=GRAY, ls=":", lw=1.2)
ax.text(0.55, 1.75, "same offset", color=COLORS["red"], fontsize=9.5)
ax.text(2.4, 0.55, "king − man + woman lands near queen", fontsize=10, color=GRAY)
ax.set_xlim(0.2, 4.9)
ax.set_ylim(0.3, 3.2)
ax.set_xlabel("embedding dimension 1")
ax.set_ylabel("embedding dimension 2")
ax.set_xticks([])
ax.set_yticks([])
ax.set_title("Illustrative sketch: similar offsets between related word pairs")
fig.tight_layout()
save(fig, "word_analogy")


# 4. Temperature reshapes the next-token distribution ---------------------------------------------
logits = np.array([3.0, 2.0, 1.0, 0.0, -1.0])
toks = ["e", "a", "o", "i", "z"]
fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.9), sharey=True)
for ax, T, sub in zip(axs, [0.3, 1.0, 5.0], ["low: nearly greedy", "the model's own", "high: nearly uniform"]):
    p = np.exp(logits / T)
    p /= p.sum()
    ax.set_axisbelow(True)
    ax.bar(toks, p, color=COLORS["blue"])
    for k, v in enumerate(p):
        ax.text(k, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.set_title(f"temperature {T:g}\n{sub}", fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("candidate next token")
axs[0].set_ylabel("probability")
fig.tight_layout()
save(fig, "temperature")


# 5. Padding and the attention mask ---------------------------------------------------------------
seqs = [["what", "a", "great", "movie", "!"], ["loved", "it"], ["not", "my", "thing", "."]]
fig, ax = canvas(13.4, 4.9, (7.6, 2.9))
w, h = 1.35, 0.6
for r, s in enumerate(seqs):
    y = 3.4 - r * 0.95
    for k in range(5):
        real = k < len(s)
        ax.add_patch(Rectangle((1.0 + k * w, y), w, h, fc=LIGHT["blue"] if real else LIGHT["gray"],
                               ec=COLORS["blue"] if real else "#9CA3AF", lw=1.1))
        ax.text(1.0 + (k + 0.5) * w, y + h / 2, s[k] if real else "<pad>", ha="center", va="center",
                fontsize=9.5, color=INK if real else GRAY)
        ax.text(8.7 + k * 0.5, y + h / 2, "1" if real else "0", ha="center", va="center", fontsize=10.5,
                color=COLORS["blue"] if real else GRAY, family="DejaVu Sans Mono")
    ax.text(12.4, y + h / 2, str(len(s)), ha="center", va="center", fontsize=10.5)
ax.text(1.0 + 2.5 * w, 4.4, "padded batch of tokens", ha="center", fontsize=10)
ax.text(9.7, 4.4, "attention mask", ha="center", fontsize=10)
ax.text(12.4, 4.4, "length", ha="center", fontsize=10)
ax.text(6.7, 0.75, "length = sum of the mask row; a packed sequence uses the lengths\n"
        "so the recurrent layer stops at each sequence's real end", ha="center", va="center", fontsize=9.5,
        color=GRAY)
save(fig, "padding_mask")


# 6. A bidirectional recurrent layer --------------------------------------------------------------
words = ["the", "right", "arm"]
fig, ax = canvas(11.6, 6.0, (6.6, 3.5))
for k, wd in enumerate(words):
    cx = 4.4 + 2.6 * k
    ax.text(cx, 0.35, wd, ha="center", fontsize=11)
    box(ax, cx, 1.9, 1.7, 0.75, "forward", color="blue", fs=9.5)
    box(ax, cx, 3.3, 1.7, 0.75, "backward", color="orange", fs=9.5)
    arrow(ax, (cx - 0.35, 0.75), (cx - 0.35, 1.5), color=GRAY, lw=1.2)
    ax.plot([cx + 0.2, cx + 0.2, cx + 1.05, cx + 1.05, cx + 0.5], [0.75, 0.95, 0.95, 2.6, 2.6], color=GRAY,
            lw=1.2, zorder=1)
    arrow(ax, (cx + 0.5, 2.6), (cx + 0.5, 2.9), color=GRAY, lw=1.2)
    box(ax, cx, 4.85, 2.1, 0.7, "concatenate", color="green", fs=9.5)
    arrow(ax, (cx - 0.5, 2.28), (cx - 0.5, 4.48), color=COLORS["blue"], z=5)
    arrow(ax, (cx + 0.1, 3.68), (cx + 0.1, 4.48), color=COLORS["orange"])
    arrow(ax, (cx, 5.2), (cx, 5.85))
    if k:
        arrow(ax, (cx - 2.6 + 0.87, 1.9), (cx - 0.87, 1.9), color=COLORS["blue"])
        arrow(ax, (cx - 0.87, 3.3), (cx - 2.6 + 0.87, 3.3), color=COLORS["orange"])
ax.text(3.2, 1.9, "reads left to right", ha="right", va="center", fontsize=9.5, color=COLORS["blue"])
ax.text(3.2, 3.3, "reads right to left", ha="right", va="center", fontsize=9.5, color="#A56A00")
ax.text(3.1, 4.85, "output at each step:\n2 × hidden size", ha="right", va="center", fontsize=9.5,
        color=COLORS["green"])
save(fig, "bidirectional")


# 7. Encoder-decoder with teacher forcing ---------------------------------------------------------
src = ["I", "like", "soccer"]
dec_in = ["<s>", "Me", "gusta", "el", "fútbol"]
dec_out = ["Me", "gusta", "el", "fútbol", "</s>"]
fig, ax = canvas(16.2, 5.2, (7.8, 2.8))
for k, wd in enumerate(src):
    cx = 1.2 + 1.7 * k
    box(ax, cx, 2.5, 1.2, 0.8, "GRU", color="blue", fs=9.5)
    ax.text(cx, 0.75, wd, ha="center", fontsize=10.5)
    arrow(ax, (cx, 1.15), (cx, 2.08), color=GRAY, lw=1.2)
    if k:
        arrow(ax, (cx - 1.7 + 0.62, 2.5), (cx - 0.62, 2.5), color=COLORS["blue"])
for k, (a, b) in enumerate(zip(dec_in, dec_out)):
    cx = 8.0 + 1.7 * k
    box(ax, cx, 2.5, 1.2, 0.8, "GRU", color="orange", fs=9.5)
    ax.text(cx, 0.75, a, ha="center", fontsize=10.5)
    arrow(ax, (cx, 1.15), (cx, 2.08), color=GRAY, lw=1.2)
    arrow(ax, (cx, 2.92), (cx, 3.8), color=COLORS["red"], lw=1.2)
    ax.text(cx, 3.95, b, ha="center", fontsize=10.5, color=COLORS["red"])
    if k:
        arrow(ax, (cx - 1.7 + 0.62, 2.5), (cx - 0.62, 2.5), color=COLORS["orange"])
arrow(ax, (1.2 + 3.4 + 0.62, 2.5), (8.0 - 0.62, 2.5), color=INK, lw=2)
ax.text(6.3, 2.75, "final state", ha="center", fontsize=8.5, color=GRAY)
ax.text(2.9, 4.75, "encoder: reads the source", ha="center", fontsize=10, color=COLORS["blue"])
ax.text(11.4, 4.75, "decoder: predicts the target, one token ahead", ha="center", fontsize=10, color="#A56A00")
ax.text(11.4, 0.1, "decoder inputs in training: the correct target, shifted by one (teacher forcing)",
        ha="center", fontsize=9, color=GRAY)
save(fig, "encoder_decoder")


# 8. Beam search with a beam width of 3 (the book's worked example) -------------------------------
cols = [
    [("Me", "75%", True), ("a", "3%", False), ("como", "1%", False)],
    [("Me gustan", "27%", True), ("Me gusta", "24%", True), ("Me encanta", "12%", False)],
    [("Me gustan los", "10%", False), ("Me gusta el", "8%", True), ("Me gusta mucho", "2%", True)],
    [("Me gusta el fútbol", "6%", True), ("Me gusta mucho el", "1%", True), ("Me gusta el deporte", "0.2%", True)],
]
links = [[(0, 0), (0, 1), (0, 2)], [(0, 0), (1, 1), (1, 2)], [(1, 0), (2, 1), (1, 2)]]
xs = [1.4, 5.0, 9.3, 14.4]
ws = [1.5, 2.6, 3.2, 4.0]
ys = [4.3, 2.8, 1.3]
fig, ax = canvas(16.8, 5.6, (7.8, 2.8))
for c, col in enumerate(cols):
    ax.text(xs[c], 5.3, f"step {c + 1}", ha="center", fontsize=9.5, color=GRAY)
    for r, (txt, p, kept) in enumerate(col):
        best = (c, r) in [(0, 0), (1, 1), (2, 1), (3, 0)]
        box(ax, xs[c], ys[r], ws[c], 0.95, f"{txt}\n{p}", color="green" if best else ("blue" if kept else "gray"),
            fs=8.6, tc=INK if kept else GRAY)
for c, lk in enumerate(links):
    for a, b in lk:
        arrow(ax, (xs[c] + ws[c] / 2 + 0.03, ys[a]), (xs[c + 1] - ws[c + 1] / 2 - 0.03, ys[b]), color=GRAY, lw=1)
ax.text(8.4, 0.2, "gray: no continuation survives the next cut     green: the path to the final winner",
        ha="center", fontsize=8.8, color=GRAY)
save(fig, "beam_search")


# 9. Attention: a weighted sum of the encoder outputs ---------------------------------------------
fig, ax = canvas(14.4, 6.6, (7.6, 3.5))
alphas = [0.05, 0.10, 0.85]
for k, (wd, a) in enumerate(zip(src, alphas)):
    cx = 1.5 + 2.2 * k
    box(ax, cx, 1.4, 1.5, 0.8, f"ŷ({k})", color="blue", fs=10.5)
    ax.text(cx, 0.45, wd, ha="center", fontsize=10.5)
    box(ax, cx, 3.1, 1.5, 0.7, f"α = {a:.2f}", color="red", fs=9.5)
    arrow(ax, (cx, 1.82), (cx, 2.73), color=GRAY, lw=1.2)
    ax.plot([cx, 3.7], [3.47, 4.95], color=COLORS["red"], lw=0.8 + 5 * a, zorder=1, solid_capstyle="round")
ax.add_patch(Circle((3.7, 5.2), 0.38, fc="white", ec=INK, lw=1.5, zorder=3))
ax.text(3.7, 5.2, "Σ", ha="center", va="center", fontsize=13, zorder=4)
ax.text(3.7, 5.95, "weighted sum of encoder outputs", ha="center", fontsize=9.5)
ax.text(0.15, 2.25, "encoder\noutputs", fontsize=8.5, color=COLORS["blue"], va="center")
for k, (lab, out) in enumerate([("h(2)", "el"), ("h(3)", "fútbol")]):
    cx = 9.6 + 2.6 * k
    box(ax, cx, 5.2, 1.5, 0.8, lab, color="orange", fs=10.5)
    arrow(ax, (cx, 5.62), (cx, 6.2), color=COLORS["red"], lw=1.2)
    ax.text(cx + 0.2, 6.0, out, fontsize=10.5, color=COLORS["red"], va="center")
arrow(ax, (9.6 + 0.77, 5.2), (12.2 - 0.77, 5.2), color=COLORS["orange"])
arrow(ax, (8.2, 5.2), (9.6 - 0.77, 5.2), color=COLORS["orange"])
ax.plot([4.08, 7.3, 7.3, 12.2], [5.2, 5.2, 4.2, 4.2], color=INK, lw=1.5, zorder=1)
arrow(ax, (12.2, 4.2), (12.2, 4.78))
ax.text(9.85, 3.9, "attention vector for this step", ha="left", fontsize=8.8, color=GRAY)
ax.plot([9.6, 9.6], [4.78, 3.1], color=GRAY, lw=1.3, ls="--", zorder=1)
ax.plot([9.6, 9.6, 6.75], [3.1, 3.1, 3.1], color=GRAY, lw=1.3, ls="--", zorder=1)
arrow(ax, (7.0, 3.1), (6.68, 3.1), color=GRAY, lw=1.3)
ax.text(7.2, 2.1, "the decoder state is the query: it is scored\nagainst each encoder output, and a softmax\n"
        "turns the scores into the α weights", ha="left", va="center", fontsize=8.8, color=GRAY)
ax.text(12.2, 0.45, "decoder (so far: Me gusta el)", ha="center", fontsize=9, color="#A56A00")
save(fig, "attention")
