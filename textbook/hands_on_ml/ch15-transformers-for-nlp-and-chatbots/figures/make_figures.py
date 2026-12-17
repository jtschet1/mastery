"""Figures for the chapter 15 flashcards (written by Claude, not the book's figures).

Run: .venv/bin/python textbook/hands_on_ml/ch15-transformers-for-nlp-and-chatbots/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

INK = COLORS["ink"]
LIGHT = {"blue": "#D6EAF8", "orange": "#FCEBC5", "green": "#D5F0E6", "red": "#F9DCCB",
         "purple": "#F3DCE8", "gray": "#ECEEF1"}


def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


def blank(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, color="blue", fs=10, weight="normal"):
    """A rounded box centred on (x, y)."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=LIGHT[color], ec=COLORS[color], lw=1.5))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight)


def arrow(ax, x1, y1, x2, y2, color=None, lw=1.5, style="-|>", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color or COLORS["gray"], lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=12))


# 1. Attention weights for a toy sentence -------------------------------------------------
tokens = ["I", "like", "soccer"]
W = np.array([[0.70, 0.20, 0.10], [0.45, 0.25, 0.30], [0.10, 0.35, 0.55]])
fig, ax = plt.subplots(figsize=(5.2, 3.8))
ax.imshow(W, cmap="Blues", vmin=0, vmax=1)
ax.grid(False)
ax.set_xticks(range(3), tokens)
ax.set_yticks(range(3), tokens)
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
ax.set_xlabel("key / value token (attended to)")
ax.set_ylabel("query token (being updated)")
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{W[i, j]:.2f}", ha="center", va="center", fontsize=12,
                color="white" if W[i, j] > 0.5 else INK)
    ax.text(2.62, i, "sum = 1", va="center", fontsize=10, color=COLORS["gray"])
ax.set_xlim(-0.5, 3.35)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
ax.set_title("Attention weights: softmax of each row of QKᵀ / √dₖ", pad=10)
save(fig, "attention_weights")

# 2. Why scale by sqrt(d_k) ---------------------------------------------------------------
raw = np.array([12.0, 6.0, 4.0, -3.0])
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
for ax, z, title, col in [(axes[0], raw, "Unscaled scores: softmax saturates", "red"),
                          (axes[1], raw / 8, "Scores ÷ √dₖ (dₖ = 64): softer weights", "blue")]:
    p = softmax(z)
    ax.bar(range(4), p, color=COLORS[col], width=0.65)
    for i, v in enumerate(p):
        ax.text(i, v + 0.02, f"{v:.3f}" if v < 0.01 or v > 0.99 else f"{v:.2f}", ha="center", fontsize=10)
    ax.set_xticks(range(4), [f"key {i + 1}\nscore {s:g}" for i, s in enumerate(z)], fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("attention weight")
fig.tight_layout()
save(fig, "sqrt_dk_scaling")

# 3. Padding mask and causal mask ----------------------------------------------------------
def mask_grid(ax, toks, allowed, title):
    n = len(toks)
    for i in range(n):
        for j in range(n):
            ok = allowed[i][j]
            ax.add_patch(Rectangle((j, n - 1 - i), 1, 1, fc=COLORS["blue"] if ok else LIGHT["gray"],
                                   ec="white", lw=2))
            if not ok:
                ax.text(j + 0.5, n - 0.5 - i, "−∞", ha="center", va="center", fontsize=10, color=COLORS["gray"])
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(n) + 0.5, toks, fontsize=10)
    ax.set_yticks(np.arange(n) + 0.5, toks[::-1], fontsize=10)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=11, pad=24)
    ax.set_ylabel("query token")


fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.0))
enc = ["I", "like", "soccer", "<pad>", "<pad>"]
mask_grid(axes[0], enc, [[j < 3 for j in range(5)] for _ in range(5)],
          "Encoder: padding mask only\n(every token sees every real token)")
dec = ["<s>", "me", "gusta", "el", "fútbol"]
mask_grid(axes[1], dec, [[j <= i for j in range(5)] for i in range(5)],
          "Decoder: causal mask\n(each token sees itself and the past)")
fig.text(0.5, 0.01, "Blue = may attend to this key.  Grey = score set to −∞ before the softmax, so the weight is 0.",
         ha="center", fontsize=10)
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, "attention_masks")

# 4. Multi-head attention block diagram ------------------------------------------------------
fig, ax = blank((8.0, 3.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 4.4)
for y, name in [(3.4, "query"), (2.2, "key"), (1.0, "value")]:
    ax.text(0.45, y, name, ha="center", va="center", fontsize=11)
    arrow(ax, 0.95, y, 1.35, y)
    box(ax, 2.05, y, 1.3, 0.7, "Linear", "gray")
    arrow(ax, 2.75, y, 3.6, 2.2 + (y - 2.2) * 0.45)
for k, (dx, dy) in enumerate([(0.36, 0.36), (0.18, 0.18), (0, 0)]):
    box(ax, 4.75 + dx, 2.2 + dy, 2.2, 1.5, "" if k < 2 else "Scaled dot-product\nattention\n(one per head)", "blue")
ax.text(4.95, 0.75, "h heads in parallel,\neach on d = E / h dimensions", ha="center", va="center", fontsize=9.5,
        color=COLORS["gray"])
arrow(ax, 6.25, 2.3, 6.75, 2.3)
box(ax, 7.45, 2.3, 1.45, 0.9, "Concatenate\nheads", "orange", fs=9.5)
arrow(ax, 8.22, 2.3, 8.5, 2.3)
box(ax, 9.1, 2.3, 1.1, 0.9, "Linear", "gray")
arrow(ax, 9.1, 2.8, 9.1, 3.5)
ax.text(9.1, 3.75, "output\n[B, Lq, E]", ha="center", va="center", fontsize=10)
ax.text(2.05, 4.1, "pick what each\nhead looks at", ha="center", va="center", fontsize=9.5, color=COLORS["gray"])
ax.text(7.45, 1.3, "back to size E", ha="center", va="center", fontsize=9.5, color=COLORS["gray"])
ax.text(9.1, 1.3, "remix the\nheads' results", ha="center", va="center", fontsize=9.5, color=COLORS["gray"])
save(fig, "multi_head_attention")

# 5. Encoder block and decoder block --------------------------------------------------------
fig, ax = blank((8.2, 4.6))
ax.set_xlim(0, 10)
ax.set_ylim(-0.9, 6.2)
# encoder
ax.text(2.2, 5.9, "Encoder block (× N)", ha="center", fontsize=12, weight="bold")
box(ax, 2.2, 1.6, 3.2, 0.8, "Self-attention\n(sees all source tokens)", "blue")
box(ax, 2.2, 3.4, 3.2, 0.8, "Feedforward (2 dense layers)", "green")
ax.text(2.2, 0.35, "source embeddings\n+ positional encodings", ha="center", va="center", fontsize=9.5)
arrow(ax, 2.2, 0.75, 2.2, 1.2)
arrow(ax, 2.2, 2.0, 2.2, 3.0)
arrow(ax, 2.2, 3.8, 2.2, 4.9)
ax.text(2.2, 5.2, "contextualized embeddings", ha="center", va="center", fontsize=9.5)
# decoder
ax.text(7.3, 5.9, "Decoder block (× N)", ha="center", fontsize=12, weight="bold")
box(ax, 7.3, 1.6, 3.4, 0.8, "Masked self-attention\n(sees past target tokens only)", "orange")
box(ax, 7.3, 2.95, 3.4, 0.8, "Cross-attention\n(queries: decoder; keys/values: encoder)", "purple", fs=9)
box(ax, 7.3, 4.3, 3.4, 0.8, "Feedforward (2 dense layers)", "green")
ax.text(7.3, 0.35, "target so far (starts with <s>)\n+ positional encodings", ha="center", va="center", fontsize=9.5)
arrow(ax, 7.3, 0.75, 7.3, 1.2)
arrow(ax, 7.3, 2.0, 7.3, 2.55)
arrow(ax, 7.3, 3.35, 7.3, 3.9)
arrow(ax, 7.3, 4.7, 7.3, 5.1)
ax.text(7.3, 5.3, "Linear → next-token logits", ha="center", va="center", fontsize=9.5)
# encoder output to cross-attention
ax.plot([2.2, 4.6], [4.6, 4.6], color=COLORS["purple"], lw=1.5)
ax.plot([4.6, 4.6], [4.6, 2.95], color=COLORS["purple"], lw=1.5)
arrow(ax, 4.6, 2.95, 5.6, 2.95, color=COLORS["purple"])
ax.text(4.72, 3.9, "encoder\noutput", ha="left", va="center", fontsize=9, color=COLORS["purple"])
ax.text(5.0, -0.6, "Every sublayer is wrapped in a skip connection plus layer normalization.", ha="center",
        va="center", fontsize=9.5, color=COLORS["gray"])
save(fig, "encoder_decoder_blocks")

# 6. Masked language modeling ----------------------------------------------------------------
fig, ax = blank((8.0, 3.7))
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.2)
orig = ["She", "had", "fun", "at", "the", "birthday", "party"]
inp = ["She", "[MASK]", "fun", "at", "the", "[MASK]", "party"]
xs = [2.4, 3.45, 4.45, 5.3, 6.1, 7.25, 8.5]
ws = [0.8, 1.05, 0.8, 0.7, 0.7, 1.35, 0.95]
ax.text(0.1, 4.5, "target", fontsize=10.5, va="center")
ax.text(0.1, 3.0, "model input", fontsize=10.5, va="center")
for x, w, o, i in zip(xs, ws, orig, inp):
    sel = i == "[MASK]"
    box(ax, x, 3.0, w, 0.7, i, "orange" if sel else "gray", fs=9.5)
    if sel:
        box(ax, x, 4.5, w, 0.7, o, "green", fs=9.5)
        arrow(ax, x, 3.4, x, 4.1, color=COLORS["green"])
    else:
        ax.text(x, 4.5, "–", ha="center", va="center", fontsize=11, color=COLORS["gray"])
ax.text(9.15, 4.5, "loss here only", fontsize=9.5, va="center", color=COLORS["green"])
ax.text(0.1, 1.75, "Each token is selected with probability 15%. A selected token becomes:", fontsize=10.5, va="center")
for x, col, t in [(1.7, "orange", "80%: [MASK]"), (5.0, "red", "10%: a random token"), (8.3, "blue", "10%: left unchanged")]:
    box(ax, x, 0.8, 2.9, 0.75, t, col, fs=10.5)
save(fig, "masked_language_modeling")

# 7. Temperature -----------------------------------------------------------------------------
logits = np.array([3.0, 2.2, 1.5, 0.6, 0.0, -0.8])
labels = ["A", "B", "C", "D", "E", "F"]
fig, axes = plt.subplots(1, 3, figsize=(7.8, 3.1), sharey=True)
for ax, T, col in zip(axes, [0.5, 1.0, 2.0], ["blue", "green", "orange"]):
    p = softmax(logits / T)
    ax.bar(labels, p, color=COLORS[col], width=0.7)
    ax.set_title(f"temperature = {T:g}", fontsize=11)
    ax.set_ylim(0, 0.9)
    ax.grid(axis="x", visible=False)
    ax.text(0.97, 0.9, f"top token: {p[0]:.0%}", transform=ax.transAxes, ha="right", va="top", fontsize=10)
    ax.set_xlabel("candidate next token")
axes[0].set_ylabel("probability = softmax(logits / T)")
fig.tight_layout()
save(fig, "temperature")

# 8. Top-k versus top-p ----------------------------------------------------------------------
def nucleus(p, top_p):
    order = np.argsort(-p)
    cum = np.cumsum(p[order])
    return int(np.searchsorted(cum, top_p) + 1)


peaked = np.array([0.93, 0.03, 0.015, 0.01, 0.006, 0.004, 0.003, 0.002])
flat = np.array([0.20, 0.17, 0.15, 0.13, 0.11, 0.09, 0.08, 0.07])
fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4), sharey=True)
for ax, p, title, names in [
        (axes[0], peaked, "“The capital city of France is”", ["Paris", "a", "the", "in", "not", "one", "now", "…"]),
        (axes[1], flat, "“My favorite city is”", ["Paris", "Rome", "Tokyo", "NYC", "Lima", "Oslo", "Cairo", "…"])]:
    n = nucleus(p, 0.9)
    cols = [COLORS["blue"] if i < n else "#C5CAD3" for i in range(len(p))]
    ax.bar(range(len(p)), p, color=cols, width=0.7)
    ax.axvline(2.5, color=COLORS["red"], ls="--", lw=1.5)
    ax.text(2.6, 0.82, "top-k = 3\nkeeps bars left\nof this line", color=COLORS["red"], fontsize=9.5, va="top")
    ax.set_xticks(range(len(p)), names, fontsize=9, rotation=40)
    ax.set_title(title, fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="x", visible=False)
    ax.text(0.97, 0.45, f"top-p = 0.9 keeps\n{n} token{'s' if n > 1 else ''} (blue)", transform=ax.transAxes,
            ha="right", va="top", fontsize=9.5, color=COLORS["blue"])
axes[0].set_ylabel("next-token probability")
fig.tight_layout()
save(fig, "top_k_vs_top_p")

# 9. DPO loss ----------------------------------------------------------------------------------
m = np.linspace(-30, 30, 400)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for beta, col in [(0.1, "blue"), (0.5, "orange")]:
    ax.plot(m, np.log1p(np.exp(-beta * m)), color=COLORS[col], label=f"β = {beta}")
ax.axvline(0, color=COLORS["gray"], lw=1, ls=":")
ax.set_xlabel("margin = δ(chosen) − δ(rejected)")
ax.set_ylabel("DPO loss = −log σ(β · margin)")
ax.set_ylim(0, 8)
ax.text(-6, 7.7, "model favours the rejected answer\nmore than the reference does:\nlarge loss", fontsize=9.5,
        va="top")
ax.text(29, 2.6, "model favours the chosen answer\nmore than the reference does:\nloss → 0", fontsize=9.5,
        va="top", ha="right")
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.55))
save(fig, "dpo_loss")

# 10. Distillation temperature ---------------------------------------------------------------
words = ["great", "good", "bad"]
p1 = np.array([0.72, 0.27, 0.005])
p2 = softmax(np.log(p1) / 2)
x = np.arange(3)
fig, ax = plt.subplots(figsize=(6.0, 3.4))
b1 = ax.bar(x - 0.2, p1, 0.38, color=COLORS["gray"], label="temperature 1 (normal)")
b2 = ax.bar(x + 0.2, p2, 0.38, color=COLORS["orange"], label="temperature 2 (soft targets)")
for bars, vals in [(b1, p1), (b2, p2)]:
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.1%}" if v < 0.01 else f"{v:.0%}", ha="center",
                fontsize=10)
ax.set_xticks(x, [f"“{w}”" for w in words])
ax.set_ylabel("teacher's probability")
ax.set_ylim(0, 0.88)
ax.set_title("“It's sunny and I feel [MASK]”", fontsize=11)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right")
save(fig, "distillation_temperature")

# 11. Next token prediction ---------------------------------------------------------------------
fig, ax = blank((7.4, 3.3))
ax.set_xlim(0, 10)
ax.set_ylim(0, 4.6)
inp = ["Happy", "birthday", "to", "you"]
tgt = ["birthday", "to", "you", "!"]
xs = [2.6, 4.6, 6.6, 8.6]
ax.text(0.1, 0.9, "input", fontsize=11, va="center")
ax.text(0.1, 3.7, "target", fontsize=11, va="center")
box(ax, 5.6, 2.3, 7.6, 0.8, "decoder-only model with a causal mask", "blue", fs=10.5)
for x, i, t in zip(xs, inp, tgt):
    box(ax, x, 0.9, 1.6, 0.7, i, "gray", fs=10.5)
    box(ax, x, 3.7, 1.6, 0.7, t, "green", fs=10.5)
    arrow(ax, x, 1.3, x, 1.85)
    arrow(ax, x, 2.75, x, 3.3)
ax.text(5.6, 4.4, "targets = inputs shifted one token to the left; every position gives a training signal",
        ha="center", va="center", fontsize=9.5, color=COLORS["gray"])
ax.text(5.6, 0.15, "position i may only attend to positions ≤ i, so it cannot peek at its own target",
        ha="center", va="center", fontsize=9.5, color=COLORS["gray"])
save(fig, "next_token_prediction")

# 12. Cosine similarity ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9))
for ax, ang, title in [(axes[0], 20, "nearly aligned\ncos ≈ +0.94"), (axes[1], 90, "orthogonal (unrelated)\ncos = 0"),
                       (axes[2], 180, "opposite\ncos = −1")]:
    a = np.deg2rad(25)
    b = a + np.deg2rad(ang)
    for th, col in [(a, "blue"), (b, "orange")]:
        ax.annotate("", xy=(np.cos(th), np.sin(th)), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=COLORS[col], lw=2.2, mutation_scale=14))
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(0, color="#E5E7EB", lw=0.8)
    ax.axvline(0, color="#E5E7EB", lw=0.8)
    ax.set_title(title, fontsize=11)
fig.suptitle("Cosine similarity depends only on the angle between two embeddings, not their lengths", fontsize=10.5,
             y=0.04, va="bottom")
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "cosine_similarity")
