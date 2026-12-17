"""Figures for the chapter 16 flashcards (written by Claude, not the book's figures).

Run: .venv/bin/python textbook/hands_on_ml/ch16-vision-and-multimodal-transformers/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

INK = COLORS["ink"]
GRAY = COLORS["gray"]
LIGHT = {"blue": "#D6EAF8", "orange": "#FCEBC5", "green": "#D5F0E6", "red": "#F9DCCB",
         "purple": "#F3DCE8", "gray": "#ECEEF1", "sky": "#E3F2FB"}


def blank(figsize, xlim, ylim):
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    return fig, ax


def box(ax, x, y, w, h, text, color="blue", fs=10, weight="normal"):
    """A rounded box centred on (x, y)."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=LIGHT[color], ec=COLORS[color], lw=1.5))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight)


def arrow(ax, x1, y1, x2, y2, color=None, lw=1.5, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color or GRAY, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=12))


def note(ax, x, y, text, fs=9.5, color=None, ha="center", va="center"):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fs, color=color or GRAY)


def softmax(z):
    e = np.exp(np.asarray(z, dtype=float) - np.max(z))
    return e / e.sum()


# 1. ViT pipeline ------------------------------------------------------------------------------
fig, ax = blank((8.8, 3.6), (0, 12.9), (0, 5))
rng = np.random.default_rng(3)
n = 4
for i in range(n):
    for j in range(n):
        shade = 0.35 + 0.5 * (i + j) / (2 * n - 2)
        ax.add_patch(Rectangle((0.3 + j * 0.5, 1.6 + i * 0.5), 0.5, 0.5, fc=plt.cm.YlGnBu(shade), ec="white", lw=1.5))
note(ax, 1.3, 4.0, "image cut into\n16 × 16 pixel patches", color=INK)
note(ax, 1.3, 1.1, "224 × 224 image\n→ 14 × 14 = 196 patches")
arrow(ax, 2.45, 2.6, 2.85, 2.6)
box(ax, 4.0, 2.6, 2.1, 1.3, "flatten each\npatch (768 values)\n+ linear layer", "gray", fs=9)
arrow(ax, 5.1, 2.6, 5.5, 2.6)
ys = [4.1, 3.4, 2.7, 2.0, 1.1]
labels = ["class", "patch 1", "patch 2", "patch 3", "patch 196"]
for y, lab in zip(ys, labels):
    box(ax, 6.3, y, 1.35, 0.5, lab, "orange" if lab == "class" else "blue", fs=9)
note(ax, 6.3, 1.56, "…", fs=13, color=INK)
note(ax, 6.3, 0.45, "+ a learned positional\nembedding for each token")
note(ax, 6.3, 4.7, "197 tokens", color=INK)
arrow(ax, 7.1, 2.6, 7.5, 2.6)
box(ax, 8.7, 2.6, 2.2, 2.4, "Transformer\nencoder\n(same as BERT's)", "green", fs=10)
arrow(ax, 9.85, 2.6, 10.25, 2.6)
box(ax, 11.5, 2.6, 2.3, 1.3, "class token's\noutput →\nclassification head", "orange", fs=9)
note(ax, 11.5, 1.5, "class logits")
save(fig, "vit_pipeline")

# 2. Attention cost versus image size --------------------------------------------------------
sides = np.array([112, 224, 448, 896])
tokens = (sides / 4) ** 2
fig, ax = plt.subplots(figsize=(6.6, 3.8))
ax.plot(sides, tokens ** 2, "o-", color=COLORS["red"], label="global attention: tokens²")
ax.plot(sides, tokens * 49, "s-", color=COLORS["blue"], label="7 × 7 windows (Swin): tokens × 49")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(sides, [f"{s}×{s}" for s in sides])
ax.set_xlabel("image size in pixels (4 × 4 pixel patches)")
ax.set_ylabel("attention scores per layer")
ax.annotate("×16 each time the\nwidth and height double", xy=(448, (448 / 4) ** 4), xytext=(150, 1.2e10),
            fontsize=9.5, color=COLORS["red"], arrowprops=dict(arrowstyle="-", color=COLORS["red"], lw=1))
ax.annotate("×4 each time", xy=(448, (448 / 4) ** 2 * 49), xytext=(560, 1.0e5), fontsize=9.5, color=COLORS["blue"],
            arrowprops=dict(arrowstyle="-", color=COLORS["blue"], lw=1))
ax.annotate("614,656", (112, 614656), xytext=(8, 8), textcoords="offset points", fontsize=9, color=COLORS["red"])
ax.annotate("38,416", (112, 38416), xytext=(8, -14), textcoords="offset points", fontsize=9, color=COLORS["blue"])
ax.set_ylim(2e2, 1e11)
ax.legend(loc="lower right")
save(fig, "attention_cost_scaling")

# 3. PVT pyramid ---------------------------------------------------------------------------------
fig, ax = blank((8.6, 3.5), (0, 12.6), (0, 5))
levels = [("input image", "256 × 192", "3 channels", 2.3, "gray"),
          ("level 1", "64 × 48", "64 channels", 2.1, "blue"),
          ("level 2", "32 × 24", "128 channels", 1.6, "blue"),
          ("level 3", "16 × 12", "320 channels", 1.15, "blue"),
          ("level 4", "8 × 6", "512 channels", 0.75, "blue")]
x = 0.3
centres = []
for name, size, ch, w, col in levels:
    h = w * 0.75
    ax.add_patch(Rectangle((x, 2.9 - h / 2), w, h, fc=LIGHT[col], ec=COLORS[col], lw=1.5))
    cx = x + w / 2
    centres.append((x, x + w))
    ax.text(cx, 4.45, name, ha="center", va="center", fontsize=10.5, weight="bold")
    ax.text(cx, 1.45, size, ha="center", va="center", fontsize=10.5)
    ax.text(cx, 1.0, ch, ha="center", va="center", fontsize=9.5, color=GRAY)
    x += w + 0.95
for (a0, a1), (b0, b1) in zip(centres[:-1], centres[1:]):
    arrow(ax, a1 + 0.08, 2.9, b0 - 0.08, 2.9)
note(ax, 6.3, 0.3, "Each level: patch embedding + transformer encoder. The grid gets smaller, the features get richer.",
     color=INK)
save(fig, "pvt_pyramid")

# 4. Swin windows ----------------------------------------------------------------------------------
def patch_grid(ax, n, title):
    for i in range(n + 1):
        ax.plot([0, n], [i, i], color="#C5CAD3", lw=0.8)
        ax.plot([i, i], [0, n], color="#C5CAD3", lw=0.8)
    ax.set_xlim(-0.3, n + 0.3)
    ax.set_ylim(-0.3, n + 0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11)


fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.1))
n, w = 8, 4
patch_grid(axes[0], n, "Layer l: regular windows (W-MSA)")
for i in range(0, n, w):
    for j in range(0, n, w):
        axes[0].add_patch(Rectangle((j, i), w, w, fill=False, ec=COLORS["blue"], lw=2.5))
patch_grid(axes[1], n, "Layer l + 1: windows shifted by half a window (SW-MSA)")
edges = [0, 2, 6, 8]
for a0, a1 in zip(edges[:-1], edges[1:]):
    for b0, b1 in zip(edges[:-1], edges[1:]):
        axes[1].add_patch(Rectangle((a0, b0), a1 - a0, b1 - b0, fill=False, ec=COLORS["orange"], lw=2.5))
for ax in axes:
    ax.add_patch(Rectangle((3, 4), 1, 1, fc=COLORS["red"], ec="none"))
    ax.add_patch(Rectangle((4, 4), 1, 1, fc=COLORS["green"], ec="none"))
fig.text(0.5, 0.03, "The red and green patches are neighbours. In layer l they sit in different windows and cannot\n"
         "attend to each other; in layer l + 1 the shifted window contains both.", ha="center", fontsize=10)
fig.tight_layout(rect=(0, 0.1, 1, 1))
save(fig, "swin_windows")

# 5. DeiT ----------------------------------------------------------------------------------------------
fig, ax = blank((8.6, 4.0), (0, 12.6), (0, 6))
toks = [("class\ntoken", "orange", 1.2), ("patch\ntokens", "blue", 3.2), ("distillation\ntoken", "purple", 5.2)]
for lab, col, x in toks:
    box(ax, x, 0.8, 1.6, 0.9, lab, col, fs=9.5)
    arrow(ax, x, 1.3, x, 1.95)
box(ax, 3.2, 2.5, 5.6, 0.9, "ViT encoder (the student)", "green", fs=10.5)
arrow(ax, 1.2, 3.0, 1.2, 3.7)
arrow(ax, 5.2, 3.0, 5.2, 3.7)
box(ax, 1.2, 4.2, 1.9, 0.8, "class head", "orange", fs=10)
box(ax, 5.2, 4.2, 2.3, 0.8, "distillation head", "purple", fs=10)
arrow(ax, 2.2, 4.3, 7.6, 5.2, color=COLORS["orange"])
arrow(ax, 6.4, 4.2, 7.6, 3.2, color=COLORS["purple"])
box(ax, 9.9, 5.2, 4.4, 0.8, "cross-entropy with the true label\n(hard target)", "orange", fs=9.5)
box(ax, 9.9, 3.2, 4.4, 0.8, "cross-entropy with the teacher's\nprediction (soft target)", "purple", fs=9.5)
box(ax, 9.9, 1.2, 3.5, 0.9, "frozen CNN teacher\nsees the same image", "gray", fs=9.5)
arrow(ax, 9.9, 1.7, 9.9, 2.75)
note(ax, 9.9, 4.2, "loss = weighted sum of the two", color=INK, fs=10)
note(ax, 3.2, 5.5, "At inference the distillation token and its head are dropped.")
save(fig, "deit_distillation")

# 6. DINO ------------------------------------------------------------------------------------------------
fig, ax = blank((8.4, 4.2), (0, 12), (0, 6.4))
box(ax, 1.0, 3.2, 1.5, 1.0, "image", "gray", fs=11)
arrow(ax, 1.8, 3.5, 2.3, 4.6)
arrow(ax, 1.8, 2.9, 2.3, 1.8)
box(ax, 3.6, 4.8, 2.5, 0.9, "full view,\nmild augmentation", "sky", fs=9)
box(ax, 3.6, 1.6, 2.5, 0.9, "zoomed-in crop,\nstrong augmentation", "sky", fs=9)
arrow(ax, 4.9, 4.8, 5.1, 4.8)
arrow(ax, 4.9, 1.6, 5.1, 1.6)
box(ax, 6.0, 4.8, 1.7, 0.9, "teacher\nnetwork", "orange", fs=10.5)
box(ax, 6.0, 1.6, 1.7, 0.9, "student\nnetwork", "blue", fs=10.5)
arrow(ax, 6.0, 2.1, 6.0, 4.3, color=COLORS["orange"], ls="--")
note(ax, 6.12, 3.2, "teacher weights =\nmoving average of\nstudent weights", ha="left", color=COLORS["orange"], fs=9)
arrow(ax, 6.9, 4.8, 7.4, 4.8)
box(ax, 8.4, 4.8, 1.9, 0.9, "centering +\nsharpening", "orange", fs=9.5)
arrow(ax, 9.4, 4.8, 10.4, 3.75)
arrow(ax, 6.9, 1.6, 10.4, 2.65)
box(ax, 10.6, 3.2, 2.6, 1.0, "loss: student must\nmatch teacher", "green", fs=9.5)
note(ax, 8.9, 1.2, "gradient descent updates\nthe student only", color=COLORS["blue"], fs=9)
note(ax, 6.0, 5.95, "no labels anywhere: the target is the teacher's own prediction", color=INK, fs=10)
save(fig, "dino_self_distillation")

# 7. Collapse, centering, sharpening ---------------------------------------------------------------
k = np.arange(6)
panels = [("Collapse 1: same class\nfor every image", [softmax([9, 0, 0, 0, 0, 0]), softmax([9, 0, 0, 0, 0, 0])],
           "centering prevents this"),
          ("Collapse 2: uniform output\nfor every image", [np.full(6, 1 / 6), np.full(6, 1 / 6)],
           "sharpening prevents this"),
          ("Healthy: confident, and\ndifferent for each image", [softmax([0, 4, 0.5, 0, 1, 0]), softmax([0.5, 0, 0, 4, 0, 1])],
           "what both together give")]
fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.4), sharey=True)
for ax, (title, dists, foot) in zip(axes, panels):
    ax.bar(k - 0.2, dists[0], 0.38, color=COLORS["blue"], label="image A")
    ax.bar(k + 0.2, dists[1], 0.38, color=COLORS["orange"], label="image B")
    ax.set_title(title, fontsize=10.5)
    ax.set_xticks(k, [str(i + 1) for i in k])
    ax.set_xlabel(f"output dimension\n({foot})", fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("teacher's output probability")
axes[1].legend(loc="upper center", ncol=2, fontsize=9)
fig.tight_layout()
save(fig, "dino_collapse")

# 8. CLIP similarity matrix ---------------------------------------------------------------------------
S = np.array([[0.92, 0.05, -0.02, 0.10], [0.03, 0.88, 0.12, -0.04], [0.08, 0.02, 0.95, 0.06],
              [-0.05, 0.11, 0.04, 0.90]])
fig, ax = plt.subplots(figsize=(6.2, 4.3))
ax.imshow(S, cmap="Blues", vmin=-0.2, vmax=1)
ax.grid(False)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", fontsize=11, color="white" if S[i, j] > 0.5 else INK)
ax.set_xticks(range(4), [f"caption {j + 1}" for j in range(4)])
ax.set_yticks(range(4), [f"image {i + 1}" for i in range(4)])
ax.xaxis.tick_top()
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlim(-0.5, 5.6)
ax.text(3.65, 0, "← each row: which caption\n    matches this image?\n    (target = the diagonal)", va="center", fontsize=9.5)
ax.text(3.65, 2.5, "Each column: which image\nmatches this caption?\n\nLoss = mean cross-entropy\nover all rows and columns,\nafter dividing the scores\nby a learned temperature.",
        va="center", fontsize=9.5)
ax.set_title("Cosine similarities for a batch of 4 image-caption pairs", fontsize=11, pad=28, loc="left")
save(fig, "clip_similarity_matrix")

# 9. Perceiver IO latent bottleneck --------------------------------------------------------------------
fig, ax = blank((8.4, 4.0), (0, 12), (0, 6))
ax.add_patch(Rectangle((0.3, 0.6), 7.2, 0.6, fc=LIGHT["gray"], ec=GRAY, lw=1.5))
ax.text(3.9, 0.9, "M input tokens (e.g., 50,176 pixels)", ha="center", va="center", fontsize=10)
box(ax, 2.0, 3.0, 2.6, 0.9, "N latent tokens\n(e.g., 512, learned)", "blue", fs=9.5)
arrow(ax, 3.35, 3.0, 3.9, 3.0)
box(ax, 4.9, 3.0, 1.9, 0.9, "cross-attention\nto the inputs", "purple", fs=9.5)
arrow(ax, 4.9, 1.25, 4.9, 2.5, color=COLORS["purple"])
note(ax, 5.05, 1.85, "keys and values", ha="left", color=COLORS["purple"], fs=9)
arrow(ax, 5.9, 3.0, 6.4, 3.0)
box(ax, 7.4, 3.0, 1.9, 0.9, "self-attention\non the latents", "blue", fs=9.5)
arrow(ax, 8.4, 3.0, 8.9, 3.0)
box(ax, 10.0, 3.0, 2.1, 0.9, "cross-attention\nto the latents", "green", fs=9.5)
box(ax, 10.0, 0.9, 3.2, 0.7, "O output query tokens", "green", fs=9.5)
arrow(ax, 10.0, 1.3, 10.0, 2.5, color=COLORS["green"])
note(ax, 10.15, 1.9, "queries", ha="left", color=COLORS["green"], fs=9)
arrow(ax, 10.0, 3.5, 10.0, 4.4, color=COLORS["green"])
note(ax, 10.0, 4.65, "O outputs", color=INK, fs=10)
for x, t, col in [(4.9, "M × N scores\nlinear in M", "purple"), (7.4, "N × N scores\nindependent of\nM and O", "blue")]:
    note(ax, x, 4.2 if x == 7.4 else 4.05, t, color=COLORS[col], fs=9.5)
note(ax, 10.0, 5.4, "O × N scores, linear in O", color=COLORS["green"], fs=9.5)
note(ax, 2.0, 5.3, "The inputs never attend to each other,\nso there is no M × M term.", color=INK, fs=9.5)
save(fig, "perceiver_latent_bottleneck")

# 10. Tanh gate ------------------------------------------------------------------------------------------
a = np.linspace(-3, 3, 300)
fig, ax = plt.subplots(figsize=(6.2, 3.5))
ax.plot(a, np.tanh(a), color=COLORS["blue"])
ax.plot([0], [0], "o", color=COLORS["red"], ms=9)
ax.annotate("start of training: α = 0, gate closed,\nthe new layer adds nothing", xy=(0, 0), xytext=(0.35, -0.62),
            fontsize=9.5, color=COLORS["red"], arrowprops=dict(arrowstyle="-", color=COLORS["red"], lw=1))
ax.annotate("as α is learned, the gate opens and\nvisual information flows in", xy=(1.6, np.tanh(1.6)),
            xytext=(-2.9, 0.62), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=GRAY, lw=1))
ax.set_xlabel("learnable scalar α")
ax.set_ylabel("gate value tanh(α)")
ax.set_title("output = input + tanh(α) × new_layer(input)", fontsize=11)
save(fig, "tanh_gate")

# 11. Q-Former attention masks ------------------------------------------------------------------------------
def qmask(ax, allowed, title, sub):
    labs = ["q1", "q2", "q3", "t1", "t2", "t3"]
    for i in range(6):
        for j in range(6):
            ax.add_patch(Rectangle((j, 5 - i), 1, 1, fc=COLORS["blue"] if allowed(i, j) else LIGHT["gray"], ec="white", lw=1.5))
    ax.plot([3, 3], [0, 6], color=INK, lw=1.2)
    ax.plot([0, 6], [3, 3], color=INK, lw=1.2)
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(6) + 0.5, labs, fontsize=9)
    ax.set_yticks(np.arange(6) + 0.5, labs[::-1], fontsize=9)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=10.5, pad=20)
    ax.set_xlabel(sub, fontsize=9.5)


fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.7))
qmask(axes[0], lambda i, j: True, "Image-text matching", "queries and text\nsee each other")
qmask(axes[1], lambda i, j: (i < 3) == (j < 3), "Image-text contrastive", "queries and text\nkept apart")
qmask(axes[2], lambda i, j: j < 3 or (i >= 3 and j <= i), "Captioning (language modeling)",
      "text sees queries and\nearlier text; queries see no text")
axes[0].set_ylabel("token doing the attending")
fig.text(0.5, 0.0, "q = query token, t = text token.  Blue = may attend to that column's token.", ha="center", fontsize=10)
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "qformer_masks")

# 12. Masked autoencoder ------------------------------------------------------------------------------------
fig, ax = blank((8.4, 3.4), (0, 12), (0, 5))
rng = np.random.default_rng(1)
visible = set(rng.choice(16, size=4, replace=False).tolist())
for idx in range(16):
    i, j = divmod(idx, 4)
    vis = idx in visible
    ax.add_patch(Rectangle((0.3 + j * 0.55, 1.5 + (3 - i) * 0.55), 0.55, 0.55,
                           fc=plt.cm.YlGnBu(0.35 + 0.04 * idx) if vis else "#D5D9E0", ec="white", lw=1.5))
note(ax, 1.4, 4.1, "75% of patches masked", color=INK, fs=10)
note(ax, 1.4, 1.0, "(grey = hidden)")
arrow(ax, 2.7, 2.6, 3.3, 2.6)
note(ax, 3.0, 3.05, "visible\nonly", fs=9)
box(ax, 4.6, 2.6, 2.3, 1.9, "large encoder\n(sees 25% of\nthe tokens)", "blue", fs=10)
arrow(ax, 5.8, 2.6, 6.5, 2.6)
note(ax, 6.2, 3.95, "+ mask tokens", fs=9)
box(ax, 7.4, 2.6, 1.6, 1.1, "lightweight\ndecoder", "orange", fs=10)
arrow(ax, 8.25, 2.6, 8.85, 2.6)
for idx in range(16):
    i, j = divmod(idx, 4)
    ax.add_patch(Rectangle((9.0 + j * 0.55, 1.5 + (3 - i) * 0.55), 0.55, 0.55, fc=plt.cm.YlGnBu(0.35 + 0.04 * idx),
                           ec="white", lw=1.5))
note(ax, 10.1, 4.1, "reconstructed pixels", color=INK, fs=10)
note(ax, 10.1, 1.0, "loss: predict the raw pixels\nof the hidden patches")
note(ax, 6.0, 0.25, "After pretraining, the decoder is discarded and the encoder is kept.", color=INK, fs=10)
save(fig, "masked_autoencoder")

# 13. Co-attention ---------------------------------------------------------------------------------------------
fig, ax = blank((7.6, 3.8), (0, 12), (0, 6))
ax.text(3.0, 5.6, "Text stream", ha="center", fontsize=12, weight="bold")
ax.text(9.0, 5.6, "Visual stream", ha="center", fontsize=12, weight="bold")
box(ax, 3.0, 3.6, 3.6, 1.0, "attention layer\nqueries: text tokens", "blue", fs=10)
box(ax, 9.0, 3.6, 3.6, 1.0, "attention layer\nqueries: image regions", "orange", fs=10)
box(ax, 3.0, 0.9, 4.0, 0.8, "text token representations", "blue", fs=9.5)
box(ax, 9.0, 0.9, 4.0, 0.8, "image region representations", "orange", fs=9.5)
arrow(ax, 2.2, 1.35, 2.2, 3.05, color=COLORS["blue"])
arrow(ax, 9.8, 1.35, 9.8, 3.05, color=COLORS["orange"])
arrow(ax, 4.3, 1.35, 8.3, 3.05, color=COLORS["blue"], ls="--")
arrow(ax, 7.7, 1.35, 3.7, 3.05, color=COLORS["orange"], ls="--")
note(ax, 1.35, 2.2, "queries", color=COLORS["blue"])
note(ax, 10.65, 2.2, "queries", color=COLORS["orange"])
note(ax, 6.0, 3.6, "keys and\nvalues cross\nover (dashed)", color=INK, fs=9)
arrow(ax, 3.0, 4.15, 3.0, 4.9, color=COLORS["blue"])
arrow(ax, 9.0, 4.15, 9.0, 4.9, color=COLORS["orange"])
note(ax, 3.0, 5.1, "text informed by the image", fs=9)
note(ax, 9.0, 5.1, "regions informed by the text", fs=9)
save(fig, "co_attention")
