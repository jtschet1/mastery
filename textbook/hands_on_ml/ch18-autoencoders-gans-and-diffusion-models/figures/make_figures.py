"""Figures for the chapter 18 flashcards (autoencoders, GANs, diffusion models).

Run: .venv/bin/python textbook/hands_on_ml/ch18-autoencoders-gans-and-diffusion-models/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

INK = COLORS["ink"]


def blank(figsize, xlim, ylim):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, color, fontsize=10, alpha=0.18):
    """A rounded box centred on (x, y) with a label inside."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, alpha=alpha, edgecolor="none"))
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor="none", edgecolor=color, linewidth=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=INK)


def arrow(ax, p0, p1, color=INK, style="-|>", lw=1.5, ls="-", rad=0.0):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls,
                                shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


# 1. Stacked autoencoder "sandwich" ------------------------------------------------
fig, ax = blank((7.2, 3.9), (0, 10), (-0.4, 5.6))
layers = [(1.0, 4.2, "784\ninputs", COLORS["gray"]), (3.0, 2.6, "128\nReLU", COLORS["blue"]),
          (5.0, 1.2, "32\ncodings", COLORS["orange"]), (7.0, 2.6, "128\nReLU", COLORS["green"]),
          (9.0, 4.2, "784\noutputs", COLORS["green"])]
for x, h, label, c in layers:
    ax.add_patch(Rectangle((x - 0.6, 2.6 - h / 2), 1.2, h, facecolor=c, alpha=0.2, edgecolor=c, linewidth=1.6))
    ax.text(x, 2.6, label, ha="center", va="center", fontsize=10)
for (x0, *_), (x1, *_) in zip(layers[:-1], layers[1:]):
    arrow(ax, (x0 + 0.65, 2.6), (x1 - 0.65, 2.6))
ax.annotate("", xy=(0.5, 5.0), xytext=(5.45, 5.0), arrowprops=dict(arrowstyle="|-|", color=COLORS["blue"], lw=1.5))
ax.text(3.0, 5.25, "encoder: compresses the input", ha="center", color=COLORS["blue"], fontsize=10.5)
ax.annotate("", xy=(5.55, 5.0), xytext=(9.5, 5.0), arrowprops=dict(arrowstyle="|-|", color=COLORS["green"], lw=1.5))
ax.text(7.55, 5.25, "decoder: rebuilds it", ha="center", color=COLORS["green"], fontsize=10.5)
arrow(ax, (9.0, 0.35), (1.0, 0.35), color=COLORS["red"], style="<|-|>", ls="--")
ax.text(5.0, -0.1, "reconstruction loss: how far are the outputs from the inputs?", ha="center",
        color=COLORS["red"], fontsize=10.5)
save(fig, "autoencoder_sandwich")

# 2. Sparsity loss: KL divergence vs MAE vs MSE -------------------------------------
p = 0.1
q = np.linspace(0.001, 0.999, 500)
kl = p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
fig, ax = plt.subplots()
ax.plot(q, kl, color=COLORS["blue"], label="KL divergence D_KL(p ‖ q)")
ax.plot(q, np.abs(p - q), color=COLORS["orange"], ls="--", label="absolute error |p − q|")
ax.plot(q, (p - q) ** 2, color=COLORS["green"], ls=":", lw=2.5, label="squared error (p − q)²")
ax.axvline(p, color=COLORS["gray"], lw=1)
ax.text(p + 0.015, 0.9, "target sparsity p = 0.1", color=COLORS["gray"], fontsize=10, va="top")
ax.set_xlim(0, 1)
ax.set_ylim(0, 0.95)
ax.set_xlabel("actual sparsity q (a coding unit's mean activation over the batch)")
ax.set_ylabel("sparsity loss")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.32))
save(fig, "sparsity_loss")

# 3. Variational autoencoder with the reparameterization trick ---------------------
fig, ax = blank((8.0, 4.0), (0, 14), (0, 6.4))
box(ax, 0.9, 3.0, 1.4, 1.0, "input x", COLORS["gray"])
box(ax, 3.1, 3.0, 1.7, 1.4, "encoder", COLORS["blue"])
box(ax, 5.9, 4.3, 2.0, 0.9, "mean μ", COLORS["blue"])
box(ax, 5.9, 1.7, 2.6, 1.2, "log-variance γ\nσ = exp(γ / 2)", COLORS["blue"], fontsize=9.5)
box(ax, 9.3, 3.0, 2.7, 1.1, "z = μ + σ ⊙ ε", COLORS["orange"], fontsize=11)
box(ax, 9.3, 5.4, 2.2, 0.8, "ε ~ N(0, I)", COLORS["red"])
box(ax, 12.0, 3.0, 1.6, 1.4, "decoder", COLORS["green"])
box(ax, 12.0, 0.8, 1.6, 0.9, "output", COLORS["gray"])
arrow(ax, (1.65, 3.0), (2.2, 3.0))
arrow(ax, (4.0, 3.3), (4.85, 4.2))
arrow(ax, (4.0, 2.7), (4.55, 1.9))
arrow(ax, (6.95, 4.2), (7.9, 3.4))
arrow(ax, (7.25, 1.9), (7.9, 2.6))
arrow(ax, (9.3, 4.95), (9.3, 3.62), color=COLORS["red"])
arrow(ax, (10.7, 3.0), (11.15, 3.0))
arrow(ax, (12.0, 2.25), (12.0, 1.32))
ax.text(7.2, 0.45, "all the randomness enters through ε,\nso gradients can flow back through μ and σ",
        ha="center", va="center", fontsize=9.5, color=INK)
ax.text(5.9, 5.6, "latent loss pulls\nμ → 0 and σ → 1", ha="center", va="center", fontsize=9.5, color=COLORS["blue"])
save(fig, "vae_reparameterization")

# 4. The two parts of the VAE latent loss, per coding dimension ---------------------
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
mu = np.linspace(-3, 3, 200)
axes[0].plot(mu, 0.5 * mu ** 2, color=COLORS["blue"])
axes[0].set_xlabel("mean μᵢ")
axes[0].set_ylabel("contribution to the latent loss")
axes[0].set_title("½ μᵢ²\nzero when μᵢ = 0", fontsize=11)
g = np.linspace(-4, 2.2, 200)
axes[1].plot(g, 0.5 * (np.exp(g) - g - 1), color=COLORS["orange"])
axes[1].set_xlabel("log-variance γᵢ = log σᵢ²")
axes[1].set_title("½ (exp(γᵢ) − γᵢ − 1)\nzero when γᵢ = 0, so σᵢ = 1", fontsize=11)
for a in axes:
    a.set_ylim(-0.1, 3.2)
    a.axvline(0, color=COLORS["gray"], lw=1)
fig.tight_layout()
save(fig, "vae_latent_loss")

# 5. VQ-VAE: snap each encoder embedding to the nearest codebook vector --------------
rng = np.random.default_rng(3)
codebook = np.array([[-1.6, 1.2], [1.4, 1.5], [-0.9, -1.4], [1.7, -0.9], [0.1, 0.1]])
emb = np.array([[-1.1, 1.7], [0.9, 1.0], [0.5, -0.3], [1.2, -1.4], [-1.4, -0.8], [-0.4, 0.6]])
fig, ax = plt.subplots(figsize=(5.6, 4.2))
for e in emb:
    k = np.argmin(((codebook - e) ** 2).sum(axis=1))
    arrow(ax, tuple(e), tuple(codebook[k] + 0.12 * (e - codebook[k]) / np.linalg.norm(e - codebook[k])),
          color=COLORS["gray"], lw=1.2)
ax.scatter(emb[:, 0], emb[:, 1], s=55, color=COLORS["blue"], zorder=3, label="encoder output embeddings")
ax.scatter(codebook[:, 0], codebook[:, 1], s=190, marker="*", color=COLORS["orange"], zorder=3,
           label="codebook vectors (trainable)")
for k, c in enumerate(codebook):
    ax.text(c[0] + (-0.4 if k == 0 else 0.16), c[1] + (-0.45 if k == 0 else 0.14), f"code {k}", fontsize=10, color=INK)
ax.set_xlim(-2.4, 2.8)
ax.set_ylim(-2.2, 2.9)
ax.set_xlabel("embedding dimension 1")
ax.set_ylabel("embedding dimension 2")
ax.legend(loc="upper center", ncol=1, bbox_to_anchor=(0.5, 1.22))
save(fig, "vq_codebook")

# 6. The two phases of one GAN training iteration ------------------------------------
fig, ax = blank((7.8, 5.0), (0, 12), (0, 8))
G, D, R = COLORS["green"], COLORS["blue"], COLORS["gray"]
# phase 1
ax.text(0.1, 7.6, "Phase 1: train the discriminator (generator untouched)", fontsize=11, fontweight="bold", color=D)
box(ax, 1.1, 6.3, 1.8, 0.9, "random\ncodings", R, fontsize=9)
box(ax, 3.6, 6.3, 1.8, 0.9, "generator", G, alpha=0.06)
box(ax, 6.3, 6.3, 2.0, 0.8, "fake images\nlabel 0", R, fontsize=9)
box(ax, 6.3, 5.0, 2.0, 0.8, "real images\nlabel 1", R, fontsize=9)
box(ax, 9.3, 5.65, 2.0, 1.2, "discriminator\n(weights\nupdated)", D, fontsize=9, alpha=0.3)
ax.text(11.2, 5.65, "BCE\nloss", ha="center", va="center", fontsize=9.5, color=COLORS["red"])
arrow(ax, (2.0, 6.3), (2.65, 6.3)); arrow(ax, (4.55, 6.3), (5.25, 6.3))
arrow(ax, (7.35, 6.3), (8.25, 5.9)); arrow(ax, (7.35, 5.0), (8.25, 5.4)); arrow(ax, (10.35, 5.65), (10.8, 5.65))
ax.plot([0, 12], [4.1, 4.1], color="#E5E7EB", lw=1)
# phase 2
ax.text(0.1, 3.6, "Phase 2: train the generator (discriminator frozen)", fontsize=11, fontweight="bold", color=G)
box(ax, 1.1, 2.3, 1.8, 0.9, "random\ncodings", R, fontsize=9)
box(ax, 3.6, 2.3, 1.9, 1.2, "generator\n(weights\nupdated)", G, fontsize=9, alpha=0.3)
box(ax, 6.3, 2.3, 2.0, 0.9, "fake images\nlabel 1 (\"real\")", R, fontsize=8.5)
box(ax, 9.3, 2.3, 2.0, 1.1, "discriminator\n(frozen)", D, fontsize=9.5, alpha=0.06)
ax.text(11.2, 2.3, "BCE\nloss", ha="center", va="center", fontsize=9.5, color=COLORS["red"])
arrow(ax, (2.0, 2.3), (2.6, 2.3)); arrow(ax, (4.6, 2.3), (5.25, 2.3))
arrow(ax, (7.35, 2.3), (8.25, 2.3)); arrow(ax, (10.35, 2.3), (10.8, 2.3))
arrow(ax, (11.2, 1.75), (3.6, 1.7), color=COLORS["red"], ls="--", rad=-0.25)
ax.text(7.2, 0.35, "gradients flow back through the discriminator to the generator", ha="center",
        fontsize=9.5, color=COLORS["red"])
save(fig, "gan_two_phases")

# 7. Cosine variance schedule (improved DDPM), T = 4000 -----------------------------
T, s = 4000, 0.008
t = np.linspace(0, T, T + 1)
f = np.cos((t / T + s) / (1 + s) * np.pi / 2) ** 2
alpha_bar = f / f[0]
betas = np.concatenate([[0], np.clip(1 - f[1:] / f[:-1], None, 0.999)])
fig, ax = plt.subplots()
ax.plot(t, alpha_bar, color=COLORS["blue"], label="ᾱₜ: share of the variance still coming from the image")
ax.plot(t, 1 - alpha_bar, color=COLORS["orange"], ls="--", label="1 − ᾱₜ: share coming from noise")
ax.plot(t, np.clip(betas * 100, 0, 1.0), color=COLORS["red"], ls=":", lw=2.2,
        label="βₜ × 100: noise variance added at step t")
ax.set_xlabel("time step t (T = 4,000)")
ax.set_ylabel("value")
ax.set_xlim(0, T)
ax.set_ylim(0, 1.02)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.32))
save(fig, "diffusion_schedule")

# 8. Forward process on a toy image -------------------------------------------------
yy, xx = np.mgrid[-1:1:48j, -1:1:48j]
img = -np.ones((48, 48))
img[(np.hypot(xx, yy) < 0.75) & (np.hypot(xx, yy) > 0.45)] = 1.0     # a ring
img[(np.abs(xx) < 0.12) & (np.abs(yy) < 0.75)] = 1.0                 # a vertical bar
rng = np.random.default_rng(0)
eps = rng.standard_normal(img.shape)
steps = [0, 1000, 2000, 3000, 4000]
fig, axes = plt.subplots(1, 5, figsize=(7.6, 2.3))
for a, step in zip(axes, steps):
    ab = alpha_bar[step]
    xt = np.sqrt(ab) * img + np.sqrt(1 - ab) * eps
    a.imshow(xt, cmap="gray", vmin=-2, vmax=2)
    a.set_title(f"t = {step:,}\nᾱₜ = {ab:.2f}", fontsize=10)
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for sp in a.spines.values():
        sp.set_visible(False)
fig.text(0.5, 0.02, "forward process (add noise) →          ← reverse process (the model removes it)",
         ha="center", fontsize=10.5)
fig.subplots_adjust(bottom=0.14, wspace=0.08)
save(fig, "forward_noising")

# 9. U-Net block diagram ------------------------------------------------------------
fig, ax = blank((7.4, 4.2), (0, 12), (0, 7))
down = [(1.6, 5.6, 2.4, "28 × 28"), (2.9, 3.9, 1.8, "14 × 14"), (4.2, 2.2, 1.3, "7 × 7")]
up = [(7.8, 2.2, 1.3, "7 × 7"), (9.1, 3.9, 1.8, "14 × 14"), (10.4, 5.6, 2.4, "28 × 28")]
for x, y, w, label in down:
    box(ax, x, y, w, 0.9, label, COLORS["blue"], fontsize=9.5)
for x, y, w, label in up:
    box(ax, x, y, w, 0.9, label, COLORS["green"], fontsize=9.5)
box(ax, 6.0, 0.8, 1.9, 0.8, "bottleneck", COLORS["orange"], fontsize=9.5)
pts = [(1.6, 5.15), (2.9, 4.35)], [(2.9, 3.45), (4.2, 2.65)], [(4.2, 1.75), (5.05, 1.0)], \
      [(6.95, 1.0), (7.8, 1.75)], [(7.8, 2.65), (9.1, 3.45)], [(9.1, 4.35), (10.4, 5.15)]
for p0, p1 in pts:
    arrow(ax, p0, p1)
for (x0, y, w0, _), (x1, _, w1, _) in zip(down, reversed(up)):
    arrow(ax, (x0 + w0 / 2 + 0.05, y), (x1 - w1 / 2 - 0.05, y), color=COLORS["red"], ls="--")
ax.text(6.0, 5.85, "skip connections carry fine detail across", ha="center", fontsize=9.5, color=COLORS["red"])
ax.text(1.6, 6.5, "noisy image xₜ  (+ time step t)", ha="center", fontsize=10)
ax.text(10.4, 6.5, "predicted noise", ha="center", fontsize=10)
ax.text(1.5, 2.0, "downsampling\n(smaller, deeper)", ha="center", fontsize=9.5, color=COLORS["blue"])
ax.text(10.6, 2.0, "upsampling\n(back to full size)", ha="center", fontsize=9.5, color=COLORS["green"])
save(fig, "unet")
