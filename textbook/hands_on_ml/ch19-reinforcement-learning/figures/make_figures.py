"""Figures for the chapter 19 flashcards (reinforcement learning).

Run: .venv/bin/python textbook/hands_on_ml/ch19-reinforcement-learning/figures/make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
from figstyle import plt, save, COLORS

import numpy as np
from matplotlib.patches import FancyBboxPatch

INK = COLORS["ink"]


def blank(figsize, xlim, ylim):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, color, fontsize=10, alpha=0.18):
    """A rounded box centred on (x, y) with a label inside."""
    for face, edge, a in ((color, "none", alpha), ("none", color, 1)):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=face, alpha=a, edgecolor=edge, linewidth=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=INK)


def arrow(ax, p0, p1, color=INK, lw=1.5, ls="-", rad=0.0):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


# The MDP of the book's Figure 19-8: T[s][a][s'], R[s][a][s'], possible actions per state.
T = [[[0.7, 0.3, 0.0], [1.0, 0.0, 0.0], [0.8, 0.2, 0.0]],
     [[0.0, 1.0, 0.0], None, [0.0, 0.0, 1.0]],
     [None, [0.8, 0.1, 0.1], None]]
R = [[[10, 0, 0], [0, 0, 0], [0, 0, 0]],
     [[0, 0, 0], [0, 0, 0], [0, 0, -50]],
     [[0, 0, 0], [40, 0, 0], [0, 0, 0]]]
ACTIONS = [[0, 1, 2], [0, 2], [1]]


def init_q():
    Q = np.full((3, 3), -np.inf)
    for s, acts in enumerate(ACTIONS):
        Q[s, acts] = 0.0
    return Q


def q_value_iteration(gamma, n_iterations=50):
    Q, history = init_q(), []
    for _ in range(n_iterations):
        prev = Q.copy()
        for s in range(3):
            for a in ACTIONS[s]:
                Q[s, a] = sum(T[s][a][sp] * (R[s][a][sp] + gamma * prev[sp].max()) for sp in range(3))
        history.append(Q.copy())
    return Q, history


# 1. The agent-environment loop ------------------------------------------------------
fig, ax = blank((6.8, 3.3), (0, 10), (0, 5))
box(ax, 2.0, 2.5, 2.6, 1.5, "agent\n(follows a policy)", COLORS["blue"], fontsize=11)
box(ax, 8.0, 2.5, 2.6, 1.5, "environment", COLORS["green"], fontsize=11)
arrow(ax, (2.0, 3.3), (8.0, 3.3), color=COLORS["blue"], rad=-0.45)
ax.text(5.0, 4.75, "action", ha="center", fontsize=11, color=COLORS["blue"])
arrow(ax, (8.0, 1.7), (2.0, 1.7), color=COLORS["green"], rad=-0.45)
ax.text(5.0, 0.12, "observation (new state) + reward", ha="center", fontsize=11, color=COLORS["green"])
ax.text(5.0, 2.5, "repeat every\ntime step", ha="center", va="center", fontsize=10, color=COLORS["gray"])
save(fig, "agent_environment_loop")

# 2. Computing returns backward (book's example: rewards +10, 0, -50, gamma = 0.8) ----
fig, ax = blank((7.0, 3.3), (0, 12), (0, 5.6))
rewards, returns = [10, 0, -50], [-22, -40, -50]
formulas = ["10 + 0.8 × (−40)", "0 + 0.8 × (−50)", "−50 (last step)"]
for i, (r, g, f) in enumerate(zip(rewards, returns, formulas)):
    x = 2.0 + 4.0 * i
    box(ax, x, 4.5, 3.2, 0.9, f"step {i + 1}: reward {r:+d}".replace("-", "−").replace("+0", "0"),
        COLORS["gray"], fontsize=10.5)
    box(ax, x, 2.2, 3.2, 1.3, f"return = {str(g).replace('-', '−')}\n{f}", COLORS["orange"], fontsize=10)
    arrow(ax, (x, 4.0), (x, 2.9))
for i in (2, 1):
    arrow(ax, (2.0 + 4.0 * i - 1.65, 2.2), (2.0 + 4.0 * (i - 1) + 1.65, 2.2), color=COLORS["red"])
    ax.text(4.0 * i, 2.5, "× γ", ha="center", color=COLORS["red"], fontsize=10.5)
ax.text(6.0, 0.6, "work backward: return = reward + γ × (next step's return), with γ = 0.8",
        ha="center", fontsize=10.5)
save(fig, "discounted_return")

# 3. How fast the discount factor shrinks future rewards --------------------------------
k = np.arange(0, 151)
fig, ax = plt.subplots()
for gamma, c in ((0.9, COLORS["green"]), (0.95, COLORS["orange"]), (0.99, COLORS["blue"])):
    ax.plot(k, gamma ** k, color=c, label=f"γ = {gamma}")
ax.axhline(0.5, color=COLORS["gray"], lw=1, ls="--")
ax.annotate("13 steps", xy=(13.5, 0.5), xytext=(22, 0.7), fontsize=10,
            arrowprops=dict(arrowstyle="-|>", color=COLORS["orange"]), color=COLORS["orange"])
ax.annotate("69 steps", xy=(69, 0.5), xytext=(80, 0.7), fontsize=10,
            arrowprops=dict(arrowstyle="-|>", color=COLORS["blue"]), color=COLORS["blue"])
ax.text(149, 0.515, "counts half as much", ha="right", fontsize=9.5, color=COLORS["gray"])
ax.set_xlabel("steps into the future, k")
ax.set_ylabel("weight of a reward, γᵏ")
ax.set_xlim(0, 150)
ax.set_ylim(0, 1.02)
ax.legend(loc="upper right")
save(fig, "discount_weights")

# 4. The optimal action in state s1 flips as gamma grows --------------------------------
gammas = np.linspace(0.80, 0.98, 37)
gap = np.array([np.subtract(*q_value_iteration(g, 600)[0][1, [2, 0]]) for g in gammas])
fig, ax = plt.subplots()
ax.plot(gammas, gap, color=COLORS["red"])
ax.axhline(0, color=INK, lw=1)
ax.fill_between(gammas, gap, 0, where=gap < 0, color=COLORS["blue"], alpha=0.15)
ax.fill_between(gammas, gap, 0, where=gap > 0, color=COLORS["red"], alpha=0.2)
for g in (0.90, 0.95):
    ax.axvline(g, color=COLORS["gray"], lw=1, ls="--")
ax.text(0.86, -3.5, "staying put (a₀) is better", ha="center", fontsize=10.5, color=COLORS["blue"])
ax.text(0.955, 1.6, "going through\nthe fire (a₂)\nis better", ha="left", va="bottom", fontsize=10.5, color=COLORS["red"])
ax.text(0.899, 2.2, "γ = 0.90", ha="right", fontsize=10)
ax.text(0.949, 2.2, "γ = 0.95", ha="right", fontsize=10)
ax.set_xlabel("discount factor γ")
ax.set_ylabel("Q*(s₁, a₂) − Q*(s₁, a₀)")
ax.set_xlim(0.80, 0.98)
ax.set_ylim(-14, 4)
save(fig, "gamma_changes_policy")

# 5. Q-value iteration (model known) vs Q-learning (model unknown) ---------------------
_, hist = q_value_iteration(0.9, 50)
rng = np.random.default_rng(42)
Q, state, ql = init_q(), 0, []
for it in range(10_000):
    action = rng.choice(ACTIONS[state])
    nxt = rng.choice(3, p=T[state][action])
    alpha = 0.05 / (1 + it * 0.005)
    Q[state, action] = (1 - alpha) * Q[state, action] + alpha * (R[state][action][nxt] + 0.9 * Q[nxt].max())
    state = nxt
    ql.append(Q[0, 0])
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
axes[0].plot(range(1, 51), [h[0, 0] for h in hist], color=COLORS["blue"])
axes[0].set_title("Q-value iteration\n(T and R known)", fontsize=11)
axes[0].set_xlabel("iterations")
axes[0].set_ylabel("estimate of Q(s₀, a₀)")
axes[1].plot(range(1, 10_001), ql, color=COLORS["orange"], lw=1.5)
axes[1].set_title("Q-learning\n(learning from sampled transitions)", fontsize=11)
axes[1].set_xlabel("iterations")
for a in axes:
    a.axhline(hist[-1][0, 0], color=COLORS["gray"], lw=1, ls="--")
axes[0].text(49, hist[-1][0, 0] - 1.7, "optimal value ≈ 18.9", ha="right", fontsize=9.5, color=COLORS["gray"])
fig.tight_layout()
save(fig, "q_iteration_vs_q_learning")

# 6. Epsilon-greedy: the book's linear decay for the CartPole DQN -----------------------
ep = np.arange(0, 801)
eps = np.maximum(1 - ep / 500, 0.01)
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.fill_between(ep, 0, eps, color=COLORS["orange"], alpha=0.25)
ax.fill_between(ep, eps, 1, color=COLORS["blue"], alpha=0.2)
ax.plot(ep, eps, color=COLORS["ink"])
ax.text(120, 0.3, "random action\n(explore)", ha="center", fontsize=10.5, color=INK)
ax.text(560, 0.55, "greedy action: highest Q-value\n(exploit)", ha="center", fontsize=10.5, color=INK)
ax.set_xlabel("training episode")
ax.set_ylabel("ε = probability of a random action")
ax.set_xlim(0, 800)
ax.set_ylim(0, 1)
save(fig, "epsilon_decay")

# 7. Online model and target model ------------------------------------------------------
fig, ax = blank((7.8, 3.7), (0, 14), (0, 6))
box(ax, 1.6, 4.6, 2.8, 1.0, "state s, action a", COLORS["gray"], fontsize=9.5)
box(ax, 1.6, 1.4, 2.8, 1.0, "next state s′,\nreward r", COLORS["gray"], fontsize=9.5)
box(ax, 5.9, 4.6, 3.4, 1.2, "online model\n(trained every step)", COLORS["blue"], fontsize=9.5)
box(ax, 5.9, 1.4, 3.4, 1.2, "target model\n(frozen copy)", COLORS["orange"], fontsize=9.5)
box(ax, 11.3, 4.6, 3.2, 1.0, "prediction Q(s, a)", COLORS["blue"], fontsize=9.5)
box(ax, 11.3, 1.4, 4.6, 1.0, "target r + γ · maxₐ′ Q(s′, a′)", COLORS["orange"], fontsize=9.5)
arrow(ax, (3.05, 4.6), (4.15, 4.6)); arrow(ax, (3.05, 1.4), (4.15, 1.4))
arrow(ax, (7.65, 4.6), (9.65, 4.6)); arrow(ax, (7.65, 1.4), (8.95, 1.4))
arrow(ax, (5.9, 3.95), (5.9, 2.05), color=COLORS["red"], ls="--")
ax.text(6.1, 3.0, "copy the weights\nevery N steps", ha="left", va="center", fontsize=9.5, color=COLORS["red"])
ax.annotate("", xy=(11.3, 4.05), xytext=(11.3, 1.95), arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=1.5))
ax.text(11.5, 3.0, "loss", ha="left", va="center", fontsize=10)
save(fig, "target_network")

# 8. Why taking the max of noisy estimates overestimates ----------------------------------
rng = np.random.default_rng(1)
noise = rng.normal(0, 1, size=(20_000, 4))      # 4 actions whose true Q-value is 0
fig, ax = plt.subplots(figsize=(6.4, 3.3))
bins = np.linspace(-4, 4, 60)
ax.hist(noise[:, 0], bins=bins, density=True, color=COLORS["blue"], alpha=0.45,
        label="noisy estimate of one action's Q-value")
ax.hist(noise.max(axis=1), bins=bins, density=True, color=COLORS["red"], alpha=0.45,
        label="max over the 4 actions' estimates")
ax.axvline(0, color=INK, lw=1.5)
ax.axvline(noise.max(axis=1).mean(), color=COLORS["red"], lw=1.5, ls="--")
ax.text(-0.1, 0.63, "true value = 0", ha="right", fontsize=10)
ax.text(noise.max(axis=1).mean() + 0.1, 0.63, f"mean of the max ≈ {noise.max(axis=1).mean():.2f}", ha="left",
        fontsize=10, color=COLORS["red"])
ax.set_xlabel("estimated Q-value (4 equally good actions, true Q = 0, noise std 1)")
ax.set_ylabel("density")
ax.set_ylim(0, 0.7)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.3))
save(fig, "max_overestimation")

# 9. Actor-critic --------------------------------------------------------------------------
fig, ax = blank((7.8, 3.9), (0, 14), (0, 6.2))
box(ax, 1.0, 3.1, 1.6, 1.0, "state s", COLORS["gray"])
box(ax, 3.7, 3.1, 2.6, 1.4, "shared body\n(hidden layers)", COLORS["gray"], fontsize=9.5)
box(ax, 7.4, 4.9, 3.2, 1.1, "actor head:\naction probabilities", COLORS["blue"], fontsize=9.5)
box(ax, 7.4, 1.3, 3.2, 1.1, "critic head:\nstate value V(s)", COLORS["orange"], fontsize=9.5)
box(ax, 11.8, 4.9, 4.0, 1.1, "actor loss:\n−log π(a | s) × TD error", COLORS["blue"], fontsize=9.5)
box(ax, 11.8, 1.3, 4.0, 1.1, "critic loss:\n(V(s) − target)²", COLORS["orange"], fontsize=9.5)
arrow(ax, (1.85, 3.1), (2.35, 3.1))
arrow(ax, (5.05, 3.5), (5.75, 4.5)); arrow(ax, (5.05, 2.7), (5.75, 1.7))
arrow(ax, (9.05, 4.9), (9.75, 4.9)); arrow(ax, (9.05, 1.3), (9.75, 1.3))
arrow(ax, (11.8, 1.9), (11.8, 4.3), color=COLORS["red"], ls="--")
ax.text(11.6, 3.1, "TD error = r + γ·V(s′) − V(s)", ha="center", va="center", fontsize=9, color=COLORS["red"],
        bbox=dict(facecolor="white", edgecolor="none", pad=2))
save(fig, "actor_critic")
