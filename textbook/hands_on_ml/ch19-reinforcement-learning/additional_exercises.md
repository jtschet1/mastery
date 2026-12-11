# Chapter 19 — Reinforcement Learning

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md; the two files together make 16 cards for this chapter.
The cards that asked for code (1, 7, 10 and 12) moved to coding_problems.md,
so the numbering has gaps.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 2. How does a PyTorch policy network pick a discrete action, and why sample the action instead of taking the most likely one?

The network maps a state to action logits (for two actions, a single logit for action 1 is enough), with no final sigmoid or softmax, for performance and numerical stability. You wrap the logits in a probability distribution, sample from it, and keep the log probability, which the policy gradient loss needs:

```python
def choose_action(model, obs):
    logit = model(torch.as_tensor(obs))
    dist = torch.distributions.Bernoulli(logits=logit)  # Categorical if >2 actions
    action = dist.sample()
    return int(action.item()), dist.log_prob(action)
```

Sampling balances exploration and exploitation: actions that worked become more likely, but the others still get tried now and then, so the agent can discover better ones. For continuous actions, the network instead outputs the mean and the (log) standard deviation of a Gaussian distribution to sample from.

Pages: 1196-1199 (Neural Network Policies)

## 3. Explain the REINFORCE algorithm and its loss function.

REINFORCE (Monte Carlo policy gradient) repeats these steps:

1. Play a full episode with the stochastic policy, recording each action's log probability and each reward.
2. Compute each action's return rₜ: the discounted sum of the rewards from that step on (reward + γ·next reward + γ²·the one after + …), computed backward through the episode.
3. Standardize the returns (subtract their mean, divide by their standard deviation) to stabilize training.
4. Take a gradient step on L(θ) = −∑ₜ log π_θ(aₜ | sₜ)·rₜ.

Minimizing L raises the probability of actions whose return was above average and lowers it for the others, which amounts to following the gradient of the expected return. It's simple but sample-inefficient, since single-episode returns are very noisy, and unstable, since it only trains on the states the current policy reaches, so it can forget how to handle the others.

Pages: 1200-1204 (Evaluating Actions: The Credit Assignment Problem; Solving the CartPole Using Policy Gradients)

## 4. State the Bellman optimality equation and explain how Q-value iteration turns it into an algorithm.

For a Markov decision process with known dynamics, the optimal state values satisfy, for every state s:

V*(s) = maxₐ ∑ₛ′ T(s, a, s′)·[R(s, a, s′) + γ·V*(s′)]

T(s, a, s′) is the probability of landing in s′ after taking action a in s, R(s, a, s′) is the reward for that transition, and γ is the discount factor. In words: a state's optimal value is what you get on average by taking the best action, the immediate reward plus the discounted optimal value of wherever you land.

Q-value iteration applies the same recursion to state-action pairs. Initialize all Q-values to 0 (−∞ for impossible actions) and repeatedly update every pair:

Qₖ₊₁(s, a) ← ∑ₛ′ T(s, a, s′)·[R(s, a, s′) + γ·maxₐ′ Qₖ(s′, a′)]

This dynamic-programming update converges to the optimal Q-values Q*(s, a), and the optimal policy is then simply π*(s) = argmaxₐ Q*(s, a).

Pages: 1207-1209 (Markov Decision Processes)

## 5. What is the Q-learning update rule, and what are the TD target and the TD error?

Q-learning adapts Q-value iteration to the realistic case where the transition probabilities and rewards are unknown. Instead of averaging over all possible next states, it learns from each transition (s, a, r, s′) the agent actually experiences, keeping a running average:

Q(s, a) ← (1 − α)·Q(s, a) + α·(r + γ·maxₐ′ Q(s′, a′))

r + γ·maxₐ′ Q(s′, a′) is the TD target: the observed reward plus the value of acting optimally from s′ on, discounted by γ. Its difference from the current estimate Q(s, a) is the TD error, and each update moves Q(s, a) a fraction α of the way toward the target. TD learning does the same for state values: V(s) ← V(s) + α·(r + γ·V(s′) − V(s)). As with SGD, α must be gradually decreased for the estimates to settle instead of bouncing around. Once the Q-values are accurate, the policy is to pick argmaxₐ Q(s, a).

Pages: 1210-1211 (Temporal Difference Learning; Q-Learning)

## 6. How does an ε-greedy exploration policy work, and what is an exploration function?

Q-learning only works if the exploration policy visits the environment thoroughly; a purely random policy eventually does, but it can take extremely long. An ε-greedy policy acts randomly with probability ε and greedily (highest estimated Q-value) with probability 1 − ε. As the estimates improve, it spends more and more time in the interesting parts of the environment while still visiting unknown regions. ε usually starts high (e.g., 1.0) and is gradually reduced (e.g., to 0.05).

An exploration function instead makes rarely tried actions look attractive by adding a bonus to the Q-values in the update target:

Q(s, a) ← (1 − α)·Q(s, a) + α·(r + γ·maxₐ′ f(Q(s′, a′), N(s′, a′)))

N(s′, a′) counts how often action a′ was chosen in state s′, and f(Q, N) = Q + κ/(1 + N), where the curiosity hyperparameter κ sets how strongly the agent is drawn to the unknown.

Pages: 1214 (Exploration Policies)

## 8. Why is basic deep Q-learning unstable, and how does a target network fix this?

The same network predicts Q(s, a) and also computes its own targets r + γ·maxₐ′ Q(s′, a′), so every update shifts the targets too, like a dog chasing its tail; training can oscillate, diverge, or freeze. The fix is to use two DQNs. The online model learns at every step and drives the agent, while the target model, a clone of it, is used only to compute the targets. The target model's weights are copied from the online model at regular intervals (e.g., every 10,000 steps for Atari), so the targets stay fixed in between and the feedback loop is damped:

```python
import copy
target_model = copy.deepcopy(model)                 # created once
# in each training step, compute the targets with the target model:
with torch.inference_mode():
    max_next_Q = target_model(next_state).max(dim=1).values
# every sync_interval steps:
target_model.load_state_dict(model.state_dict())
```

Pages: 1222 (Implementing Deep Q-Learning; DQN Improvements)

## 9. What problem does each of these DQN improvements address: double DQN, prioritized experience replay, and dueling DQN?

- Double DQN: taking the max over noisy Q-estimates tends to overestimate Q-values. So the online model picks the best next action and the target model evaluates it: y = r + γ·Q_target(s′, argmaxₐ′ Q_online(s′, a′)).
- Prioritized experience replay (PER): uniform sampling wastes time on unsurprising experiences. Each one gets priority p = |δ|, its latest TD error plus a small constant (new ones start very high so they're sampled at least once), and is sampled with probability P ∝ p^ζ (ζ = 0 means uniform). To compensate for this bias, its loss is weighted by w = (n·P)^(−β), where n is the buffer size and β is raised toward 1 during training.
- Dueling DQN: the network estimates a state value V(s) and an advantage A(s, a) per action, and outputs Q(s, a) = V(s) + A(s, a) − maxₐ′ A(s, a′), since the best action's advantage should be 0.

Pages: 1223-1224 (DQN Improvements)

## 11. What do A3C, A2C, SAC, and PPO each add to the basic actor-critic, and which would you reach for first?

- A3C (asynchronous advantage actor-critic): several agents explore their own copies of the environment in parallel, asynchronously pushing weight updates to a master network and pulling its latest weights; the critic estimates action advantages rather than state values.
- A2C: A3C without the asynchrony; synchronous updates over larger batches make better use of a GPU.
- SAC (soft actor-critic): maximizes the entropy of its actions as well as the rewards (be as unpredictable as possible while still earning rewards), which drives exploration and makes it very sample-efficient.
- PPO (proximal policy optimization): built on A2C, it clips the loss to prevent excessively large policy updates, which often destabilize training; it's a simpler take on TRPO.

Rule of thumb: PPO is a strong general-purpose default, SAC is the most sample-efficient for continuous actions (e.g., robotics), and DQN remains strong for discrete tasks like Atari or board games.

Pages: 1227-1229 (Actor-Critic Algorithms)
