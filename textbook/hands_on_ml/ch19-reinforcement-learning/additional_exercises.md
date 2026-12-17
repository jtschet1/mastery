# Chapter 19 — Reinforcement Learning

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md. The cards that asked for code (1, 7, 10 and 12) moved to
coding_problems.md, so the numbering has gaps.

Revision: no card was removed from this file (none was non-technical), but the
code snippets were taken out of cards 2 and 8, which now explain the idea in
words. New cards are numbered from 101: foundation cards (marked Type:
foundation) teach the concepts the other cards rely on and sit just before the
first card that needs them, so card numbers are not in file order; scenario
cards (Type: scenario) are at the end. Every card has a Choices block for
multiple-choice mode, and some have figures made by figures/make_figures.py
and math formula blocks. All of it was written by Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. Define the basic vocabulary of reinforcement learning: agent, environment, observation, action, reward, and episode.
Type: foundation

In reinforcement learning (RL), a software agent interacts with an environment in a loop:
- The agent is the program that decides what to do (e.g., the controller of a robot, or a game-playing program).
- The environment is everything it interacts with: the real world, or a simulation such as a game.
- An observation is what the agent perceives at a given step (sensor readings, a screenshot). The state is the full situation of the environment; an observation may reveal all of it or only part.
- An action is what the agent does at that step (a joystick position, a motor signal).
- A reward is a number the environment sends back after each action. Positive is good, negative is bad; there may be no positive rewards at all (a maze that costs −1 per step).
- An episode is one run of the environment from a reset until the game is over or interrupted.

Figure: agent_environment_loop.svg | At every step the agent acts, and the environment answers with an observation and a reward

The agent's objective is to learn, by trial and error, to act in a way that maximizes its expected rewards over time.

Pages: 1187-1188, 1194-1195 (What Is Reinforcement Learning?; Introduction to the Gymnasium Library)

### Choices
- The agent is the simulator, the environment is the neural network, an observation is a label, and a reward is the loss computed on each training batch.
- The agent chooses rewards, the environment chooses actions, an observation is the sum of past rewards, and an episode is one pass over the training set.
+ The agent chooses actions; the environment responds with an observation and a reward (a number saying how good that was); an episode is one run until the end.
- The agent labels observations, the environment checks the labels, a reward is the accuracy on a batch, and an episode is one gradient descent step.

## 102. What is a policy, what makes it stochastic, and what are the main ways of searching for a good one?
Type: foundation

A policy is the algorithm the agent uses to determine its actions: anything that maps what the agent observes to what it does. It can be a hardcoded rule or a neural network that takes observations as inputs and outputs the action to take. The policy's adjustable numbers are its parameters.

A stochastic policy involves randomness: the same observation can lead to different actions. Example: a robot vacuum that moves forward with probability p each second, and otherwise turns by a random angle between −r and +r. Its two parameters are p and r.

Ways to find good parameters (policy search):
- Brute force: try many parameter values and keep the best. Hopeless when the policy space is large.
- Genetic algorithms: try a population of policies, keep the best ones, and create offspring by copying them with random variations; repeat over generations.
- Policy gradients (PG): estimate the gradient of the rewards with regard to the policy parameters, and tweak the parameters in the direction of higher rewards (gradient ascent).

Pages: 1190-1191 (Policy Gradients)

### Choices
- A policy is the reward function of the environment; it is stochastic if rewards are noisy; it is found by value iteration over all states.
+ A policy is the agent's rule for choosing actions; it is stochastic if it involves randomness; it can be found by brute-force search, genetic algorithms, or policy gradients.
- A policy is a table of transition probabilities; it is stochastic if those probabilities sum to 1; it is found by counting observed transitions.
- A policy is the estimate of each state's expected return; it is stochastic if computed from samples; it is found by temporal difference learning.

## 103. What is the exploration/exploitation dilemma?
Type: foundation

It is the tension between two things an RL agent must do with its limited time:
- Exploit: choose the actions it currently believes are best, to collect rewards now.
- Explore: try other actions, which may look worse right now, to find out whether they are actually better.

Only exploiting means the agent may lock onto a mediocre choice forever, because it never gathers evidence about the alternatives. Only exploring means it never uses what it has learned. The book's analogy: at a new restaurant you pick a dish at random and it's good. You should become more likely to order it again, but not 100% likely, or you will never try the other dishes, some of which may be better.

Unlike supervised learning, where the training data is simply given, an RL agent generates its own training data through its choices, so how it balances the two determines what it can learn. Tools for this balance include sampling actions from a stochastic policy, ε-greedy policies, exploration bonuses, and entropy terms in the loss.

Pages: 1197-1198 (Neural Network Policies)

### Choices
- The difficulty of knowing which past action deserves the credit for a reward that arrives many steps later.
- The trade-off between a model that is too simple to fit the data and one so flexible that it fits the noise.
+ The trade-off between choosing actions already known to work well and trying other actions that might turn out to be better.
- The difficulty of training a network whose targets are produced by the network itself, so they shift at every update.

## 2. How does a neural network policy pick a discrete action, and why sample the action instead of taking the most likely one?

The policy network takes the state (for CartPole, the 4 numbers of the observation) and outputs one score per possible action; with only two actions, a single output is enough. These scores are logits: raw numbers that become probabilities through a sigmoid (two actions) or a softmax (more). The network has no final sigmoid or softmax, for performance and numerical stability; the probability distribution is built from the logits directly.

```math
p = exp(logit) / (1 + exp(logit))
```

Here p is the probability of action 1 (push right) and 1 − p that of action 0 (a Bernoulli distribution; with more than two actions, a categorical distribution). The agent samples its action from this distribution: if p = 0.7, it goes right 70% of the time. It also keeps the log probability of the action it sampled, log(p) or log(1 − p), which the policy gradient loss needs.

Why sample rather than take the most likely action? To balance exploration and exploitation: actions that worked become more likely, but the others still get tried now and then, so the agent can discover better ones.

For continuous actions, the network instead outputs the mean and the (log) standard deviation of a Gaussian distribution to sample from.

Pages: 1196-1199 (Neural Network Policies)

### Choices
- It outputs a Q-value per action and takes the argmax, except with probability ε, when it acts randomly; sampling is avoided because it makes the gradients noisy.
- It outputs the action directly as a number rounded to the nearest integer; sampling is only used at test time to make the evaluation episodes differ.
+ It outputs logits that define action probabilities and samples the action from them; sampling keeps the agent trying less likely actions, balancing exploration and exploitation.
- It outputs logits that define action probabilities and always picks the most probable; sampling would stop the agent from exploiting what it has learned.

## 104. What is an action's return, and how do you compute it?
Type: foundation

An action's return is the sum of all the rewards that come after it, each multiplied by the discount factor γ (gamma, between 0 and 1) once for every step of delay. It is how RL scores an action: not by its immediate reward alone, but by everything that followed.

```math
return at step t = rₜ + γ · rₜ₊₁ + γ² · rₜ₊₂ + γ³ · rₜ₊₃ + …
```

rₜ is the reward received right after the action at step t, rₜ₊₁ the next one, and so on.

Example with γ = 0.8 and rewards +10, 0, −50: the first action's return is 10 + 0.8 × 0 + 0.8² × (−50) = −22. So an action followed by an immediate +10 is still judged bad, because of what came after.

Figure: discounted_return.svg | Returns are computed backward: each one is its reward plus γ times the next return

In practice you compute returns from the last step backward: the last return is the last reward, and each earlier one is its reward plus γ times the return of the next step (−50, then 0 + 0.8 × (−50) = −40, then 10 + 0.8 × (−40) = −22).

Pages: 1200-1201 (Evaluating Actions: The Credit Assignment Problem)

### Choices
- The reward received immediately after the action, divided by the discount factor to compensate for the delay between acting and being rewarded.
- The sum of all rewards received before the action, each multiplied by the discount factor once per step elapsed since it was received.
- The average reward per step over the whole episode, which is the same number for every action taken during that episode.
+ The sum of the rewards that follow the action, each multiplied by the discount factor once per step of delay; computed backward from the end of the episode.

## 3. Explain the REINFORCE algorithm and its loss function.

REINFORCE (also called Monte Carlo policy gradient) trains a policy network directly from complete episodes. It repeats these steps:

1. Play a full episode with the stochastic policy, recording each action's log probability and each reward.
2. Compute each action's return rₜ: the discounted sum of the rewards from that step on, computed backward through the episode.
3. Standardize the returns (subtract their mean, divide by their standard deviation). Optional, but it stabilizes training.
4. Take a gradient descent step on the loss:

```math
L(θ) = − ∑ₜ log π_θ(aₜ | sₜ) · rₜ
```

π_θ(aₜ | sₜ) is the probability the policy network (with parameters θ) gave to the action aₜ it actually took in state sₜ, and rₜ is that action's return.

Minimizing L raises the probability of actions followed by a high return and lowers it for actions followed by a low one, which amounts to following the gradient of the expected discounted rewards.

It's simple but sample-inefficient (it needs a great many episodes), because single-episode returns are very noisy estimates of how good an action was. It's also unstable: it only trains on the states the current policy reaches, so it can forget how to handle the others.

Pages: 1200-1204 (Evaluating Actions: The Credit Assignment Problem; Solving the CartPole Using Policy Gradients)

### Choices
- After every single step, it moves Q(s, a) toward the reward plus the discounted best Q-value of the next state; the loss is the squared TD error.
+ After each full episode, it weights each taken action's log probability by its return; minimizing −∑ log π(aₜ | sₜ)·rₜ makes actions with high returns more likely.
- After each full episode, it weights each taken action's log probability by its return; minimizing +∑ log π(aₜ | sₜ)·rₜ makes actions with high returns more likely.
- After every single step, it weights the action's log probability by the TD error from a value network; the loss also trains that value network.

## 105. What are a Markov chain and a Markov decision process (MDP)?
Type: foundation

A Markov chain is a random process with a fixed number of states that jumps from state to state at each step. The probability of going from state s to state s′ is fixed and depends only on the pair (s, s′), not on how the process got to s: the process has no memory. A state with no way out is called a terminal state.

A Markov decision process (MDP) adds an agent and rewards:
- At each step, the agent chooses one of several possible actions.
- The transition probabilities depend on the chosen action: T(s, a, s′) is the probability of landing in s′ after taking action a in state s (they sum to 1 over s′).
- Transitions can return a reward, positive or negative: R(s, a, s′).
- The agent's goal is to find a policy that maximizes its cumulative (discounted) reward over time.

Example from the book: in state s₀, action a₀ gives +10 and stays in s₀ with probability 0.7, but moves to s₁ with probability 0.3. An MDP is the standard mathematical model of an RL problem with discrete actions; in real problems the agent doesn't know T and R in advance.

Pages: 1204-1207 (Markov Decision Processes)

### Choices
- A Markov chain is a sequence of actions chosen by an agent; an MDP is the same sequence with the rewards removed, so that only state transitions remain.
- A Markov chain is a process whose next state depends on its whole history; an MDP limits that memory to the last few states to make learning tractable.
- A Markov chain is a neural network policy with no hidden state; an MDP is a policy that also estimates the value of each state it visits.
+ A Markov chain jumps between states with fixed probabilities that depend only on the current state; an MDP adds actions that change those probabilities, and rewards.

## 106. What are the optimal state value V*(s) and the optimal Q-value Q*(s, a), and how do you get the optimal policy from Q-values?
Type: foundation

Both are expected returns under optimal behaviour, in an MDP:

- V*(s), the optimal state value, is the sum of all discounted future rewards the agent can expect on average starting from state s, assuming it acts optimally.
- Q*(s, a), the optimal state-action value or Q-value (Q for quality), is the sum of discounted future rewards the agent can expect on average if it starts in state s and chooses action a (whatever its outcome turns out to be), assuming it acts optimally after that action.

The difference is the forced first action. V* already assumes the best first action, so V*(s) is the largest Q-value available in s.

State values alone don't tell the agent what to do, since it would also need to know where each action leads. Q-values do: in state s, choose the action with the highest Q-value.

```math
π*(s) = argmaxₐ Q*(s, a)        V*(s) = maxₐ Q*(s, a)
```

π* is the optimal policy, and argmaxₐ means the action a that maximizes the expression. In the book's example MDP with γ = 0.9, Q*(s₀, ·) ≈ (18.9, 17.0, 13.6), so the best action in s₀ is a₀.

Pages: 1207-1210 (Markov Decision Processes)

### Choices
+ V*(s) is the expected discounted return from state s when acting optimally; Q*(s, a) is the same after first taking action a; the optimal policy picks the action with the highest Q-value.
- V*(s) is the immediate reward for entering state s; Q*(s, a) is the immediate reward for taking action a there; the optimal policy picks the action with the highest immediate reward.
- V*(s) is the probability of reaching state s; Q*(s, a) is the probability that the policy takes action a there; the optimal policy samples actions with those probabilities.
- V*(s) is the expected return from state s under a random policy; Q*(s, a) is how much better action a is than average; the optimal policy picks any action with positive Q-value.

## 4. State the Bellman optimality equation and explain how Q-value iteration turns it into an algorithm.

For a Markov decision process with known dynamics, the optimal state values satisfy, for every state s:

```math
V*(s) = maxₐ ∑ₛ′ T(s, a, s′) · [ R(s, a, s′) + γ · V*(s′) ]
```

T(s, a, s′) is the probability of landing in s′ after taking action a in s, R(s, a, s′) is the reward for that transition, and γ is the discount factor. In words: a state's optimal value is what you get on average by taking the best action, namely the immediate reward plus the discounted optimal value of wherever you land. The equation is recursive: values are defined in terms of other values.

Q-value iteration applies the same recursion to state-action pairs. Initialize all Q-value estimates to 0 (−∞ for impossible actions) and repeatedly update every pair, using the previous round's estimates Qₖ on the right:

```math
Qₖ₊₁(s, a) ← ∑ₛ′ T(s, a, s′) · [ R(s, a, s′) + γ · maxₐ′ Qₖ(s′, a′) ]
```

This is dynamic programming (solving a problem through smaller subproblems, iteratively), and the estimates converge to the optimal Q-values Q*(s, a). The optimal policy is then π*(s) = argmaxₐ Q*(s, a). The catch: it needs T and R, which a real agent usually doesn't know.

Pages: 1207-1209 (Markov Decision Processes)

### Choices
- A state's optimal value is the average, over all actions, of the immediate reward only; Q-value iteration estimates it by playing random episodes and averaging returns.
- A state's optimal value is the best action's expected reward plus discounted next-state value; Q-value iteration moves one Q-value per sampled transition, without knowing T or R.
+ A state's optimal value is the best action's expected reward plus discounted next-state value; Q-value iteration repeatedly applies this update to every state-action pair, using the known T and R.
- A state's optimal value is the log probability of the best action times its return; Q-value iteration follows the gradient of this quantity with regard to the policy parameters.

## 5. What is the Q-learning update rule, and what are the TD target and the TD error?

Q-learning adapts Q-value iteration to the realistic case where the transition probabilities and rewards are unknown. Instead of averaging over all possible next states, it learns from each transition (s, a, r, s′) the agent actually experiences (in state s it took action a, got reward r, landed in s′), keeping a running average:

```math
Q(s, a) ← (1 − α) · Q(s, a) + α · ( r + γ · maxₐ′ Q(s′, a′) )
```

α is the learning rate (e.g., 0.01) and γ the discount factor.

- The TD target is r + γ·maxₐ′ Q(s′, a′): the observed reward plus the discounted value of acting optimally from s′ on. It is a one-step-better estimate of what Q(s, a) should be.
- The TD error is the target minus the current estimate Q(s, a). Each update moves Q(s, a) a fraction α of the way toward the target.

TD stands for temporal difference. TD learning does the same for state values: V(s) ← V(s) + α·(r + γ·V(s′) − V(s)). As with stochastic gradient descent, α must be gradually decreased for the estimates to settle instead of bouncing around. Once the Q-values are accurate, the policy is to pick argmaxₐ Q(s, a).

Figure: q_iteration_vs_q_learning.svg | On the book's small MDP, Q-learning needs thousands of sampled transitions where Q-value iteration needs about 20 sweeps

Pages: 1210-1212 (Temporal Difference Learning; Q-Learning)

### Choices
- Q(s, a) is replaced by the average return of all episodes that took a in s; the TD target is the episode's total reward, and the TD error is its variance.
- Q(s, a) moves a fraction α toward r + γ·Q(s′, a′) for the action a′ the agent actually takes next; the TD target is r alone, and the TD error is γ·Q(s′, a′).
- Q(s, a) is recomputed as the sum over next states of T(s, a, s′)·[R + γ·max Q(s′, a′)]; the TD target is T, and the TD error is the change in Q.
+ Q(s, a) moves a fraction α toward r + γ·maxₐ′ Q(s′, a′) after each observed transition; that quantity is the TD target, and its gap from Q(s, a) is the TD error.

## 6. How does an ε-greedy exploration policy work, and what is an exploration function?

Q-learning only works if the exploration policy (the policy the agent follows while learning) visits the environment thoroughly. A purely random policy eventually does, but it can take extremely long.

An ε-greedy policy (ε is epsilon) acts randomly with probability ε and greedily, i.e., choosing the action with the highest estimated Q-value, with probability 1 − ε. As the estimates improve, it spends more and more time in the interesting parts of the environment while still visiting unknown regions. ε usually starts high (e.g., 1.0) and is gradually reduced (e.g., to 0.05).

Figure: epsilon_decay.svg | A typical ε schedule: mostly random actions early on, mostly greedy ones later

An exploration function instead makes rarely tried actions look attractive, by adding a bonus to the Q-values in the update target:

```math
Q(s, a) ← (1 − α) · Q(s, a) + α · ( r + γ · maxₐ′ f(Q(s′, a′), N(s′, a′)) )
f(Q, N) = Q + κ / (1 + N)
```

N(s′, a′) counts how often action a′ was chosen in state s′, so the bonus shrinks as an action gets tried. The curiosity hyperparameter κ (kappa) sets how strongly the agent is drawn to the unknown.

Pages: 1214 (Exploration Policies)

### Choices
- ε-greedy samples each action with probability proportional to its Q-value raised to the power ε; an exploration function is a schedule that decays the learning rate.
+ ε-greedy takes a random action with probability ε and the highest-Q action otherwise; an exploration function adds a bonus to the Q-values of rarely tried actions.
- ε-greedy takes the highest-Q action with probability ε and a random action otherwise; an exploration function subtracts a penalty from the Q-values of rarely tried actions.
- ε-greedy adds Gaussian noise of standard deviation ε to every Q-value; an exploration function is a second network that predicts which states are unvisited.

## 107. What are approximate Q-learning and a deep Q-network (DQN), and how is a DQN trained?
Type: foundation

Plain Q-learning stores one Q-value per state-action pair in a table. That cannot scale: Ms. Pac-Man has about 240 pellets that are each present or eaten, which alone gives about 2²⁴⁰ ≈ 10⁷³ states.

Approximate Q-learning replaces the table with a function Q_θ(s, a), with parameters θ, that estimates the Q-value of any state-action pair. When that function is a deep neural network, it is called a deep Q-network (DQN), and the method is deep Q-learning. In practice the network takes a state as input and outputs one Q-value per possible action.

Training turns Q-learning into regression. For an experienced transition (s, a, r, s′), compute a target Q-value:

```math
y(s, a) = r + γ · maxₐ′ Q_θ(s′, a′)
```

That is the observed reward plus the discounted best Q-value the network itself predicts for the next state (just r if the episode ended). Then take a gradient descent step to bring the prediction Q_θ(s, a) closer to y, using the squared error or the Huber loss. The agent acts with an ε-greedy policy, and transitions are drawn from a replay buffer.

A DQN needs to take a max over actions, so it doesn't suit continuous action spaces.

Pages: 1215-1217 (Approximate Q-Learning and Deep Q-Learning; Implementing Deep Q-Learning)

### Choices
- A DQN is a network that outputs action probabilities; it is trained after each full episode by weighting log probabilities with the returns.
- A DQN is a network that predicts the next state and reward; it is trained by supervised learning on recorded transitions and used for planning ahead.
+ A DQN is a network that estimates Q-values in place of a table; it is trained by regression toward the target r + γ·maxₐ′ Q(s′, a′).
- A DQN is a table of Q-values compressed with PCA; it is trained by Q-value iteration using the known transition probabilities and rewards.

## 8. Why is basic deep Q-learning unstable, and how does a target network fix this?

In basic deep Q-learning, the same network predicts Q(s, a) and also computes its own targets r + γ·maxₐ′ Q(s′, a′). Every gradient step that changes the predictions also shifts the targets, like a dog chasing its own tail. This feedback loop can make training oscillate, diverge, or freeze.

The fix is to use two DQNs:
- The online model learns at every step and is used to move the agent around.
- The target model, a clone of the online model, is used only to compute the targets.

Figure: target_network.svg | The online model is trained toward targets computed by a frozen copy of itself

The target model's weights are not trained. They are copied from the online model at regular intervals (e.g., every 10,000 steps in DeepMind's Atari models), so the targets stay fixed in between. The targets are much more stable, and the feedback loop is damped.

DeepMind combined this with a very large replay buffer, a tiny learning rate, very long training, and a very slowly decreasing ε.

Pages: 1222 (Implementing Deep Q-Learning; DQN Improvements)

### Choices
- Because consecutive experiences are highly correlated; a target network stores past experiences and replays them in random order to break the correlations.
- Because the max over noisy estimates overestimates Q-values; a target network picks the best next action while the online network evaluates that action.
- Because single-episode returns are very noisy; a target network estimates state values so the policy can be updated with the TD error rather than the return.
+ Because the network sets its own targets, which shift at every update; a target network is a copy, refreshed only periodically, that computes the targets.

## 9. What problem does each of these DQN improvements address: double DQN, prioritized experience replay, and dueling DQN?

Double DQN fixes overestimated Q-values. The target takes a max over noisy Q-estimates, and the largest of several noisy numbers tends to be too high, even if all actions are equally good.

Figure: max_overestimation.svg | Four equally good actions with noisy estimates: the maximum is biased upward

So the online model picks the best next action, and the target model only evaluates that action:

```math
y = r + γ · Q_target( s′, argmaxₐ′ Q_online(s′, a′) )
```

Prioritized experience replay (PER) fixes wasteful uniform sampling from the replay buffer. Each experience gets a priority p = |δ|, the size of its latest TD error plus a small constant (surprising transitions are worth learning from; new ones start very high so they're sampled at least once), and is sampled with probability P proportional to p^ζ (ζ = 0 means uniform). To compensate for this sampling bias, its loss is weighted by w = (n·P)^(−β), where n is the buffer size and β is raised toward 1 during training.

Dueling DQN changes the architecture: the network estimates a state value V(s) and, for each action, an advantage A(s, a), meaning how much better that action is than the others in that state. Since the best action's advantage should be 0, the output is:

```math
Q(s, a) = V(s) + A(s, a) − maxₐ′ A(s, a′)
```

Pages: 1223-1224 (DQN Improvements)

### Choices
- Double DQN trains two agents in parallel environments; PER samples the oldest experiences first; dueling DQN pits two networks against each other, like a GAN's generator and discriminator.
- Double DQN doubles the replay buffer to reduce correlations; PER replays only high-reward episodes; dueling DQN adds an actor network that outputs action probabilities.
+ Double DQN counters overestimated Q-values (online model selects the action, target model evaluates it); PER samples surprising experiences more often; dueling DQN splits Q into state value plus advantages.
- Double DQN counters unstable targets by copying weights periodically; PER samples experiences uniformly at random; dueling DQN splits the reward into immediate and discounted parts.

## 108. What is an actor-critic algorithm, and how are the actor and the critic trained?
Type: foundation

An actor-critic combines policy gradients with value-based methods. It has two parts, trained at the same time:
- The actor is a policy network: it outputs action probabilities and chooses the actions.
- The critic is a value network: it estimates the value V(s) of states (or the value or advantage of actions).

Often they share their lower layers (the body) and differ only in their output heads.

Figure: actor_critic.svg | One network body, two heads; the critic's TD error tells the actor how good its action was

At each step, with reward r and next state s′, compute the TD error:

```math
δ = r + γ · V(s′) − V(s)
actor loss = − log π(a | s) · δ
critic loss = ( V(s) − (r + γ · V(s′)) )²
```

The actor's loss is REINFORCE's, with the noisy whole-episode return replaced by the TD error: an action is encouraged if things went better than the critic expected (δ > 0). The critic's loss pulls V(s) toward the target r + γ·V(s′). The total loss is a weighted sum, usually with less weight on the critic's loss.

Benefits: learning at every step instead of once per episode, less noisy feedback than REINFORCE, and support for stochastic policies and continuous actions, which DQN lacks.

Pages: 1224-1226 (Actor-Critic Algorithms)

### Choices
+ A policy network (actor) picks actions while a value network (critic) estimates values; the actor's log probabilities are weighted by the critic's TD error, and the critic is regressed toward r + γ·V(s′).
- A generator (actor) proposes actions while a discriminator (critic) labels them real or fake; both are trained in alternating phases with the binary cross-entropy loss.
- An online network (actor) predicts Q-values while a frozen copy (critic) computes the targets; the critic's weights are copied from the actor at regular intervals.
- A policy network (actor) picks actions while an environment model (critic) simulates their outcomes; the actor is trained on imagined episodes using Monte Carlo tree search.

## 11. What do A3C, A2C, SAC, and PPO each add to the basic actor-critic, and which would you reach for first?

- A3C (asynchronous advantage actor-critic): several agents learn in parallel, each exploring its own copy of the environment. At regular intervals, but asynchronously, each one pushes weight updates to a master network and pulls its latest weights. The critic estimates the advantage of each action (how much better it is than the others in that state) rather than state values.
- A2C (advantage actor-critic): A3C without the asynchrony. Updates are synchronous, over larger batches, which makes better use of a GPU.
- SAC (soft actor-critic): maximizes the entropy of its actions as well as the rewards. Entropy measures how unpredictable the action distribution is, so the agent tries to be as unpredictable as possible while still earning rewards. This drives exploration and makes SAC very sample-efficient (it needs comparatively few interactions with the environment).
- PPO (proximal policy optimization): built on A2C, it clips the loss function to prevent excessively large policy updates, which often destabilize training. It's a simpler take on the earlier TRPO (trust region policy optimization).

Rule of thumb: PPO is a strong general-purpose default, SAC is the most sample-efficient for continuous actions (e.g., robotics), and DQN remains strong for discrete tasks like Atari or board games.

Pages: 1227-1229 (Actor-Critic Algorithms)

### Choices
- A3C adds a replay buffer; A2C adds a target network; SAC clips the loss to limit policy updates; PPO maximizes action entropy. SAC is the usual default choice.
+ A3C adds parallel agents updating a master network asynchronously; A2C makes that synchronous; SAC also maximizes action entropy; PPO clips the loss to limit policy updates. PPO is a good default.
- A3C adds an environment model for planning; A2C removes it; SAC uses soft labels; PPO prioritizes surprising experiences. DQN is the default for continuous actions.
- A3C adds three critics that vote; A2C keeps two of them; SAC samples actions with a softmax; PPO pretrains the policy by imitation. A3C is the usual default choice.

## 109. What is curiosity-based exploration, and what problem does it address?

It addresses sparse rewards. When the environment gives a reward only rarely (say, only at the end of a long game), the agent gets almost no feedback, and learning is very slow and inefficient.

Curiosity-based exploration ignores the environment's rewards and makes the reward intrinsic to the agent instead: the agent is rewarded for being surprised.
- The agent continuously tries to predict the outcome of its own actions.
- It seeks situations where the outcome does not match its prediction. A predictable outcome is boring, so it goes elsewhere.
- If an outcome is unpredictable but the agent notices it has no control over it (pure noise), it also loses interest after a while.

With curiosity alone, agents have learned to play many video games. They even avoid losing, although there is no penalty for it, because losing restarts the game from the beginning, where everything is already familiar and therefore boring.

Compare with the exploration function used in Q-learning, which adds a bonus for rarely tried actions on top of the environment's rewards. Curiosity replaces the rewards altogether.

Pages: 1235 (Overview of Some Popular RL Algorithms)

### Choices
- Rewards that are too noisy: the agent averages each reward over many parallel copies of the environment before using it to update its policy.
- Unstable targets: the agent keeps a slowly updated copy of its network to compute targets, so the values it chases stop moving at every step.
+ Sparse rewards: the agent is rewarded intrinsically for reaching situations whose outcome it fails to predict, so it keeps exploring without relying on the environment's rewards.
- Sparse rewards: the designer adds hand-written intermediate rewards based on knowledge of the task, such as a bonus for each captured chess piece.

## 110. You train REINFORCE on CartPole. The episode reward climbs to the maximum, then suddenly crashes to about 30, recovers, and crashes again. What explains this roller coaster, and what would you change?
Type: scenario

This is REINFORCE's known instability, and it has two sources.

1. The training data is not independent and identically distributed (IID). The agent trains only on the states its current policy reaches. Once it balances the pole well, it stops seeing tilted poles, so nothing in its training data covers them anymore, and its weights drift until it has forgotten how to recover from a tilt. The first disturbance then makes it fall; it relearns, and the cycle repeats.
2. The feedback is very noisy. Each action is scored by the return of a single episode, in which good and bad actions are mixed, so one unlucky episode can push the policy far in a bad direction.

What to change:
- Standardize the returns (subtract the mean, divide by the standard deviation) if that is not already done, and consider a lower learning rate.
- Move to an actor-critic: a critic's value estimates give less noisy, per-step feedback than whole-episode returns, and stabilize training.
- Use PPO, which clips the loss so that no single update can change the policy too much; that is precisely a guard against this kind of catastrophic forgetting.
- Inject prior knowledge to make rewards less sparse, e.g., a penalty proportional to the pole's angle.

Expect sensitivity to hyperparameters and random seeds whatever you choose.

Pages: 1203-1204, 1224-1225, 1228, 1232 (Solving the CartPole Using Policy Gradients; Actor-Critic Algorithms; Mastering Atari Breakout Using the StableBaselines3 PPO Implementation)

### Choices
- The discount factor is too close to 1, so returns grow without bound and overflow; fix it by lowering γ to about 0.5 and removing the standardization step.
- The policy overfits a fixed training set of episodes; fix it by holding out a validation set of episodes and stopping training when validation reward peaks.
+ The agent trains only on states its current policy visits and on noisy single-episode returns, so it forgets; an actor-critic, or PPO's clipped updates, makes training more stable.
- The network sets its own Q-value targets, which shift at every update; fix it by adding a target network whose weights are copied every 10,000 steps.

## 111. While training a DQN, the loss has fallen steadily for 200 episodes, yet the total reward per episode is getting worse. A colleague says the logging must be broken. Is it?
Type: scenario

Not necessarily. In deep Q-learning, the loss is a poor indicator of how well the agent performs, and the two can move in opposite directions.

Why the loss can fall while the agent gets worse:
1. The loss measures how well the network's Q-values match its targets on the experiences it is trained on. It says nothing about whether acting greedily on those Q-values earns rewards.
2. If the agent gets stuck in one small region of the environment, its recent experiences all look alike. The DQN can overfit that region, so the loss falls, while the policy is bad everywhere else.

The opposite also happens: the loss can rise while the agent improves, for example if the DQN was underestimating the target Q-values and starts correctly increasing them. Remember that the targets are produced by the network itself, so they move as it learns; this is not a fixed-label regression.

What to do: judge and monitor the agent by the total rewards per episode (averaged over several episodes, since they are noisy), not by the loss. For the collapse itself, look at the usual DQN remedies: enough exploration (ε not decayed too fast), a large replay buffer, and a target network to damp the feedback loop.

Pages: 1220-1222 (Implementing Deep Q-Learning)

### Choices
- Yes: the loss is the squared TD error, which is exactly the negative of the reward, so the two curves must always move in opposite directions by construction.
- Yes: a falling loss proves the Q-values are converging to the optimal ones, so the reward per episode has to rise; the reward logging should be fixed.
- No: the loss only falls because the learning rate is decaying; the reward is dropping because the discount factor is too high for the replay buffer size.
+ No: the loss only says how well Q-values fit their own moving targets on sampled experiences; the agent may be overfitting a small region, so track rewards per episode.

## 112. A colleague wants to train a DQN to control a robot arm whose action is 6 continuous joint torques. What is the problem with that plan, and what would you use?
Type: scenario

A DQN doesn't suit continuous action spaces.

1. A DQN acts, and computes its targets, by finding the action with the highest Q-value: argmax (or max) over actions. Its network outputs one Q-value per possible action, which assumes a small, finite list of actions.
2. With continuous torques there are infinitely many actions. Finding the best one would mean running an optimization over the Q-function at every single step, which is not practical.
3. Discretizing only works when the space is tiny. Here, even a coarse 10 levels per joint gives 10⁶ combinations, i.e., a million output units, and coarse control at that.

What to use instead: a policy-gradient or actor-critic method, which supports stochastic policies and continuous actions. The policy network outputs, for each torque, the mean and the (log) standard deviation of a Gaussian distribution, and the action is sampled from it. Among these, SAC (soft actor-critic) is the most sample-efficient for continuous action tasks, which matters on a real robot where every trial is slow and costly; PPO is a solid general-purpose alternative. Train in a physics simulator first if at all possible.

Pages: 1192, 1199, 1217, 1225, 1228-1229 (Introduction to the Gymnasium Library; Neural Network Policies; Implementing Deep Q-Learning; Actor-Critic Algorithms)

### Choices
- DQNs cannot use a replay buffer with continuous actions, so experiences stay correlated; use REINFORCE, which needs no buffer and is the most sample-efficient method.
+ A DQN must take a max over actions, which is impractical when actions are continuous; use an actor-critic such as SAC or PPO, whose policy outputs a Gaussian over actions.
- DQNs are on-policy and so cannot learn from a robot's past trials; use tabular Q-learning with one table entry for every combination of torques.
- A DQN would work as is: add one output unit per joint and read each unit's Q-value as the torque to apply to that joint.

## 113. In a maze game the agent gets +1 for each nearby coin (they respawn) and +100 for reaching the exit, about 40 steps away. Trained with a discount factor of 0.8, it circles forever collecting coins. Why, and what do you change?
Type: scenario

With γ = 0.8, the agent is being trained to be extremely short-sighted, and circling is in fact close to the optimal policy for the objective you gave it.

Do the arithmetic. A reward k steps in the future is multiplied by γᵏ:
- With γ = 0.8, the exit's +100 at 40 steps is worth 100 × 0.8⁴⁰ ≈ 100 × 0.00013 ≈ 0.013. A coin right now is worth 1. The coins win easily.
- With γ = 0.99, the same exit is worth 100 × 0.99⁴⁰ ≈ 100 × 0.67 ≈ 67. Now the exit dominates.

Figure: discount_weights.svg | The weight γᵏ of a reward k steps away: it halves after 13 steps with γ = 0.95 and after 69 steps with γ = 0.99

The optimal policy is defined as the one maximizing the expected sum of discounted rewards, so it depends on γ: change γ and the best behaviour changes. What we actually care about is usually the undiscounted total reward per episode, so the fix is to raise γ: typical values are 0.9 to 0.99, and long-horizon tasks may need 0.995 to 0.999. Don't push it too close to 1, though, or training becomes slow and unstable. Evaluate the agent on undiscounted episode reward.

Pages: 1201, 1207, 1210, 1232 (Evaluating Actions: The Credit Assignment Problem; Markov Decision Processes; Mastering Atari Breakout Using the StableBaselines3 PPO Implementation)

### Choices
- The learning rate of 0.8 is too high, so the Q-values for the exit never settle; lower the learning rate gradually, as with stochastic gradient descent.
+ With γ = 0.8, a reward 40 steps away is multiplied by 0.8⁴⁰ ≈ 0.0001, so the exit is worth less than one coin; raise γ to about 0.99.
- With γ = 0.8, a reward 40 steps away is multiplied by 0.8 × 40 = 32, so the exit is overvalued and training diverges; lower γ to about 0.5.
- The exploration rate of 0.8 keeps the agent acting randomly 80% of the time, so it cannot follow a path to the exit; decay ε down to 0.05.

## 114. You run tabular Q-learning with a purely greedy agent (always the action with the highest current Q-value, all initialized to 0). It soon repeats the first action that ever gave a reward and its Q-table stays mostly zeros. What went wrong, and how do you fix it?
Type: scenario

The agent never explores, and Q-learning can only learn about state-action pairs it actually experiences.

Step by step:
1. All Q-values start at 0. The first action that happens to yield a positive reward gets a positive Q-value.
2. A greedy agent now always picks that action in that state. The alternatives keep their initial 0, not because they are bad, but because they were never tried.
3. Q-learning converges to the optimal Q-values only if the exploration policy visits every state and tries every action many times. Here, most of the table is never updated, so the "best" action is just the first lucky one.

Note that Q-learning is off-policy: the policy that gathers the data doesn't have to be the one being learned. So you can explore as much as you like during training and still learn the Q-values of the greedy policy.

Fixes:
- Use an ε-greedy policy: act randomly with probability ε, greedily otherwise. Start with ε high (e.g., 1.0) and reduce it gradually (e.g., to 0.05).
- Or use an exploration function, which adds a bonus κ/(1 + N) to the Q-value of an action tried N times, so untried actions look attractive until they have been tested.

Also decay the learning rate α, or the estimates will keep bouncing around.

Pages: 1212-1214 (Q-Learning; Exploration Policies)

### Choices
- The discount factor is too low, so future rewards vanish from the table; raise γ toward 1 so that the zeros are filled in by the Bellman updates.
- Q-learning is on-policy, so it can only ever learn the value of the greedy policy it follows; switch to REINFORCE, which is off-policy and explores by itself.
- The Q-table should have been initialized to −∞ for all actions, so that the first rewarded action does not stand out; reinitialize and train again.
+ Without exploration, untried actions keep their initial values and are never chosen; use an ε-greedy policy with decaying ε, or an exploration bonus for rarely tried actions.

## 115. A DQN for CartPole (reward +1 per step, γ = 0.95) uses the target r + γ·maxₐ′ Q(s′, a′) for every transition, including the last one of each episode. Its Q-values all drift toward 20 and the agent never learns to balance. What is the bug?
Type: scenario

The target ignores the end of the episode. When s′ is the final state, there are no future rewards, so the target must be just r:

```math
y = r + running · γ · maxₐ′ Q(s′, a′),    with running = 0 if the episode ended at s′, else 1
```

Why the bug produces exactly this symptom:
1. In CartPole every step pays +1 whatever the agent does. The only thing that makes a bad action bad is that the episode ends sooner, cutting off future rewards.
2. With the buggy target, a transition into "pole fell" is treated like any other: +1 now, plus the discounted value of a next state that the network happily assigns a normal-looking value. The information that the future is zero never enters training.
3. So every state-action pair looks as if rewards continue forever: Q = 1 + γ·Q, whose solution is Q = 1/(1 − γ) = 1/0.05 = 20. All Q-values converge to about 20, good and bad actions are indistinguishable, and the greedy policy is arbitrary.

Fix: multiply the discounted max by 0 when the episode is over. The book does this whether the episode ended naturally (done) or was truncated by the step limit, treating both identically, though some algorithms distinguish the two.

Pages: 1195, 1218-1219 (Introduction to the Gymnasium Library; Implementing Deep Q-Learning)

### Choices
- The target should use the min over next actions rather than the max, since taking the max makes Q-values grow by a factor of 20 at every update.
- The reward should be standardized to zero mean before computing the target; with a constant +1 the gradients vanish and Q-values freeze at 1/γ.
+ For the last transition of an episode the target should be just r, with no future term; without that, every state looks like it earns +1 forever, i.e., 1/(1 − γ) = 20.
- The discount factor should be applied to the reward rather than to the next Q-value; as written, the rewards are summed without discounting and reach 20.
