# Chapter 19 — Reinforcement Learning

Coding problems for *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Problems 9 and 10 are the book's hands-on exercises 9 and 10;
the author hasn't published solutions for them yet, so those solutions are
ours. Problems 1, 5, 7 and 8 used to be flashcards (additional cards 1, 7, 10
and 12); their solutions follow the code of the chapter's notebook. Problems
2, 3, 4 and 6 are ours and rebuild the chapter's core algorithms. The book's
exercise 11 (buy a Raspberry Pi and build a robot that runs PyTorch) is left
out because it needs hardware, not a script. Everything except problems 3, 4
and 6 needs Gymnasium, which is not in the repo's .venv: the pip install is
noted in each statement. Because of that, the CartPole solutions (1, 2, 5, 7)
were checked against a small stand-in environment with CartPole's physics, not
the real package, so their expected outputs are ballparks; problems 8, 9 and 10
have not been run against their real environments at all.

## 1. Run CartPole episodes with a hard-coded policy
Source: flashcard a1
Solution: author

Needs: pip install gymnasium

Create the CartPole-v1 environment with render_mode="rgb_array" and a limit of 1,000 steps per episode, and print its action space. Write a policy function that takes an observation and pushes the cart left (action 0) when the pole leans left (the pole angle, obs[2], is negative) and right (action 1) otherwise. Play 100 episodes with it, resetting episode number i with seed=i, and add up the rewards of each episode. Close the environment, then print the mean, standard deviation, minimum and maximum of the 100 episode totals.

### Starter
```python
import gymnasium as gym
import numpy as np
```

### Hints
1. Call gym.make with the environment's name, render_mode="rgb_array" (so that render() would return frames as NumPy arrays) and max_episode_steps=1000 (overriding the default episode length limit).
2. Print env.action_space. It is Discrete(2): the valid actions are the integers 0 and 1.
3. Define the policy: read the pole's angle at index 2 of the observation and return 0 if it is negative, else 1.
4. Loop over 100 episodes. At the start of each, set a running total to 0 and call env.reset with seed=episode. It returns two things: the first observation and an info dict.
5. Inside, loop forever: get the action from the policy and pass it to env.step.
6. env.step returns five values: the new observation, the reward, done (the episode is over, for example the pole fell), truncated (cut short by the step limit) and info. Add the reward to the running total.
7. Break out of the inner loop when done or truncated is true. You must not call step again before the next reset.
8. After the inner loop, append the episode's total to a list.
9. Once all episodes are played, call env.close(), then print the mean, standard deviation, min and max of the list with NumPy.

### Solution
gym.make("CartPole-v1", render_mode="rgb_array", max_episode_steps=1000) creates an environment: render_mode="rgb_array" makes env.render() return frames as NumPy arrays, and max_episode_steps overrides the default episode length limit. env.reset(seed=...) starts an episode and returns (obs, info), where info is an environment-specific dict. env.action_space describes the valid actions (Discrete(2) means 0 or 1). env.step(action) returns five values: the new observation, the reward, done (the episode is over, e.g., the pole fell; Gymnasium's docs call it terminated), truncated (cut short, typically by the step limit), and info. After an episode ends, you must call reset() before stepping again, and you call env.close() once you're completely done with the environment.

A CartPole observation holds four numbers: the cart's position and velocity, then the pole's angle and angular velocity. The reward is 1 for every step the pole stays up, so an episode's total is simply how long it lasted. This naive policy never gets far: it overcorrects and the pole oscillates more and more.

```python
import gymnasium as gym
import numpy as np

env = gym.make("CartPole-v1", render_mode="rgb_array", max_episode_steps=1000)
print("action space:", env.action_space)

def basic_policy(obs):
    angle = obs[2]
    return 0 if angle < 0 else 1  # push left if the pole leans left, else right

totals = []
for episode in range(100):
    total_rewards = 0
    obs, info = env.reset(seed=episode)
    while True:  # no infinite loop: the episode is truncated after 1,000 steps
        action = basic_policy(obs)
        obs, reward, done, truncated, info = env.step(action)
        total_rewards += reward
        if done or truncated:
            break
    totals.append(total_rewards)
env.close()

print(f"mean {np.mean(totals):.1f}, std {np.std(totals):.1f}, "
      f"min {min(totals):.0f}, max {max(totals):.0f}")
```

Expected output: the action space prints as Discrete(2), and the totals have a mean around 42 with a standard deviation around 9, a minimum around 25 and a maximum around 60 (the book reports a mean of 41.7 over 500 episodes). No episode gets anywhere near 1,000 steps.

## 2. REINFORCE on CartPole
Source: ours
Solution: ours

Needs: pip install gymnasium

Implement the REINFORCE policy gradient algorithm and train a tiny policy network on CartPole-v1. Write three functions: compute_returns(rewards, discount_factor), which turns a list of rewards into a tensor of discounted returns; choose_action(model, obs), which samples an action from the policy and returns it with its log probability; and run_episode(model, env, seed), which plays one episode and returns the lists of log probabilities and rewards. First print compute_returns([10., 0., -50.], 0.8). Then train the network from the Starter for 200 episodes (one gradient step per episode, discount factor 0.95, returns standardized) and print the mean total reward of each block of 20 episodes.

### Starter
```python
import gymnasium as gym
import torch
import torch.nn as nn

torch.manual_seed(42)
env = gym.make("CartPole-v1")
model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 1))
optimizer = torch.optim.NAdam(model.parameters(), lr=0.06)
```

### Hints
1. compute_returns: copy the list of rewards, then walk backward from the last step to the second one, adding to the previous step's entry the current entry times the discount factor. Each entry ends up as its reward plus the discounted sum of everything after it. Return the list as a tensor.
2. Print compute_returns for the rewards 10, 0, -50 with discount factor 0.8 to check it.
3. choose_action: turn the observation into a tensor and pass it through the model. The single output is a logit: how strongly the policy prefers action 1. There is no sigmoid in the model.
4. Wrap the logit in torch.distributions.Bernoulli (using its logits argument), sample an action from it, and compute the action's log probability with log_prob. Return the action as a Python int along with the log probability tensor.
5. run_episode: reset the environment with the seed, then loop: choose an action, step the environment, append the log probability and the reward to two lists, and return both lists as soon as done or truncated is true.
6. Training loop, for each of 200 episodes: draw a random seed with torch.randint and run an episode.
7. Compute the episode's returns with discount factor 0.95, then standardize them: subtract their mean and divide by their standard deviation (plus a tiny epsilon).
8. Build the loss: concatenate the log probabilities into one tensor, multiply by the standardized returns, sum, and negate. Minimizing it raises the probability of actions followed by above-average returns.
9. Zero the gradients, backpropagate, and take an optimizer step.
10. Record the episode's total reward (the sum of its rewards), and every 20 episodes print the mean of the last 20 totals. Close the environment at the end.

### Solution
REINFORCE (Monte Carlo policy gradient) plays a full episode with the stochastic policy, records each action's log probability and each reward, computes each action's return (the discounted sum of the rewards from that step on), standardizes the returns to stabilize training, and takes a gradient step on L(θ) = −∑ₜ log π_θ(aₜ | sₜ)·rₜ. Actions whose return was above average become more likely, and the others less likely.

The policy samples its action instead of taking the most likely one so that it keeps exploring. The network outputs a raw logit and the Bernoulli distribution handles the sigmoid internally, which is numerically more stable. With more than two actions you would output one logit per action and use a Categorical distribution instead.

```python
import gymnasium as gym
import torch
import torch.nn as nn

def compute_returns(rewards, discount_factor):
    returns = rewards[:]  # copy the rewards
    for step in range(len(returns) - 1, 0, -1):
        returns[step - 1] += returns[step] * discount_factor
    return torch.tensor(returns)

print("returns for rewards [10, 0, -50], discount 0.8:",
      compute_returns([10., 0., -50.], 0.8).tolist())

def choose_action(model, obs):
    logit = model(torch.as_tensor(obs))  # one logit: how much to prefer action 1
    dist = torch.distributions.Bernoulli(logits=logit)
    action = dist.sample()
    return int(action.item()), dist.log_prob(action)

def run_episode(model, env, seed=None):
    log_probs, rewards = [], []
    obs, info = env.reset(seed=seed)
    while True:  # the environment truncates episodes that last too long
        action, log_prob = choose_action(model, obs)
        obs, reward, done, truncated, info = env.step(action)
        log_probs.append(log_prob)
        rewards.append(reward)
        if done or truncated:
            return log_probs, rewards

torch.manual_seed(42)
env = gym.make("CartPole-v1")
model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 1))
optimizer = torch.optim.NAdam(model.parameters(), lr=0.06)
totals = []
for episode in range(200):
    seed = torch.randint(0, 2**32, size=()).item()
    log_probs, rewards = run_episode(model, env, seed=seed)
    returns = compute_returns(rewards, discount_factor=0.95)
    std_returns = (returns - returns.mean()) / (returns.std() + 1e-7)
    loss = -(torch.cat(log_probs) * std_returns).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    totals.append(sum(rewards))
    if (episode + 1) % 20 == 0:
        print(f"episodes {episode - 18}-{episode + 1}: "
              f"mean reward {sum(totals[-20:]) / 20:.1f}")
env.close()
```

Expected output: the first line shows the returns [-22.0, -40.0, -50.0]. The mean reward then starts around 20-30 and climbs into the hundreds within 100-150 episodes (500 is the maximum for CartPole-v1), but it is noisy and can fall back again: REINFORCE is unstable. Exact numbers vary from run to run.

## 3. Q-value iteration on a small MDP
Source: ours
Solution: ours

The Starter defines the chapter's Markov decision process: 3 states, up to 3 actions per state, with transition_probabilities[s][a][s'] and rewards[s][a][s'], and possible_actions[s] listing the actions available in state s. Write q_value_iteration(gamma, n_iterations=50), which returns the 3 × 3 array of optimal Q-values (−inf for impossible actions). Run it with discount factors 0.90 and 0.95, and for each print the Q-values rounded to 2 decimals and the best action in each state.

### Starter
```python
import numpy as np

transition_probabilities = [  # shape=[s, a, s']
    [[0.7, 0.3, 0.0], [1.0, 0.0, 0.0], [0.8, 0.2, 0.0]],
    [[0.0, 1.0, 0.0], None, [0.0, 0.0, 1.0]],
    [None, [0.8, 0.1, 0.1], None]]
rewards = [  # shape=[s, a, s']
    [[+10, 0, 0], [0, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [0, 0, 0], [0, 0, -50]],
    [[0, 0, 0], [+40, 0, 0], [0, 0, 0]]]
possible_actions = [[0, 1, 2], [0, 2], [1]]
```

### Hints
1. Start the function by creating a 3 × 3 array filled with −inf, then set the entries of the possible actions of each state to 0. Impossible actions stay at −inf so they are never the max.
2. Loop n_iterations times. At the top of each iteration, take a copy of the Q-values: every update in this sweep must read the previous iteration's values, not the half-updated ones.
3. Inside, loop over each state s and each possible action a of that state.
4. The new Q(s, a) is a sum over the three possible next states s': the transition probability T(s, a, s') times the bracket [reward R(s, a, s') + gamma × the largest previous Q-value of s'].
5. Return the array once the iterations are done.
6. Call the function for gamma 0.90 and then 0.95. Print the rounded array, and the optimal policy, which is the argmax along each row.

### Solution
For a Markov decision process with known dynamics, the Bellman optimality equation says a state's optimal value is what you get on average by taking the best action: the immediate reward plus the discounted optimal value of wherever you land. Q-value iteration applies that recursion to state-action pairs. Initialize all Q-values to 0 (−∞ for impossible actions) and repeatedly update every pair:

Qₖ₊₁(s, a) ← ∑ₛ′ T(s, a, s′)·[R(s, a, s′) + γ·maxₐ′ Qₖ(s′, a′)]

This dynamic-programming update converges to the optimal Q-values, and the optimal policy is then π*(s) = argmaxₐ Q*(s, a). Note how the policy changes with the discount factor: with γ = 0.95 the agent values the future enough to walk through the fire (action 2 in state 1, which costs 50) to reach the +40 reward sooner.

```python
import numpy as np

transition_probabilities = [  # shape=[s, a, s']
    [[0.7, 0.3, 0.0], [1.0, 0.0, 0.0], [0.8, 0.2, 0.0]],
    [[0.0, 1.0, 0.0], None, [0.0, 0.0, 1.0]],
    [None, [0.8, 0.1, 0.1], None]]
rewards = [  # shape=[s, a, s']
    [[+10, 0, 0], [0, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [0, 0, 0], [0, 0, -50]],
    [[0, 0, 0], [+40, 0, 0], [0, 0, 0]]]
possible_actions = [[0, 1, 2], [0, 2], [1]]

def q_value_iteration(gamma, n_iterations=50):
    Q_values = np.full((3, 3), -np.inf)  # -inf for impossible actions
    for state, actions in enumerate(possible_actions):
        Q_values[state, actions] = 0.0  # 0 for all possible actions
    for iteration in range(n_iterations):
        Q_prev = Q_values.copy()
        for s in range(3):
            for a in possible_actions[s]:
                Q_values[s, a] = np.sum([
                    transition_probabilities[s][a][sp]
                    * (rewards[s][a][sp] + gamma * Q_prev[sp].max())
                    for sp in range(3)])
    return Q_values

for gamma in (0.90, 0.95):
    Q_values = q_value_iteration(gamma)
    print(f"gamma = {gamma}")
    print(Q_values.round(2))
    print("optimal action per state:", Q_values.argmax(axis=1))
```

Expected output: for gamma = 0.9 the Q-values are [[18.92, 17.03, 13.62], [0, -inf, -4.88], [-inf, 50.13, -inf]] and the optimal actions are [0 0 1]. For gamma = 0.95 they are [[21.73, 20.64, 16.7], [0.95, -inf, 1.01], [-inf, 53.71, -inf]] and the optimal actions are [0 2 1].

## 4. Q-learning on the same MDP
Source: ours
Solution: ours

Now pretend the agent does not know the MDP's transition probabilities or rewards. The Starter gives the same MDP plus a step(state, action) function, which samples a next state and returns it with the reward, and a purely random exploration policy. Implement tabular Q-learning: start in state 0 with Q-values initialized as in Q-value iteration, run 10,000 steps with discount factor 0.90 and a learning rate that decays as α = α₀ / (1 + iteration × decay), with α₀ = 0.05 and decay = 0.005. Print the learned Q-values rounded to 2 decimals and the greedy action in each state.

### Starter
```python
import numpy as np

transition_probabilities = [  # shape=[s, a, s']
    [[0.7, 0.3, 0.0], [1.0, 0.0, 0.0], [0.8, 0.2, 0.0]],
    [[0.0, 1.0, 0.0], None, [0.0, 0.0, 1.0]],
    [None, [0.8, 0.1, 0.1], None]]
rewards = [  # shape=[s, a, s']
    [[+10, 0, 0], [0, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [0, 0, 0], [0, 0, -50]],
    [[0, 0, 0], [+40, 0, 0], [0, 0, 0]]]
possible_actions = [[0, 1, 2], [0, 2], [1]]

def step(state, action):  # the environment: the agent can't see inside it
    probas = transition_probabilities[state][action]
    next_state = np.random.choice([0, 1, 2], p=probas)
    return next_state, rewards[state][action][next_state]

def exploration_policy(state):  # purely random
    return np.random.choice(possible_actions[state])

np.random.seed(42)
Q_values = np.full((3, 3), -np.inf)
for state, actions in enumerate(possible_actions):
    Q_values[state][actions] = 0
```

### Hints
1. Set the hyperparameters: initial learning rate 0.05, decay 0.005, discount factor 0.90, and the current state 0.
2. Loop for 10,000 iterations. In each one, pick an action for the current state with the exploration policy.
3. Call step to get the next state and the reward: one experienced transition (s, a, r, s').
4. Estimate the value of the next state as the largest Q-value in its row. This is the greedy policy at the next step, whatever the exploration policy does, which is what makes Q-learning off-policy.
5. Compute this iteration's learning rate from the decay formula.
6. The TD target is the reward plus gamma times the next state's value. The TD error is the target minus the current Q(s, a).
7. Move Q(s, a) a fraction alpha of the way toward the target: add alpha times the TD error. This is the same as (1 − alpha) × old value + alpha × target.
8. Make the next state the current state, and continue.
9. After the loop, print the rounded Q-values and the argmax of each row.

### Solution
Q-learning adapts Q-value iteration to the case where the transition probabilities and rewards are unknown. Instead of averaging over all possible next states, it learns from each transition (s, a, r, s′) the agent actually experiences, keeping a running average:

Q(s, a) ← (1 − α)·Q(s, a) + α·(r + γ·maxₐ′ Q(s′, a′))

r + γ·maxₐ′ Q(s′, a′) is the TD target, and its difference from the current estimate is the TD error. As with SGD, the learning rate must be gradually decreased for the estimates to settle instead of bouncing around. The exploration policy here is purely random, which is fine for 3 states; in a larger environment you would use an ε-greedy policy so the agent spends more time in the interesting parts.

```python
import numpy as np

transition_probabilities = [  # shape=[s, a, s']
    [[0.7, 0.3, 0.0], [1.0, 0.0, 0.0], [0.8, 0.2, 0.0]],
    [[0.0, 1.0, 0.0], None, [0.0, 0.0, 1.0]],
    [None, [0.8, 0.1, 0.1], None]]
rewards = [  # shape=[s, a, s']
    [[+10, 0, 0], [0, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [0, 0, 0], [0, 0, -50]],
    [[0, 0, 0], [+40, 0, 0], [0, 0, 0]]]
possible_actions = [[0, 1, 2], [0, 2], [1]]

def step(state, action):  # the environment: the agent can't see inside it
    probas = transition_probabilities[state][action]
    next_state = np.random.choice([0, 1, 2], p=probas)
    return next_state, rewards[state][action][next_state]

def exploration_policy(state):  # purely random
    return np.random.choice(possible_actions[state])

np.random.seed(42)
Q_values = np.full((3, 3), -np.inf)
for state, actions in enumerate(possible_actions):
    Q_values[state][actions] = 0

alpha0 = 0.05  # initial learning rate
decay = 0.005  # learning rate decay
gamma = 0.90  # discount factor
state = 0
for iteration in range(10_000):
    action = exploration_policy(state)
    next_state, reward = step(state, action)
    next_value = Q_values[next_state].max()  # greedy policy at the next step
    alpha = alpha0 / (1 + iteration * decay)
    td_target = reward + gamma * next_value
    td_error = td_target - Q_values[state, action]
    Q_values[state, action] += alpha * td_error
    state = next_state

print(Q_values.round(2))
print("greedy action per state:", Q_values.argmax(axis=1))
```

Expected output: [[18.78, 17.22, 13.75], [0, -inf, -8.0], [-inf, 49.4, -inf]] and greedy actions [0 0 1]: close to the optimal Q-values found by Q-value iteration (18.92, 17.03, 13.62 / 0, -4.88 / 50.13), and the same policy.

## 5. Deep Q-learning on CartPole
Source: flashcard a7
Solution: author

Needs: pip install gymnasium

Train a DQN on CartPole-v1 with an ε-greedy policy and a replay buffer. The Starter provides the model (a state goes in, one Q-value per action comes out), the optimizer, the buffer, and sample_experiences, which returns six tensors for a random batch: state, action, reward, next_state, done, truncated. Write (1) choose_dqn_action(model, obs, epsilon); (2) play_and_record_episode(model, env, replay_buffer, epsilon, seed), which plays one episode, appends each experience tuple (obs, action, reward, next_obs, done, truncated) to the buffer and returns the total reward; (3) dqn_training_step(model, optimizer, criterion, replay_buffer, batch_size, discount_factor), the heart of the exercise: one gradient step on a sampled batch; and (4) the training loop: 800 episodes, ε decaying linearly from 1 to 0.01 over the first 500, and from episode 30 on, one training step (batch size 32, discount factor 0.95) after each episode. Print ε and the mean and max episode reward for each block of 100 episodes.

### Starter
```python
from collections import deque
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

def to_tensor(data):
    array = np.stack(data)
    dtype = torch.float32 if array.dtype == np.float64 else None
    return torch.as_tensor(array, dtype=dtype)

def sample_experiences(replay_buffer, batch_size):
    indices = torch.randint(len(replay_buffer), size=[batch_size])
    batch = [replay_buffer[index] for index in indices.tolist()]
    return [to_tensor([exp[index] for exp in batch]) for index in range(6)]

torch.manual_seed(42)
env = gym.make("CartPole-v1")
dqn = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                    nn.Linear(32, 2))  # one Q-value per action
optimizer = torch.optim.NAdam(dqn.parameters(), lr=0.03)
mse = nn.MSELoss()
replay_buffer = deque(maxlen=100_000)
```

### Hints
1. choose_dqn_action: draw a uniform random number; if it is below epsilon, return a random action (0 or 1). Otherwise pass the observation through the model and return the index of the largest Q-value.
2. play_and_record_episode: reset the environment with the seed and set the total to 0. Do everything inside torch.no_grad(), since playing needs no gradients.
3. Loop: choose an action, step the environment, append the six-element experience tuple to the buffer, add the reward to the total, return the total if done or truncated, and otherwise make next_obs the current observation.
4. dqn_training_step: sample a batch from the buffer and unpack the six tensors.
5. Without tracking gradients (torch.inference_mode), run the model on the next states to get their Q-values, and keep the max over the actions (dim 1) for each row.
6. Build a float mask that is 0 where the episode ended (done or truncated) and 1 where it is still running.
7. The target Q-value is the reward plus mask × discount factor × max next Q-value: an ended episode gets no future value.
8. Run the model on the states (with gradients this time). It returns all the Q-values; use gather along dim 1 with the actions (unsqueezed to a column) to pick, in each row, the Q-value of the action actually taken.
9. Compute the loss between those Q-values and the targets (unsqueezed to a column so the shapes match), then zero the gradients, backpropagate and step the optimizer.
10. Training loop over 800 episodes: epsilon is max(1 − episode / 500, 0.01). Draw a random seed, play and record one episode, and store its total.
11. If at least 30 episodes have been played (the warmup that lets the buffer fill up), run one training step with batch size 32 and discount factor 0.95.
12. Every 100 episodes print epsilon and the mean and max of the last 100 totals. Close the environment at the end.

### Solution
The DQN takes a state and outputs one Q-value per action, which is much more efficient than feeding it (state, action) pairs. Each training step works on a random batch of experiences sampled from the replay buffer. The target is y = r + γ·maxₐ′ Q(s′, a′), computed without tracking gradients, and it gets no future value if the episode ended. The chapter treats a truncated episode (cut short by a step limit) the same way for simplicity; some algorithms still add the future value there, since the state isn't truly terminal. gather() picks, in each row, the predicted Q-value of the action actually taken, and gradient descent pulls it toward the target (with an MSE or Huber loss).

Because the agent needs the action with the highest Q-value at every step, DQNs generally don't suit continuous action spaces. Watch the rewards during training: they typically improve, collapse, and recover. The same network both predicts Q-values and sets its own targets, so learning is unstable (catastrophic forgetting); the next problem covers the usual fixes.

```python
from collections import deque
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

def choose_dqn_action(model, obs, epsilon=0.0):
    if torch.rand(()) < epsilon:  # epsilon-greedy policy
        return torch.randint(2, size=()).item()
    return model(torch.as_tensor(obs)).argmax().item()

def to_tensor(data):
    array = np.stack(data)
    dtype = torch.float32 if array.dtype == np.float64 else None
    return torch.as_tensor(array, dtype=dtype)

def sample_experiences(replay_buffer, batch_size):
    indices = torch.randint(len(replay_buffer), size=[batch_size])
    batch = [replay_buffer[index] for index in indices.tolist()]
    return [to_tensor([exp[index] for exp in batch]) for index in range(6)]

def play_and_record_episode(model, env, replay_buffer, epsilon, seed=None):
    obs, info = env.reset(seed=seed)
    total_rewards = 0
    with torch.no_grad():
        while True:
            action = choose_dqn_action(model, obs, epsilon)
            next_obs, reward, done, truncated, info = env.step(action)
            replay_buffer.append((obs, action, reward, next_obs, done, truncated))
            total_rewards += reward
            if done or truncated:
                return total_rewards
            obs = next_obs

def dqn_training_step(model, optimizer, criterion, replay_buffer, batch_size,
                      discount_factor):
    experiences = sample_experiences(replay_buffer, batch_size)
    state, action, reward, next_state, done, truncated = experiences
    with torch.inference_mode():
        next_Q_value = model(next_state)
    max_next_Q_value, _ = next_Q_value.max(dim=1)
    running = (~(done | truncated)).float()  # 0 if s' is over, 1 if running
    target_Q_value = reward + running * discount_factor * max_next_Q_value
    all_Q_values = model(state)
    Q_value = all_Q_values.gather(dim=1, index=action.unsqueeze(1))
    loss = criterion(Q_value, target_Q_value.unsqueeze(1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

torch.manual_seed(42)
env = gym.make("CartPole-v1")
dqn = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                    nn.Linear(32, 2))  # one Q-value per action
optimizer = torch.optim.NAdam(dqn.parameters(), lr=0.03)
mse = nn.MSELoss()
replay_buffer = deque(maxlen=100_000)
totals = []
for episode in range(800):
    epsilon = max(1 - episode / 500, 0.01)
    seed = torch.randint(0, 2**32, size=()).item()
    totals.append(play_and_record_episode(dqn, env, replay_buffer, epsilon, seed=seed))
    if episode >= 30:  # warmup: let the buffer fill up a bit first
        dqn_training_step(dqn, optimizer, mse, replay_buffer, batch_size=32,
                          discount_factor=0.95)
    if (episode + 1) % 100 == 0:
        print(f"episodes {episode - 98}-{episode + 1}: epsilon {epsilon:.2f}, "
              f"mean reward {np.mean(totals[-100:]):.1f}, max {max(totals[-100:]):.0f}")
env.close()
```

Expected output: the mean reward starts around 20, and by the last 200-300 episodes (once ε has reached 0.01) at least some blocks should reach a mean of several hundred with a max of 500. Expect it to be erratic along the way: a collapse to a mean near 10 in the middle of training, followed by a recovery, is normal. Exact numbers vary from run to run.

## 6. Target network and double DQN targets
Source: ours
Solution: ours

No environment needed here: the Starter builds an online DQN, a target model cloned from it before the online model's weights drifted away, and a fixed batch of 6 experiences (rewards all 1, two of them terminal). Compute the training targets three ways and print each as a row of 6 numbers: (1) basic DQN, where the online model computes its own targets; (2) fixed Q-value targets, where the target model computes them; (3) double DQN, where the online model picks the best next action and the target model evaluates it. Then compute the MSE loss between the online model's Q-values for the actions taken and the double DQN targets, backpropagate, and print whether any gradient reached the target model. Finally sync the target model with the online model and check that the two now agree on next_state.

### Starter
```python
import copy
import torch
import torch.nn as nn

torch.manual_seed(42)
model = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 2))
target_model = copy.deepcopy(model)  # a frozen clone of the online model
with torch.no_grad():  # pretend the online model has trained for a while since
    for param in model.parameters():
        param.add_(0.3 * torch.randn_like(param))

batch_size, gamma = 6, 0.95
state = torch.randn(batch_size, 4)
action = torch.randint(2, (batch_size,))
reward = torch.ones(batch_size)
next_state = torch.randn(batch_size, 4)
done = torch.tensor([False, False, True, False, False, True])
running = (~done).float()  # 0 where the episode ended
```

### Hints
1. Do all three target computations inside a torch.no_grad() block: targets are constants as far as gradient descent is concerned.
2. Basic DQN: run the online model on next_state, take the max over the actions (dim 1), multiply by gamma and by the running mask, and add the reward.
3. Fixed targets: exactly the same formula, but run the target model on next_state instead.
4. Double DQN, step one: run the online model on next_state and take the argmax over the actions, keeping the dimension so you get a column of action indices.
5. Double DQN, step two: run the target model on next_state and use gather along dim 1 with that column to read off the target model's Q-value for the action the online model chose. Squeeze it back to one dimension and plug it into the same reward + mask × gamma × value formula.
6. Outside the no_grad block, run the online model on state and gather the Q-values of the actions taken (unsqueeze the actions to a column, then squeeze the result).
7. Compute the MSE loss against the double DQN targets and call backward on it.
8. Print the three rows of targets. Also print whether the double DQN targets are all less than or equal to the fixed targets: they must be, since the target model's value for one particular action can never exceed its max over all actions.
9. Check the gradients: no parameter of the target model should have a grad, because the targets were computed without tracking gradients.
10. Sync: load the online model's state_dict into the target model, then compare both models' outputs on next_state with torch.allclose.

### Solution
In basic deep Q-learning the same network predicts Q(s, a) and computes its own targets, so every update shifts the targets too, like a dog chasing its tail. The fix is a second network: the online model learns at every step and drives the agent, while the target model, a clone of it, is used only to compute the targets, and its weights are copied from the online model at regular intervals so the targets stay fixed in between.

Taking the max over noisy Q-value estimates tends to overestimate them. Double DQN splits the job: the online model picks the best next action and the target model evaluates it, y = r + γ·Q_target(s′, argmaxₐ′ Q_online(s′, a′)). The double DQN target can therefore never be larger than the fixed target. Terminal experiences get a target equal to the reward alone in all three variants.

```python
import copy
import torch
import torch.nn as nn

torch.manual_seed(42)
model = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 2))
target_model = copy.deepcopy(model)  # a frozen clone of the online model
with torch.no_grad():  # pretend the online model has trained for a while since
    for param in model.parameters():
        param.add_(0.3 * torch.randn_like(param))

batch_size, gamma = 6, 0.95
state = torch.randn(batch_size, 4)
action = torch.randint(2, (batch_size,))
reward = torch.ones(batch_size)
next_state = torch.randn(batch_size, 4)
done = torch.tensor([False, False, True, False, False, True])
running = (~done).float()  # 0 where the episode ended

with torch.no_grad():
    # 1. basic DQN: the online model computes its own targets
    basic = reward + running * gamma * model(next_state).max(dim=1).values
    # 2. fixed Q-value targets: the target model computes them
    fixed = reward + running * gamma * target_model(next_state).max(dim=1).values
    # 3. double DQN: the online model picks a', the target model evaluates it
    best_next_action = model(next_state).argmax(dim=1, keepdim=True)
    next_Q = target_model(next_state).gather(dim=1, index=best_next_action)
    double = reward + running * gamma * next_Q.squeeze(1)

Q = model(state).gather(dim=1, index=action.unsqueeze(1)).squeeze(1)
loss = nn.functional.mse_loss(Q, double)
loss.backward()
print("basic DQN targets: ", basic.numpy().round(3))
print("fixed targets:     ", fixed.numpy().round(3))
print("double DQN targets:", double.numpy().round(3))
print("double <= fixed everywhere:", bool((double <= fixed + 1e-6).all()))
print(f"loss {loss.item():.4f}; target model got gradients:",
      any(p.grad is not None for p in target_model.parameters()))
target_model.load_state_dict(model.state_dict())  # the periodic sync
print("after sync, models agree:",
      torch.allclose(model(next_state), target_model(next_state)))
```

Expected output: basic DQN targets [0.273 0.704 1. 2.523 1.277 1.], fixed targets [1.488 1.235 1. 1.237 1.444 1.], double DQN targets [0.817 1.235 1. 1.237 1.444 1.]. Double ≤ fixed everywhere: True. Loss 1.8544, target model got gradients: False. After sync, models agree: True.

## 7. Actor-critic on CartPole
Source: flashcard a10
Solution: author

Needs: pip install gymnasium

Train an actor-critic agent on CartPole-v1, with one gradient step after every environment step. The Starter provides the ActorCritic network: a shared body with an actor head (one action logit) and a critic head (the state value). Write (1) choose_action_and_evaluate(model, obs), which returns the sampled action, its log probability and the critic's value for the state; (2) get_target_value(model, next_obs, reward, done, truncated, discount_factor), which returns y = r + γ·V(s′), or just r if the episode ended; (3) ac_training_step(optimizer, criterion, state_value, target_value, log_prob, critic_weight), which combines the actor loss and the critic loss and takes one step; and (4) the loop: 200 episodes, discount factor 0.95, critic weight 0.3. Print the mean total reward of each block of 25 episodes.

### Starter
```python
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(4, 32), nn.ReLU(),
                                  nn.Linear(32, 32), nn.ReLU())
        self.actor_head = nn.Linear(32, 1)  # outputs the action logit
        self.critic_head = nn.Linear(32, 1)  # outputs the state value

    def forward(self, state):
        features = self.body(state)
        return self.actor_head(features), self.critic_head(features)

torch.manual_seed(42)
env = gym.make("CartPole-v1")
model = ActorCritic()
optimizer = torch.optim.NAdam(model.parameters(), lr=1.1e-3)
criterion = nn.MSELoss()
```

### Hints
1. choose_action_and_evaluate: pass the observation (as a tensor) through the model to get the logit and the state value. Build a Bernoulli distribution from the logit, sample an action, and return the action as an int, its log probability, and the state value.
2. get_target_value: inside torch.inference_mode, evaluate the next observation with the same function and keep only the state value it returns. The target must not carry gradients.
3. Still in get_target_value: use a factor of 0 if the episode is done or truncated and 1 otherwise, and return reward + factor × discount factor × next state value.
4. ac_training_step: the TD error is the target value minus the state value. It measures how much better things went than the critic expected.
5. The actor loss is minus the log probability times the TD error, with the TD error detached so this term only trains the actor, not the critic.
6. The critic loss is the criterion (MSE) between the state value and the target value.
7. The total loss is the actor loss plus the critic weight times the critic loss. Zero the gradients, backpropagate, step.
8. Main loop, for each of 200 episodes: reset the environment with a random seed, and set the total to 0.
9. At every step of the episode: choose an action and get its log probability and the state value, step the environment, compute the target value from the next observation, run a training step, and add the reward to the total.
10. Stop the episode when done or truncated; otherwise move on to the next observation. Record the total, and every 25 episodes print the mean of the last 25.

### Solution
An actor-critic trains a policy network (the actor) and a value network (the critic) together. They often share their lower layers, with an actor head that outputs action logits and a critic head that estimates the state value V(s). At every environment step, the agent samples an action, observes r and s′, computes the target y = r + γ·V(s′) (just r if the episode ended) without tracking gradients, then takes a gradient step on the actor loss plus a weighted critic loss (the critic is weighted lower, e.g., 0.3).

The actor loss is REINFORCE's with the TD error δ = y − V(s) in place of the return: it makes actions that did better than the critic expected more likely. detach() stops the actor loss from updating the critic. Using the critic's estimate instead of a full-episode return reduces the noise and lets the actor learn at every step, and like policy gradients, it supports stochastic policies and continuous actions.

```python
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(4, 32), nn.ReLU(),
                                  nn.Linear(32, 32), nn.ReLU())
        self.actor_head = nn.Linear(32, 1)  # outputs the action logit
        self.critic_head = nn.Linear(32, 1)  # outputs the state value

    def forward(self, state):
        features = self.body(state)
        return self.actor_head(features), self.critic_head(features)

def choose_action_and_evaluate(model, obs):
    logit, state_value = model(torch.as_tensor(obs))
    dist = torch.distributions.Bernoulli(logits=logit)
    action = dist.sample()
    return int(action.item()), dist.log_prob(action), state_value

def get_target_value(model, next_obs, reward, done, truncated, discount_factor):
    with torch.inference_mode():
        _, _, next_state_value = choose_action_and_evaluate(model, next_obs)
    running = 0.0 if (done or truncated) else 1.0
    return reward + running * discount_factor * next_state_value

def ac_training_step(optimizer, criterion, state_value, target_value, log_prob,
                     critic_weight):
    td_error = target_value - state_value
    actor_loss = -log_prob * td_error.detach()
    critic_loss = criterion(state_value, target_value)
    loss = actor_loss + critic_weight * critic_loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

torch.manual_seed(42)
env = gym.make("CartPole-v1")
model = ActorCritic()
optimizer = torch.optim.NAdam(model.parameters(), lr=1.1e-3)
criterion = nn.MSELoss()
totals = []
for episode in range(200):
    obs, info = env.reset(seed=torch.randint(0, 2**32, size=()).item())
    total_rewards = 0
    while True:
        action, log_prob, state_value = choose_action_and_evaluate(model, obs)
        next_obs, reward, done, truncated, info = env.step(action)
        target_value = get_target_value(model, next_obs, reward, done, truncated,
                                        discount_factor=0.95)
        ac_training_step(optimizer, criterion, state_value, target_value,
                         log_prob, critic_weight=0.3)
        total_rewards += reward
        if done or truncated:
            break
        obs = next_obs
    totals.append(total_rewards)
    if (episode + 1) % 25 == 0:
        print(f"episodes {episode - 23}-{episode + 1}: "
              f"mean reward {np.mean(totals[-25:]):.1f}")
env.close()
```

Expected output: the mean reward starts around 10-20 and rises steadily, reaching roughly 100-200 or more in the last blocks (the book trains for 400 episodes; 200 keeps the run to well under a minute). Exact numbers vary from run to run.

## 8. PPO on Atari Breakout with Stable-Baselines3
Source: flashcard a12
Solution: author

Needs: pip install stable-baselines3 "gymnasium[atari]" ale-py

Train a PPO agent on Breakout with Stable-Baselines3, save it, load it back and play one evaluation game. Create a vectorized environment with 4 copies of BreakoutNoFrameskip-v4 (seed 42) and print the shape of the observations that reset() returns; stack the last 4 frames and print the shape again. Create a PPO model with a CNN policy and the chapter's hyperparameters: learning rate 2.5e-4, rollouts of 256 steps per environment, batch size 256, 4 epochs per rollout, clip range 0.1, value coefficient 0.5, entropy coefficient 0.01, gamma 0.99. Train it for 50,000 time steps (a scaled-down run that takes a few minutes on a GPU; the book trains for millions of steps to get a good player), saving a checkpoint every 10,000 calls. Save the final model, load it back, then play one game in a fresh single-copy environment with deterministic actions, for at most 5,000 steps, and print how many steps it lasted and the total reward.

### Starter
```python
import ale_py  # registers the Atari environments with Gymnasium
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack
```

### Hints
1. Call make_atari_env with the environment name, n_envs=4 and seed=42. It bundles 4 copies of the game, stepped together with one action per copy, and preprocesses the frames to 84 × 84 grayscale.
2. Call reset() on it and print the shape of what it returns. Stable-Baselines3's vectorized API differs from Gymnasium's: reset returns only the observations, with no info dict.
3. Wrap the environment in VecFrameStack with n_stack=4, so each observation holds the last 4 frames along the channel axis and captures motion. Reset it and print the shape.
4. Create the PPO model: the first argument is the policy name "CnnPolicy" (a CNN with an actor head and a critic head), the second is the stacked environment, then the hyperparameters by keyword: learning_rate, batch_size, n_steps, n_epochs, clip_range, vf_coef, ent_coef, gamma. Also pass a seed.
5. Create a CheckpointCallback with a save frequency, a folder to save to, and a name prefix.
6. Call the model's learn method with total_timesteps=50_000 and the callback.
7. Save the model with its save method (it writes a zip file), then load it back with the class method PPO.load.
8. For the evaluation, build a second environment the same way but with n_envs=1, wrap it in VecFrameStack again, and reset it.
9. Loop at most 5,000 times: ask the model to predict an action with deterministic=True (predict returns the action and a state you can ignore), then step the environment.
10. The vectorized step returns four values, not five: observations, rewards, dones and infos. There is no truncated flag. Each is an array with one entry per copy, so add reward[0] to the total and break when done[0] is true.
11. Close the evaluation environment and print the number of steps and the total reward.

### Solution
make_atari_env("BreakoutNoFrameskip-v4", n_envs=4) creates a vectorized environment bundling 4 copies of the game, stepped together with one action per copy, and preprocesses frames to 84 × 84 grayscale. Wrapping it in VecFrameStack(envs, n_stack=4) stacks the last 4 frames along the channel axis, so a single observation captures motion. Beware that SB3's vectorized API differs from Gymnasium's: reset() returns only the observations, and step() returns (obs, rewards, dones, infos), with no truncated flag.

"CnnPolicy" builds a CNN with an actor head and a critic head. n_steps is the rollout length per environment before each update, n_epochs the number of optimization passes over that rollout, clip_range limits how much the policy can change per update, vf_coef weights the value loss, and ent_coef weights an entropy bonus that encourages exploration. CheckpointCallback saves the model at regular intervals during learn(), save() writes the final model and PPO.load() restores it. The code below follows the chapter's notebook, with the training shortened from the book's 10 million steps and without the TensorBoard logging.

```python
import ale_py  # registers the Atari environments with Gymnasium
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack

envs = make_atari_env("BreakoutNoFrameskip-v4", n_envs=4, seed=42)
obs = envs.reset()  # note: no info dict
print("one frame per environment:", obs.shape)  # (4, 84, 84, 1)
envs_stacked = VecFrameStack(envs, n_stack=4)
obs = envs_stacked.reset()
print("with 4 stacked frames:", obs.shape)  # (4, 84, 84, 4)

ppo_model = PPO("CnnPolicy", envs_stacked, learning_rate=2.5e-4,
                batch_size=256, n_steps=256, n_epochs=4, clip_range=0.1,
                vf_coef=0.5, ent_coef=0.01, gamma=0.99, verbose=0, seed=42)
cb = CheckpointCallback(save_freq=10_000, save_path="my_checkpoints",
                        name_prefix="breakout")
ppo_model.learn(total_timesteps=50_000, callback=cb)
ppo_model.save("my_ppo_agent_breakout")  # writes my_ppo_agent_breakout.zip

ppo_model = PPO.load("my_ppo_agent_breakout")
eval_env = make_atari_env("BreakoutNoFrameskip-v4", n_envs=1, seed=42)
eval_stacked = VecFrameStack(eval_env, n_stack=4)
obs = eval_stacked.reset()
total_reward = 0.0
for step in range(5000):  # some limit in case the agent never loses
    action, _ = ppo_model.predict(obs, deterministic=True)
    obs, reward, done, info = eval_stacked.step(action)  # no truncated flag
    total_reward += reward[0]
    if done[0]:
        break
eval_stacked.close()
print(f"evaluation ran {step + 1} steps, total (clipped) reward {total_reward:.0f}")
```

Expected output: not run here (stable-baselines3 and ale-py are not installed). The shapes should print as (4, 84, 84, 1) and then (4, 84, 84, 4). After only 50,000 steps the agent is barely better than random: expect a total reward of a few points at most. The script leaves a my_checkpoints folder and my_ppo_agent_breakout.zip in the chapter folder.

## 9. Policy gradients on LunarLander
Source: book exercise 9
Solution: ours

Needs: pip install swig "gymnasium[box2d]"

Book exercise 9: use policy gradients to solve Gymnasium's LunarLander-v2 environment. Recent Gymnasium versions have replaced v2 with LunarLander-v3, so use that. The observation has 8 values and there are 4 discrete actions (do nothing, fire the left engine, fire the main engine, fire the right engine); a landing is worth about 100-140 points, a crash −100, and the environment counts as solved at an average of 200.

Implement REINFORCE with two changes from the CartPole version: the policy outputs 4 logits and samples from a Categorical distribution, and each gradient step uses a batch of 8 episodes rather than one, which makes the gradient much less noisy. Use a discount factor of 0.99. Scaled-down target: run 150 updates (1,200 episodes, several minutes on a CPU) and print the mean episode reward over each block of 10 updates. The aim is to see it climb well above a random policy's score of roughly −180; actually reaching 200 takes several thousand episodes, so raise n_iterations if you want to go for it.

### Starter
```python
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

n_iterations = 150  # policy updates
episodes_per_update = 8
discount_factor = 0.99
```

### Hints
1. Write compute_returns as in the CartPole version: copy the rewards and walk backward, adding to each earlier entry the next one times the discount factor. Return a plain list this time, since several episodes will be pooled.
2. run_episode: reset the environment with the seed, then loop. At each step pass the observation (as a tensor) through the model to get 4 logits.
3. Build a torch.distributions.Categorical from the logits, sample an action, and step the environment with it as a Python int.
4. Append the action's log probability and the reward to two lists, and return them when done or truncated is true.
5. Setup: seed PyTorch, create the LunarLander-v3 environment, a policy network with 8 inputs, two hidden layers of 64 ReLU units and 4 outputs, and a NAdam optimizer with learning rate 5e-3.
6. For each of the 150 updates, start three empty lists: all log probabilities, all returns, and the episode totals.
7. Play 8 episodes, each with a fresh random seed. After each, extend the pooled list of log probabilities, extend the pooled returns with that episode's discounted returns (computed per episode, so they never leak across episode boundaries), and record the episode's total reward.
8. Turn the pooled returns into a tensor and standardize it over the whole batch: subtract the mean, divide by the standard deviation.
9. Stack the log probabilities into one tensor, multiply by the standardized returns, average, and negate to get the loss.
10. Zero the gradients, backpropagate, step the optimizer.
11. Store the mean total reward of this update's 8 episodes, and every 10 updates print the mean over the last 10 updates. Close the environment at the end.

### Solution
This is the chapter's REINFORCE algorithm with a Categorical distribution over the 4 actions in place of the Bernoulli. The other change is batching: a single LunarLander episode gives a very noisy gradient estimate, so each update pools the steps of 8 episodes. Returns are discounted within each episode, then standardized across the whole batch, so steps from a bad episode get negative weights and steps from a good one get positive weights. A discount factor of 0.99 suits episodes that last hundreds of steps: the reward for landing must reach back to the decisions that set it up.

The author hasn't published a solution for this exercise; this one is ours. It has only been checked for mechanics against a stand-in environment with the same observation and action shapes, because Gymnasium and Box2D are not installed in this repo's environment.

```python
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

n_iterations = 150  # policy updates
episodes_per_update = 8
discount_factor = 0.99

def compute_returns(rewards, discount_factor):
    returns = rewards[:]
    for step in range(len(returns) - 1, 0, -1):
        returns[step - 1] += returns[step] * discount_factor
    return returns

def run_episode(model, env, seed):
    log_probs, rewards = [], []
    obs, info = env.reset(seed=seed)
    while True:
        logits = model(torch.as_tensor(obs))  # 4 logits, one per action
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        obs, reward, done, truncated, info = env.step(int(action.item()))
        log_probs.append(dist.log_prob(action))
        rewards.append(float(reward))
        if done or truncated:
            return log_probs, rewards

torch.manual_seed(42)
env = gym.make("LunarLander-v3")
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                      nn.Linear(64, 4))
optimizer = torch.optim.NAdam(model.parameters(), lr=5e-3)
history = []
for iteration in range(n_iterations):
    all_log_probs, all_returns, totals = [], [], []
    for _ in range(episodes_per_update):
        seed = torch.randint(0, 2**32, size=()).item()
        log_probs, rewards = run_episode(model, env, seed)
        all_log_probs += log_probs
        all_returns += compute_returns(rewards, discount_factor)
        totals.append(sum(rewards))
    returns = torch.tensor(all_returns)
    std_returns = (returns - returns.mean()) / (returns.std() + 1e-7)
    loss = -(torch.stack(all_log_probs) * std_returns).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    history.append(np.mean(totals))
    if (iteration + 1) % 10 == 0:
        print(f"update {iteration + 1}: mean reward over the last 10 updates "
              f"{np.mean(history[-10:]):.1f}")
env.close()
```

Expected output: not verified on the real environment. The mean reward should start around −150 to −200 and trend upward over the 150 updates; plain REINFORCE is noisy, so expect setbacks along the way.

## 10. BipedalWalker with PPO from scratch
Source: book exercise 10
Solution: ours

Needs: pip install swig "gymnasium[box2d]"

Book exercise 10: solve the BipedalWalker-v3 environment using the RL algorithm of your choice. The observation has 24 values and the action is 4 continuous motor torques, each between −1 and 1, so a DQN is out. Implement PPO from scratch in PyTorch: an actor that outputs the mean of a Gaussian over the 4 torques (with a learned, state-independent log standard deviation), a critic that estimates the state value, rollouts of 2,048 steps, generalized advantage estimation (γ = 0.99, λ = 0.95), and 10 epochs of minibatch updates (batch size 64) on the clipped objective with clip range 0.2.

Scaled-down target: run 150 rollouts (about 300,000 steps, several minutes on a CPU) and print the mean reward of the last 20 finished episodes every 10 rollouts. A walker that falls straight away scores about −100; the aim is to see the score rise clearly above that. The environment counts as solved at 300, which takes a few million steps: raise n_iterations if you want to go for it.

### Starter
```python
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

n_iterations, n_steps = 150, 2048  # 150 rollouts of 2,048 steps each
gamma, gae_lambda, clip_range = 0.99, 0.95, 0.2
n_epochs, batch_size = 10, 64
```

### Hints
1. Define an ActorCritic module with two separate networks, each with two hidden layers of 64 tanh units: the actor maps the observation to 4 action means, the critic maps it to 1 value. Add a parameter vector of 4 zeros for the log standard deviation.
2. Give it a dist method returning a Normal distribution whose mean is the actor's output and whose standard deviation is the exponential of the log-std parameter, and a value method returning the critic's output with the last dimension squeezed out.
3. Seed PyTorch, create the environment, read the observation and action sizes from its spaces, create the model and an Adam optimizer with learning rate 3e-4, and reset the environment once. Keep a running reward for the current episode and a list of finished episode totals.
4. Each iteration starts by allocating storage for the rollout: tensors with 2,048 rows for the states, the actions, the log probabilities, the rewards, the values, the next-state values, and a flag saying the episode ended on that step.
5. Collect the rollout. At each step, without tracking gradients: build the action distribution for the current state, sample an action, and store the state, the action, the action's log probability (summed over the 4 torques, since they are independent) and the critic's value.
6. Step the environment with the action clamped to [−1, 1] and converted to NumPy. Store the reward and add it to the running episode reward.
7. Unless the episode terminated (the walker fell or reached the end), store the critic's value of the new observation as the next-state value. A terminal state keeps a next value of 0; a merely truncated episode still gets its value.
8. If the episode is done or truncated, set the ended flag for this step, record the episode total, zero the running reward and reset the environment. The rollout simply carries on into the next episode.
9. Compute the advantages with GAE, walking backward through the rollout: the TD error of a step is reward + gamma × next value − value, and the advantage is that TD error plus gamma × lambda × the next step's advantage, where the carried-over term is dropped (multiplied by 0) if the episode ended on this step.
10. The critic's targets (the returns) are the advantages plus the values.
11. Update phase: for each of 10 epochs, shuffle the 2,048 indices and split them into minibatches of 64.
12. For each minibatch, rebuild the distribution for its states with the current model and compute the new log probabilities of the stored actions. The ratio of new to old action probability is the exponential of the difference of log probabilities.
13. Standardize the minibatch's advantages. The clipped objective is the minimum of ratio × advantage and clipped ratio × advantage, where the ratio is clamped to [1 − 0.2, 1 + 0.2]. The actor loss is minus its mean.
14. The critic loss is the MSE between the critic's current values for the minibatch states and the returns. The total loss is the actor loss plus 0.5 times the critic loss.
15. Zero the gradients, backpropagate, clip the gradient norm to 0.5, and step the optimizer.
16. Every 10 rollouts, print the number of steps so far and the mean of the last 20 episode totals. Close the environment at the end.

### Solution
PPO is the chapter's recommended default, and it handles continuous actions, which DQN can't. The actor outputs the mean of a Gaussian for each torque and the action is sampled from it; the log standard deviation is a free parameter that the optimizer shrinks as the policy becomes more confident. Like the actor-critic of the chapter, the critic's value estimates turn rewards into advantages, here with generalized advantage estimation, which blends one-step TD errors over many steps (λ = 0.95) to trade bias against variance.

What makes it PPO is the update. The same rollout is reused for several epochs, which would normally let the policy drift far from the one that collected the data; the clipped objective removes the incentive to move the action probabilities by more than 20% from the old policy, which prevents the excessively large policy updates that destabilize training. Truncated episodes (the 1,600-step limit) still bootstrap from the critic's value of the last state, while truly terminal ones do not.

The author hasn't published a solution for this exercise; this one is ours. It has only been checked for mechanics against a stand-in environment with the same observation and action shapes, because Gymnasium and Box2D are not installed in this repo's environment, so the hyperparameters (the usual PPO defaults) are untuned for the real walker.

```python
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

n_iterations, n_steps = 150, 2048  # 150 rollouts of 2,048 steps each
gamma, gae_lambda, clip_range = 0.99, 0.95, 0.2
n_epochs, batch_size = 10, 64

class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(),
                                   nn.Linear(64, 64), nn.Tanh(),
                                   nn.Linear(64, action_dim))  # the Gaussian's mean
        self.log_std = nn.Parameter(torch.zeros(action_dim))  # state-independent
        self.critic = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(),
                                    nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

torch.manual_seed(42)
env = gym.make("BipedalWalker-v3")
obs_dim, action_dim = env.observation_space.shape[0], env.action_space.shape[0]
model = ActorCritic(obs_dim, action_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
obs, info = env.reset(seed=42)
episode_reward, finished = 0.0, []

for iteration in range(n_iterations):
    # 1. collect a rollout with the current policy
    states = torch.zeros(n_steps, obs_dim)
    actions = torch.zeros(n_steps, action_dim)
    log_probs, rewards = torch.zeros(n_steps), torch.zeros(n_steps)
    values, next_values = torch.zeros(n_steps), torch.zeros(n_steps)
    ended = torch.zeros(n_steps)
    for step in range(n_steps):
        state = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            dist = model.dist(state)
            action = dist.sample()
            states[step], actions[step] = state, action
            log_probs[step] = dist.log_prob(action).sum()
            values[step] = model.value(state)
        obs, reward, done, truncated, info = env.step(action.clamp(-1, 1).numpy())
        rewards[step] = float(reward)
        episode_reward += float(reward)
        if not done:  # a truncated episode's last state still has a future value
            with torch.no_grad():
                next_values[step] = model.value(torch.as_tensor(obs, dtype=torch.float32))
        if done or truncated:
            ended[step] = 1.0
            finished.append(episode_reward)
            episode_reward = 0.0
            obs, info = env.reset()

    # 2. generalized advantage estimation, backward through the rollout
    advantages = torch.zeros(n_steps)
    last_advantage = 0.0
    for step in range(n_steps - 1, -1, -1):
        td_error = rewards[step] + gamma * next_values[step] - values[step]
        last_advantage = td_error + gamma * gae_lambda * (1 - ended[step]) * last_advantage
        advantages[step] = last_advantage
    returns = advantages + values  # the critic's targets

    # 3. several epochs of clipped-objective updates on that same rollout
    for epoch in range(n_epochs):
        for idx in torch.randperm(n_steps).split(batch_size):
            dist = model.dist(states[idx])
            new_log_probs = dist.log_prob(actions[idx]).sum(dim=-1)
            ratio = (new_log_probs - log_probs[idx]).exp()  # new prob / old prob
            adv = advantages[idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            actor_loss = -torch.min(ratio * adv,
                                    ratio.clamp(1 - clip_range, 1 + clip_range) * adv).mean()
            critic_loss = nn.functional.mse_loss(model.value(states[idx]), returns[idx])
            loss = actor_loss + 0.5 * critic_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

    if (iteration + 1) % 10 == 0:
        print(f"rollout {iteration + 1} ({(iteration + 1) * n_steps:,} steps): mean reward "
              f"of the last 20 episodes {np.mean(finished[-20:]):.1f}")
env.close()
```

Expected output: not verified on the real environment. The mean reward should start near −100 (the walker falls immediately) and rise over the run as it learns to stay up and shuffle forward.
