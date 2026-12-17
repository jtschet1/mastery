# Chapter 19 — Reinforcement Learning

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. Answers below
are the author's, from the exercise solutions at the end of
`handson-mlp-main/19_reinforcement_learning.ipynb`, converted to plain text
for the flashcard app.

The notebook numbers the hands-on exercises 8-10; they're 9-11 in the book.

Revision: question 2 (think of three possible applications of RL not mentioned
in the chapter) was removed because it is not technical, so the numbering has a
gap. The author's answers are unchanged. Each card now ends with a `### Choices`
block for multiple-choice mode, and two answers include a figure made by
figures/make_figures.py; the Choices blocks and the figures were written by
Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; see the book for the full text. Exercises 9 and 10 are
coding problems in coding_problems.md, with solutions written by Claude since
the author has none yet; exercise 11 needs hardware and is not a coding
problem.

- 9. Use policy gradients to solve Gymnasium's LunarLander-v2. No author
  solution yet.
- 10. Solve BipedalWalker-v3 with the RL algorithm of your choice. No author
  solution yet.
- 11. Build a Raspberry Pi robot running PyTorch: start simple (turn toward
  light or the nearest object), then add deep learning such as object
  detection, or RL for the motors. Open-ended; no solution.

## 1. How would you define reinforcement learning? How is it different from regular supervised or unsupervised learning?

Reinforcement Learning is an area of Machine Learning aimed at creating agents capable of taking actions in an environment in a way that maximizes rewards over time. There are many differences between RL and regular supervised and unsupervised learning. Here are a few:
- In supervised and unsupervised learning, the goal is generally to find patterns in the data and use them to make predictions. In Reinforcement Learning, the goal is to find a good policy.
- Unlike in supervised learning, the agent is not explicitly given the "right" answer. It must learn by trial and error.
- Unlike in unsupervised learning, there is a form of supervision, through rewards. We do not tell the agent how to perform the task, but we do tell it when it is making progress or when it is failing.
- A Reinforcement Learning agent needs to find the right balance between exploring the environment, looking for new ways of getting rewards, and exploiting sources of rewards that it already knows. In contrast, supervised and unsupervised learning systems generally don't need to worry about exploration; they just feed on the training data they are given.
- In supervised and unsupervised learning, training instances are typically independent (in fact, they are generally shuffled). In Reinforcement Learning, consecutive observations are generally not independent. An agent may remain in the same region of the environment for a while before it moves on, so consecutive observations will be very correlated. In some cases a replay buffer (memory) is used to ensure that the training algorithm gets fairly independent observations.

Figure: agent_environment_loop.svg | The reinforcement learning loop: act, then receive an observation and a reward

Pages: 1187, 1197-1199, 1204 (What Is Reinforcement Learning?; Neural Network Policies; Evaluating Actions: The Credit Assignment Problem; Solving the CartPole Using Policy Gradients)

### Choices
- An area of machine learning where a model learns to predict labels from examples; unlike unsupervised learning, the right answer is given for every training instance.
+ An area of machine learning where an agent learns, by trial and error, to act in an environment so as to maximize rewards over time; it gets rewards, not the right answers.
- An area of machine learning where a model finds structure in unlabeled data; unlike supervised learning, there is no feedback signal of any kind during training.
- An area of machine learning where an agent imitates recorded expert actions; like supervised learning, its training instances are independent and shuffled.

## 3. What is the discount factor? Can the optimal policy change if you modify the discount factor?

When estimating the value of an action, Reinforcement Learning algorithms typically sum all the rewards that this action led to, giving more weight to immediate rewards and less weight to later rewards (considering that an action has more influence on the near future than on the distant future). To model this, a discount factor is typically applied at each time step. For example, with a discount factor of 0.9, a reward of 100 that is received two time steps later is counted as only 0.9² × 100 = 81 when you are estimating the value of the action. You can think of the discount factor as a measure of how much the future is valued relative to the present: if it is very close to 1, then the future is valued almost as much as the present; if it is close to 0, then only immediate rewards matter. Of course, this impacts the optimal policy tremendously: if you value the future, you may be willing to put up with a lot of immediate pain for the prospect of eventual rewards, while if you don't value the future, you will just grab any immediate reward you can find, never investing in the future.

Figure: gamma_changes_policy.svg | In the book's example MDP, the best action in state s₁ flips once γ is high enough

Pages: 1200-1201, 1207, 1210 (Evaluating Actions: The Credit Assignment Problem; Markov Decision Processes)

### Choices
- The fraction of the learning rate kept after each episode; changing it affects how fast the agent learns but never which policy is optimal.
- The probability of taking a random action at each step; changing it affects how much the agent explores but never which policy is optimal.
+ The factor applied at each time step to future rewards, so later rewards count less; changing it can change the optimal policy, since it sets how much the future is valued.
- The factor applied at each time step to past rewards, so earlier rewards count less; changing it can change the optimal policy, since it sets how much the past is valued.

## 4. How do you measure the performance of a reinforcement learning agent?

To measure the performance of a Reinforcement Learning agent, you can simply sum up the rewards it gets. In a simulated environment, you can run many episodes and look at the total rewards it gets on average (and possibly look at the min, max, standard deviation, and so on).

Pages: 1195-1196, 1207 (Introduction to the Gymnasium Library; Markov Decision Processes)

### Choices
- Track the training loss of the policy or Q-network: the lower the loss, the better the agent, so average it over many training steps.
- Take the largest Q-value the agent predicts for the starting state, since that estimates the best return the agent can obtain.
- Count the fraction of steps where the agent picked the greedy action, averaged over many episodes of the simulated environment.
+ Sum the rewards the agent gets; in a simulated environment, run many episodes and look at the average total (plus min, max, standard deviation).

## 5. What is the credit assignment problem? When does it occur? How can you alleviate it?

The credit assignment problem is the fact that when a Reinforcement Learning agent receives a reward, it has no direct way of knowing which of its previous actions contributed to this reward. It typically occurs when there is a large delay between an action and the resulting reward (e.g., during a game of Atari's Pong, there may be a few dozen time steps between the moment the agent hits the ball and the moment it wins the point). One way to alleviate it is to provide the agent with shorter-term rewards, when possible. This usually requires prior knowledge about the task. For example, if we want to build an agent that will learn to play chess, instead of giving it a reward only when it wins the game, we could give it a reward every time it captures one of the opponent's pieces.

Pages: 1199-1200, 1203 (Evaluating Actions: The Credit Assignment Problem; Solving the CartPole Using Policy Gradients)

### Choices
- The agent cannot tell whether to explore new actions or exploit known ones; it occurs when rewards are frequent, and decaying ε alleviates it.
+ The agent cannot tell which of its earlier actions earned a reward; it occurs when rewards are long delayed, and shorter-term rewards alleviate it.
- The agent overestimates Q-values by taking a max over noisy estimates; it occurs with many actions, and a second network alleviates it.
- The agent cannot tell which of several parallel agents earned a reward; it occurs with asynchronous updates, and a master network alleviates it.

## 6. What is the point of using a replay buffer?

An agent can often remain in the same region of its environment for a while, so all of its experiences will be very similar for that period of time. This can introduce some bias in the learning algorithm. It may tune its policy for this region of the environment, but it will not perform well as soon as it moves out of this region. To solve this problem, you can use a replay buffer; instead of using only the most immediate experiences for learning, the agent will learn based on a buffer of its past experiences, recent and not so recent (perhaps this is why we dream at night: to replay our experiences of the day and better learn from them?).

Pages: 1204, 1217 (Solving the CartPole Using Policy Gradients; Implementing Deep Q-Learning)

### Choices
- It stores the weights of past versions of the network, so the targets can be computed with an older, more stable copy of the model.
- It stores the best episodes only, so the agent keeps imitating its highest-scoring behavior and never drifts away from it.
+ It lets the agent learn from a mix of recent and older experiences rather than only the latest, very similar ones, which reduces bias toward the current region.
- It stores the environment's transition probabilities, so the agent can plan ahead by simulating the outcomes of its possible actions.

## 7. What is an off-policy RL algorithm? What are the benefits?

An off-policy RL algorithm learns the value of the optimal policy (i.e., the sum of discounted rewards that can be expected for each state if the agent acts optimally) while the agent follows a different policy. Q-Learning is a good example of such an algorithm. In contrast, an on-policy algorithm learns the value of the policy that the agent actually executes, including both exploration and exploitation.

Pages: 1213-1214 (Q-Learning)

### Choices
- It learns the value of the policy the agent actually executes, exploration included, while following it; REINFORCE is a good example.
- It learns a model of the environment and plans ahead by simulating action sequences rather than by acting; MuZero is a good example.
+ It learns the value of the optimal policy while the agent follows a different policy; Q-learning is a good example.
- It learns from a fixed dataset collected before training, with no interaction with the environment at all; value iteration is a good example.

## 8. What is a model-based RL algorithm? Can you give some examples?

A model-based RL algorithm includes a model of the environment, which it uses to predict future states and rewards. This makes it possible to plan ahead by simulating the outcomes of potential actions or sequences of actions. A good example is MuZero, which learns such a model and uses Monte-Carlo Tree Search (MCTS) for planning.

Pages: 1234 (Overview of Some Popular RL Algorithms)

### Choices
- An algorithm that uses a neural network as its policy model or its value model, such as DQN, REINFORCE or PPO.
- An algorithm that learns the value of the optimal policy while following another policy, such as Q-learning.
- An algorithm that combines a policy network with a value network trained together, such as A2C or SAC.
+ An algorithm that includes a model of the environment, used to predict future states and rewards and plan ahead, such as MuZero with MCTS.
