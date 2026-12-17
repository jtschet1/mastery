# Chapter 5 — Decision Trees

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md. The card that asked for code (1) moved to coding_problems.md,
so the original numbering here starts at 2.

Revision notes: no card was removed from this file (all of them are
technical), but card 13's code block was replaced by prose, since cards
whose answer is code belong in coding_problems.md. New cards are numbered
from 101 upward so they can never collide with an old number. Cards marked
`Type: foundation` (101-109) teach concepts the other cards rely on and are
placed before the first card that needs them, so file order is study order,
not number order. Cards marked `Type: scenario` (111-116) are practice
situations to diagnose. Every card ends with a `### Choices` block for the
multiple-choice mode, and several have a `Figure:` (made by
figures/make_figures.py) or a formula block. All of it, choices and figures
included, was written by Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. What is a decision tree, and what are its root node, split nodes, leaf nodes and depth?
Type: foundation

A decision tree is a model that makes a prediction by asking a sequence of yes/no questions about the input features, each answer deciding which question comes next. It is drawn as an upside-down tree:
- Root node: the single node at the top (depth 0), where every instance starts.
- Split node: any node that asks a question, such as "is petal length ≤ 2.45 cm?", and sends the instance to its left child (yes) or right child (no).
- Leaf node: a node with no children. It asks nothing; it just holds the prediction (a class, or a value for regression).
- Depth: the number of questions between the root and a node. The tree's depth is that of its deepest leaf.

Training a tree (also called growing it) means choosing the questions from the training data. Trees handle classification, regression and even multioutput tasks.

Figure: tree_anatomy.svg | The iris tree: one root, one more split node, three leaves, depth 2

Pages: 309-311 (Training and Visualizing a Decision Tree; Making Predictions)

### Choices
- A model that computes a weighted sum of the input features at its root node and passes it through one threshold per leaf, the depth being the number of features.
- An ensemble of many small models, the leaves, whose predictions are averaged at the root node; depth is the number of models that were averaged.
+ A model that routes an instance from the root through split nodes, each asking a yes/no question about one feature, down to a leaf that holds the prediction; depth counts the questions.
- A model that stores all training instances in its leaves and predicts by finding the closest stored instances; depth is the number of neighbors compared.

## 102. What do overfitting and underfitting mean, and what is regularization?
Type: foundation

Overfitting means the model performs well on the training data but does not generalize well to new data: it has learned noise and accidental patterns of the training set, not just the underlying structure. The telltale sign is a training score much better than the score on held-out data. It happens when the model is too complex for the amount and noisiness of the data.

Underfitting is the opposite: the model is too simple to learn the underlying structure, so it is inaccurate even on the training examples.

Regularization means constraining a model to make it simpler and reduce the risk of overfitting. For a decision tree, that means restricting its freedom while it grows, for example by limiting its maximum depth. Too much regularization causes underfitting, so the right amount is a balance.

Pages: 82-84, 87, 317 (Overfitting the Training Data; Underfitting the Training Data; Regularization Hyperparameters)

### Choices
- Overfitting is being inaccurate even on the training data, underfitting is doing well in training but badly on new data, and regularization adds model capacity to fix both.
+ Overfitting is doing well on the training data but generalizing poorly, underfitting is being too simple to fit even the training data, and regularization constrains a model to curb overfitting.
- Overfitting is training for too long, underfitting is training on too few instances, and regularization means rescaling the input features so that they all have similar ranges.
- Overfitting and underfitting both mean a high error on the training set, caused by noisy and missing data respectively, and regularization means cleaning the data to remove outliers.

## 103. What is the difference between a model parameter and a hyperparameter?
Type: foundation

A model parameter is something the training algorithm learns from the data. In a decision tree, the parameters are the feature and threshold used by each split node and the prediction stored in each leaf.

A hyperparameter is a parameter of the learning algorithm, not of the model. It is not affected by training: you set it before training, and it stays constant while training runs. For a decision tree, max_depth and min_samples_leaf are hyperparameters: they control how the tree is allowed to grow, and through that how much it is regularized.

Because hyperparameters are not learned, you choose them by trying several values and comparing the resulting models on data that was not used for training.

Pages: 87, 317 (Overfitting the Training Data; Regularization Hyperparameters)

### Choices
- A parameter is set by hand before training and stays constant, while a hyperparameter is learned from the training data, like the threshold of a split node.
- A parameter belongs to a parametric model such as linear regression, while a hyperparameter is what a nonparametric model such as a decision tree has instead.
- A parameter is learned on the training set, while a hyperparameter is learned afterward on the test set, which is why a test set must be held out.
+ A parameter is learned from the data during training, like a split threshold, while a hyperparameter such as max_depth is set before training and stays constant.

## 2. How does a trained decision tree classify a new instance, and what do the samples, value and gini fields shown in each node mean?

Start at the root node and answer its yes/no question about one feature (e.g., is petal length ≤ 2.45 cm?). Go to the left child if the answer is yes and the right child if it's no, and repeat until you reach a leaf, which predicts the most common class among its training instances. In the rendered tree:
- samples: how many training instances reach that node.
- value: how many of those training instances belong to each class.
- gini: the node's Gini impurity, a measure of how mixed the classes are; it is 0 when all of them belong to the same class (a pure node).

Scikit-Learn trains trees with the CART (Classification and Regression Tree) algorithm, which only builds binary trees, where every split node has exactly two children; other algorithms, such as ID3, can create nodes with more.

Figure: tree_anatomy.svg | A flower with petal length 5 cm and width 1.5 cm goes right at the root (5 > 2.45), then left (1.5 ≤ 1.75): versicolor

Figure: tree_decision_boundaries.svg | The same tree seen in feature space: each split is a straight boundary, each leaf a rectangle

Pages: 310-312 (Making Predictions)

### Choices
+ Follow yes/no questions from the root to a leaf and predict its majority class; samples counts the training instances reaching a node, value splits that count per class, gini measures class mixing.
- Follow yes/no questions from the root to a leaf and predict its majority class; samples counts the leaves below a node, value is the split threshold, gini is the node's error rate.
- Evaluate every node's question and take a majority vote of all the leaves; samples counts the training instances in a node, value counts them per class, gini is the probability of the top class.
- Follow the questions to a leaf and return the fraction of its training instances in each class; samples, value and gini are the three class probabilities for the three iris species.

## 3. Define the Gini impurity of a node, and compute it for a node whose 54 training instances split 0, 49 and 5 across three classes.

The Gini impurity measures how mixed the classes are among the training instances in a node:

```math
G = 1 − ∑ₖ pₖ²
```

Here pₖ is the fraction of the node's training instances that belong to class k, and the sum runs over all classes. It's 0 for a pure node (one pₖ is 1, the rest 0) and grows as more classes are present in more even proportions (the maximum with K classes is 1 − 1/K, so 0.5 for two classes). One way to read it: the probability that two instances drawn at random (with replacement) from the node belong to different classes.

For this node: G = 1 − (0/54)² − (49/54)² − (5/54)² ≈ 1 − 0.823 − 0.009 ≈ 0.168.

Figure: gini_vs_entropy.svg | For two classes, Gini impurity is 0 at p = 0 or 1 and peaks at 0.5 when the classes are evenly mixed (entropy, the alternative measure, peaks at 1)

Pages: 311 (Making Predictions)

### Choices
- G is minus the sum over classes of pₖ × log₂(pₖ), where pₖ is the fraction of the node's instances in class k; for this node it is about 0.445.
- G is one minus the largest class fraction pₖ in the node, the share of instances the leaf would misclassify; for this node it is 5/54, about 0.093.
+ G is one minus the sum over classes of pₖ², where pₖ is the fraction of the node's instances in class k; for this node it is about 0.168.
- G is the sum over classes of pₖ², where pₖ is the fraction of the node's instances in class k, so a pure node scores 1; for this node it is about 0.832.

## 4. What distinguishes a white box model from a black box model, and why does the distinction matter?

A white box model's decisions are easy to interpret: a decision tree boils down to simple if/then rules that you can follow, or even apply by hand, to see exactly why an instance got its prediction. Black box models such as random forests (many trees voting together) and neural networks often predict better, and you can check every calculation they perform, yet it's hard to explain in simple terms why they made a given prediction (which part of a photo made a network recognize someone?). Interpretability matters whenever people must review or justify decisions: a doctor checking a diagnosis, analysts assessing financial risk, a judge making the final call, or checking that decisions aren't biased. Interpretable ML is the field that aims to build systems able to explain their decisions to humans.

Pages: 314 (Making Predictions)

### Choices
- A white box model exposes its learned parameters while a black box model keeps them hidden, so only a white box model's calculations can be checked after training.
- A white box model is one with no hyperparameters to tune, such as a decision tree with default settings, while a black box model needs tuning before it can be trusted.
- A white box model is a parametric model with a fixed number of parameters, while a black box model is nonparametric, so it overfits and its decisions cannot be trusted.
+ A white box model, like a decision tree, gives simple rules that explain each prediction; a black box model's calculations can be checked but its reasons are hard to explain.

## 5. How does a decision tree estimate class probabilities, and what's a weakness of those estimates?

It routes the instance down to its leaf and returns the fraction of that leaf's training instances that belong to each class. For a leaf holding 0, 49 and 5 training instances of three classes, the predict_proba() method returns about [0, 0.907, 0.093] (that is 0/54, 49/54 and 5/54), and predict() returns the most probable class. The weakness is that the estimate is constant over the leaf's entire region of feature space: an instance near the far edge of that region, even one that plainly resembles another class, gets exactly the same probabilities as one in the middle. The probabilities are coarse, piecewise-constant values set by the leaf counts rather than a smooth function of the inputs.

Figure: tree_decision_boundaries.svg | Both starred flowers (5 × 1.5 cm and 6 × 1.5 cm) fall in the same leaf, so they get identical probabilities, although the second sits among the virginicas

Pages: 314 (Estimating Class Probabilities)

### Choices
- It passes a weighted sum of the features through the softmax function, as softmax regression does; the weakness is that the estimates assume linear class boundaries.
+ It returns the class proportions among the training instances in the instance's leaf; the weakness is that every point in that leaf's region gets identical probabilities.
- It returns one minus the Gini impurity of the instance's leaf as the probability of the predicted class; the weakness is that the other classes get no estimate.
- It returns the class proportions among the training instances at the root node; the weakness is that the estimate ignores the instance's own features entirely.

## 105. What is a greedy algorithm, and why does decision tree training use one?
Type: foundation

A greedy algorithm builds a solution step by step, taking at each step the choice that looks best right now, and never going back to reconsider. It is fast, and it often gives a reasonably good solution, but not necessarily the best one overall: a choice that looks slightly worse now might have enabled much better choices later.

Tree training is greedy because the alternative is hopeless. Finding the optimal tree is an NP-complete problem: no efficient algorithm for it is known, and it requires O(exp(m)) time, meaning the computation grows exponentially with the number of training instances m. That is intractable even for small training sets. So CART, the training algorithm Scikit-Learn uses, picks the best split for the current node, then repeats on each child, without checking whether that split leads to the lowest impurity several levels down.

Pages: 315, 329 (The CART Training Algorithm; Exercises)

### Choices
- An algorithm that tries every possible solution and keeps the best; trees use it because the number of possible trees stays small enough to enumerate exactly.
- An algorithm that follows the gradient of a cost function downhill in small steps; trees use it because the impurity is a smooth function of the split thresholds.
+ An algorithm that takes the best-looking choice at each step without reconsidering; trees use it because finding the optimal tree is NP-complete, so a good tree must do.
- An algorithm that makes random choices and keeps the best of many runs; trees use it because Scikit-Learn picks the features to evaluate at random at each node.

## 6. Walk through how the CART algorithm grows a classification tree, including the cost function it minimizes at each split.

CART (Classification and Regression Tree) is the algorithm Scikit-Learn uses to train, or grow, trees.

1. At the current node, consider each feature k and candidate threshold tₖ (e.g., petal length ≤ 2.45 cm).
2. Pick the pair that produces the purest two subsets, weighted by their size. That is, minimize this cost:

```math
J(k, tₖ) = (m_left / m) × G_left + (m_right / m) × G_right
```

G_left and G_right are the impurities (Gini by default) of the left and right subsets, m_left and m_right are their numbers of instances, and m = m_left + m_right. The weights make a big impure subset cost more than a small one.

3. Split the node's instances accordingly, then apply the same procedure recursively to each subset.
4. Stop at max_depth, when no split reduces impurity, or when another limit such as min_samples_split, min_samples_leaf or max_leaf_nodes applies.

CART is greedy: each split is the best one available at that moment, with no check on whether another split would lead to purer nodes a few levels down. Finding the optimal tree is NP-complete (O(exp(m)) time), intractable even for small training sets, so we settle for a reasonably good greedy tree.

Figure: cart_split_search.svg | One step of CART on a node holding A, B, A, A, A: every threshold is scored with J and the lowest (0.2) wins

Pages: 315 (The CART Training Algorithm)

### Choices
- At each node it picks the feature and threshold that minimize the unweighted sum of the two subsets' Gini impurities, then recurses, and finally backtracks to replace splits that turned out poorly.
- At each node it picks a random feature and a random threshold, keeps the split if the size-weighted impurity went down, and recurses until every leaf holds a single training instance.
- It searches over whole trees for the one with the lowest total impurity across all its leaves, which is guaranteed optimal but takes O(n × m log₂(m)) time.
+ At each node it picks the feature and threshold that minimize the size-weighted sum of the two subsets' impurities, then recurses greedily on each subset until a stopping condition applies.

## 104. What does big O notation such as O(log₂(m)) tell you, and what is log₂(m)?
Type: foundation

Big O notation describes how fast a computation's cost grows as its input gets larger, ignoring constant factors. O(m) means the time is proportional to m: ten times more data, ten times longer. O(exp(m)) means it grows exponentially, which becomes impossible very quickly. It is an upper bound on the growth, made as tight as possible.

log₂(m) is the binary logarithm of m: the power to which 2 must be raised to get m, or equivalently the number of times you can halve m before reaching 1. It equals log(m) / log(2). It grows extremely slowly: log₂(1,000) ≈ 10, log₂(1,000,000) ≈ 20, log₂(1,000,000,000) ≈ 30.

So an O(log₂(m)) operation stays cheap even on huge inputs. In this chapter m is the number of training instances and n the number of features.

Figure: balanced_tree_depth.svg | Why log₂ appears with trees: each level of a balanced binary tree doubles the node count, so reaching m leaves takes about log₂(m) levels

Pages: 315-316, 329 (Computational Complexity; Exercises)

### Choices
- It gives the exact running time in seconds for an input of size m, and log₂(m) is the number of digits of m written in base ten.
+ It says how the cost grows with input size m, ignoring constant factors, and log₂(m) is the power of 2 that gives m, about 20 for a million.
- It gives the smallest possible cost over all inputs of size m, and log₂(m) is half of m, which is why the cost grows so slowly with m.
- It says how the memory used grows with the number of features n, and log₂(m) is the square root of m, about 1,000 for a million.

## 7. What's the computational cost of making a prediction with a trained decision tree, and why doesn't it depend on the number of features?

A prediction just follows one path from the root to a leaf. Trees end up roughly balanced, so that path goes through about log₂(m) nodes, where m is the number of training instances: the cost is O(log₂(m)). For a tree trained on a million instances, that is only about 20 comparisons. Each node on the path checks the value of a single feature against a threshold, so the cost doesn't grow with the total number of features n. That's why trees predict very quickly even when trained on large datasets; the expensive part is training, which by default compares all features on all samples at every node.

Pages: 315-316 (Computational Complexity)

### Choices
- O(n × m log₂(m)): the instance is compared with all n features on all m training samples at each node, as during training, so cost grows with both.
- O(m): the instance must be compared with every training instance stored in the leaves, but each comparison uses one feature, so n does not matter.
+ O(log₂(m)): a prediction follows one root-to-leaf path of about log₂(m) nodes, and each node checks only one feature, whatever the total number of features.
- O(n): a prediction checks each of the n features exactly once on the way down, so the cost depends on the features but not on the training set size.

## 106. What is the computational cost of training a decision tree, and where does each factor come from?
Type: foundation

By default, CART (Scikit-Learn's training algorithm) compares all features on all samples at each node, which gives a training complexity of:

```math
O(n × m log₂(m))
```

n is the number of features and m the number of training instances. One way to see where the factors come from: at any one level of the tree, every training instance sits in exactly one node, so examining all n features for all the instances costs about n × m per level; and a roughly balanced tree has about log₂(m) levels.

Consequences: doubling the number of features doubles the training time; multiplying the instances by 10 multiplies the time by a bit more than 10 (the log₂ factor grows too). To speed training up, limit the depth with max_depth, or limit the number of features considered at each node with max_features (they are then chosen randomly). Both can also reduce overfitting, but going too far causes underfitting.

Pages: 316 (Computational Complexity)

### Choices
- O(log₂(m)): training follows one root-to-leaf path per instance and checks a single feature at each node, so it is independent of the number of features n.
- O(exp(m)): CART examines every possible tree to find the optimal one, which is why training is intractable even for small training sets.
- O(n² × m): CART examines every pair of features on all m instances once, at the root, and the lower levels reuse the result at no extra cost.
+ O(n × m log₂(m)): CART compares all n features on all m samples at each node, and a roughly balanced tree has about log₂(m) levels.

## 8. How is entropy used as a node's impurity measure, and how do you choose between it and Gini impurity?

Entropy is an alternative to Gini impurity for measuring how mixed a node's classes are. The idea comes from information theory, where entropy measures the average information content of a message and is zero when all messages are identical. A node's entropy is:

```math
H = −∑ₖ pₖ × log₂(pₖ)
```

pₖ is the fraction of the node's instances in class k, and the sum runs over the classes present in the node (pₖ ≠ 0). Like Gini impurity, it's 0 for a pure node and largest when the classes are evenly mixed. For a node holding 0, 49 and 5 instances of three classes: H = −(49/54) × log₂(49/54) − (5/54) × log₂(5/54) ≈ 0.445. Select it by setting DecisionTreeClassifier's criterion hyperparameter to "entropy"; Gini is the default.

Most of the time the choice barely matters, as both lead to similar trees. Gini is slightly faster to compute, which makes it a good default; when they do differ, Gini tends to isolate the most frequent class in its own branch, while entropy tends to produce slightly more balanced trees.

Figure: gini_vs_entropy.svg | The two measures have the same shape: zero for a pure node, maximal for an even mix

Pages: 316 (Gini Impurity or Entropy?)

### Choices
- Entropy is 1 − ∑ pₖ², zero for a pure node; it usually gives very different trees from Gini, so you should try both and keep the better one.
+ Entropy is −∑ pₖ log₂(pₖ), zero for a pure node; it usually gives similar trees, Gini being slightly faster, while entropy tends to give slightly more balanced trees.
- Entropy is −∑ pₖ log₂(pₖ), largest for a pure node; it is the faster of the two to compute, and it tends to isolate the most frequent class in its own branch.
- Entropy is the size-weighted average of the two children's Gini impurities; it is the cost function CART minimizes at each split, whichever impurity measure is chosen.

## 9. What makes a decision tree a nonparametric model, and why does that make it prone to overfitting?

Nonparametric doesn't mean it has no parameters (a tree often has many: every split's feature and threshold); it means their number isn't fixed before training, so the model's structure is free to adapt to the training data as closely as it likes. A parametric model such as linear regression has a predetermined number of parameters, which limits its degrees of freedom: less risk of overfitting, more risk of underfitting. Decision trees also make very few assumptions about the data (a linear model assumes the data is linear), and left unconstrained, CART keeps splitting until it can no longer reduce impurity, usually leaving pure leaves. So an unrestricted tree will most likely overfit, fitting the training set almost perfectly but generalizing poorly, unless you limit its freedom during training (regularization).

Figure: regularization_moons.svg | Left: an unrestricted tree carves out a region for every noisy point. Right: restricting it gives a simpler boundary that generalizes better

Pages: 316-317 (Regularization Hyperparameters)

### Choices
- It has no parameters at all, only hyperparameters, so nothing is learned from the data and the tree memorizes the training set instead of generalizing.
- Its parameters are not numbers but categories, so they cannot be shrunk toward zero the way a linear model's weights are with ℓ₂ regularization.
+ Its number of parameters is not fixed before training, so the structure can grow to follow the training data very closely unless it is constrained.
- Its number of parameters is fixed before training by max_depth, which limits its degrees of freedom and raises the risk of fitting noise in the data.

## 10. Name DecisionTreeClassifier's main regularization hyperparameters, and state the general rule for using them.

Each one restricts the shape of the tree in a different way:
- max_depth: maximum depth of the tree (default None, meaning unlimited).
- max_leaf_nodes: maximum number of leaf nodes.
- max_features: maximum number of features evaluated for splitting at each node.
- min_samples_split: minimum number of samples a node must have before it can be split.
- min_samples_leaf: minimum number of samples a leaf node must have.
- min_weight_fraction_leaf: like min_samples_leaf, but as a fraction of the total number of weighted instances.
- min_impurity_decrease: only split a node if the split reduces impurity by at least this amount.
- ccp_alpha: strength of minimal cost-complexity pruning (default 0, no pruning).

To regularize, increase the min-prefixed hyperparameters or ccp_alpha, or decrease the max-prefixed ones. The logic: a larger minimum makes splits harder to justify, and a smaller maximum caps the tree's size. max_depth is a good default, since it also keeps the tree small and readable; min_samples_leaf helps especially on small datasets, and max_features on high-dimensional ones.

Pages: 317-318 (Regularization Hyperparameters)

### Choices
- To regularize, decrease the min-prefixed hyperparameters such as min_samples_leaf and increase the max-prefixed ones such as max_depth, since both changes make each leaf more reliable.
- To regularize, increase every one of them: larger values of max_depth, max_leaf_nodes and min_samples_leaf all mean a more constrained tree with fewer degrees of freedom.
+ To regularize, increase the min-prefixed hyperparameters such as min_samples_leaf (or ccp_alpha) and decrease the max-prefixed ones such as max_depth, which caps the tree's size.
- To regularize, switch criterion from Gini to entropy and set random_state, since the impurity measure and the random feature order are what make a tree overfit.

## 11. What does it mean to prune a decision tree, and how does pruning differ from restricting the tree's growth?

Hyperparameters like max_depth or min_samples_leaf stop the tree from growing in the first place. Pruning instead trains the tree without restrictions, then deletes unnecessary nodes. In the classic statistical approach, a node whose children are all leaves is checked with a test such as the χ² (chi-squared) test, which estimates the probability that its purity improvement is purely due to chance. That probability is called the p-value, and "the improvement is just chance" is the null hypothesis. If the p-value exceeds a threshold, typically 5%, the improvement is not statistically significant: the node is considered unnecessary and its children are deleted. This repeats until no unnecessary nodes remain. Scikit-Learn's pruning option is minimal cost-complexity pruning, set with ccp_alpha: it prunes subtrees whose impurity reduction isn't worth their number of leaves, and a larger ccp_alpha prunes more, giving a smaller tree.

Pages: 317-318 (Regularization Hyperparameters)

### Choices
- Pruning stops a branch from growing as soon as it reaches max_depth or a leaf gets too small, while growth restrictions delete nodes after an unrestricted tree is trained.
- Pruning removes the least important input features before training so that fewer splits are possible, while growth restrictions limit the tree's depth during training.
- Pruning trains many trees and discards the ones with the worst validation score, while growth restrictions keep a single tree small enough to read.
+ Pruning grows the tree without restrictions and then deletes nodes whose purity gain is not worth keeping, while growth restrictions stop the splits from happening during training.

## 107. What is the mean squared error (MSE), and what single prediction minimizes it for a group of values?
Type: foundation

The mean squared error measures how far predictions are from the true target values: take each error (prediction minus target), square it, and average over the instances.

```math
MSE = (1 / m) × ∑ᵢ (ŷ − y⁽ⁱ⁾)²
```

Here m is the number of instances in the group, y⁽ⁱ⁾ is the target of instance i, and ŷ is the prediction. Squaring makes all errors positive and penalizes large errors much more than small ones. It is 0 only when every prediction is exactly right.

If you must predict one single value ŷ for a whole group of instances, the value that makes the MSE smallest is the mean of their targets. That is why a regression tree's leaf predicts the average target of its training instances, and with that choice the leaf's MSE is simply the variance of its targets.

Pages: 321-323 (Regression)

### Choices
- The average of the absolute errors between predictions and targets; the single prediction that minimizes it for a group of values is their median.
- The square root of the average squared error, expressed in the target's units; the single prediction that minimizes it for a group is their largest value.
+ The average of the squared errors between predictions and targets; the single prediction that minimizes it for a group of values is their mean.
- The fraction of predictions that differ from their targets; the single prediction that minimizes it for a group of values is the most frequent one.

## 12. How does a regression tree make predictions, and what does CART minimize when growing one?

It's traversed exactly like a classification tree, but each leaf predicts a value: the average target of the training instances that reach that leaf. The model is therefore piecewise constant, with one flat prediction per region. To grow it, CART chooses the feature k and threshold tₖ that minimize the size-weighted mean squared error (MSE) of the two subsets:

```math
J(k, tₖ) = (m_left / m) × MSE_left + (m_right / m) × MSE_right
```

m_left and m_right are the numbers of instances in the two subsets, m is their total, and each subset's MSE is the average squared distance between its targets and its own mean target. It is the classification cost function with MSE in place of impurity. So each split makes the training instances in each region as close as possible to the region's prediction. Regression trees overfit just as easily as classification trees: with default hyperparameters they chase every noisy point, while simply setting min_samples_leaf=10 gives a much more reasonable model.

Figure: regression_tree_steps.svg | Each leaf predicts the mean target of its region, so the prediction is a staircase; more depth means more, narrower steps

Pages: 321-323 (Regression)

### Choices
+ Each leaf predicts the average target of its training instances, giving piecewise-constant output; CART picks the splits that minimize the size-weighted MSE of the two subsets.
- Each leaf fits a small linear regression to its training instances, giving piecewise-linear output; CART picks the splits that minimize the size-weighted MSE of the two subsets.
- Each leaf predicts the average target of its training instances, giving piecewise-constant output; CART picks the splits that minimize the size-weighted Gini impurity of the targets.
- Each leaf predicts the most frequent target value among its training instances; CART picks the splits that maximize the difference between the two subsets' mean targets.

## 109. What is feature scaling, and why don't decision trees need it?
Type: foundation

Feature scaling means transforming the numerical input features so that they all have a similar scale. The two common ways:
- Min-max scaling: shift and rescale each feature so its values range from 0 to 1 (subtract the min, divide by max minus min).
- Standardization: subtract the feature's mean, then divide by its standard deviation, giving zero mean and a standard deviation of 1. It is much less affected by outliers.

Most algorithms perform poorly when features have very different scales, because the large-valued features dominate. Decision trees are an exception: they need no scaling or centering at all. The reason is that a split only compares one feature with a threshold. Rescaling a feature keeps its values in the same order, so the same split of the instances is available, just with a rescaled threshold, and the resulting tree is the same.

Pages: 154-155, 311 (Feature Scaling and Transformation; Making Predictions)

### Choices
- Rotating the data so that features become uncorrelated; trees don't need it because their splits can already follow a boundary at any angle.
- Removing the features with the smallest ranges; trees don't need it because max_features already limits how many features are examined at each node.
+ Bringing all features to similar ranges, for example by standardizing; trees don't need it because each split compares a single feature with a threshold.
- Bringing all features to similar ranges, for example by standardizing; trees don't need it because Scikit-Learn standardizes the features inside the CART algorithm.

## 13. Why are decision trees sensitive to the orientation of the data, and how can you reduce the problem?

Every split compares a single feature with a threshold, so every decision boundary (the border between regions that get different predictions) is perpendicular to an axis. A class boundary that runs diagonally to the axes has to be approximated by a staircase of splits: a linearly separable dataset rotated by 45° gets a needlessly convoluted boundary that probably won't generalize, even if it fits the training set perfectly.

One remedy is to scale the data and then apply principal component analysis (PCA), a transformation that rotates the data in a way that reduces the correlation between the features. This often (not always) lets the tree separate the classes with fewer splits. On the iris petals, after standardizing and rotating with PCA, a depth-2 tree fits the data pretty well using a single rotated feature, which is a linear function of the original petal length and width.

Figure: axis_orientation.svg | The same linearly separable data before and after a 45° rotation: one split suffices on the left, a staircase is needed on the right

Pages: 323-326 (Sensitivity to Axis Orientation)

### Choices
- Because trees require all features to have the same scale, so a rotation that stretches one axis distorts the thresholds; standardizing the features alone removes the problem.
- Because trees are trained greedily, so rotating the data changes which split looks best first; setting random_state makes the tree independent of orientation.
+ Because all splits are perpendicular to an axis, so a diagonal boundary needs a staircase of splits; scaling the data and then rotating it with PCA often helps.
- Because trees have a high variance, so any small change to the data gives a different tree; averaging many trees is the only way to handle rotated data.

## 108. What are a model's bias and variance, and how do they relate to underfitting and overfitting?
Type: foundation

A model's generalization error (its error on new data) can be split into three parts:
- Bias: error due to wrong assumptions, such as assuming the data is linear when it is quadratic. A high-bias model is likely to underfit.
- Variance: error due to the model's excessive sensitivity to small variations in the training data. A model with many degrees of freedom has high variance and is likely to overfit: train it on a slightly different sample and you get a quite different model.
- Irreducible error: the noise in the data itself.

Making a model more complex typically raises its variance and lowers its bias; making it simpler, or regularizing it more, does the opposite. That is the bias/variance trade-off.

An unrestricted decision tree sits at the low-bias, high-variance end: it assumes almost nothing about the data, and it changes a lot when the data changes a little.

Pages: 279, 326 (Learning Curves; Decision Trees Have a High Variance)

### Choices
- Bias is sensitivity to small changes in the training data and leads to overfitting; variance is error from wrong assumptions and leads to underfitting; more complex models have more bias.
- Bias is the noise in the data itself and variance is the spread of the target values; neither depends on the model, so both are called irreducible error.
- Bias is the error on the training set and variance is the error on the validation set; a good model is one where the two are as far apart as possible.
+ Bias is error from wrong assumptions and leads to underfitting; variance is excessive sensitivity to small changes in the training data and leads to overfitting; more complex models have more variance.

## 14. Why do decision trees have high variance, and what's the usual remedy?

High variance means the trained model is very sensitive to the details of its training: small changes to the training data or to the hyperparameters can produce a very different tree. A slightly different split near the root changes everything grown beneath it. Scikit-Learn's training algorithm is also stochastic: it randomly selects the set of features to evaluate at each node, which can decide between equally good splits. So even retraining the same tree on exactly the same data can give a very different model unless you set random_state. The remedy is to average the predictions of many trees, which reduces variance significantly; such an ensemble of decision trees is called a random forest.

Figure: high_variance.svg | Two unrestricted trees trained on two random halves of one dataset: the data come from the same distribution, yet the boundaries differ a lot

Pages: 326-327 (Decision Trees Have a High Variance)

### Choices
+ Small changes to the data or hyperparameters, or just a different random seed, can give a very different tree; averaging the predictions of many trees reduces the variance.
- Their splits are perpendicular to the axes, so a rotated dataset gives a convoluted boundary; scaling the data and rotating it with PCA reduces the variance.
- They make strong assumptions about the shape of the data, so they miss its real structure; using a deeper tree with more leaves reduces the variance.
- Their leaf probabilities are constant over large regions, so nearby instances get the same estimate; switching the criterion to entropy reduces the variance.

## 111. You train a DecisionTreeClassifier with default hyperparameters on 150 noisy instances. It scores 100% on the training set but 89.8% on 1,000 fresh instances. What is happening, and what do you try?
Type: scenario

The tree is overfitting. With default hyperparameters nothing limits its growth (max_depth is None), so it keeps splitting until its leaves are pure. On noisy data that means carving out a tiny region around every noisy point: perfect on the training set, wrong on new data. The 10-point gap between training and test accuracy is the signature.

What to do: regularize, that is, restrict the tree's freedom. Increase a min-prefixed hyperparameter or decrease a max-prefixed one. On the book's moons dataset, just setting min_samples_leaf=5 (every leaf must hold at least 5 training instances) lowers the training accuracy but raises the test accuracy from 89.8% to 92%. Reducing max_depth is the other usual first move. Compare the candidates on held-out data, and don't overdo it: too much restriction makes the tree underfit.

Figure: regularization_moons.svg | The book's example: the unrestricted tree (left) against the same tree with min_samples_leaf = 5 (right)

Pages: 316-319 (Regularization Hyperparameters)

### Choices
- The tree is underfitting because 150 instances are too few for it to learn; increase max_depth and decrease min_samples_leaf so it can fit the data more closely.
- The tree's features are on different scales, which distorts the split thresholds; standardize the inputs and retrain with the same default hyperparameters.
+ The unrestricted tree is overfitting, having grown until it fits the noise; regularize it, for example with min_samples_leaf=5 or a smaller max_depth, and compare on held-out data.
- The tree is fine and the gap is due to its stochastic training; set random_state so that the training and test accuracies come out the same.

## 112. A colleague retrains the same DecisionTreeClassifier on exactly the same data and gets a visibly different tree with different predictions. They suspect a bug in the data pipeline. What do you tell them?
Type: scenario

It is probably not a bug. Two things are going on.

1. Scikit-Learn's tree training is stochastic: it randomly selects the set of features to evaluate at each node. When two splits are about equally good, that randomness decides which one is chosen. Unless random_state is set, two runs on identical data can therefore differ.
2. Trees have high variance, so a small difference is amplified: a different split near the root changes every node below it, and the final trees can look nothing alike.

What to do: first set random_state to make runs reproducible and confirm that the trees then match. That fixes reproducibility, not the underlying instability: the model would still change a lot if the data changed a little. If stable predictions matter, average many trees (a random forest), which reduces the variance significantly.

Pages: 326-327 (Decision Trees Have a High Variance)

### Choices
- It is a bug: CART is a deterministic greedy algorithm that always picks the split with the lowest cost, so identical data must always give an identical tree.
+ It is expected: training randomly selects the features to evaluate at each node and trees have high variance; set random_state to reproduce, and average many trees for stability.
- It is expected: the tree was pruned with a χ² test, whose p-values are random; set ccp_alpha to 0 so that the same nodes are kept in every run.
- It is expected: the features were not scaled, so tiny rounding differences change the thresholds; standardize the inputs to get the same tree in every run.

## 113. Your tree with max_depth=2 reaches only 70% accuracy on the training set and about the same on the validation set. A teammate proposes adding a StandardScaler before the tree. What's wrong with that, and what do you do instead?
Type: scenario

Low accuracy on both the training and the validation set means underfitting: the model is too constrained to capture the structure of the data.

Scaling cannot help. A tree's splits compare one feature with a threshold, so shifting or rescaling a feature leaves the possible splits unchanged; trees need no feature scaling or centering at all. The scaler would be wasted effort.

The real cause is the regularization. A depth-2 tree has at most 4 leaves, so it can only cut the feature space into 4 rectangles. Give the tree more freedom: increase the max-prefixed hyperparameters (max_depth, max_leaf_nodes) or decrease the min-prefixed ones (min_samples_leaf, min_samples_split), step by step, checking validation accuracy as you go. Stop when training accuracy keeps rising but validation accuracy no longer does: beyond that point you are overfitting.

Pages: 311, 316-318 (Making Predictions; Computational Complexity; Regularization Hyperparameters)

### Choices
- Scaling is right, since large-valued features dominate the impurity; in addition, decrease max_depth to 1 so that the tree stops fitting noise.
- Scaling won't help, since trees ignore feature scales; the tree is overfitting, so increase min_samples_leaf or ccp_alpha to regularize it more strongly.
- Scaling won't help unless it is followed by a switch from Gini to entropy, which gives more balanced trees and so fixes the low training accuracy.
+ Scaling won't help, since trees ignore feature scales; the tree is underfitting, so loosen the regularization, for example by raising max_depth step by step.

## 114. Two features are strongly correlated and the classes are separated by a clean diagonal line. Your tree needs dozens of leaves, draws a staircase boundary, fits the training set perfectly and does poorly on the test set. Diagnose and fix.
Type: scenario

Diagnosis: sensitivity to axis orientation. A tree can only split on one feature at a time, so each boundary is perpendicular to an axis. It cannot draw a diagonal line; it approximates one with a staircase of many small steps. Each step is placed to fit particular training points, so the staircase fits the training set perfectly but generalizes poorly.

Fix: change the coordinates so that the class boundary lines up with an axis. Scale the data, then apply a PCA (principal component analysis) transformation, which rotates the data in a way that reduces the correlation between the features, and train the tree on the rotated features. With luck one or two splits now do the job. This often helps but not always: PCA ignores the labels, so nothing guarantees that the rotated axes line up with the class boundary. Check on held-out data.

Figure: axis_orientation.svg | A boundary parallel to an axis takes one split; the same boundary rotated by 45° takes a staircase

Pages: 323-326 (Sensitivity to Axis Orientation)

### Choices
+ Splits are perpendicular to the axes, so a diagonal boundary becomes an overfit staircase; scale the data and rotate it with PCA, then train the tree on the rotated features.
- The tree is underfitting because correlated features carry too little information; add more depth and more leaves until the staircase follows the diagonal closely.
- Correlated features make the Gini impurity unreliable; switch the criterion to entropy, which produces more balanced trees that can follow a diagonal boundary.
- The training algorithm is stochastic, so the staircase is an accident of the random seed; set random_state and retrain to obtain a straight diagonal boundary.

## 115. A depth-2 tree returns exactly the same probabilities, [0, 0.907, 0.093], for a flower with 5 cm petals and one with 6 cm petals (both 1.5 cm wide). A colleague wants to rank flowers by these probabilities. What's the catch?
Type: scenario

A tree's probability estimate is not a smooth function of the features. The tree routes each instance to a leaf and returns the class proportions of the training instances in that leaf: here 0/54, 49/54 and 5/54. Every instance landing in the same leaf gets exactly those numbers. Both flowers satisfy petal length > 2.45 and petal width ≤ 1.75, so they share a leaf, even though the 6 cm flower sits among the virginicas and is most likely one.

Consequences for ranking:
- A depth-2 tree has at most 4 leaves, so it can output at most 4 distinct probability vectors. Thousands of flowers will be tied.
- Within a leaf, the estimate ignores how close an instance is to the leaf's edge.

A deeper tree gives more leaves and finer distinctions, but each leaf then holds fewer training instances, so its proportions are noisier, and an unrestricted tree's pure leaves output only 0s and 1s.

Figure: tree_decision_boundaries.svg | The two starred flowers share the lower-right leaf, so they get identical probabilities

Pages: 312-314 (Making Predictions; Estimating Class Probabilities)

### Choices
- The probabilities come from a softmax over distances to the split thresholds, so they are only reliable once the petal measurements have been standardized.
- The probabilities are the leaf's Gini impurity per class, so they measure how mixed the leaf is and say nothing about class membership of new flowers.
- The probabilities are identical because training is stochastic and random_state was not set; fixing the seed would give each flower its own estimate.
+ The probabilities are the class proportions of the leaf's training instances, identical for every instance in that leaf, so the ranking is full of ties and ignores position within the region.

## 116. You fit a DecisionTreeRegressor with max_depth=2 to 200 noisy points on a parabola: it only ever predicts four different values. With default settings instead, the prediction curve passes through nearly every point. Explain both, and choose a fix.
Type: scenario

Four values: a regression tree predicts, in each leaf, the average target of the training instances in that leaf. A depth-2 tree has at most 2² = 4 leaves, hence four flat steps. That is how the model works, not a bug; here it is too coarse for a parabola, so it underfits.

Through every point: with default hyperparameters nothing stops the splitting, so CART keeps reducing the MSE (mean squared error) until leaves hold a single instance each. A leaf with one instance predicts exactly that instance's target, noise included, so the training error is about zero and the curve is a jagged mess that overfits very badly.

Fix: something in between, chosen by regularization. Setting min_samples_leaf=10 forces every prediction to be an average over at least 10 training points, which smooths out the noise while leaving enough steps to follow the curve. Tuning max_depth is the alternative. Compare settings on held-out data.

Figure: regression_tree_steps.svg | Depth 2 gives four flat steps; depth 3 gives eight

Figure: regression_tree_overfit.svg | Default settings chase every noisy point (left); min_samples_leaf = 10 gives a reasonable staircase (right)

Pages: 320-323 (Regression)

### Choices
- Four values because a regression tree fits one straight line per feature; default settings pass through every point because regression trees cannot overfit; no fix is needed.
+ Four values because each of the four leaves predicts its mean target; default settings grow until leaves fit individual noisy points; a setting like min_samples_leaf=10 sits in between.
- Four values because max_depth=2 keeps only the four most frequent target values; default settings interpolate linearly between points; setting criterion to entropy smooths the curve.
- Four values because each of the four leaves predicts its mean target; default settings are the correct choice since the training MSE is near zero, so keep them.
