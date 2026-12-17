# Chapter 5 — Decision Trees

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. Answers below
are the author's, from the exercise solutions at the end of
`handson-mlp-main/05_decision_trees.ipynb`, converted to plain text for the
flashcard app.

Revision notes: every card now ends with a `### Choices` block (four options for
the multiple-choice mode), and some answers include a `Figure:` line. The choices
and the figures (made by figures/make_figures.py) were written by Claude, not the
author; the answer text itself is still the author's, unchanged. No card was
removed from this file: all six questions are technical.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; see the book for the full text. Each one is a problem in
coding_problems.md, with the author's solution from the same notebook.

- 7. Train and fine-tune a decision tree on make_moons(n_samples=10000,
  noise=0.4): split, grid-search max_leaf_nodes, evaluate on the test set
  (~85-87%).
- 8. Grow a forest by hand: train 1,000 trees on random 100-instance
  subsets, then take their majority vote (SciPy's mode()) and compare with
  the single tree.

## 1. What is the approximate depth of a decision tree trained (without restrictions) on a training set with one million instances?

The depth of a well-balanced binary tree containing m leaves is equal to log₂(m), rounded up. log₂ is the binary log; log₂(m) = log(m) / log(2). A binary Decision Tree (one that makes only binary decisions, as is the case with all trees in Scikit-Learn) will end up more or less well balanced at the end of training, with one leaf per training instance if it is trained without restrictions. Thus, if the training set contains one million instances, the Decision Tree will have a depth of log₂(10⁶) ≈ 20 (actually a bit more since the tree will generally not be perfectly well balanced).

Figure: balanced_tree_depth.svg | In a balanced binary tree the number of nodes doubles at each level, so m leaves need a depth of about log₂(m)

Pages: 315-316, 317 (Computational Complexity; Regularization Hyperparameters)

### Choices
- About 1,000: an unrestricted tree keeps splitting until its depth reaches the square root of the number of training instances, which is 1,000 for one million instances.
+ About 20: an unrestricted tree ends with roughly one leaf per instance, and a roughly balanced binary tree with m leaves has a depth of log₂(m), about 20 here.
- About 6: each level of the tree divides the remaining instances by ten, so the depth is log₁₀(m), which is 6 for one million training instances.
- It cannot be estimated: finding the optimal tree is an NP-complete problem requiring O(exp(m)) time, so nothing can be said about the depth of the trained tree.

## 2. Is a node’s Gini impurity generally lower or higher than its parent’s? Is it generally lower/higher, or always lower/higher?

A node's Gini impurity is generally lower than its parent's. This is due to the CART training algorithm's cost function, which splits each node in a way that minimizes the weighted sum of its children's Gini impurities. However, it is possible for a node to have a higher Gini impurity than its parent, as long as this increase is more than compensated for by a decrease in the other child's impurity. For example, consider a node containing four instances of class A and one of class B. Its Gini impurity is 1 – (1/5)² – (4/5)² = 0.32. Now suppose the dataset is one-dimensional and the instances are lined up in the following order: A, B, A, A, A. You can verify that the algorithm will split this node after the second instance, producing one child node with instances A, B, and the other child node with instances A, A, A. The first child node's Gini impurity is 1 – (1/2)² – (1/2)² = 0.5, which is higher than its parent's. This is compensated for by the fact that the other node is pure, so its overall weighted Gini impurity is 2/5 × 0.5 + 3/5 × 0 = 0.2, which is lower than the parent's Gini impurity.

Figure: cart_split_search.svg | The example from this answer: CART tries every threshold and keeps the one with the lowest weighted impurity (0.2), even though the left child (gini 0.5) is more impure than the parent (0.32)

Pages: 311, 315 (Making Predictions; The CART Training Algorithm)

### Choices
- Always lower: CART only makes a split when it reduces impurity, so each of the two children must be purer than the node they were split from.
- Generally higher: deeper nodes hold fewer instances, so their class proportions get noisier, which pushes the Gini impurity up toward its maximum value.
+ Generally lower but not always: CART minimizes the weighted sum of the children's impurities, so one child may be more impure than its parent if the other compensates.
- Always lower or equal: the Gini impurity is 0 for a pure node, and an unrestricted tree keeps splitting until every leaf is pure, so impurity can only fall.

## 3. If a decision tree is overfitting the training set, is it a good idea to try decreasing max_depth?

If a Decision Tree is overfitting the training set, it may be a good idea to decrease max_depth, since this will constrain the model, regularizing it.

Pages: 317 (Regularization Hyperparameters)

### Choices
- No: a smaller max_depth makes the tree fit the training set more closely; to regularize a tree you should decrease min_samples_leaf instead.
- No: a tree overfits because its input features have different scales, so standardizing the inputs is the fix and max_depth has little effect.
- Not really: the remedy for a tree's high variance is averaging many trees in a random forest, and max_depth only changes training speed.
+ Yes, it may be a good idea: decreasing max_depth constrains the model, which regularizes it and so reduces the risk of overfitting.

## 4. If a decision tree is underfitting the training set, is it a good idea to try scaling the input features?

Decision Trees don't care whether or not the training data is scaled or centered; that's one of the nice things about them. So if a Decision Tree underfits the training set, scaling the input features will just be a waste of time.

Pages: 311 (Making Predictions)

### Choices
+ No: decision trees don't care whether the data is scaled or centered, so scaling the inputs of an underfitting tree is just a waste of time.
- Yes: features with large ranges dominate the impurity computation, so standardizing them lets the tree use the small-scale features and fit better.
- Yes: like models trained with gradient descent, trees find better solutions when all features have similar scales, so try scaling first.
- No, scaling only helps a tree that is overfitting: it shrinks the split thresholds, which acts as a mild form of regularization.

## 5. If it takes one hour to train a decision tree on a training set containing one million instances, roughly how much time will it take to train another decision tree on a training set containing ten million instances? Hint: consider the CART algorithm’s computational complexity.

The computational complexity of training a Decision Tree is O(n × m log₂(m)). So if you multiply the training set size by 10, the training time will be multiplied by K = (n × 10 m × log₂(10 m)) / (n × m × log₂(m)) = 10 × log₂(10 m) / log₂(m). If m = 10⁶, then K ≈ 11.7, so you can expect the training time to be roughly 11.7 hours.

Pages: 316 (Computational Complexity)

### Choices
- About 10 hours: training complexity is O(n × m), linear in the number of instances m, so ten times more data takes exactly ten times longer.
- About 100 hours: CART compares every pair of instances at each node, so training is O(n × m²) and ten times more data costs a hundred times more.
- About 1.2 hours: the cost of traversing a tree grows as O(log₂(m)), so going from one to ten million instances adds only about 17%.
+ About 11.7 hours: training is O(n × m log₂(m)), so ten times more instances multiplies the time by 10 × log₂(10⁷) / log₂(10⁶) ≈ 11.7.

## 6. If it takes one hour to train a decision tree on a given training set, roughly how much time will it take if you double the number of features?

If the number of features doubles, then the training time will also roughly double.

Pages: 316 (Computational Complexity)

### Choices
- Roughly one hour still: each node only checks the value of one feature, so the cost is independent of the total number of features.
+ Roughly two hours: the training complexity O(n × m log₂(m)) is proportional to the number of features n, so doubling n doubles the time.
- Roughly four hours: at each node CART evaluates every pair of features, so the training time grows with the square of n.
- Slightly more than two hours: time grows as n log₂(n) in the number of features, just as it grows as m log₂(m) in the instances.
