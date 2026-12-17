# Chapter 6 — Ensemble Learning and Random Forests

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md. The cards that asked for code (2, 4 and 10) moved to
coding_problems.md, so the original numbering here has gaps.

Revision notes: no card was removed from this file (all of them are
technical), but the code blocks in cards 7, 8 and 13 were replaced by
prose, since cards whose answer is code belong in coding_problems.md. New
cards are numbered from 101 upward so they can never collide with an old
number. Cards marked `Type: foundation` (101-110) teach concepts the other
cards rely on and are placed before the first card that needs them, so file
order is study order, not number order. Cards marked `Type: scenario`
(112-117; 111 is unused) are practice situations to diagnose. Every card ends with a
`### Choices` block for the multiple-choice mode, and several have a
`Figure:` (made by figures/make_figures.py) or a formula block. All of it,
choices and figures included, was written by Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. What is ensemble learning, and what does it cost compared with a single model?
Type: foundation

An ensemble is a group of predictors (classifiers or regressors). Ensemble learning means aggregating the predictions of the group to get one prediction, which is often better than that of the best individual predictor. An algorithm that builds and combines such a group is called an ensemble method. The intuition is the wisdom of the crowd: the aggregated answer of many people is often better than one expert's answer, because individual errors partly cancel.

The chapter's ensemble methods differ in how the group is built and combined: voting classifiers, bagging and pasting, random forests, boosting, and stacking.

The price: an ensemble needs much more computing resources than a single model, both for training and for making predictions, and its predictions are harder to interpret.

Pages: 330 (Chapter 6. Ensemble Learning and Random Forests)

### Choices
- Training one large model on several copies of the training set, so that it sees every instance many times; it costs more memory but is easier to interpret.
- Selecting the best of several candidate models using a validation set and discarding the others; it costs extra training time but nothing at prediction time.
+ Aggregating the predictions of a group of predictors, which often beats the best individual one; it costs more computation for training and predicting, and is harder to interpret.
- Splitting the features among several predictors so that each solves a smaller problem; it costs accuracy but makes training and predictions much cheaper.

## 102. What are a weak learner and a strong learner?
Type: foundation

A weak learner is a predictor that does only slightly better than random guessing: for a two-class problem, think of a classifier that is right 51% of the time. A strong learner is one that achieves high accuracy.

The terms matter because ensemble methods can turn the first into the second. A majority vote over weak learners can be a strong learner, provided there are enough of them and they are sufficiently diverse, meaning they focus on different aspects of the data and make different kinds of errors. Boosting is defined this way: any ensemble method that can combine several weak learners into a strong learner. A typical weak learner used in boosting is a decision stump, a decision tree with a single split.

Pages: 332, 344, 349 (Voting Classifiers; Boosting; AdaBoost)

### Choices
+ A weak learner does only slightly better than random guessing, a strong learner achieves high accuracy; enough diverse weak learners can be combined into a strong one.
- A weak learner underfits because it is strongly regularized, a strong learner overfits because it is not; an ensemble needs an equal number of each.
- A weak learner is one trained on a small sample of the data, a strong learner is trained on all of it; bagging turns strong learners into weak ones.
- A weak learner does worse than random guessing, a strong learner does better; an ensemble can only use strong learners since weak ones add errors.

## 1. Why can an ensemble of weak learners be much more accurate than any of its members, and what condition does that depend on?

Picture a coin that lands heads 51% of the time: over 1,000 tosses, the probability of getting a majority of heads is about 75%, and it keeps climbing with more tosses (over 97% with 10,000). This is the law of large numbers: as you keep tossing, the ratio of heads gets closer and closer to the true probability, 51%, so it ends up reliably above 50%. Likewise, 1,000 classifiers that are each right only 51% of the time (weak learners) could reach up to about 75% accuracy by majority vote, but only if their errors are independent. In practice they're trained on the same data, so they tend to make the same kinds of mistakes, many votes go to the same wrong class, and the gain shrinks. So an ensemble works best when its members are as diverse as possible: trained with very different algorithms, with different hyperparameters, or on different subsets of the data.

Figure: law_of_large_numbers.svg | Left: the ratio of heads of a 51% coin settles just above 50% as tosses accumulate. Right: the chance that a majority of independent 51%-accurate voters is right grows with the number of voters

Pages: 332-334 (Voting Classifiers)

### Choices
- Because each new member is trained on the errors of the previous one, so the ensemble's bias falls step by step; this depends on training the members in sequence.
+ Because with many votes the majority reliably lands on the side that each member only slightly favors, by the law of large numbers; this depends on the members' errors being independent.
- Because averaging many members increases the capacity of the model, by the law of large numbers; this depends on all members being trained on exactly the same data.
- Because the vote gives more weight to the most confident members, so the best member decides; this depends on the members making the same kinds of errors.

## 103. What do high bias and high variance mean for a predictor, and what happens to each when you average several predictors?
Type: foundation

Imagine training the same kind of predictor many times on different samples of data and looking at its predictions for one instance.
- High bias means the average prediction is far off target: the predictor is systematically wrong, typically because it is too simple (it underfits).
- High variance means the predictions are very scattered: the predictor is overly sensitive to the particular training sample (it overfits).

We want both low, but lowering one usually raises the other: the bias/variance trade-off.

Averaging predictors mainly attacks variance. If two independent predictors each have a standard deviation of 10,000 dollars (variance 100,000,000), their average has a variance of (10,000² + 10,000²) / 2² = 50,000,000: half. Scatter cancels out; a shared systematic error does not. The more independent the predictors, the more the scatter cancels.

Pages: 279, 336-337 (Learning Curves; Bagging and Pasting)

### Choices
- High bias means predictions are very scattered, high variance means they are far off target on average; averaging independent predictors mainly reduces the bias.
- High bias means the training set is too small, high variance means it is too noisy; averaging independent predictors removes both, whatever the model.
- High bias means the average prediction is far off target, high variance means predictions are very scattered; averaging predictors mainly reduces a bias that they all share.
+ High bias means the average prediction is far off target, high variance means predictions are very scattered; averaging independent predictors mainly reduces the variance.

## 104. What are bagging and pasting, and how does the ensemble make a prediction once trained?
Type: foundation

Both get a diverse set of predictors from a single training algorithm by training each predictor on a different random subset of the training set.
- Bagging (short for bootstrap aggregating): each subset is sampled with replacement, like drawing a card, noting it and putting it back. The same instance can appear several times in one predictor's subset. In statistics, resampling with replacement is called bootstrapping.
- Pasting: each subset is sampled without replacement, so an instance appears at most once per predictor.

In both, an instance can be used by several different predictors.

To predict, every predictor makes its prediction and the ensemble aggregates them: the statistical mode (the most frequent class, as in hard voting) for classification, the average for regression. Because the predictors are independent of each other, they can be trained in parallel, and can predict in parallel, on separate CPU cores or servers.

Figure: bagging_vs_pasting.svg | Bagging samples contain duplicates and leave some instances out; pasting samples don't repeat an instance within one sample

Pages: 335-337 (Bagging and Pasting)

### Choices
- Both train each predictor on the instances its predecessor got wrong, bagging by reweighting them and pasting by resampling them; the last predictor makes the prediction.
+ Both train each predictor on a random subset of the training set, bagging sampling with replacement and pasting without; predictions are aggregated by most frequent class or by average.
- Both train each predictor on a random subset of the training set, bagging sampling without replacement and pasting with; predictions are aggregated by a trained blender model.
- Both train each predictor on a random subset of the features while keeping all instances, bagging with replacement and pasting without; predictions are aggregated by weighted vote.

## 3. Why does bagging mostly reduce variance, and which kinds of base models benefit most from it?

Bagging trains many copies of one algorithm on random samples of the training set drawn with replacement (pasting samples without replacement), then aggregates their predictions: the most frequent class for classification, the average for regression. Each predictor is a bit more biased than one trained on the full set, since it sees less distinct data, but their errors are partly independent, so averaging cancels much of the scatter: the average of two independent predictions with equal variance has half that variance. In practice, the ensemble ends up with about the same bias as a single predictor trained on the full set, but a lower variance. So it helps most with low-bias, high-variance models such as deep decision trees (which overfit), and little with stable, high-bias ones like linear regression. Bagging's resampling adds diversity, making its predictors less correlated than pasting's; that's why it's usually preferred, especially for noisy data or overfitting-prone models.

Figure: tree_vs_bagging.svg | One unrestricted tree against a bagging ensemble of 500 trees on the moons dataset: about as few training errors, but a much less irregular boundary

Pages: 335-338 (Bagging and Pasting; Bagging and Pasting in Scikit-Learn)

### Choices
- Because each predictor focuses on the instances its predecessor underfit, so the systematic error shrinks; it helps most with weak, high-bias models such as decision stumps.
- Because each predictor sees less data and is therefore simpler, so the ensemble is more regularized; it helps most with high-bias models such as linear regression.
+ Because averaging predictors whose errors are partly independent cancels much of their scatter while leaving the bias about the same; it helps most with low-bias, high-variance models such as deep trees.
- Because averaging predictors whose errors are partly independent cancels their systematic error while leaving the scatter the same; it helps most with low-variance models such as linear regression.

## 5. Why does each predictor in a bagging ensemble see only about 63% of the distinct training instances?

By default each predictor draws m instances with replacement from a training set of size m. A given instance is missed by one draw with probability 1 − 1/m, so it's missed by all m draws with probability:

```math
(1 − 1/m)ᵐ → e⁻¹ ≈ 0.37 as m grows
```

So about 37% of the training instances are never sampled for a given predictor, and only about 63% of the distinct instances are actually used (some of them several times). The unused ones are that predictor's out-of-bag (OOB) instances, and they're a different 37% for each predictor. With enough predictors, each training instance is likely to be OOB for several of them, so those predictors can make a fair ensemble prediction for it. This is what lets the ensemble score itself on data its predictors haven't seen, without a separate validation set (in Scikit-Learn: oob_score=True, then read oob_score_).

Figure: oob_fraction.svg | The chance that a given instance is never drawn in m draws with replacement settles at 1/e ≈ 37% very quickly

Pages: 339-340 (Out-of-Bag Evaluation)

### Choices
- Because max_samples defaults to 0.63, so each predictor is given a random 63% of the training set, drawn without replacement, and the other 37% serves as its validation set.
- Because each predictor splits off a validation set for early stopping, as gradient boosting does when n_iter_no_change is set, and that set holds about 37% of the instances.
- Because drawing m instances with replacement repeats each instance about 1.63 times on average, so the predictor only has room for 63% of the distinct instances.
+ Because drawing m instances with replacement misses a given instance with probability (1 − 1/m)ᵐ, about 37%, so only about 63% of the distinct instances get sampled.

## 6. What are the random patches and random subspaces methods, and how do you get each with BaggingClassifier?

Both sample the input features, so each predictor is trained on a random subset of them. BaggingClassifier controls this with max_features and bootstrap_features, which work like max_samples and bootstrap (how many instances to draw, and whether with replacement) but for features instead of instances.
- Random patches: sample both the training instances and the features.
- Random subspaces: keep all training instances (bootstrap=False and max_samples=1.0) but sample features (bootstrap_features=True and/or max_features below 1.0).

Sampling features adds even more predictor diversity, trading a bit more bias for a lower variance. It's particularly useful for high-dimensional inputs such as images, where it can speed up training considerably.

Pages: 340-341 (Random Patches and Random Subspaces)

### Choices
- Random patches samples only the features and keeps all training instances; random subspaces samples both the instances and the features for each predictor.
+ Random patches samples both the training instances and the features for each predictor; random subspaces keeps all training instances and samples only the features.
- Random patches picks a random subset of features at every node of a tree; random subspaces picks random split thresholds as well, as extra-trees do.
- Random patches samples instances with replacement; random subspaces samples instances without replacement; neither samples features, which only random forests do.

## 7. How does a random forest differ from simply bagging decision trees, and what BaggingClassifier is equivalent to a RandomForestClassifier?

A random forest is an ensemble of decision trees generally trained with bagging (typically with samples as large as the training set), plus extra randomness when growing each tree: at every node, it searches for the best split among a random subset of the features instead of all n of them, √n features by default. The trees become more diverse, trading a higher bias for a lower variance, which generally yields a better model overall.

So a RandomForestClassifier is equivalent to a BaggingClassifier whose base estimator is a DecisionTreeClassifier with max_features="sqrt", given the same tree and ensemble settings (for example max_leaf_nodes=16 on the tree and n_estimators=500 on the ensemble). The dedicated class is more convenient and optimized for trees, and with a few exceptions it accepts both the decision tree hyperparameters (how trees are grown) and the bagging ones (the ensemble itself).

Pages: 341 (Random Forests)

### Choices
+ At each node a random forest searches for the best split among a random subset of features, √n by default; it equals bagging trees that have max_features="sqrt".
- At each node a random forest uses a random threshold for each feature instead of the best one; it equals bagging trees that have splitter="random".
- A random forest samples a random subset of features once per tree, not per node; it equals a BaggingClassifier with max_features set to √n and bootstrap=False.
- A random forest trains its trees in sequence, each on its predecessor's residual errors; it equals bagging trees with learning_rate=1.0.

## 8. How does a random forest measure feature importance, and how do you read it in Scikit-Learn?

For each feature, it looks at the tree nodes that split on that feature and measures how much they reduce impurity on average across all the trees. It is a weighted average in which each node counts in proportion to the number of training samples that reach it, so a split near the root, which affects many instances, counts more than one deep in a branch. After training, the scores are scaled to sum to 1 and exposed in the feature_importances_ attribute.

On the iris dataset, a 500-tree forest gives petal length 0.44 and petal width 0.42, against 0.11 for sepal length and 0.02 for sepal width. This makes random forests a quick way to find out which features actually matter, for example when you need to perform feature selection.

Figure: feature_importance_iris.svg | The book's iris example: the two petal measurements carry most of the importance

Pages: 342-344 (Feature Importance)

### Choices
- By shuffling each feature's values in turn and measuring how much the forest's accuracy drops; the scores are read from oob_score_ and can exceed 1.
- By counting how many trees use each feature at their root node; the counts are read from feature_importances_ and sum to the number of trees.
- By the absolute value of the weight each tree assigns to each feature, averaged over the trees; the scores are read from the coef_ attribute.
+ By how much the nodes that split on each feature reduce impurity on average over all trees, weighted by node size; the scores are in feature_importances_ and sum to 1.

## 105. What is boosting, and how does it differ from bagging?
Type: foundation

Boosting is any ensemble method that can combine several weak learners (predictors barely better than random guessing) into a strong learner. The general idea of most boosting methods: train predictors sequentially, each one trying to correct its predecessor. The two most popular are AdaBoost, where each new predictor pays more attention to the training instances its predecessor got wrong, and gradient boosting, where each new predictor is fit to its predecessor's residual errors.

Contrast with bagging:
- Bagging trains its predictors independently, on random samples, and aggregates them as equals. It mainly reduces variance, and it parallelizes well.
- Boosting trains its predictors one after another, each depending on the previous ones. It progressively reduces the error the ensemble still makes, so it can start from very simple (high-bias) predictors. Training cannot be parallelized, so it does not scale as well.

Pages: 344-347 (Boosting; AdaBoost)

### Choices
- Boosting trains predictors independently on random samples drawn with replacement and aggregates them as equals; unlike bagging, its training is easy to parallelize.
- Boosting trains a final model, the blender, to combine the predictions of independently trained predictors; unlike bagging, it does not use voting or averaging.
+ Boosting trains predictors sequentially, each trying to correct its predecessor, turning weak learners into a strong one; unlike bagging, its training cannot be parallelized.
- Boosting trains predictors sequentially, each on a smaller random subset of the features than the last; unlike bagging, it mainly reduces the variance.

## 9. Walk through the AdaBoost training loop and how the final ensemble makes predictions.

AdaBoost (adaptive boosting) trains predictors in sequence, each paying more attention to the training instances its predecessors got wrong.

1. Give every training instance the same weight, w⁽ⁱ⁾ = 1/m (m instances, so the weights sum to 1).
2. Train a predictor and compute its weighted error rate rⱼ: the sum of the weights of the instances it misclassifies.
3. Give the predictor a weight:

```math
αⱼ = η × log((1 − rⱼ) / rⱼ)
```

η is the learning rate (default 1). αⱼ is high if the predictor is accurate, near 0 if it's guessing randomly (rⱼ = 0.5), negative if it's worse than random.

4. Update the instance weights: multiply the weight of each misclassified instance by exp(αⱼ), leave the others, then divide all weights by their sum so they add up to 1 again.
5. Train the next predictor on the reweighted instances, and repeat until there are enough predictors or one is perfect.

To predict, each predictor votes for its class with weight αⱼ, and the class with the largest total wins:

```math
ŷ(x) = argmaxₖ ∑ αⱼ   (sum over the predictors j that predict class k)
```

Scikit-Learn's AdaBoostClassifier uses SAMME, a multiclass version of AdaBoost, with decision stumps (trees with max_depth=1: one split node, two leaves) as its default base estimator.

Figure: adaboost_loop.svg | Each round trains a predictor on the current instance weights, scores it, and boosts the weights of the instances it got wrong before the next round

Figure: adaboost_predictor_weight.svg | The predictor weight αⱼ as a function of the weighted error rate rⱼ; halving the learning rate η halves every weight

Pages: 345-349 (AdaBoost)

### Choices
- Each predictor is fit to the residual errors left by the previous ones; to predict, the predictions of all predictors, each scaled by the learning rate, are added up.
- Each predictor is trained on a bootstrap sample of the instances; misclassified instances are then removed, and to predict, all predictors vote with equal weight.
+ Each predictor is trained on weighted instances and gets a weight αⱼ from its weighted error rate; misclassified instances' weights are boosted, and predictors vote with weights αⱼ.
- Each predictor is trained on weighted instances and gets a weight αⱼ from its weighted error rate; correctly classified instances' weights are boosted, and the last predictor decides alone.

## 106. How does gradient boosting work? Walk through it with regression trees.
Type: foundation

Like AdaBoost, gradient boosting adds predictors to an ensemble one at a time, each correcting its predecessor. But instead of changing instance weights, it fits each new predictor to the residual errors of the ensemble so far. A residual is what is still unexplained: target minus current prediction. With decision trees as base predictors this is called gradient tree boosting, or gradient boosted regression trees (GBRT).

1. Fit tree h₁ to the targets y.
2. Compute the residuals y − h₁(x) and fit tree h₂ to them.
3. Compute the new residuals y − h₁(x) − h₂(x) and fit tree h₃ to them. And so on.

The ensemble predicts by adding up the predictions of all the trees:

```math
ŷ(x) = h₁(x) + h₂(x) + h₃(x)
```

Each tree after the first predicts a correction, not the target. Each tree is small (for example max_depth=2) and weak on its own; the sum gets gradually better as trees are added.

Figure: gradient_boosting_residuals.svg | Left column: each new tree is fit to what the previous trees left unexplained. Right column: the ensemble, the running sum of the trees, hugs the data more closely each round

Pages: 349-351 (Gradient Boosting)

### Choices
- Each new tree is trained on the same targets with larger weights on the instances the previous tree misclassified, and the trees vote with weights based on their accuracy.
+ Each new tree is fit to the residual errors left by the ensemble so far, and the ensemble's prediction is the sum of the predictions of all the trees.
- Each new tree is fit to the residual errors left by the ensemble so far, and the ensemble's prediction is the average of the predictions of all the trees.
- Each new tree is trained on a fresh bootstrap sample of the training set, and the ensemble's prediction is the sum of the predictions of all the trees.

## 107. What does the learning rate do in gradient boosting, and what is shrinkage?
Type: foundation

The learning_rate hyperparameter scales the contribution of each tree: with a learning rate of 0.05, only 5% of each tree's correction is added to the ensemble, so every step toward the targets is a small one.

Set it to a low value and you will need more trees to fit the training set, but the predictions will usually generalize better. This regularization technique is called shrinkage. The learning rate and the number of trees (n_estimators) therefore work as a pair:
- too few trees for the learning rate: the ensemble underfits;
- about the right number: a good fit;
- too many: the ensemble starts to overfit the training set.

So if a gradient boosting ensemble overfits, lower the learning rate or reduce the number of trees; if it underfits, add trees or raise the learning rate. The best learning rate can be found with cross-validation.

Figure: gbrt_trees_and_learning_rate.svg | Validation error against the number of trees for learning rates 1.0 and 0.05: the low rate needs many more trees but reaches a lower error, and overfits far more slowly

Pages: 351-352 (Gradient Boosting)

### Choices
+ It scales each tree's contribution; a low value needs more trees but usually generalizes better, a regularization technique called shrinkage.
- It scales each tree's contribution; a low value needs fewer trees and fits the training set faster, a speed-up technique called shrinkage.
- It sets the fraction of training instances used to train each tree; a low value trades a higher bias for a lower variance, which is called shrinkage.
- It sets how much the weights of misclassified instances are boosted after each tree; a low value makes later trees ignore the hard cases, which is called shrinkage.

## 108. What is early stopping?
Type: foundation

Early stopping is a way to regularize an iterative learning algorithm: stop training as soon as the error on a validation set reaches its minimum. As training proceeds, the error on the training set keeps going down, and at first the validation error goes down with it. After a while the validation error stops decreasing and starts to go back up: the model has begun to overfit the training data. Stopping at the minimum keeps the model at the point where it generalizes best.

It needs a validation set, held out from training, to measure that error. In gradient boosting, each iteration adds one tree, so early stopping chooses the number of trees: stop adding trees once more of them no longer helps on the validation set. In practice you allow some patience, tolerating a few iterations without progress before stopping, because the validation error is bumpy.

Figure: gbrt_trees_and_learning_rate.svg | Training error (dotted) keeps falling as trees are added, while validation error (solid) reaches a minimum, marked by a circle: that is where to stop

Pages: 290, 352 (Early Stopping; Gradient Boosting)

### Choices
- Stopping training as soon as the error on the training set reaches zero, since any further iteration can no longer change the model.
- Stopping training after a fixed, small number of iterations chosen in advance, so that the model stays too simple to overfit the training set.
- Lowering the learning rate each time the validation error stops improving, so that training can continue with smaller and smaller steps.
+ Stopping training when the error on a validation set stops improving, since beyond that point the model starts to overfit the training set.

## 11. How does GradientBoostingRegressor's built-in early stopping work, and what does its subsample hyperparameter do?

Set the n_iter_no_change hyperparameter to an integer, say 10, together with a fairly small learning rate (0.05) and a generous n_estimators (500). The fit() method then splits off a validation set (validation_fraction, 10% of the training set by default), evaluates the ensemble each time it adds a tree, and stops adding trees once the last n_iter_no_change trees haven't improved the validation score by more than tol (default 0.0001). This is early stopping with patience: it tolerates a few rounds without progress. The number of trees it actually kept is stored in n_estimators_, often far fewer than n_estimators (53 instead of 500 in the book's example). Too small an n_iter_no_change may stop training too early and underfit; too large a value lets it overfit.

Separately, subsample=0.25 trains each tree on a random 25% of the training instances. This is stochastic gradient boosting: it trades a higher bias for a lower variance and speeds up training considerably.

Pages: 352-353 (Gradient Boosting)

### Choices
- n_iter_no_change stops training once the training error has not improved for that many trees; subsample sets the fraction of features each tree may use for its splits.
+ n_iter_no_change stops adding trees once that many trees in a row fail to improve the score on a held-out validation set; subsample trains each tree on a random fraction of the instances.
- n_iter_no_change sets the exact number of trees to train before stopping; subsample sets the fraction of instances held out as the validation set, 10% by default.
- n_iter_no_change removes that many of the worst trees after training ends; subsample bins each feature into that fraction of its distinct values to speed up training.

## 12. What makes histogram-based gradient boosting so much faster than regular gradient boosting, and how does its Scikit-Learn API differ?

Histogram-based gradient boosting (HGB) bins each input feature, replacing its values with integers, using at most max_bins bins (default 255, which is also the maximum). With far fewer thresholds to evaluate, compact integer data structures, and no need to sort the features for each tree, the training complexity drops:

```math
O(n × m × log(m))  →  O(b × m)
```

n is the number of features, m the number of training instances and b the number of bins. HGB is often hundreds of times faster on large datasets. The precision lost to binning acts as a regularizer, which may reduce overfitting or cause underfitting, and can make HGB a bit less accurate than regular gradient boosting. Compared with GradientBoostingRegressor and GradientBoostingClassifier, the HistGradientBoosting classes:
- turn early stopping on automatically above 10,000 instances (set early_stopping to force it on or off);
- don't support subsampling;
- call n_estimators max_iter;
- only expose the max_leaf_nodes, min_samples_leaf, max_depth and max_features tree hyperparameters;
- handle missing values and categorical features natively; categories must be integers below max_bins (e.g., from an OrdinalEncoder), flagged with categorical_features.

Pages: 353-354 (Histogram-Based Gradient Boosting)

### Choices
- It trains each tree on a random fraction of the instances, which cuts the work per tree; its classes support subsampling but not early stopping or missing values.
- It uses random split thresholds instead of searching for the best ones, as extra-trees do; its classes default to bootstrap=False but are otherwise identical.
- It trains all its trees in parallel on separate CPU cores, since binned trees are independent; its classes need one-hot encoded categories and imputed missing values.
+ It bins each feature into at most 255 integer values, leaving far fewer thresholds to evaluate; its classes handle missing values and categorical features natively and use max_iter.

## 109. What is a stacking ensemble, and what is its blender?
Type: foundation

Stacking (short for stacked generalization) replaces the trivial aggregation function of a voting ensemble (most frequent class, or average) with a trained model. The base predictors each make a prediction for the instance; then a final predictor, called the blender or meta learner, takes those predictions as its input features and outputs the final prediction. For example, three regressors predict 3.1, 2.7 and 2.9, and the blender turns these three numbers into 3.0.

The blender can learn things a fixed vote cannot: which predictors to trust more, and in which situations. Whatever the number of original features, the blender's input has one feature per base predictor.

It is even possible to train several blenders (a whole layer of them) and put another blender on top, which may squeeze out a little more performance at the cost of training time and complexity.

Figure: stacking.svg | Left: predictions flow from the base predictors through the blender. Right: how the blender's training set is built from out-of-sample predictions

Pages: 355-357 (Stacking)

### Choices
- An ensemble whose predictors are trained in sequence, each on its predecessor's residual errors; the blender is the first predictor, which the others correct.
- An ensemble that averages the estimated class probabilities of its predictors; the blender is the function that computes this average and picks the top class.
+ An ensemble in which a trained model, the blender or meta learner, takes the base predictors' predictions as input features and makes the final prediction.
- An ensemble in which a trained model, the blender or meta learner, selects the single best base predictor for each instance and returns that predictor's output.

## 110. What is k-fold cross-validation, and what are out-of-sample predictions?
Type: foundation

k-fold cross-validation: split the training set into k nonoverlapping subsets called folds. Train the model k times, each time on k − 1 folds, keeping a different fold aside. Each model is then used only on the fold it did not see.

Two things can come out of it:
- k evaluation scores, one per held-out fold (what the cross_val_score() function returns), a more reliable estimate of performance than a single split.
- One prediction per training instance, each made by a model that never saw that instance during training (what cross_val_predict() returns). These are called out-of-sample, or clean, predictions.

Out-of-sample predictions show how a model behaves on new data. Predictions on instances the model was trained on (in-sample) are misleadingly good, especially for a model that overfits. Note that cross_val_predict() returns only predictions: the k models it trained along the way are not kept.

Pages: 173-174, 201 (Better Evaluation Using Cross-Validation; Confusion Matrices)

### Choices
- Sampling k random subsets of the training set with replacement and training one model on each; out-of-sample predictions are those made for the instances a subset left out.
- Splitting the data once into a training set and a validation set that holds a fraction 1/k of it; out-of-sample predictions are those made on the test set.
+ Splitting the training set into k folds and training k times, each time holding out a different fold; out-of-sample predictions are those made for instances the model did not train on.
- Splitting the training set into k folds and training k times, each time on a single fold; out-of-sample predictions are those made for the fold the model was trained on.

## 13. How is the blender in a stacking ensemble trained, and how does Scikit-Learn's StackingClassifier automate it?

The blender (the model that combines the base predictors' outputs) must learn from predictions like those the base predictors will make on new data. So its training set, the blending training set, is built from out-of-sample predictions: run cross_val_predict() on each base predictor, so every training instance gets predictions from models that didn't see it. Each instance gets one input feature per base predictor, and its target is copied from the original training set. If the blender were trained on in-sample predictions instead, it would learn to trust whichever base predictor overfits the most. After training the blender, retrain the base predictors one last time on the full training set, since cross_val_predict() doesn't keep its fitted models.

StackingClassifier does all of this: give it the list of base estimators, a final_estimator (the blender) and cv, the number of cross-validation folds. It feeds the blender each base estimator's predict_proba() output if available, else decision_function(), else predict(). Without a final_estimator, it uses LogisticRegression (StackingRegressor uses RidgeCV). On the book's moons example, stacking reaches 92.8% test accuracy, a bit better than soft voting's 92%.

Figure: stacking.svg | Right panel: cross_val_predict() gives out-of-sample predictions, which become the blender's input features, with the original targets

Pages: 355-357 (Stacking)

### Choices
- On the base predictors' predictions for the very instances they were trained on, with the original targets; StackingClassifier does this in a single pass with no cross-validation.
- On the residual errors of the base predictors, so that it learns to correct them; StackingClassifier trains it in sequence after each base estimator.
+ On out-of-sample predictions of the base predictors, obtained with cross-validation, with the original targets; StackingClassifier does this, then retrains the base estimators on the full set.
- On the out-of-bag instances of each base predictor, with weights given by each predictor's accuracy; StackingClassifier does this when oob_score=True.

## 112. For one instance, classifier A predicts class 0 with probability 0.95, while B and C each predict class 1 with probability 0.55. What do hard and soft voting each output, why do they differ, and which would you trust?
Type: scenario

Hard voting counts votes: A says 0, B and C say 1, so class 1 wins 2 to 1. It ignores how sure each classifier is.

Soft voting averages the estimated probabilities per class, then picks the highest average:
- class 0: (0.95 + 0.45 + 0.45) / 3 ≈ 0.62
- class 1: (0.05 + 0.55 + 0.55) / 3 ≈ 0.38

So soft voting predicts class 0. One very confident vote outweighs two near coin-flips: soft voting gives more weight to highly confident votes, which is why it often performs better than hard voting.

Which to trust: soft voting, provided the probabilities mean what they say. It works best when the estimated probabilities are well calibrated; if A is simply overconfident, its 0.95 will wrongly dominate. In that case calibrate the classifiers first (Scikit-Learn has CalibratedClassifierCV), or fall back to hard voting. Soft voting also requires every classifier to estimate probabilities (for SVC, set probability=True).

Figure: hard_vs_soft_voting.svg | The three classifiers' probabilities and their average

Pages: 331, 335 (Voting Classifiers)

### Choices
- Hard voting outputs class 0 and soft voting class 1, since hard voting follows the most confident classifier; trust hard voting, as it uses more information.
- Both output class 1, since two of the three classifiers prefer it; they can only differ when the classifiers are unable to estimate class probabilities.
+ Hard voting outputs class 1 (2 votes to 1) and soft voting class 0 (average 0.62 against 0.38); trust soft voting if the probabilities are well calibrated.
- Hard voting outputs class 1 (2 votes to 1) and soft voting class 0 (average 0.62 against 0.38); trust hard voting, since averaging probabilities overfits.

## 113. You bag 500 linear regression models, each on a bootstrap sample, hoping to beat a single linear regression that underfits. The ensemble's validation error is practically identical. Why, and what would you do instead?
Type: scenario

Bagging mainly reduces variance. Each predictor is trained on a different random sample, and averaging cancels the scatter between them; the ensemble ends up with a similar bias to a single predictor trained on the whole set, but a lower variance.

A linear regression that underfits is a high-bias, low-variance model. Train it on 500 different bootstrap samples and you get 500 nearly identical lines: there is almost no scatter to average away, and the systematic error (the model is too simple for the data) is shared by all of them, so it survives the averaging untouched.

What to do instead:
- Use a base model with low bias and high variance, such as an unrestricted decision tree: that is where bagging pays off, and a random forest is exactly that.
- Or attack the bias: use a more powerful model, or boosting, which trains predictors in sequence, each correcting what its predecessors still get wrong.

Pages: 336-338, 344 (Bagging and Pasting; Bagging and Pasting in Scikit-Learn; Boosting)

### Choices
- 500 predictors are too few for the law of large numbers to apply; increase n_estimators to several thousand and the validation error will fall.
- Sampling with replacement leaves out 37% of the instances, which makes each model worse; switch to pasting so that each model sees every instance.
- Bagging mainly reduces bias, and linear models have no bias to remove; add ℓ₂ regularization to each model so that the ensemble has something to average.
+ Bagging mainly reduces variance, and an underfitting linear model has high bias and little variance; bag high-variance models such as deep trees, or use boosting.

## 114. Your random forest scores 100% on a noisy, high-dimensional training set but 84% on the validation set. A colleague suggests growing more trees. What do you do?
Type: scenario

A 16-point gap between training and validation accuracy means the forest is overfitting: its trees are unrestricted, so each one fits the noise in its sample, and the averaging has not cancelled all of it. Adding more trees averages the same kind of overgrown tree a few more times; it does not make any individual tree simpler.

Better options, from the chapter:
1. Regularize the trees. A RandomForestClassifier accepts the decision tree hyperparameters, so limit how trees grow, for example max_leaf_nodes=16, or a larger min_samples_leaf.
2. Add randomness to trade bias for variance. Try extra-trees (ExtraTreesClassifier): on top of the random feature subset at each node, they use random thresholds instead of searching for the best ones. That trades more bias for a lower variance and may beat a random forest that overfits, especially on noisy or high-dimensional data. They also train much faster.
3. Check feature_importances_: features with negligible importance are candidates for removal.

Compare the candidates on validation data (or with the out-of-bag score).

Pages: 341-344 (Random Forests; Extra-Trees; Feature Importance)

### Choices
+ The forest is overfitting; rather than more trees, regularize the trees (for example max_leaf_nodes) or try extra-trees, which trade more bias for a lower variance.
- The forest is underfitting; grow more and deeper trees and consider all features at every node, so that each tree can fit the training set better.
- The forest is overfitting; switch from extra randomness to searching all features and the best thresholds at every node, which lowers the variance of each tree.
- The forest is overfitting because bagging samples with replacement; set bootstrap=False so every tree sees the full training set, which lowers the variance.

## 115. A GradientBoostingRegressor with learning_rate=1.0 and 500 trees has a training error near zero, but its validation error bottomed out around tree 10 and has risen since. What is happening, and what do you change?
Type: scenario

It is overfitting. Each tree is fit to the residuals of the ensemble so far and its full correction is added (learning rate 1.0). After the first few trees the real structure is captured, and what remains in the residuals is mostly noise; the next 490 trees faithfully fit that noise. Training error goes to zero, validation error climbs.

Two changes, usually together:
1. Lower the learning rate, for example to 0.05. Each tree then contributes only 5% of its correction (shrinkage). More trees are needed, but the ensemble usually generalizes better.
2. Stop at the right number of trees with early stopping: set n_iter_no_change=10. Training then holds out a validation set (10% by default) and stops adding trees once 10 in a row bring no real improvement. Leave n_estimators high as an upper limit; the number actually used is in n_estimators_.

Cautions: too small an n_iter_no_change stops too early and underfits. Optionally, subsample below 1.0 trains each tree on a random fraction of the instances, trading a higher bias for a lower variance.

Figure: gbrt_trees_and_learning_rate.svg | The same situation on a toy dataset: with learning rate 1.0 the validation error turns back up after a few trees

Pages: 351-353 (Gradient Boosting)

### Choices
- It is underfitting, since the validation error is rising; raise the learning rate further and add more trees until the validation error follows the training error down.
+ It is overfitting, the later trees fitting noise in the residuals; lower the learning rate and use early stopping (n_iter_no_change) to keep only the trees that help.
- It is overfitting, the later trees fitting noise in the residuals; raise the learning rate so that fewer trees are trained and set n_iter_no_change to 500.
- It is overfitting because boosting cannot be parallelized; switch to max_bins=255 so that features are binned, which removes the need for a validation set.

## 116. Training an AdaBoost ensemble of 2,000 stumps on a large dataset takes hours. A colleague wants to spread the training over 16 servers. What's wrong with that, and what are the alternatives?
Type: scenario

It will not help. Boosting is sequential by construction: predictor j can only be trained after predictor j − 1 has been trained and evaluated, because its instance weights depend on which instances predictor j − 1 got wrong. There is nothing for the other 15 servers to do in the meantime. This is the main drawback of boosting: it does not scale as well as bagging or pasting.

Alternatives:
- If the goal is parallel training, use an ensemble whose predictors are independent: bagging, pasting, a random forest or extra-trees. Their predictors can be trained (and can predict) in parallel on different CPU cores or servers. Extra-trees are faster still, since they skip the search for the best thresholds.
- If you want to stay with boosting on a large dataset, use histogram-based gradient boosting (HGB). It bins the features into at most 255 integer values, which brings the training complexity from O(n × m × log(m)) down to O(b × m), b being the number of bins: often hundreds of times faster. It can be a bit less accurate because of the binning, so compare.

Pages: 337, 347, 353-354 (Bagging and Pasting; AdaBoost; Histogram-Based Gradient Boosting)

### Choices
- Nothing is wrong: each stump is trained on its own bootstrap sample, so the 2,000 stumps can be shared among the servers; no alternative is needed.
- Boosting trains its predictors in parallel already, so servers add nothing; the alternative is stacking, whose layers can all be trained at the same time.
- Boosting needs the whole dataset in the memory of one machine; the alternative is pasting, which is sequential too but samples without replacement.
+ Boosting is sequential, each predictor depending on the previous one; alternatives are independent-predictor ensembles such as random forests, or histogram-based gradient boosting.

## 117. A colleague builds a stacking ensemble by hand: they fit three base models on the training set, predict that same training set with them, and train the blender on those predictions. The blender puts almost all its trust in the random forest, and test accuracy is worse than plain voting. What went wrong?
Type: scenario

The blender was trained on in-sample predictions, which do not look like the predictions the base models will make on new data. A random forest fits its own training set almost perfectly, so on the training set its predictions match the targets nearly every time. The blender learns the obvious rule: copy the random forest, ignore the others. On new data the forest is nowhere near that accurate, the rule fails, and the ensemble is no better than the forest alone; the other models' information is wasted.

The fix is to build the blending training set from out-of-sample predictions:
1. Run cross_val_predict() on each base model, so that every training instance is predicted by a model that did not see it during training.
2. Train the blender on those predictions (one input feature per base model), with the original targets.
3. Retrain the base models on the full training set, since cross_val_predict() does not keep its fitted models.

StackingClassifier does all three steps; its cv hyperparameter sets the number of folds.

Figure: stacking.svg | Right panel: the blender's inputs must come from cross_val_predict(), not from predicting the training set directly

Pages: 355-357 (Stacking)

### Choices
- The blender should have been a hard voting function, not a trained model; a trained blender always overfits, so stacking cannot beat voting on a test set.
+ The blender saw in-sample predictions, on which the overfit forest looks nearly perfect; build its training set from out-of-sample predictions with cross_val_predict(), then retrain the base models.
- The base models were too diverse, so their predictions conflicted; use three random forests with different seeds so that the blender receives consistent inputs.
- The blender saw too few input features, one per base model; give it the original features as well, and train the base models on the test set too.
