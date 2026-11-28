# Chapter 6 — Ensemble Learning and Random Forests

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problems 7, 8 and 9 are the book's two coding
exercises for this chapter: exercise 8 (a voting ensemble on MNIST) and
exercise 9 (stacking), the latter split into two parts so each runs on its
own. Their solutions are the author's, from the end of
handson-mlp-main/06_ensemble_learning_and_random_forests.ipynb, condensed
into scripts and scaled down so they run in a minute or two on a CPU: the
classifiers train on 10,000 MNIST images, not 50,000, with 5,000 for
validation, and the StackingClassifier uses 3 folds, not 5. Problems 1, 3
and 6 used to be flashcards (additional exercises 2, 4 and 10) and keep
those cards' explanations in their solutions. Problems 2, 4 and 5 are ours,
written by Claude from the chapter's text to implement voting, bagging and
AdaBoost at a low level; their solutions are ours too. No book exercise was
left out.

## 1. Build a voting classifier and switch it to soft voting
Source: flashcard a2
Solution: ours

On the moons dataset below, build a VotingClassifier from three different models: a LogisticRegression, a RandomForestClassifier and an SVC, each with random_state=42, named "lr", "rf" and "svc". Fit it on the training set. Print the test accuracy of each fitted member, then the test accuracy of the ensemble (hard voting, the default). Also print the three members' individual predictions and the ensemble's prediction for the first test instance.

Then switch the ensemble to soft voting, which requires every member to estimate class probabilities, fit it again, and print the new test accuracy.

### Starter
```python
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
```

### Hints
1. Create the VotingClassifier with its estimators argument set to a list of (name, estimator) pairs: ("lr", a LogisticRegression), ("rf", a RandomForestClassifier), ("svc", an SVC), each created with random_state=42.
2. Fit it on the training set. This clones each estimator and trains the clones; the originals stay unfitted.
3. The fitted clones live in the named_estimators_ dictionary (with a trailing underscore). Loop over its items and print each name with that classifier's score on the test set.
4. Print the ensemble's own score on the test set.
5. For the first test instance (a slice of length 1, to keep it 2D), print the prediction of each classifier in estimators_ and then the ensemble's prediction: it is the majority of the three.
6. To switch to soft voting, set the ensemble's voting attribute to "soft".
7. The SVC doesn't estimate probabilities by default: reach the original, unfitted SVC through named_estimators (no underscore) and set its probability attribute to True.
8. Fit the ensemble again so the members are retrained with the new settings, and print the new test score.

### Solution
Pass a list of (name, estimator) pairs and use the ensemble like any classifier; fit() clones each estimator and trains the clones.

estimators (a list) and named_estimators (a dict) hold the original, unfitted models; estimators_ and named_estimators_ hold the fitted clones. predict() uses hard voting by default: each member votes for a class and the majority wins. To switch to soft voting, set voting="soft", make sure every member has a predict_proba() method (e.g., set probability=True on the SVC, which makes it run an internal cross-validation to calibrate probabilities), and call fit() again. Soft voting averages the class probabilities, so it gives more weight to highly confident votes and often does better. Scikit-Learn 1.9 prints a FutureWarning here: SVC's probability parameter is deprecated, and wrapping the SVC in CalibratedClassifierCV(SVC(), ensemble=False) is the announced replacement. The code below keeps the book's version, which still works.

```python
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

voting_clf = VotingClassifier(
    estimators=[
        ("lr", LogisticRegression(random_state=42)),
        ("rf", RandomForestClassifier(random_state=42)),
        ("svc", SVC(random_state=42)),
    ]
)
voting_clf.fit(X_train, y_train)

for name, clf in voting_clf.named_estimators_.items():
    print(name, "=", clf.score(X_test, y_test))
print("hard voting =", voting_clf.score(X_test, y_test))

print("members' predictions:",
      [clf.predict(X_test[:1]) for clf in voting_clf.estimators_])
print("ensemble's prediction:", voting_clf.predict(X_test[:1]))

voting_clf.voting = "soft"
voting_clf.named_estimators["svc"].probability = True
voting_clf.fit(X_train, y_train)
print("soft voting =", voting_clf.score(X_test, y_test))
```

Expected output: lr = 0.864, rf = 0.896, svc = 0.896, hard voting = 0.912. For the first test instance the members predict 1, 1 and 0, and the ensemble predicts 1. Soft voting = 0.92.

## 2. Hard and soft voting by hand
Source: ours
Solution: ours

Implement what a voting classifier does at prediction time. The starter trains three classifiers on the moons dataset. Using only their predict() and predict_proba() methods and NumPy:

- Hard voting: for each test instance, predict the class that gets the most votes among the three classifiers.
- Soft voting: for each test instance, average the three classifiers' class probabilities and predict the class with the highest average.

Print the test accuracy of each classifier, of your hard vote and of your soft vote, and the number of test instances on which hard and soft voting disagree.

### Starter
```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

classifiers = [LogisticRegression(random_state=42),
               RandomForestClassifier(random_state=42),
               SVC(probability=True, random_state=42)]
for clf in classifiers:
    clf.fit(X_train, y_train)
    print(type(clf).__name__, clf.score(X_test, y_test))
```

### Hints
1. Collect the predictions of every classifier on the test set into one 2D array with one row per classifier and one column per test instance (np.array of a list comprehension).
2. For hard voting you need, for each column, the most frequent value. Count the votes per class: for each class k (0 and 1 here), count how many classifiers predicted k in each column, by comparing the array with k and summing along axis 0.
3. Stack those per-class counts as columns (np.stack with axis=1 or np.c_) to get an array with one row per instance and one column per class, then take the argmax along axis 1: the class with the most votes.
4. The accuracy is the mean of (hard predictions == y_test).
5. For soft voting, collect predict_proba of every classifier on the test set into a 3D array: classifiers × instances × classes.
6. Average it over the classifiers (axis 0), leaving instances × classes, and take the argmax along axis 1.
7. Compute its accuracy the same way.
8. Count the disagreements: the sum of (hard predictions != soft predictions).

### Solution
A hard vote only looks at each classifier's final answer; a soft vote averages their probability estimates, so one very confident classifier can outvote two hesitant ones. That is the whole difference, and it is why soft voting needs predict_proba() on every member. The starter's SVC(probability=True) triggers a deprecation FutureWarning in Scikit-Learn 1.9 (see problem 1); it is harmless. With three voters and two classes there can be no ties in the hard vote; in general, argmax breaks ties in favor of the lowest class index, which is also what Scikit-Learn's VotingClassifier does.

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

classifiers = [LogisticRegression(random_state=42),
               RandomForestClassifier(random_state=42),
               SVC(probability=True, random_state=42)]
for clf in classifiers:
    clf.fit(X_train, y_train)
    print(type(clf).__name__, clf.score(X_test, y_test))

# hard voting: most frequent predicted class
Y_pred = np.array([clf.predict(X_test) for clf in classifiers])   # (3, n)
votes = np.stack([(Y_pred == k).sum(axis=0) for k in (0, 1)], axis=1)  # (n, 2)
y_hard = votes.argmax(axis=1)
print("hard voting:", (y_hard == y_test).mean())

# soft voting: highest average class probability
Y_proba = np.array([clf.predict_proba(X_test) for clf in classifiers])  # (3, n, 2)
y_soft = Y_proba.mean(axis=0).argmax(axis=1)
print("soft voting:", (y_soft == y_test).mean())

print("instances where they disagree:", (y_hard != y_soft).sum())
```

Expected output: LogisticRegression 0.864, RandomForestClassifier 0.896, SVC 0.896, hard voting 0.912, soft voting 0.92 (the same accuracies as the VotingClassifier of problem 1), and 3 instances where the two votes disagree.

## 3. Bagging ensemble of decision trees with out-of-bag evaluation
Source: flashcard a4
Solution: ours

On the moons dataset below, train a bagging ensemble of 500 decision trees with Scikit-Learn, each tree trained on 100 instances sampled from the training set with replacement, using all CPU cores, with random_state=42. Ask for out-of-bag evaluation.

Print the out-of-bag score, the ensemble's accuracy on the test set, the out-of-bag class probabilities of the first three training instances, and for comparison the test accuracy of a single DecisionTreeClassifier(random_state=42) trained on the whole training set.

### Starter
```python
from sklearn.datasets import make_moons
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
```

### Hints
1. Create a BaggingClassifier whose first argument is the base estimator, a DecisionTreeClassifier().
2. Set n_estimators=500 for the number of trees and max_samples=100 for the number of instances drawn for each tree. Sampling with replacement (bootstrap=True) is the default, so nothing to set for that.
3. Add oob_score=True to request out-of-bag evaluation, n_jobs=-1 to use all cores, and random_state=42.
4. Fit it on the training set.
5. Print oob_score_: the accuracy measured on each training instance using only the trees that did not see it.
6. Print the score on the test set; it should be close to the out-of-bag score.
7. Print the first three rows of oob_decision_function_, the out-of-bag class probabilities for each training instance.
8. Fit a single DecisionTreeClassifier(random_state=42) on the training set and print its test score.

### Solution
The key hyperparameters:

- n_estimators: the number of predictors.
- max_samples: how many instances are drawn for each predictor, as a count or as a fraction of the training set (by default, as many as the training set has).
- bootstrap: True (the default) samples with replacement, which is bagging; False gives pasting.
- n_jobs: the number of CPU cores used for training and predictions; -1 means all of them.
- oob_score=True: evaluates the ensemble on out-of-bag instances after training; the score lands in oob_score_, and each training instance's OOB class probabilities in oob_decision_function_.

If the base estimator has a predict_proba() method, as decision trees do, the ensemble automatically uses soft voting. BaggingRegressor is the regression counterpart. The ensemble generalizes clearly better than the single tree: about the same bias, but a much lower variance.

```python
from sklearn.datasets import make_moons
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

bag_clf = BaggingClassifier(DecisionTreeClassifier(), n_estimators=500,
                            max_samples=100, oob_score=True, n_jobs=-1,
                            random_state=42)
bag_clf.fit(X_train, y_train)

print("OOB score:", bag_clf.oob_score_)
print("test accuracy:", bag_clf.score(X_test, y_test))
print(bag_clf.oob_decision_function_[:3])

tree_clf = DecisionTreeClassifier(random_state=42)
tree_clf.fit(X_train, y_train)
print("single tree:", tree_clf.score(X_test, y_test))
```

Expected output: OOB score about 0.925, test accuracy 0.904, out-of-bag probabilities for the first three training instances of about [0.356 0.644], [0.435 0.565] and [1. 0.], and 0.856 for the single tree.

## 4. Bagging from scratch, with out-of-bag evaluation
Source: ours
Solution: ours

Implement bagging yourself, using Scikit-Learn only for the individual decision trees. On the moons dataset below, train 500 trees, each on 100 training instances drawn at random with replacement (use the NumPy generator rng = np.random.default_rng(42) for the sampling, and DecisionTreeClassifier(random_state=i) for tree number i).

- Predict the test set by soft voting: average the trees' class probabilities and take the most probable class. Print the test accuracy.
- Do the out-of-bag evaluation: for every training instance, average the class probabilities from only those trees whose sample did not contain it, predict from that average, and print the resulting accuracy on the training set.
- Print the average fraction of training instances that are out-of-bag for a tree.

### Starter
```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

n_estimators, max_samples = 500, 100
rng = np.random.default_rng(42)
```

### Hints
1. Let m be the number of training instances. Prepare an empty list for the trees, an m × 2 array of zeros to accumulate out-of-bag probabilities, and an empty list for the out-of-bag fractions.
2. Loop over the estimators. Draw max_samples indices between 0 and m − 1 with the generator's integers method; drawing independently like this is sampling with replacement, so some indices repeat.
3. Train a DecisionTreeClassifier(random_state=i) on the rows of X_train and y_train selected by those indices, and append it to the list.
4. Build the out-of-bag mask for this tree: a boolean array of m True values, set to False at the sampled indices. What remains True is the instances this tree never saw.
5. Add this tree's predict_proba for the out-of-bag training instances to the corresponding rows of the accumulator, and append the mask's mean (the out-of-bag fraction) to its list.
6. After the loop, compute every tree's predict_proba on the test set, average over the trees (axis 0), and take the argmax along axis 1 for the predicted classes. Print the mean of (predictions == y_test).
7. For the out-of-bag evaluation there is no need to divide the accumulated probabilities by the number of trees that contributed: the argmax of a sum is the same as the argmax of the average. Take the argmax of the accumulator along axis 1 and compare with y_train.
8. Print the mean of the out-of-bag fractions.

### Solution
Bagging is just this loop: bootstrap a sample, train a predictor on it, repeat, then aggregate. Because each tree only sees its own sample, the instances it missed work as a free validation set for it, and with enough trees every training instance is out-of-bag for many of them, which gives an evaluation of the ensemble without a separate validation set.

With the default setting (samples as large as the training set), about 37% of the instances are out-of-bag for each tree; here each tree draws only 100 instances out of 375, so the out-of-bag fraction is much higher, about (1 − 1/375)¹⁰⁰ ≈ 77%. The accuracies will be close to, but not identical to, BaggingClassifier's, since the random draws differ.

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

n_estimators, max_samples = 500, 100
rng = np.random.default_rng(42)

m = len(X_train)
trees = []
oob_proba = np.zeros((m, 2))               # summed OOB class probabilities
oob_fractions = []
for i in range(n_estimators):
    indices = rng.integers(0, m, size=max_samples)   # with replacement
    tree = DecisionTreeClassifier(random_state=i)
    tree.fit(X_train[indices], y_train[indices])
    trees.append(tree)
    oob = np.ones(m, dtype=bool)
    oob[indices] = False                   # instances this tree never saw
    oob_proba[oob] += tree.predict_proba(X_train[oob])
    oob_fractions.append(oob.mean())

test_proba = np.mean([tree.predict_proba(X_test) for tree in trees], axis=0)
y_pred = test_proba.argmax(axis=1)
print("test accuracy:", (y_pred == y_test).mean())

oob_pred = oob_proba.argmax(axis=1)
print("OOB accuracy:", (oob_pred == y_train).mean())
print("mean OOB fraction:", round(np.mean(oob_fractions), 3))
```

Expected output: test accuracy 0.912, OOB accuracy about 0.923, mean OOB fraction 0.765.

## 5. AdaBoost from scratch
Source: ours
Solution: ours

Implement the AdaBoost training loop from the chapter, using Scikit-Learn only for the base predictors: decision stumps, DecisionTreeClassifier(max_depth=1, random_state=42), trained with instance weights through fit()'s sample_weight argument. Use the moons dataset below, 30 stumps and a learning rate η of 0.5.

For each predictor j: compute its weighted error rate rⱼ (the total weight of the training instances it misclassifies, the weights summing to 1), its predictor weight αⱼ = η·log((1 − rⱼ)/rⱼ), then multiply the weights of the misclassified instances by exp(αⱼ) and normalize all the weights. To predict, each stump votes for its predicted class with weight αⱼ and the class with the largest total wins.

Print r and α for the first three stumps, your ensemble's test accuracy, and the test accuracy of Scikit-Learn's AdaBoostClassifier with the same base estimator, 30 estimators, learning rate 0.5 and random_state=42.

### Starter
```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

n_estimators, learning_rate = 30, 0.5
```

### Hints
1. Let m be the number of training instances and initialize the instance weights to 1/m each. Prepare empty lists for the stumps and for their α weights.
2. Loop over the estimators. Create a stump, DecisionTreeClassifier(max_depth=1, random_state=42), and fit it on the training set passing the current weights as sample_weight, so that heavily weighted instances count more in its split.
3. Predict the training set with the stump and build a boolean mask of the misclassified instances.
4. The weighted error rate r is the sum of the weights of the misclassified instances (the weights sum to 1, so no division is needed).
5. Compute α as the learning rate times the log of (1 − r) / r: large for an accurate stump, near 0 for one that guesses randomly.
6. Boost the misclassified instances: multiply their weights by exp(α). Then divide all the weights by their sum so they add up to 1 again.
7. Append the stump and its α to the lists; for the first three rounds, print r and α.
8. Write the prediction function: create a zero array with one row per instance and one column per class to accumulate votes. For each stump and its α, get the stump's predictions and add α to the entry (row i, predicted class of i) for every instance, which fancy indexing with np.arange(len(X)) and the predictions does in one line. Return the argmax along axis 1.
9. Print the mean of (your predictions on the test set == y_test).
10. Create AdaBoostClassifier with a DecisionTreeClassifier(max_depth=1) as base estimator, n_estimators=30, learning_rate=0.5 and random_state=42, fit it and print its test score.

### Solution
AdaBoost trains its predictors one after the other, each paying more attention to the training instances its predecessors got wrong. The instance weights carry that attention: every misclassified instance has its weight multiplied by exp(αⱼ), and the next stump is trained on the reweighted set. The predictor weight αⱼ also serves at prediction time, as the size of that stump's vote.

The first stump has an error rate around 20%, but after reweighting, each following stump faces a harder weighted problem, so its weighted error is closer to 50% and its α smaller. For two classes this is the same algorithm that Scikit-Learn's AdaBoostClassifier runs (SAMME, the multiclass version of AdaBoost, reduces to AdaBoost with two classes), so the two accuracies should match or be very close.

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

n_estimators, learning_rate = 30, 0.5

m = len(X_train)
sample_weights = np.ones(m) / m
stumps, alphas = [], []
for j in range(n_estimators):
    stump = DecisionTreeClassifier(max_depth=1, random_state=42)
    stump.fit(X_train, y_train, sample_weight=sample_weights)
    wrong = stump.predict(X_train) != y_train
    r = sample_weights[wrong].sum()                  # weighted error rate
    alpha = learning_rate * np.log((1 - r) / r)      # predictor weight
    sample_weights[wrong] *= np.exp(alpha)           # boost the mistakes
    sample_weights /= sample_weights.sum()           # normalize
    stumps.append(stump)
    alphas.append(alpha)
    if j < 3:
        print(f"stump {j}: r = {r:.4f}, alpha = {alpha:.4f}")


def ada_predict(X):
    votes = np.zeros((len(X), 2))                    # one column per class
    for stump, alpha in zip(stumps, alphas):
        votes[np.arange(len(X)), stump.predict(X)] += alpha
    return votes.argmax(axis=1)


print("our AdaBoost:", (ada_predict(X_test) == y_test).mean())

ada_clf = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1),
                             n_estimators=30, learning_rate=0.5,
                             random_state=42)
ada_clf.fit(X_train, y_train)
print("AdaBoostClassifier:", ada_clf.score(X_test, y_test))
```

Expected output: stump 0: r = 0.1813, alpha = 0.7537; stump 1: r = 0.2533, alpha = 0.5405; stump 2: r = 0.3005, alpha = 0.4224. Both our AdaBoost and AdaBoostClassifier reach 0.88 on the test set.

## 6. Gradient boosting by hand with three trees
Source: flashcard a10
Solution: ours

Build a gradient boosting ensemble for regression by hand on the noisy quadratic data below (y = 3x² + noise, 100 instances). Train three DecisionTreeRegressor models with max_depth=2 (use random_state 42, 43 and 44): the first on the targets, the second on the residual errors left by the first, the third on the residual errors left by the first two. Print the ensemble's predictions for x = −0.4, 0 and 0.5.

Then train GradientBoostingRegressor(max_depth=2, n_estimators=3, learning_rate=1.0, random_state=42) on the same data and print its predictions for the same inputs; they should be the same.

### Starter
```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

m = 100  # number of instances
rng = np.random.default_rng(seed=42)
X = rng.random((m, 1)) - 0.5
noise = 0.05 * rng.standard_normal(m)
y = 3 * X[:, 0] ** 2 + noise  # y = 3x² + Gaussian noise

X_new = np.array([[-0.4], [0.0], [0.5]])
```

### Hints
1. Create the first tree, a DecisionTreeRegressor with max_depth=2 and random_state=42, and fit it on X and y.
2. Compute the first tree's residual errors: y minus its predictions on X. Call them y2.
3. Create a second tree (max_depth=2, random_state=43) and fit it on X and y2: it learns to predict what the first tree got wrong.
4. Compute what is still missing: y2 minus the second tree's predictions on X. Call it y3.
5. Create a third tree (max_depth=2, random_state=44) and fit it on X and y3.
6. The ensemble's prediction is the sum of the three trees' predictions: call predict(X_new) on each tree and add them up (the built-in sum over a generator works).
7. Print the result.
8. Create the GradientBoostingRegressor with max_depth=2, n_estimators=3, learning_rate=1.0 and random_state=42, fit it on X and y, and print its predictions for X_new.

### Solution
Instead of reweighting instances like AdaBoost, each new tree is trained on the residual errors left by the previous predictor.

The ensemble's prediction is the sum of all the trees' predictions, so each tree adds a correction to what came before. GradientBoostingRegressor(max_depth=2, n_estimators=3, learning_rate=1.0) builds the same ensemble. A learning_rate below 1 scales down each tree's contribution (shrinkage), so you need more trees, but the model usually generalizes better. Where the name comes from: with a squared-error loss, the residuals are proportional to the negative gradient of the loss with respect to the current predictions, so adding each tree amounts to a gradient descent step on the predictions.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

m = 100  # number of instances
rng = np.random.default_rng(seed=42)
X = rng.random((m, 1)) - 0.5
noise = 0.05 * rng.standard_normal(m)
y = 3 * X[:, 0] ** 2 + noise  # y = 3x² + Gaussian noise

X_new = np.array([[-0.4], [0.0], [0.5]])

tree_reg1 = DecisionTreeRegressor(max_depth=2, random_state=42)
tree_reg1.fit(X, y)

y2 = y - tree_reg1.predict(X)      # residual errors of the first tree
tree_reg2 = DecisionTreeRegressor(max_depth=2, random_state=43)
tree_reg2.fit(X, y2)

y3 = y2 - tree_reg2.predict(X)     # what the first two trees still miss
tree_reg3 = DecisionTreeRegressor(max_depth=2, random_state=44)
tree_reg3.fit(X, y3)

y_pred = sum(tree.predict(X_new) for tree in (tree_reg1, tree_reg2, tree_reg3))
print("by hand:", y_pred)

gbrt = GradientBoostingRegressor(max_depth=2, n_estimators=3,
                                 learning_rate=1.0, random_state=42)
gbrt.fit(X, y)
print("GradientBoostingRegressor:", gbrt.predict(X_new))
```

Expected output: both print [0.57356534 0.0405142 0.66914249].

## 7. Voting ensemble on MNIST
Source: book exercise 8
Solution: author

Load the MNIST dataset (introduced in Chapter 3), and split it into a training set, a validation set, and a test set (e.g., use 50,000 instances for training, 10,000 for validation, and 10,000 for testing). Then train various classifiers, such as a random forest classifier, an extra-trees classifier, and an SVM classifier. Next, try to combine them into an ensemble that outperforms each individual classifier on the validation set, using soft or hard voting. Once you have found one, try it on the test set. How much better does it perform compared to the individual classifiers?

Scaled-down target, so that everything runs in about a minute on a CPU: train on the first 10,000 images, validate on the next 5,000, and test on the usual last 10,000. Like the author, use four classifiers: a random forest and an extra-trees classifier with 100 trees each, a LinearSVC, and an MLPClassifier. Print the validation accuracy of each classifier, of the hard-voting ensemble with and without the SVM, and of the soft-voting ensemble; then print the test accuracy of the best ensemble and of its members. The first run downloads MNIST (about 15 MB) into Scikit-Learn's data cache.

### Starter
```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import (ExtraTreesClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

X_mnist, y_mnist = fetch_openml('mnist_784', return_X_y=True, as_frame=False,
                                parser='auto')
```

### Hints
1. MNIST from fetch_openml is already shuffled, with the last 10,000 images being the test set. Slice it: the first 10,000 instances for training, the next 5,000 for validation, and everything from index 60,000 on for testing.
2. Create the four classifiers, all with random_state=42: a RandomForestClassifier and an ExtraTreesClassifier with n_estimators=100, a LinearSVC with max_iter=100, tol=20 and dual=True, and an MLPClassifier with default settings.
3. Put them in a list, fit each on the training set, and print each one's score on the validation set. The linear SVM will be clearly behind the others.
4. Build a list of (name, classifier) pairs for the four classifiers and create a VotingClassifier from it. Fit it on the training set (this trains clones of the four) and print its validation score: that is hard voting with all four members.
5. The clones were trained on class indices, not on the original string labels, so to score them individually convert the validation labels to integers with astype(np.int64). Print the score of each classifier in estimators_.
6. Try dropping the SVM: call set_params(svm_clf="drop") on the ensemble. This updates the estimators list but not the fitted ones.
7. So also remove the trained SVM clone by hand: pop "svm_clf" from named_estimators_ and remove the popped object from the estimators_ list. That avoids refitting everything.
8. Print the ensemble's validation score again; without the weak SVM it should go up a little.
9. Try soft voting without retraining: just set the voting attribute to "soft" (the three remaining members all have predict_proba) and print the validation score.
10. Keep whichever of hard and soft voting scored best on the validation set: set the voting attribute accordingly and print the ensemble's score on the test set.
11. Print the test score of each remaining member in estimators_ (with the test labels converted to integers) to see how much the ensemble gains over the best individual classifier.

### Solution
This is the author's solution, joined into one script and scaled down (10,000 training images, not 50,000, and 5,000 validation images, not 10,000). One more thing changed with the scale: in the author's full-size run hard voting wins on the validation set, so the notebook switches back to hard voting before the test; the script below instead keeps whichever of the two scored best on the validation set, which is what the exercise asks for.

Points worth noticing: VotingClassifier trains clones on class indices, so its fitted members must be scored against integer labels; an estimator can be removed with set_params(name="drop"), but the already-fitted clone must be taken out of estimators_ and named_estimators_ by hand if you don't want to refit; and since the remaining members all have predict_proba(), switching between hard and soft voting is just a matter of setting the voting attribute.

```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import (ExtraTreesClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

X_mnist, y_mnist = fetch_openml('mnist_784', return_X_y=True, as_frame=False,
                                parser='auto')

X_train, y_train = X_mnist[:10_000], y_mnist[:10_000]
X_valid, y_valid = X_mnist[10_000:15_000], y_mnist[10_000:15_000]
X_test, y_test = X_mnist[60_000:], y_mnist[60_000:]

random_forest_clf = RandomForestClassifier(n_estimators=100, random_state=42)
extra_trees_clf = ExtraTreesClassifier(n_estimators=100, random_state=42)
svm_clf = LinearSVC(max_iter=100, tol=20, dual=True, random_state=42)
mlp_clf = MLPClassifier(random_state=42)

estimators = [random_forest_clf, extra_trees_clf, svm_clf, mlp_clf]
for estimator in estimators:
    print("Training the", estimator)
    estimator.fit(X_train, y_train)

print("validation:", [estimator.score(X_valid, y_valid)
                      for estimator in estimators])

named_estimators = [
    ("random_forest_clf", random_forest_clf),
    ("extra_trees_clf", extra_trees_clf),
    ("svm_clf", svm_clf),
    ("mlp_clf", mlp_clf),
]
voting_clf = VotingClassifier(named_estimators)
voting_clf.fit(X_train, y_train)
print("hard voting, 4 members:", voting_clf.score(X_valid, y_valid))

y_valid_encoded = y_valid.astype(np.int64)
print("clones:", [estimator.score(X_valid, y_valid_encoded)
                  for estimator in voting_clf.estimators_])

voting_clf.set_params(svm_clf="drop")
svm_clf_trained = voting_clf.named_estimators_.pop("svm_clf")
voting_clf.estimators_.remove(svm_clf_trained)
hard_score = voting_clf.score(X_valid, y_valid)
print("hard voting without the SVM:", hard_score)

voting_clf.voting = "soft"
soft_score = voting_clf.score(X_valid, y_valid)
print("soft voting without the SVM:", soft_score)

voting_clf.voting = "soft" if soft_score > hard_score else "hard"
print(voting_clf.voting, "voting on the test set:",
      voting_clf.score(X_test, y_test))
print("members on the test set:",
      [estimator.score(X_test, y_test.astype(np.int64))
       for estimator in voting_clf.estimators_])
```

Expected output: validation accuracies of about 0.944 (random forest), 0.948 (extra-trees), 0.857 (linear SVM) and 0.913 (MLP); hard voting with all four 0.9458; hard voting without the SVM 0.949; soft voting without the SVM 0.9256, so hard voting is kept. On the test set the ensemble scores 0.9544, against 0.9504, 0.9541 and 0.9211 for its members: at this reduced scale it only just edges out the extra-trees classifier. Takes about a minute.

## 8. Stacking ensemble by hand: train a blender
Source: book exercise 9 (part 1 of 2)
Solution: author

Run the individual classifiers from the previous exercise to make predictions on the validation set, and create a new training set with the resulting predictions: each training instance is a vector containing the set of predictions from all your classifiers for an image, and the target is the image's class. Train a classifier on this new training set. Congratulations, you have just trained a blender, and together with the classifiers it forms a stacking ensemble! Now evaluate the ensemble on the test set. For each image in the test set, make predictions with all your classifiers, then feed the predictions to the blender to get the ensemble's predictions. How does it compare to the voting classifier you trained earlier?

This part assumes the scaled-down MNIST split and the four trained classifiers of problem 7 (random forest, extra-trees, LinearSVC, MLP, trained on the first 10,000 images); the starter recreates them, which takes about 20 seconds. Use a random forest with 200 trees and out-of-bag scoring as the blender. Print the blender's out-of-bag score and the stacking ensemble's test accuracy, and compare with the voting ensemble's test accuracy from problem 7.

### Starter
```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

X_mnist, y_mnist = fetch_openml('mnist_784', return_X_y=True, as_frame=False,
                                parser='auto')
X_train, y_train = X_mnist[:10_000], y_mnist[:10_000]
X_valid, y_valid = X_mnist[10_000:15_000], y_mnist[10_000:15_000]
X_test, y_test = X_mnist[60_000:], y_mnist[60_000:]

# the four classifiers from the previous exercise
estimators = [
    RandomForestClassifier(n_estimators=100, random_state=42),
    ExtraTreesClassifier(n_estimators=100, random_state=42),
    LinearSVC(max_iter=100, tol=20, dual=True, random_state=42),
    MLPClassifier(random_state=42),
]
for estimator in estimators:
    estimator.fit(X_train, y_train)
```

### Hints
1. Create an empty array to hold the blender's training set: one row per validation image and one column per classifier. The predictions are class labels stored as strings ("0" to "9"), so use dtype=object.
2. Loop over the classifiers with their index, and fill column number index with that classifier's predictions for the validation set.
3. Create the blender: a RandomForestClassifier with n_estimators=200, oob_score=True and random_state=42.
4. Fit the blender on the array of validation predictions, with the validation labels as targets. The base classifiers never saw the validation set, so these predictions are like the ones they will make on new data.
5. Print the blender's oob_score_, a free estimate of how well it does.
6. Build the same kind of array for the test set: one column of test predictions per classifier.
7. Feed that array to the blender's predict method to get the ensemble's predictions.
8. Print the accuracy of those predictions against the test labels with accuracy_score.

### Solution
This is the author's solution on the scaled-down split. The blender (or meta learner) learns how to combine the base classifiers' predictions, instead of using a fixed rule like majority voting. It must be trained on predictions the base classifiers made for instances they were not trained on, which is why a held-out validation set is used here.

This hand-made stacking ensemble typically does no better than the voting ensemble of problem 7, and often a little worse: the blender only sees four hard class predictions per image, and it is trained on just the validation set. The author suggests fine-tuning the blender or trying other kinds, such as an MLPClassifier, then selecting the best one using cross-validation.

```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

X_mnist, y_mnist = fetch_openml('mnist_784', return_X_y=True, as_frame=False,
                                parser='auto')
X_train, y_train = X_mnist[:10_000], y_mnist[:10_000]
X_valid, y_valid = X_mnist[10_000:15_000], y_mnist[10_000:15_000]
X_test, y_test = X_mnist[60_000:], y_mnist[60_000:]

# the four classifiers from the previous exercise
estimators = [
    RandomForestClassifier(n_estimators=100, random_state=42),
    ExtraTreesClassifier(n_estimators=100, random_state=42),
    LinearSVC(max_iter=100, tol=20, dual=True, random_state=42),
    MLPClassifier(random_state=42),
]
for estimator in estimators:
    estimator.fit(X_train, y_train)

X_valid_predictions = np.empty((len(X_valid), len(estimators)), dtype=object)

for index, estimator in enumerate(estimators):
    X_valid_predictions[:, index] = estimator.predict(X_valid)

rnd_forest_blender = RandomForestClassifier(n_estimators=200, oob_score=True,
                                            random_state=42)
rnd_forest_blender.fit(X_valid_predictions, y_valid)
print("blender OOB score:", rnd_forest_blender.oob_score_)

X_test_predictions = np.empty((len(X_test), len(estimators)), dtype=object)

for index, estimator in enumerate(estimators):
    X_test_predictions[:, index] = estimator.predict(X_test)

y_pred = rnd_forest_blender.predict(X_test_predictions)
print("stacking ensemble on the test set:", accuracy_score(y_test, y_pred))
```

Expected output: blender OOB score 0.9426 and a test accuracy of 0.9485 for the stacking ensemble, a little below the 0.9544 of the voting ensemble in problem 7. Takes about 30 seconds.

## 9. Stacking ensemble with StackingClassifier
Source: book exercise 9 (part 2 of 2)
Solution: author

Now try again using a StackingClassifier instead. Do you get better performance? If so, why?

This part stands on its own. Use the same four base classifiers as in problems 7 and 8 (random forest, extra-trees, LinearSVC, MLP) and the same blender (a random forest with 200 trees). Since StackingClassifier uses cross-validation, no separate validation set is needed: train it on the first 15,000 MNIST images (the 10,000 training plus 5,000 validation images of the previous problems) and print its accuracy on the usual 10,000 test images. Scaled-down target: 15,000 training images, not the author's 60,000, and cv=3, not the default 5 folds; it trains each base classifier four times and takes one to three minutes on a CPU. Compare the result with the hand-made stacking ensemble of problem 8.

### Starter
```python
from sklearn.datasets import fetch_openml
from sklearn.ensemble import (ExtraTreesClassifier, RandomForestClassifier,
                              StackingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

X_mnist, y_mnist = fetch_openml('mnist_784', return_X_y=True, as_frame=False,
                                parser='auto')
X_test, y_test = X_mnist[60_000:], y_mnist[60_000:]
```

### Hints
1. Take the first 15,000 images and labels as the full training set: with cross-validation inside the StackingClassifier, the former validation set can be reclaimed for training.
2. Build the list of (name, estimator) pairs for the four base classifiers, with the same settings as before: 100-tree random forest and extra-trees, LinearSVC with max_iter=100, tol=20 and dual=True, and a default MLPClassifier, all with random_state=42.
3. Create the blender: a RandomForestClassifier with n_estimators=200, oob_score=True and random_state=42.
4. Create a StackingClassifier from the list of named estimators, with final_estimator set to the blender and cv=3.
5. Fit it on the full training set. For each of the 3 folds it trains the four base classifiers on the other folds and collects their out-of-sample predictions, then trains the blender on those, and finally retrains the four base classifiers on the whole training set.
6. Print its score on the test set.

### Solution
This is the author's solution, scaled down (15,000 training images and 3 folds; the author uses all 60,000 training images and the default 5 folds, which takes 15 to 30 minutes). The StackingClassifier clearly outperforms the hand-made stacking ensemble of problem 8, for mainly two reasons, as the author explains:

- Since the validation set could be reclaimed, the StackingClassifier was trained on a larger dataset.
- It used predict_proba() if available, or else decision_function() if available, or else predict(). This gave the blender much more nuanced inputs to work with than hard class predictions.

```python
from sklearn.datasets import fetch_openml
from sklearn.ensemble import (ExtraTreesClassifier, RandomForestClassifier,
                              StackingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

X_mnist, y_mnist = fetch_openml('mnist_784', return_X_y=True, as_frame=False,
                                parser='auto')
X_test, y_test = X_mnist[60_000:], y_mnist[60_000:]

X_train_full, y_train_full = X_mnist[:15_000], y_mnist[:15_000]

named_estimators = [
    ("random_forest_clf", RandomForestClassifier(n_estimators=100,
                                                 random_state=42)),
    ("extra_trees_clf", ExtraTreesClassifier(n_estimators=100,
                                             random_state=42)),
    ("svm_clf", LinearSVC(max_iter=100, tol=20, dual=True, random_state=42)),
    ("mlp_clf", MLPClassifier(random_state=42)),
]
rnd_forest_blender = RandomForestClassifier(n_estimators=200, oob_score=True,
                                            random_state=42)

stack_clf = StackingClassifier(named_estimators,
                               final_estimator=rnd_forest_blender, cv=3)
stack_clf.fit(X_train_full, y_train_full)
print("StackingClassifier on the test set:", stack_clf.score(X_test, y_test))
```

Expected output: a test accuracy of 0.9655, clearly better than the 0.9485 of the hand-made stacking ensemble in problem 8 and the 0.9544 of the voting ensemble in problem 7. Takes one to three minutes depending on how busy the CPU is.
