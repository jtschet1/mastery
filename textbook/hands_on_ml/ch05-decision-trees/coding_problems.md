# Chapter 5 — Decision Trees

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problems 7 and 8 are the book's two coding
exercises for this chapter (exercises 7 and 8), with the author's solutions
from the end of handson-mlp-main/05_decision_trees.ipynb, each condensed into
one script. Problem 1 used to be a flashcard (additional exercise 1) and
keeps that card's explanation in its solution. Problems 2 to 6 are ours,
written by Claude from the chapter's text to implement the CART algorithm
piece by piece (impurity, one split, the recursive tree, prediction, the
regression variant); their solutions are ours too. No book exercise was left
out.

## 1. Train a decision tree on iris and export it for Graphviz
Source: flashcard a1
Solution: ours

Train a DecisionTreeClassifier with max_depth=2 and random_state=42 on two features of the iris dataset, petal length and petal width, with all three classes as targets. Export the fitted tree in Graphviz's DOT format with the feature names, the class names, rounded corners and filled (colored) nodes, and print the DOT source instead of writing it to a file.

Then print the class probabilities and the predicted class for a flower whose petals are 5 cm long and 1.5 cm wide.

### Hints
1. Import load_iris from sklearn.datasets, and DecisionTreeClassifier and export_graphviz from sklearn.tree.
2. Load iris with as_frame=True so the data is a DataFrame whose columns you can select by name.
3. Put the two column names, "petal length (cm)" and "petal width (cm)", in a list, select those columns from iris.data and take their values as X; use iris.target as y.
4. Create the classifier with max_depth=2 and random_state=42, and fit it on X and y.
5. Call export_graphviz with the fitted tree, out_file=None (which makes it return the DOT source as a string rather than write a file), feature_names set to your list, class_names set to iris.target_names, rounded=True and filled=True.
6. Print the returned string.
7. Call predict_proba and predict on a list holding the single instance [5, 1.5], and print both results.

### Solution
export_graphviz() describes the fitted tree in DOT, Graphviz's graph language. Here out_file=None returns the source as a string so it can be printed; passing out_file="iris_tree.dot" writes it to a file instead, which is what the book does. In a Jupyter notebook, graphviz.Source.from_file("iris_tree.dot") displays the tree, and Graphviz's dot command-line tool converts .dot files to formats such as PNG or PDF. The fitted structure is also available programmatically through tree_clf.tree_. Both DecisionTreeClassifier and DecisionTreeRegressor handle missing values natively, so no imputer is needed.

In the printed source you can read the tree: the root asks whether petal length ≤ 2.45, its left child is a pure setosa leaf, and its right child asks whether petal width ≤ 1.75. The flower in question lands in the leaf holding 0 setosa, 49 versicolor and 5 virginica training instances, hence the probabilities 0, 49/54 and 5/54.

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, export_graphviz

iris = load_iris(as_frame=True)
features = ["petal length (cm)", "petal width (cm)"]
X_iris, y_iris = iris.data[features].values, iris.target

tree_clf = DecisionTreeClassifier(max_depth=2, random_state=42)
tree_clf.fit(X_iris, y_iris)

dot_source = export_graphviz(tree_clf, out_file=None, feature_names=features,
                             class_names=iris.target_names, rounded=True,
                             filled=True)
print(dot_source)

print(tree_clf.predict_proba([[5, 1.5]]).round(3))
print(tree_clf.predict([[5, 1.5]]))
```

Expected output: the DOT source of a five-node tree (root: petal length (cm) <= 2.45, gini = 0.667, samples = 150, value = [50, 50, 50]; then petal width (cm) <= 1.75; leaves with value [50, 0, 0], [0, 49, 5] and [0, 1, 45]), followed by the probabilities [[0. 0.907 0.093]] and the predicted class [1] (versicolor).

## 2. Gini impurity and entropy of a node
Source: ours
Solution: ours

Write two functions, gini(counts) and entropy(counts), that take the number of training instances of each class in a node (a list such as [0, 49, 5]) and return the node's Gini impurity, G = 1 − ∑ pₖ², and its entropy, H = −∑ pₖ·log₂(pₖ), where pₖ is the fraction of the node's instances in class k. Classes with no instances must not break the entropy (log of 0).

Print both measures, rounded to 4 decimals, for the four nodes of the chapter's iris tree: [50, 50, 50] (the root), [50, 0, 0], [0, 49, 5] and [0, 1, 45].

### Starter
```python
import numpy as np

nodes = [[50, 50, 50], [50, 0, 0], [0, 49, 5], [0, 1, 45]]
```

### Hints
1. In gini, convert the counts to a NumPy array and divide by their sum to get the class fractions p.
2. Return 1 minus the sum of the squared fractions.
3. In entropy, compute the fractions the same way, then keep only the nonzero ones with a boolean mask (p > 0). The sum in the formula only runs over the classes present in the node.
4. Return the sum of p times np.log2(1 / p) over those nonzero fractions. That equals minus the sum of p times log₂(p), written so that a pure node gives 0.0 and not a negative zero.
5. Loop over the nodes and print the counts with both values rounded to 4 decimals.

### Solution
Both measures are 0 for a pure node and largest when the classes are evenly mixed (for three classes, 1 − 1/3 ≈ 0.667 for Gini and log₂(3) ≈ 1.585 for entropy). One way to read the Gini impurity: the probability that two instances drawn at random, with replacement, from the node belong to different classes. Dropping the zero fractions before taking the logarithm is the standard convention that 0·log(0) counts as 0.

```python
import numpy as np

nodes = [[50, 50, 50], [50, 0, 0], [0, 49, 5], [0, 1, 45]]


def gini(counts):
    p = np.array(counts) / np.sum(counts)
    return 1 - (p ** 2).sum()


def entropy(counts):
    p = np.array(counts) / np.sum(counts)
    p = p[p > 0]                       # 0 * log(0) counts as 0
    return (p * np.log2(1 / p)).sum()  # same as -sum(p * log2(p))


for counts in nodes:
    print(counts, "gini", round(gini(counts), 4),
          "entropy", round(entropy(counts), 4))
```

Expected output: [50, 50, 50] gini 0.6667 entropy 1.585; [50, 0, 0] gini 0.0 entropy 0.0; [0, 49, 5] gini 0.168 entropy 0.4451; [0, 1, 45] gini 0.0425 entropy 0.1511.

## 3. Find the best CART split by brute force
Source: ours
Solution: ours

Implement the heart of the CART training algorithm: one split. Write best_split(X, y), which tries every feature k and every candidate threshold tₖ, and returns the pair that minimizes the cost J(k, tₖ) = (m_left/m)·G_left + (m_right/m)·G_right, where the left subset holds the instances with feature k ≤ tₖ, G is the Gini impurity of a subset, and m the number of instances. As candidate thresholds for a feature, use the midpoints between consecutive distinct sorted values of that feature. Return the feature index, the threshold and the cost.

Using the iris petal length and petal width (features 0 and 1), print the best split for the whole training set, then the best split for the instances that go right at that first split. Compare with the root split of a Scikit-Learn DecisionTreeClassifier(max_depth=2, random_state=42) by printing tree_.feature[0] and tree_.threshold[0].

### Starter
```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = iris.target.values


def gini(y):
    """Gini impurity of a set of class labels."""
    p = np.bincount(y) / len(y)
    return 1 - (p ** 2).sum()
```

### Hints
1. In best_split, read the number of instances m and features n from X.shape, and start with a best result of (None, None, infinity): no feature, no threshold, infinite cost.
2. Loop over the feature indices k.
3. For feature k, get its sorted distinct values with np.unique, then the candidate thresholds as the midpoints between neighbors: the average of the array without its last element and the array without its first element.
4. Loop over the thresholds. Build a boolean mask that is True for the instances whose feature k is ≤ the threshold: those go left, the others (the inverted mask) go right.
5. Compute the cost: the fraction of instances going left times the Gini impurity of their labels, plus the fraction going right times the Gini impurity of theirs. Midpoint thresholds guarantee neither side is empty.
6. If the cost is strictly lower than the best cost so far, replace the best result with (k, threshold, cost).
7. Return the best result after both loops.
8. Call best_split on the full X and y and print the result.
9. Build the mask of instances going right at that split (feature value greater than the threshold), call best_split on just those rows of X and y, and print it.
10. Fit the Scikit-Learn tree on X and y and print tree_.feature[0] and tree_.threshold[0], the root node's feature index and threshold.

### Solution
CART is greedy: at each node it simply searches all (feature, threshold) pairs for the one producing the purest subsets, weighted by their size, with no check on whether another split would lead to purer nodes a few levels down. Only midpoints between consecutive distinct values need to be tried, because any threshold between the same two values splits the training set identically.

This brute-force version recomputes the impurities from scratch for every candidate; real implementations sort each feature once and update the class counts incrementally as the threshold sweeps across. On the root node two splits tie exactly (petal length ≤ 2.45 and petal width ≤ 0.8 both isolate the 50 setosas); keeping the first one found, by using a strict comparison, gives petal length, the same choice Scikit-Learn makes here with random_state=42.

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = iris.target.values


def gini(y):
    """Gini impurity of a set of class labels."""
    p = np.bincount(y) / len(y)
    return 1 - (p ** 2).sum()


def best_split(X, y):
    m, n = X.shape
    best = (None, None, np.inf)        # feature, threshold, cost
    for k in range(n):
        values = np.unique(X[:, k])
        thresholds = (values[:-1] + values[1:]) / 2
        for t in thresholds:
            left = X[:, k] <= t
            cost = (left.sum() / m * gini(y[left])
                    + (~left).sum() / m * gini(y[~left]))
            if cost < best[2]:
                best = (k, t, cost)
    return best


k, t, cost = best_split(X, y)
print(f"root: feature {k}, threshold {t:.2f}, cost {cost:.4f}")

right = X[:, k] > t
k2, t2, cost2 = best_split(X[right], y[right])
print(f"right child: feature {k2}, threshold {t2:.2f}, cost {cost2:.4f}")

tree_clf = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X, y)
print("sklearn root:", tree_clf.tree_.feature[0], tree_clf.tree_.threshold[0])
```

Expected output: root: feature 0, threshold 2.45, cost 0.3333. Right child: feature 1, threshold 1.75, cost 0.1103. Scikit-Learn's root: feature 0, threshold 2.449999988079071 (the same midpoint, stored as a 32-bit float).

## 4. Grow a CART classification tree recursively and predict with it
Source: ours
Solution: ours

Using the gini and best_split functions from problem 3 (given in the starter), write the rest of a decision tree classifier:

- build_tree(X, y, depth, max_depth) returns a node as a dictionary holding the class counts of the training instances that reach it. If the node is not pure, the maximum depth is not reached, and the best split actually lowers the impurity, it also stores the split's feature and threshold and its two children, built recursively.
- predict_one(node, x) routes one instance from the root down to a leaf and returns the leaf's most common class.
- print_tree(node) prints one line per node, indented by depth, showing the split (if any) and the class counts.

Grow a tree with max_depth=2 on the iris petal features, print it, and print its accuracy on the training set next to that of DecisionTreeClassifier(max_depth=2, random_state=42). Then grow one with max_depth=3 and print its training accuracy.

### Starter
```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = iris.target.values
n_classes = 3


def gini(y):
    p = np.bincount(y) / len(y)
    return 1 - (p ** 2).sum()


def best_split(X, y):
    m, n = X.shape
    best = (None, None, np.inf)        # feature, threshold, cost
    for k in range(n):
        values = np.unique(X[:, k])
        thresholds = (values[:-1] + values[1:]) / 2
        for t in thresholds:
            left = X[:, k] <= t
            cost = (left.sum() / m * gini(y[left])
                    + (~left).sum() / m * gini(y[~left]))
            if cost < best[2]:
                best = (k, t, cost)
    return best
```

### Hints
1. In build_tree, start by creating the node: a dictionary with one entry, "counts", the number of instances of each class among y (np.bincount with minlength=n_classes so that absent classes still get a 0).
2. Decide whether to try splitting: only if depth is below max_depth and the node is impure (its Gini impurity is above 0).
3. If so, call best_split. Go ahead only if it found a feature (it returns None when all instances are identical) and the split's cost is lower than the node's own impurity.
4. Build the mask of instances going left (feature ≤ threshold), store "feature" and "threshold" in the node, and store "left" and "right" as the results of calling build_tree on the left rows and on the right rows, with depth + 1.
5. Return the node. A node without a "feature" key is a leaf.
6. In predict_one, loop while the current node has a "feature" key: compare the instance's value for that feature with the node's threshold and move to the left child if it is ≤, else to the right child.
7. When the loop ends you are at a leaf: return the index of its largest count (argmax).
8. In print_tree, take the node and an indent string. For a split node, print the indent, the feature index, the threshold and the counts, then call print_tree on both children with a longer indent. For a leaf, print the indent and the counts.
9. Build the depth-2 tree starting at depth 0, print it, and compute the predictions for every row of X with a list comprehension; the accuracy is the mean of (predictions == y).
10. Fit the Scikit-Learn tree and print its score on X and y, then repeat the build and accuracy steps with max_depth=3.

### Solution
The whole algorithm is the single split from problem 3 applied recursively: split the node's instances in two, then treat each subset as a new training set. The recursion stops at max_depth, at a pure node, or when no split reduces the impurity; Scikit-Learn has more stopping conditions (min_samples_split, min_samples_leaf, max_leaf_nodes and so on), which are all extra tests at the same place in the code.

Prediction just follows one path from the root to a leaf, checking a single feature at each node, which is why it is fast and independent of the number of features. The depth-2 tree is the one from the chapter: a pure setosa leaf, then a split of the rest on petal width ≤ 1.75.

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = iris.target.values
n_classes = 3


def gini(y):
    p = np.bincount(y) / len(y)
    return 1 - (p ** 2).sum()


def best_split(X, y):
    m, n = X.shape
    best = (None, None, np.inf)        # feature, threshold, cost
    for k in range(n):
        values = np.unique(X[:, k])
        thresholds = (values[:-1] + values[1:]) / 2
        for t in thresholds:
            left = X[:, k] <= t
            cost = (left.sum() / m * gini(y[left])
                    + (~left).sum() / m * gini(y[~left]))
            if cost < best[2]:
                best = (k, t, cost)
    return best


def build_tree(X, y, depth, max_depth):
    node = {"counts": np.bincount(y, minlength=n_classes)}
    if depth < max_depth and gini(y) > 0:
        k, t, cost = best_split(X, y)
        if k is not None and cost < gini(y):
            left = X[:, k] <= t
            node["feature"] = k
            node["threshold"] = t
            node["left"] = build_tree(X[left], y[left], depth + 1, max_depth)
            node["right"] = build_tree(X[~left], y[~left], depth + 1, max_depth)
    return node


def predict_one(node, x):
    while "feature" in node:
        if x[node["feature"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]
    return node["counts"].argmax()


def print_tree(node, indent=""):
    if "feature" in node:
        print(f"{indent}x[{node['feature']}] <= {node['threshold']:.2f}"
              f"  counts={node['counts']}")
        print_tree(node["left"], indent + "    ")
        print_tree(node["right"], indent + "    ")
    else:
        print(f"{indent}leaf  counts={node['counts']}")


tree = build_tree(X, y, depth=0, max_depth=2)
print_tree(tree)
y_pred = np.array([predict_one(tree, x) for x in X])
print("our tree, depth 2:", (y_pred == y).mean())

tree_clf = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X, y)
print("sklearn, depth 2: ", tree_clf.score(X, y))

tree3 = build_tree(X, y, depth=0, max_depth=3)
y_pred3 = np.array([predict_one(tree3, x) for x in X])
print("our tree, depth 3:", (y_pred3 == y).mean())
```

Expected output: the printed tree splits on x[0] <= 2.45 at the root (counts [50 50 50]), has a leaf with counts [50 0 0] on the left, and on the right splits on x[1] <= 1.75 into leaves with counts [0 49 5] and [0 1 45]. Training accuracy is 0.96 for both our depth-2 tree and Scikit-Learn's, and about 0.973 for our depth-3 tree.

## 5. Predict by walking a fitted tree's arrays
Source: ours
Solution: ours

A fitted Scikit-Learn tree stores its structure in the tree_ attribute as parallel arrays indexed by node number (node 0 is the root): children_left and children_right (the child node numbers, −1 for a leaf), feature and threshold (the split of each node), and value (the class distribution of the training instances in each node, with shape nodes × 1 × classes).

Train DecisionTreeClassifier(max_depth=3, random_state=42) on the iris petal features. Print the number of nodes, then one line per node showing whether it is a leaf or which split it makes. Write predict_proba_one(x), which walks these arrays from the root to a leaf and returns the leaf's class probabilities. Check that your function gives the same probabilities as tree_clf.predict_proba() on all 150 instances, and print your probabilities for the instance [5, 1.5].

### Starter
```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = iris.target.values

tree_clf = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X, y)
tree = tree_clf.tree_
```

### Hints
1. The number of nodes is tree.node_count; print it.
2. Loop over the node numbers. A node is a leaf when its entry in children_left is −1; print that it is a leaf with its value row, otherwise print its feature index, threshold and the numbers of its two children.
3. In predict_proba_one, start at node 0.
4. Loop while the current node is not a leaf (children_left of the node differs from −1).
5. Inside the loop, look up the node's feature and threshold; if the instance's value for that feature is ≤ the threshold, move to children_left of the node, otherwise to children_right.
6. At the leaf, take tree.value for that node and its first (only) row: the class distribution of the training instances that ended up there.
7. Divide that row by its sum and return it. Depending on the Scikit-Learn version the row holds counts or already-normalized fractions; dividing by the sum gives probabilities either way.
8. Stack your function's output for every row of X into an array and compare it with tree_clf.predict_proba(X) using np.allclose; print the result.
9. Print your function's output for [5, 1.5], rounded.

### Solution
This is what predict_proba() does internally: follow one path from the root to a leaf, comparing a single feature with a threshold at each node, and return the class fractions of the training instances in that leaf. The cost is the depth of the tree, roughly log₂(m) for a balanced tree, whatever the number of features. Every instance that lands in the same leaf gets exactly the same probabilities, which is why a tree's probability estimates are coarse.

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = iris.target.values

tree_clf = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X, y)
tree = tree_clf.tree_

print("nodes:", tree.node_count)
for node in range(tree.node_count):
    if tree.children_left[node] == -1:
        print(f"node {node}: leaf, value {tree.value[node][0].round(3)}")
    else:
        print(f"node {node}: x[{tree.feature[node]}] <= "
              f"{tree.threshold[node]:.2f} -> left {tree.children_left[node]}, "
              f"right {tree.children_right[node]}")


def predict_proba_one(x):
    node = 0                                   # start at the root
    while tree.children_left[node] != -1:      # -1 marks a leaf
        if x[tree.feature[node]] <= tree.threshold[node]:
            node = tree.children_left[node]
        else:
            node = tree.children_right[node]
    value = tree.value[node][0]
    return value / value.sum()


our_proba = np.array([predict_proba_one(x) for x in X])
print("same as predict_proba:", np.allclose(our_proba, tree_clf.predict_proba(X)))
print("proba for [5, 1.5]:", predict_proba_one([5, 1.5]).round(3))
```

Expected output: 9 nodes: node 0 splits on x[0] <= 2.45, node 2 on x[1] <= 1.75, node 3 on x[0] <= 4.95, node 6 on x[0] <= 4.85, and nodes 1, 4, 5, 7 and 8 are leaves. The comparison with predict_proba prints True, and the probabilities for [5, 1.5] are [0. 0.333 0.667].

## 6. Best split for a regression tree
Source: ours
Solution: ours

For regression, CART works the same way but minimizes the size-weighted MSE of the two subsets, J(k, tₖ) = (m_left/m)·MSE_left + (m_right/m)·MSE_right, where each subset's MSE is measured around its own mean target, and each leaf predicts the mean target of its training instances.

On the noisy quadratic dataset below (one feature, 200 instances), write best_split_mse(X, y) that returns the best feature index, threshold and cost, trying the midpoints between consecutive distinct sorted values as thresholds. Print the best threshold and cost, and the predictions (mean targets) of the two resulting leaves. Compare with DecisionTreeRegressor(max_depth=1, random_state=42): print its root threshold and its predictions for x = −0.4 and x = 0.4.

### Starter
```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(seed=42)
X_quad = rng.random((200, 1)) - 0.5        # one feature between -0.5 and 0.5
y_quad = (X_quad ** 2 + 0.025 * rng.standard_normal((200, 1))).ravel()
```

### Hints
1. Write a helper mse(y) returning the mean squared difference between the targets and their own mean. That is simply the variance of y.
2. In best_split_mse, get m and n from X.shape and start with a best result of (None, None, infinity).
3. Loop over the features; for each, compute the candidate thresholds as the midpoints between consecutive values of np.unique of that column.
4. For each threshold, build the boolean mask of instances going left (feature ≤ threshold).
5. Compute the cost: the fraction going left times the MSE of their targets, plus the fraction going right times the MSE of theirs.
6. Keep the (feature, threshold, cost) with the lowest cost, and return it at the end.
7. Call it on X_quad and y_quad, and print the threshold and cost.
8. Rebuild the left mask for the winning split and print the mean of y on each side: those are the two leaf predictions.
9. Fit DecisionTreeRegressor(max_depth=1, random_state=42) on the same data, print tree_.threshold[0], and print its predictions for the two inputs −0.4 and 0.4 (a 2 × 1 array).

### Solution
The only changes from the classification split are the impurity measure (MSE around the subset's mean instead of Gini impurity) and what a leaf predicts (the mean target instead of the majority class). Minimizing the weighted MSE makes the training instances in each region as close as possible to that region's prediction, so the model is piecewise constant: with one split, two flat segments. Since the data is a parabola centered on 0, the best single cut isolates one of the high ends rather than cutting in the middle.

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(seed=42)
X_quad = rng.random((200, 1)) - 0.5        # one feature between -0.5 and 0.5
y_quad = (X_quad ** 2 + 0.025 * rng.standard_normal((200, 1))).ravel()


def mse(y):
    return ((y - y.mean()) ** 2).mean()


def best_split_mse(X, y):
    m, n = X.shape
    best = (None, None, np.inf)            # feature, threshold, cost
    for k in range(n):
        values = np.unique(X[:, k])
        thresholds = (values[:-1] + values[1:]) / 2
        for t in thresholds:
            left = X[:, k] <= t
            cost = (left.sum() / m * mse(y[left])
                    + (~left).sum() / m * mse(y[~left]))
            if cost < best[2]:
                best = (k, t, cost)
    return best


k, t, cost = best_split_mse(X_quad, y_quad)
print(f"best split: x <= {t:.4f}, cost {cost:.5f}")
left = X_quad[:, k] <= t
print(f"leaf predictions: left {y_quad[left].mean():.4f}, "
      f"right {y_quad[~left].mean():.4f}")

tree_reg = DecisionTreeRegressor(max_depth=1, random_state=42)
tree_reg.fit(X_quad, y_quad)
print("sklearn threshold:", round(tree_reg.tree_.threshold[0], 4))
print("sklearn predictions for -0.4 and 0.4:",
      tree_reg.predict([[-0.4], [0.4]]).round(4))
```

Expected output: best split x <= 0.3430 with cost 0.00401; leaf predictions 0.0648 on the left and 0.1847 on the right. Scikit-Learn agrees: threshold 0.343 and predictions [0.0648 0.1847].

## 7. Train and fine-tune a decision tree for the moons dataset
Source: book exercise 7
Solution: author

Train and fine-tune a decision tree for the moons dataset by following these steps:

- a. Use make_moons(n_samples=10000, noise=0.4) to generate a moons dataset (add random_state=42 so the result is reproducible).
- b. Use train_test_split() to split the dataset into a training set and a test set (20% for the test set, random_state=42).
- c. Use grid search with cross-validation (with the help of the GridSearchCV class) to find good hyperparameter values for a DecisionTreeClassifier. Hint: try various values for max_leaf_nodes.
- d. Train it on the full training set using these hyperparameters, and measure your model's performance on the test set. You should get roughly 85% to 87% accuracy.

Print the best hyperparameters found and the test accuracy. The author's grid trains about 5,300 small trees, three folds each, which takes around 20 to 30 seconds.

### Hints
1. Import make_moons, train_test_split, GridSearchCV, DecisionTreeClassifier and accuracy_score.
2. Generate the dataset with make_moons, using n_samples=10000, noise=0.4 and random_state=42.
3. Split it with train_test_split, test_size=0.2 and random_state=42.
4. Define the grid as a dictionary: max_leaf_nodes from 2 to 99, max_depth from 1 to 6, and min_samples_split of 2, 3 or 4.
5. Create a GridSearchCV around a DecisionTreeClassifier(random_state=42) with that grid and cv=3, and fit it on the training set.
6. Print best_params_ (or best_estimator_) to see which combination won.
7. By default GridSearchCV retrains the best model on the whole training set (refit=True), so there is nothing to retrain: call predict on the test set directly with the grid search object.
8. Compute and print the accuracy with accuracy_score.

### Solution
This is the author's solution, with the notebook cells joined into one script. An unrestricted tree would overfit this noisy dataset, so the grid search looks for the amount of regularization that generalizes best, mainly through max_leaf_nodes. GridSearchCV refits the best model on the whole training set by default, so step d needs no extra training.

```python
from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier

X_moons, y_moons = make_moons(n_samples=10000, noise=0.4, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(X_moons, y_moons,
                                                    test_size=0.2,
                                                    random_state=42)

params = {
    'max_leaf_nodes': list(range(2, 100)),
    'max_depth': [1, 2, 3, 4, 5, 6],
    'min_samples_split': [2, 3, 4]
}
grid_search_cv = GridSearchCV(DecisionTreeClassifier(random_state=42),
                              params,
                              cv=3)

grid_search_cv.fit(X_train, y_train)
print(grid_search_cv.best_params_)

y_pred = grid_search_cv.predict(X_test)
print("test accuracy:", accuracy_score(y_test, y_pred))
```

Expected output: best hyperparameters max_depth 6, max_leaf_nodes 17, min_samples_split 2, and a test accuracy of 0.8595.

## 8. Grow a forest by hand
Source: book exercise 8
Solution: author

Grow a forest by following these steps:

- a. Continuing the previous exercise, generate 1,000 subsets of the training set, each containing 100 instances selected randomly. Hint: you can use Scikit-Learn's ShuffleSplit class for this.
- b. Train one decision tree on each subset, using the best hyperparameter values found in the previous exercise. Evaluate these 1,000 decision trees on the test set. Since they were trained on smaller sets, these decision trees will likely perform worse than the first decision tree, achieving only about 80% accuracy.
- c. Now comes the magic. For each test set instance, generate the predictions of the 1,000 decision trees, and keep only the most frequent prediction (you can use SciPy's mode() function for this). This approach gives you majority-vote predictions over the test set.
- d. Evaluate these predictions on the test set: you should obtain a slightly higher accuracy than your first model (about 0.5 to 1.5% higher). Congratulations, you have trained a random forest classifier!

This assumes the moons dataset, the train/test split and the best hyperparameters from problem 7 (max_depth=6, max_leaf_nodes=17). The starter recreates them and trains that single best tree directly, without rerunning the grid search. Print the single tree's test accuracy, the mean test accuracy of the 1,000 small trees, and the accuracy of their majority vote.

### Starter
```python
import numpy as np
from scipy.stats import mode
from sklearn.base import clone
from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.tree import DecisionTreeClassifier

X_moons, y_moons = make_moons(n_samples=10000, noise=0.4, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X_moons, y_moons,
                                                    test_size=0.2,
                                                    random_state=42)

# the best model found by the grid search in the previous exercise
best_tree = DecisionTreeClassifier(max_depth=6, max_leaf_nodes=17,
                                   random_state=42)
best_tree.fit(X_train, y_train)
print("single tree:", accuracy_score(y_test, best_tree.predict(X_test)))
```

### Hints
1. Set n_trees to 1000 and n_instances to 100, and create an empty list to hold the mini training sets.
2. Create a ShuffleSplit with n_splits=n_trees, test_size equal to the training set size minus n_instances, and random_state=42. Each split's "train" part is then a random 100-instance subset.
3. Loop over the (train indices, test indices) pairs that its split method yields for X_train; ignore the test indices, use the train indices to select rows of X_train and y_train, and append the pair to the list.
4. Build the forest: a list of n_trees clones of the best tree (sklearn.base.clone copies the hyperparameters and gives an untrained model).
5. Loop over the trees paired with the mini sets: fit each tree on its mini set, predict the test set, and append the test accuracy to a list.
6. Print the mean of those accuracies (about 80%).
7. Create an empty array Y_pred with one row per tree and one column per test instance (dtype uint8 is enough for class labels), and fill each row with that tree's predictions for the test set.
8. Call scipy.stats.mode on Y_pred with axis=0: for each test instance (column) it returns the most frequent prediction and how many trees voted for it.
9. Compute the accuracy of the majority-vote predictions against y_test (flatten them with reshape if needed) and print it.

### Solution
This is the author's solution, joined into one script; the only change is that the best tree from exercise 7 is recreated from its hyperparameters instead of being taken from the grid search object. Each small tree sees only 100 instances, so individually they are worse than the tree trained on all 8,000. But they make partly different errors, so taking the most frequent prediction among the 1,000 trees cancels many of them out and beats the single big tree: this is the idea behind random forests.

```python
import numpy as np
from scipy.stats import mode
from sklearn.base import clone
from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.tree import DecisionTreeClassifier

X_moons, y_moons = make_moons(n_samples=10000, noise=0.4, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X_moons, y_moons,
                                                    test_size=0.2,
                                                    random_state=42)

# the best model found by the grid search in the previous exercise
best_tree = DecisionTreeClassifier(max_depth=6, max_leaf_nodes=17,
                                   random_state=42)
best_tree.fit(X_train, y_train)
print("single tree:", accuracy_score(y_test, best_tree.predict(X_test)))

n_trees = 1000
n_instances = 100

mini_sets = []

rs = ShuffleSplit(n_splits=n_trees, test_size=len(X_train) - n_instances,
                  random_state=42)

for mini_train_index, mini_test_index in rs.split(X_train):
    X_mini_train = X_train[mini_train_index]
    y_mini_train = y_train[mini_train_index]
    mini_sets.append((X_mini_train, y_mini_train))

forest = [clone(best_tree) for _ in range(n_trees)]

accuracy_scores = []

for tree, (X_mini_train, y_mini_train) in zip(forest, mini_sets):
    tree.fit(X_mini_train, y_mini_train)

    y_pred = tree.predict(X_test)
    accuracy_scores.append(accuracy_score(y_test, y_pred))

print("mean accuracy of the small trees:", np.mean(accuracy_scores))

Y_pred = np.empty([n_trees, len(X_test)], dtype=np.uint8)

for tree_index, tree in enumerate(forest):
    Y_pred[tree_index] = tree.predict(X_test)

y_pred_majority_votes, n_votes = mode(Y_pred, axis=0)

print("majority vote:", accuracy_score(y_test, y_pred_majority_votes.reshape([-1])))
```

Expected output: single tree 0.8595, mean accuracy of the small trees about 0.8057, majority vote 0.873.
