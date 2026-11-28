# Chapter 8 — Unsupervised Learning Techniques

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problems 1 to 7 are ours, with our solutions:
from-scratch NumPy versions of the chapter's algorithms (k-means, k-means++,
the silhouette score, DBSCAN, EM for Gaussian mixtures, BIC and AIC) plus the
chapter's label propagation recipe written with the Scikit-Learn API.
Problems 8 to 11 are the book's four coding exercises, 10 to 13, on the
Olivetti faces; their solutions are the author's, from the end of
handson-mlp-main/08_unsupervised_learning.ipynb, condensed into standalone
scripts (exercise 10 draws the first 8 clusters instead of all of them). No
flashcard from this chapter was moved here, and no book exercise was left out.

## 1. K-means from scratch
Source: ours
Solution: ours

Implement the k-means algorithm with NumPy and run it on the blobs in the starter with k = 5. Start from k instances picked at random (use the rng from the starter), then alternate between assigning instances to their closest centroid and moving each centroid to the mean of its instances, until the centroids stop moving. Print the number of iterations, the final centroids, and the inertia. Then check against Scikit-Learn: run KMeans with your initial centroids passed as init and n_init=1, and print its inertia, which should match yours.

### Starter
```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

blob_centers = np.array([[0.2, 2.3], [-1.5, 2.3], [-2.8, 1.8], [-2.8, 2.8], [-2.8, 1.3]])
blob_std = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
X, _ = make_blobs(n_samples=2000, centers=blob_centers, cluster_std=blob_std,
                  random_state=7)
k = 5
rng = np.random.default_rng(42)
```

### Hints
1. Pick the initial centroids: use rng.choice to draw k distinct row indices (replace=False) and index X with them. Keep a copy named init_centroids for the Scikit-Learn check at the end.
2. Start a loop with a generous cap on the number of iterations, say 100.
3. Assignment step: compute the distance from every instance to every centroid. Broadcasting X[:, None, :] against centroids[None, :, :] gives an m × k × 2 array of differences; take np.linalg.norm along the last axis to get an m × k distance matrix.
4. Each instance's label is the index of its closest centroid: np.argmin along axis 1.
5. Update step: build the new centroids by taking, for each cluster j, the mean along axis 0 of the instances whose label is j.
6. If the new centroids are equal to the old ones (np.allclose), the algorithm has converged: break. Otherwise replace the centroids and loop again.
7. The inertia is the sum of squared distances between each instance and its own centroid. Index the centroids with the labels array to line each instance up with its centroid, subtract, square, and sum everything.
8. For the check, create KMeans with n_clusters=k, init=init_centroids and n_init=1, fit it on X, and print its inertia_.

### Solution
Each of the two steps can only lower the inertia or leave it unchanged: assigning an instance to a closer centroid lowers its squared distance, and the mean is the point that minimizes the sum of squared distances to a set of instances. Since the inertia cannot go below zero, the algorithm converges in a finite (usually small) number of iterations. What it converges to depends on the initial centroids, which is why KMeans supports several restarts through n_init and keeps the solution with the lowest inertia.

This version does not handle a cluster that ends up with no instances (its mean would be NaN). With centroids initialized on actual instances it rarely happens; Scikit-Learn handles it by relocating the empty cluster's centroid.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

blob_centers = np.array([[0.2, 2.3], [-1.5, 2.3], [-2.8, 1.8], [-2.8, 2.8], [-2.8, 1.3]])
blob_std = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
X, _ = make_blobs(n_samples=2000, centers=blob_centers, cluster_std=blob_std,
                  random_state=7)
k = 5
rng = np.random.default_rng(42)

init_centroids = X[rng.choice(len(X), size=k, replace=False)]
centroids = init_centroids.copy()
for iteration in range(1, 101):
    # Assign each instance to the closest centroid
    distances = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
    labels = distances.argmin(axis=1)
    # Move each centroid to the mean of its instances
    new_centroids = np.array([X[labels == j].mean(axis=0) for j in range(k)])
    if np.allclose(new_centroids, centroids):
        break
    centroids = new_centroids

inertia = np.square(X - centroids[labels]).sum()
print("Iterations:", iteration)
print("Centroids:")
print(centroids.round(3))
print("Inertia:", round(inertia, 3))

kmeans = KMeans(n_clusters=k, init=init_centroids, n_init=1).fit(X)
print("sklearn inertia with the same init:", round(kmeans.inertia_, 3))
```

Expected output: converges after 8 iterations to centroids near (-2.79, 2.80), (-1.47, 2.29), (-2.80, 1.30), (-2.80, 1.80) and (0.21, 2.26), with an inertia of 211.599, and Scikit-Learn reports the same inertia from the same starting centroids.

## 2. K-means++ initialization from scratch
Source: ours
Solution: ours

Write a function kmeans_plus_plus(X, k, rng) that returns k initial centroids chosen with the k-means++ procedure, and a function inertia(X, centroids) that returns the sum of squared distances from each instance to its closest centroid. Using the blobs in the starter and k = 5, compare k-means++ with plain random initialization over 50 different seeds: for each seed, compute the inertia of the initial centroids themselves (before any k-means iteration). Print the mean initial inertia for both methods.

### Starter
```python
import numpy as np
from sklearn.datasets import make_blobs

blob_centers = np.array([[0.2, 2.3], [-1.5, 2.3], [-2.8, 1.8], [-2.8, 2.8], [-2.8, 1.3]])
blob_std = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
X, _ = make_blobs(n_samples=2000, centers=blob_centers, cluster_std=blob_std,
                  random_state=7)
k = 5


def kmeans_plus_plus(X, k, rng):
    ...


def inertia(X, centroids):
    ...
```

### Hints
1. Both functions need the squared distance from every instance to its nearest centroid, so write a helper for it: broadcast X against the centroids to get an m × (number of centroids) matrix of squared distances, and take the minimum along axis 1.
2. inertia() is just the sum of that helper's output.
3. In kmeans_plus_plus(), pick the first centroid uniformly at random among the instances: draw one index with rng.integers and start a list of centroids with that row.
4. Loop until the list holds k centroids. Each time, compute D², the squared distance from every instance to the nearest centroid chosen so far.
5. Turn D² into a probability distribution by dividing it by its sum. Instances far from all existing centroids get a high probability; an instance that is already a centroid gets probability 0.
6. Draw the next centroid's index with rng.choice, passing those probabilities as p, and append that row to the list.
7. Return the list as an array.
8. For the comparison, loop over seeds 0 to 49. For each, create a default_rng with that seed, compute the inertia of the k-means++ centroids, then the inertia of k instances drawn uniformly without replacement.
9. Print the mean of each list of inertias.

### Solution
K-means++ spreads the initial centroids out. The first centroid is picked uniformly at random; each following one is an instance x⁽ⁱ⁾ picked with probability D(x⁽ⁱ⁾)² / ∑ⱼ D(x⁽ʲ⁾)², where D(x) is the distance from x to the nearest centroid already chosen. Well-separated starting centroids make it far less likely to miss a cluster or get stuck in a poor local optimum, so many fewer restarts are needed.

The initial inertia is a rough measure of how good a starting point is. KMeans uses init="k-means++" by default, in a greedy variant that samples several candidates at each step and keeps the best one.

```python
import numpy as np
from sklearn.datasets import make_blobs

blob_centers = np.array([[0.2, 2.3], [-1.5, 2.3], [-2.8, 1.8], [-2.8, 2.8], [-2.8, 1.3]])
blob_std = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
X, _ = make_blobs(n_samples=2000, centers=blob_centers, cluster_std=blob_std,
                  random_state=7)
k = 5


def sq_dist_to_nearest(X, centroids):
    diffs = X[:, None, :] - np.asarray(centroids)[None, :, :]
    return np.square(diffs).sum(axis=2).min(axis=1)


def kmeans_plus_plus(X, k, rng):
    centroids = [X[rng.integers(len(X))]]          # first one: uniformly at random
    while len(centroids) < k:
        d2 = sq_dist_to_nearest(X, centroids)      # D(x)² for every instance
        next_idx = rng.choice(len(X), p=d2 / d2.sum())
        centroids.append(X[next_idx])
    return np.array(centroids)


def inertia(X, centroids):
    return sq_dist_to_nearest(X, centroids).sum()


pp_inertias, random_inertias = [], []
for seed in range(50):
    rng = np.random.default_rng(seed)
    pp_inertias.append(inertia(X, kmeans_plus_plus(X, k, rng)))
    random_centroids = X[rng.choice(len(X), size=k, replace=False)]
    random_inertias.append(inertia(X, random_centroids))

print("Mean initial inertia, k-means++:", np.mean(pp_inertias).round(1))
print("Mean initial inertia, random:   ", np.mean(random_inertias).round(1))
```

Expected output: the mean initial inertia is about 503 with k-means++ against about 1322 with random initialization, so k-means++ starts roughly 2.6 times closer.

## 3. Silhouette score from scratch to choose k
Source: ours
Solution: ours

Write a function silhouette(X, labels) that returns the mean silhouette coefficient over all instances, using only NumPy. Then fit Scikit-Learn's KMeans (random_state=42) on the blobs in the starter for k = 2 to 8, and for each k print the inertia, your silhouette score, and Scikit-Learn's silhouette_score (they should agree). Finally print the k with the highest silhouette score.

### Starter
```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

blob_centers = np.array([[0.2, 2.3], [-1.5, 2.3], [-2.8, 1.8], [-2.8, 2.8], [-2.8, 1.3]])
blob_std = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
X, _ = make_blobs(n_samples=2000, centers=blob_centers, cluster_std=blob_std,
                  random_state=7)


def silhouette(X, labels):
    ...
```

### Hints
1. An instance's silhouette coefficient is (b − a) / max(a, b), where a is its mean distance to the other instances in its own cluster and b is its mean distance to the instances of the nearest other cluster.
2. Start by computing the full m × m matrix of distances between instances, by broadcasting X against itself and taking the norm along the last axis.
3. Build an m × k matrix whose column j holds each instance's mean distance to the instances of cluster j: for each cluster, select that cluster's columns of the distance matrix with a boolean mask and take the mean along axis 1.
4. That is right for b but slightly wrong for a: the mean over an instance's own cluster includes its distance to itself, which is 0. To get the mean over the other members, take the sum of distances to the own cluster and divide by the cluster size minus 1.
5. Pick out a for each instance: it is the entry of the corrected matrix in the column given by the instance's label (index with np.arange(m) and labels).
6. For b, overwrite each instance's own-cluster entry in the mean-distance matrix with infinity, then take the minimum along axis 1.
7. Return the mean of (b − a) / np.maximum(a, b).
8. In the main loop, fit KMeans for each k, print inertia_, your score on labels_, and silhouette_score(X, labels_). Store your scores so you can take the argmax at the end.

### Solution
The silhouette coefficient ranges from −1 to +1: close to +1 means the instance is well inside its own cluster and far from the others, close to 0 means it sits near a boundary, and close to −1 means it may be in the wrong cluster. Unlike the inertia, which keeps decreasing as k grows (so you can only look for an elbow), the mean silhouette score has a maximum you can pick.

Here k = 4 scores highest and k = 5 comes second, as in the book, where the silhouette diagram then tips the choice toward k = 5 because its clusters are more even in size. The inertia column shows the elbow at k = 4.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

blob_centers = np.array([[0.2, 2.3], [-1.5, 2.3], [-2.8, 1.8], [-2.8, 2.8], [-2.8, 1.3]])
blob_std = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
X, _ = make_blobs(n_samples=2000, centers=blob_centers, cluster_std=blob_std,
                  random_state=7)


def silhouette(X, labels):
    m = len(X)
    clusters = np.unique(labels)
    distances = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    # sums[i, j] = total distance from instance i to the instances of cluster j
    sums = np.stack([distances[:, labels == c].sum(axis=1) for c in clusters], axis=1)
    sizes = np.array([(labels == c).sum() for c in clusters])
    own = np.searchsorted(clusters, labels)        # column of each instance's cluster
    rows = np.arange(m)
    a = sums[rows, own] / (sizes[own] - 1)         # exclude the instance itself
    means = sums / sizes
    means[rows, own] = np.inf
    b = means.min(axis=1)                          # nearest other cluster
    return np.mean((b - a) / np.maximum(a, b))


scores = {}
for k in range(2, 9):
    kmeans = KMeans(n_clusters=k, random_state=42).fit(X)
    scores[k] = silhouette(X, kmeans.labels_)
    print(f"k={k}  inertia={kmeans.inertia_:8.1f}  silhouette={scores[k]:.4f}  "
          f"sklearn={silhouette_score(X, kmeans.labels_):.4f}")
print("Best k by silhouette score:", max(scores, key=scores.get))
```

Expected output: your score and Scikit-Learn's agree on every line. Silhouette scores for k = 2 to 8 are 0.5954, 0.5724, 0.6885, 0.6268, 0.5940, 0.6074, 0.5459, the inertia falls from 1149.9 to 127.1 with its elbow at k = 4 (261.8), and the best k by silhouette score is 4.

## 4. Semi-supervised learning with k-means: representatives and label propagation
Source: ours
Solution: ours

Reproduce the chapter's semi-supervised recipe on the digits dataset (1,797 images of 8 × 8 pixels; the first 1,400 are the training set, the rest the test set). Pretend only 50 training labels are available and print the test accuracy of a LogisticRegression (max_iter=10_000) in three settings:
1. trained on the first 50 training instances;
2. trained on 50 representative instances instead: cluster the training set into 50 clusters with KMeans (random_state=42) and take, for each cluster, the image closest to its centroid (look up its label in y_train, which stands for labeling it by hand);
3. trained on the whole training set after label propagation: give every training instance the label of its cluster's representative.

### Starter
```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

X_digits, y_digits = load_digits(return_X_y=True)
X_train, y_train = X_digits[:1400], y_digits[:1400]
X_test, y_test = X_digits[1400:], y_digits[1400:]
n_labeled = 50
```

### Hints
1. Baseline: create a LogisticRegression with max_iter=10_000, fit it on the first n_labeled training instances and their labels, and print its score() on the test set.
2. Create a KMeans with n_clusters=50 and random_state=42 and call fit_transform() on the training set. The result is a 1400 × 50 matrix: the distance from each instance to each centroid.
3. The representative of cluster j is the instance with the smallest distance in column j, so take np.argmin along axis 0. That gives 50 row indices.
4. Index X_train with those indices to get the representative images, and y_train to get their labels. In real life you would look at the 50 images and label them by hand.
5. Fit a new LogisticRegression on the 50 representatives and print its test score. Same number of labels as the baseline, but better chosen.
6. Label propagation: create an empty integer array with one entry per training instance. Loop over the 50 clusters; for each, set the entries where kmeans.labels_ equals the cluster index to that cluster's representative label.
7. Fit a third LogisticRegression on the full training set with the propagated labels and print its test score.
8. As a sanity check on the propagation itself, print the fraction of propagated labels that equal the true labels in y_train.

### Solution
With few labels, which instances are labeled matters a lot. Clustering the training set and labeling the instance closest to each centroid gives labels spread across every region of the data, instead of whichever instances happen to come first. Label propagation then copies each representative's label to the rest of its cluster, which turns 50 labels into 1,400 mostly correct ones.

The book goes one step further and drops the 1% of instances farthest from their centroid before training, since those are the most likely to carry a wrong propagated label. Finding the representatives is the argmin trick: KMeans.transform() gives distances to every centroid, and one argmin per column picks the closest instance.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

X_digits, y_digits = load_digits(return_X_y=True)
X_train, y_train = X_digits[:1400], y_digits[:1400]
X_test, y_test = X_digits[1400:], y_digits[1400:]
n_labeled = 50

# 1. Baseline: the first 50 instances
log_reg = LogisticRegression(max_iter=10_000)
log_reg.fit(X_train[:n_labeled], y_train[:n_labeled])
print("First 50 instances:     ", round(log_reg.score(X_test, y_test), 4))

# 2. 50 representative instances, one per cluster
k = 50
kmeans = KMeans(n_clusters=k, random_state=42)
X_digits_dist = kmeans.fit_transform(X_train)        # shape [m, k]
representative_idx = X_digits_dist.argmin(axis=0)    # closest instance per cluster
X_representative = X_train[representative_idx]
y_representative = y_train[representative_idx]       # "labeled by hand"

log_reg = LogisticRegression(max_iter=10_000)
log_reg.fit(X_representative, y_representative)
print("50 representatives:     ", round(log_reg.score(X_test, y_test), 4))

# 3. Propagate each representative's label to its whole cluster
y_train_propagated = np.empty(len(X_train), dtype=np.int64)
for i in range(k):
    y_train_propagated[kmeans.labels_ == i] = y_representative[i]

log_reg = LogisticRegression(max_iter=10_000)
log_reg.fit(X_train, y_train_propagated)
print("After label propagation:", round(log_reg.score(X_test, y_test), 4))
print("Propagated labels that are correct:", round((y_train_propagated == y_train).mean(), 4))
```

Expected output: about 0.758 with the first 50 instances, 0.834 with the 50 representatives and 0.869 after label propagation, with about 95% of the propagated labels correct. The exact figures depend on the Scikit-Learn version (the book reports 74.8%, 84.9% and 89.4%).

## 5. DBSCAN from scratch
Source: ours
Solution: ours

Implement DBSCAN with NumPy and run it on the moons dataset in the starter with eps = 0.05 and min_samples = 5. Produce a labels array with one cluster index per instance (0, 1, 2, ... in the order the clusters are discovered, and −1 for anomalies) and a boolean array marking the core instances. Print the number of clusters, the number of core instances and the number of anomalies, then check against Scikit-Learn's DBSCAN: print whether your labels are identical to its labels_ and whether your core instances match its core_sample_indices_.

### Starter
```python
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons

X, _ = make_moons(n_samples=1000, noise=0.05, random_state=42)
eps, min_samples = 0.05, 5
m = len(X)
```

### Hints
1. Compute the m × m matrix of distances between all pairs of instances (broadcast X against itself and take the norm along the last axis).
2. An instance's ε-neighborhood is the set of instances within distance eps of it, itself included. Comparing the distance matrix with eps (less than or equal) gives a boolean m × m matrix whose row i is the neighborhood of instance i.
3. A core instance has at least min_samples instances in its neighborhood. Sum the boolean matrix along axis 1 and compare with min_samples to get the boolean array is_core.
4. Create the labels array filled with −1: everything is an anomaly until a cluster claims it. Keep a counter for the current cluster index, starting at 0.
5. Loop over the instances in order. Skip any instance that is not a core instance or that already has a label: only an unvisited core instance can start a new cluster.
6. When you find one, give it the current cluster index and put it in a list that serves as a stack of instances to expand.
7. While the stack is not empty, pop an instance and look at all the instances in its neighborhood (np.flatnonzero of its row in the boolean matrix). Each neighbor that still has label −1 joins the cluster.
8. If the neighbor that just joined is itself a core instance, push it on the stack so its own neighborhood gets explored too. That is how a chain of neighboring core instances forms a single cluster. A non-core neighbor joins the cluster but is not expanded: it is a border instance.
9. When the stack is empty the cluster is complete; increment the cluster counter and continue the outer loop.
10. Instances still labeled −1 at the end are anomalies: they are not core instances and have no core instance in their neighborhood.
11. For the check, fit DBSCAN with the same eps and min_samples, compare its labels_ with yours using np.array_equal, and compare np.flatnonzero(is_core) with its core_sample_indices_.

### Solution
For each instance, DBSCAN counts how many instances lie within a distance ε. An instance with at least min_samples instances in its neighborhood, itself included, is a core instance: it sits in a dense region. Every instance in a core instance's neighborhood joins that core instance's cluster, and since neighborhoods can contain other core instances, a chain of neighboring core instances forms a single cluster. Anything that is neither a core instance nor in the neighborhood of one is an anomaly.

The dense distance matrix makes this O(m²) in memory, which is fine for 1,000 points (Scikit-Learn uses a tree-based neighbor search instead). Scanning the instances in index order and numbering clusters as they are found is also what Scikit-Learn does, so the labels come out identical, not just equivalent up to renaming. With eps = 0.05 the two moons break into several clusters and quite a few anomalies; eps = 0.2 gives the two clean moons.

```python
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons

X, _ = make_moons(n_samples=1000, noise=0.05, random_state=42)
eps, min_samples = 0.05, 5
m = len(X)

distances = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
in_neighborhood = distances <= eps                    # row i: ε-neighborhood of i
is_core = in_neighborhood.sum(axis=1) >= min_samples  # the count includes i itself

labels = np.full(m, -1)
cluster = 0
for i in range(m):
    if not is_core[i] or labels[i] != -1:
        continue
    labels[i] = cluster                               # a new cluster starts here
    stack = [i]
    while stack:
        j = stack.pop()
        for neighbor in np.flatnonzero(in_neighborhood[j]):
            if labels[neighbor] == -1:
                labels[neighbor] = cluster
                if is_core[neighbor]:                 # only core instances spread
                    stack.append(neighbor)
    cluster += 1

print("Clusters:", cluster)
print("Core instances:", is_core.sum())
print("Anomalies:", (labels == -1).sum())

dbscan = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
print("Same labels as sklearn:", np.array_equal(labels, dbscan.labels_))
print("Same core instances:", np.array_equal(np.flatnonzero(is_core),
                                             dbscan.core_sample_indices_))
```

Expected output: 7 clusters, 808 core instances, 77 anomalies, then True and True.

## 6. Expectation-maximization for a Gaussian mixture from scratch
Source: ours
Solution: ours

Implement the EM algorithm for a Gaussian mixture model with NumPy (SciPy's multivariate_normal may be used for the Gaussian density) and fit k = 3 clusters to the dataset in the starter: 1,250 points from three Gaussians, two of them stretched and tilted. Initialize the means on 3 instances drawn with the starter's rng, the covariances to the identity matrix, and the weights to 1/3 each. Alternate expectation and maximization steps until the mean log-likelihood per instance improves by less than 1e-6. Print the number of iterations, the weights, the means, and the final mean log-likelihood, then print the weights and the score() of Scikit-Learn's GaussianMixture(n_components=3, n_init=10, random_state=42) for comparison.

### Starter
```python
import numpy as np
from scipy.stats import multivariate_normal
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

X1, _ = make_blobs(n_samples=1000, centers=((4, -4), (0, 0)), random_state=42)
X1 = X1.dot(np.array([[0.374, 0.95], [0.732, 0.598]]))
X2, _ = make_blobs(n_samples=250, centers=1, random_state=42)
X2 = X2 + [6, -8]
X = np.r_[X1, X2]

k = 3
m, n = X.shape
rng = np.random.default_rng(42)
```

### Hints
1. Initialize the parameters: weights as an array of k values equal to 1/k, means as k rows of X picked with rng.choice without replacement, and covariances as an array of k identity matrices (shape k × n × n).
2. Keep the previous mean log-likelihood in a variable, starting at minus infinity, and loop for at most a few hundred iterations.
3. Expectation step, part 1: build an m × k matrix whose column j is the cluster's weight times the Gaussian density of every instance under cluster j's current mean and covariance (multivariate_normal.pdf takes X, mean and cov).
4. The sum of each row of that matrix is the mixture's density at that instance. The mean of the log of those row sums is the mean log-likelihood per instance; it is what score() returns in Scikit-Learn.
5. Expectation step, part 2: divide each row by its sum. The result is the responsibilities: for each instance, the probability that it belongs to each cluster. Each row now sums to 1.
6. Check convergence: if the log-likelihood improved by less than 1e-6 since the previous iteration, stop; otherwise remember it.
7. Maximization step: the effective number of instances in each cluster is the column sum of the responsibilities. The new weights are those sums divided by m.
8. The new means are responsibility-weighted averages of the instances: the transposed responsibilities matrix-multiplied by X, divided by the column sums.
9. For each cluster's new covariance, subtract the cluster's new mean from X, multiply each row of differences by that instance's responsibility, matrix-multiply the transposed result by the unweighted differences, and divide by the cluster's column sum. Add a tiny value such as 1e-6 to the diagonal for numerical safety (Scikit-Learn's reg_covar does the same).
10. After the loop, print the results. Then fit GaussianMixture with n_components=3, n_init=10 and random_state=42, and print its weights_ and its score(X). The clusters may come out in a different order, so sort both sets of weights before comparing.

### Solution
EM alternates two steps. The expectation step uses the current parameters to estimate, for each instance, the probability that it belongs to each cluster: the responsibilities, which are each cluster's weighted density divided by the total density. The maximization step updates each cluster's weight ϕ⁽ʲ⁾, mean μ⁽ʲ⁾ and covariance matrix Σ⁽ʲ⁾ using all the instances, each weighted by the cluster's responsibility for it. It is k-means with soft assignments, and with clusters that have a shape and a size as well as a center.

Each iteration can only increase the likelihood, so the mean log-likelihood is a natural convergence test. Like k-means, EM can converge to a poor local optimum depending on the initialization, which is why GaussianMixture has n_init. The data was generated with weights 0.4, 0.4 and 0.2.

```python
import numpy as np
from scipy.stats import multivariate_normal
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

X1, _ = make_blobs(n_samples=1000, centers=((4, -4), (0, 0)), random_state=42)
X1 = X1.dot(np.array([[0.374, 0.95], [0.732, 0.598]]))
X2, _ = make_blobs(n_samples=250, centers=1, random_state=42)
X2 = X2 + [6, -8]
X = np.r_[X1, X2]

k = 3
m, n = X.shape
rng = np.random.default_rng(42)

weights = np.full(k, 1 / k)
means = X[rng.choice(m, size=k, replace=False)]
covariances = np.array([np.eye(n) for _ in range(k)])

previous_log_likelihood = -np.inf
for iteration in range(1, 501):
    # Expectation step: each cluster's responsibility for each instance
    weighted_pdf = np.stack([weights[j] * multivariate_normal.pdf(X, means[j], covariances[j])
                             for j in range(k)], axis=1)          # shape [m, k]
    density = weighted_pdf.sum(axis=1, keepdims=True)
    responsibilities = weighted_pdf / density
    log_likelihood = np.log(density).mean()
    if log_likelihood - previous_log_likelihood < 1e-6:
        break
    previous_log_likelihood = log_likelihood

    # Maximization step: update the parameters, weighting instances by responsibility
    totals = responsibilities.sum(axis=0)                         # shape [k]
    weights = totals / m
    means = responsibilities.T @ X / totals[:, None]
    for j in range(k):
        diff = X - means[j]
        covariances[j] = (responsibilities[:, j, None] * diff).T @ diff / totals[j]
        covariances[j] += 1e-6 * np.eye(n)

print("Iterations:", iteration)
print("Weights:", weights.round(3))
print("Means:")
print(means.round(3))
print("Mean log-likelihood:", log_likelihood.round(4))

gm = GaussianMixture(n_components=3, n_init=10, random_state=42).fit(X)
print("sklearn weights:", np.sort(gm.weights_).round(3), "| ours sorted:", np.sort(weights).round(3))
print("sklearn score:", round(gm.score(X), 4))
```

Expected output: converges in 40 iterations to weights of about 0.396, 0.204 and 0.400, means near (0.07, 0.10), (3.46, 1.04) and (-1.41, 1.43), and a mean log-likelihood of -3.227. Scikit-Learn gives sorted weights 0.21, 0.39, 0.40 and a score of -3.2274.

## 7. BIC and AIC by hand to choose the number of Gaussians
Source: ours
Solution: ours

Using the same dataset as the previous problem, fit a GaussianMixture (n_init=10, random_state=42, default full covariances) for each k from 1 to 6, and compute the BIC and the AIC yourself from their definitions: count the model's learned parameters and get the maximized log-likelihood from the model's score() method. Print your BIC and AIC for each k next to the values returned by the model's bic() and aic() methods, then print the k that minimizes each criterion.

### Starter
```python
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

X1, _ = make_blobs(n_samples=1000, centers=((4, -4), (0, 0)), random_state=42)
X1 = X1.dot(np.array([[0.374, 0.95], [0.732, 0.598]]))
X2, _ = make_blobs(n_samples=250, centers=1, random_state=42)
X2 = X2 + [6, -8]
X = np.r_[X1, X2]
m, n = X.shape
```

### Hints
1. The definitions are BIC = log(m)·p − 2·log(L̂) and AIC = 2p − 2·log(L̂), where m is the number of instances, p the number of parameters learned by the model, and L̂ the maximized value of the likelihood.
2. Loop over k from 1 to 6 and fit a GaussianMixture with n_components=k, n_init=10 and random_state=42.
3. score(X) returns the mean log-likelihood per instance, so the total log-likelihood log(L̂) is score(X) times m.
4. Count the parameters. The weights: k of them, but they must sum to 1, so only k − 1 are free.
5. The means: k vectors of n values each, so k·n.
6. The covariances: each is an n × n symmetric matrix, which has n(n + 1)/2 free values, so k·n(n + 1)/2 in total with full covariance matrices.
7. Add the three counts to get p, then apply the two formulas.
8. Print your values next to gm.bic(X) and gm.aic(X); they should be identical.
9. Store the values in lists so that at the end you can use np.argmin (plus 1, since k starts at 1) to report the best k for each criterion.

### Solution
Both criteria reward a good fit, through the maximized likelihood, and penalize the number of parameters. BIC's penalty grows with the number of instances, so it tends to pick simpler models than AIC. Lower is better.

For this dataset with k = 3 the count is 2 free weights, 3 × 2 mean values and 3 × 3 covariance values, 17 parameters in total. Both criteria are lowest at k = 3, the true number of Gaussians.

```python
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

X1, _ = make_blobs(n_samples=1000, centers=((4, -4), (0, 0)), random_state=42)
X1 = X1.dot(np.array([[0.374, 0.95], [0.732, 0.598]]))
X2, _ = make_blobs(n_samples=250, centers=1, random_state=42)
X2 = X2 + [6, -8]
X = np.r_[X1, X2]
m, n = X.shape

bics, aics = [], []
for k in range(1, 7):
    gm = GaussianMixture(n_components=k, n_init=10, random_state=42).fit(X)
    log_likelihood = gm.score(X) * m          # score() is the mean per instance
    n_params_for_weights = k - 1              # the weights sum to 1
    n_params_for_means = k * n
    n_params_for_covariances = k * n * (n + 1) // 2
    p = n_params_for_weights + n_params_for_means + n_params_for_covariances
    bic = np.log(m) * p - 2 * log_likelihood
    aic = 2 * p - 2 * log_likelihood
    bics.append(bic)
    aics.append(aic)
    print(f"k={k}  p={p:2d}  BIC={bic:8.2f} (sklearn {gm.bic(X):8.2f})  "
          f"AIC={aic:8.2f} (sklearn {gm.aic(X):8.2f})")

print("Best k by BIC:", np.argmin(bics) + 1, "| best k by AIC:", np.argmin(aics) + 1)
```

Expected output: your BIC and AIC equal Scikit-Learn's on every line. p goes 5, 11, 17, 23, 29, 35; the BIC is 9330.42, 8971.20, 8189.73, 8229.60, 8273.88, 8312.00 and the AIC is 9304.76, 8914.76, 8102.51, 8111.58, 8125.09, 8132.41, so both pick k = 3.

## 8. Cluster the Olivetti faces with k-means
Source: book exercise 10
Solution: author

The classic Olivetti faces dataset contains 400 grayscale 64 × 64–pixel images of faces. Each image is flattened to a 1D vector of size 4,096. Forty different people were photographed (10 times each), and the usual task is to train a model that can predict which person is represented in each picture. Load the dataset using the sklearn.datasets.fetch_olivetti_faces() function, then split it into a training set, a validation set, and a test set (note that the dataset is already scaled between 0 and 1). Since the dataset is quite small, you will probably want to use stratified sampling to ensure that there are the same number of images per person in each set. Next, cluster the images using k-means, and ensure that you have a good number of clusters (using one of the techniques discussed in this chapter). Visualize the clusters: do you see similar faces in each cluster?

Concretely: hold out 40 images for the test set and 80 for the validation set, reduce the training set with PCA (99% of the variance) to speed things up, fit k-means for k = 5, 10, ..., 145, and pick k with the silhouette score. Print the three set shapes, the number of PCA dimensions and the best k; plot the silhouette score and the inertia against k; and draw the faces of the first 8 clusters, each face titled with its person's number.

### Starter
```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedShuffleSplit

olivetti = fetch_olivetti_faces()
```

### Hints
1. Create a StratifiedShuffleSplit with n_splits=1, test_size=40 and random_state=42. Its split() method takes the data and the targets and yields pairs of index arrays; take the first (and only) pair with next(). Stratifying on the target puts exactly one image of each person in the test set.
2. Use the two index arrays to build X_train_valid, y_train_valid, X_test and y_test.
3. Repeat with a second StratifiedShuffleSplit (test_size=80, random_state=43) on the train-and-validation part to carve out the validation set: two images per person, leaving seven per person for training.
4. Print the shapes of the three sets: 280, 80 and 40 images.
5. Fit a PCA that preserves 99% of the variance (pass 0.99) on the training set with fit_transform(), and only transform() the validation and test sets. Print n_components_.
6. Loop over k in range(5, 150, 5): for each, fit a KMeans with random_state=42 on the PCA-reduced training set and keep the fitted model in a list.
7. Compute the silhouette score of each model with silhouette_score, passing the reduced training set and the model's labels_.
8. The best k is the one with the highest silhouette score: find its position with np.argmax and look up k and the model at that position.
9. Plot the silhouette scores against k and mark the best one; in a second figure plot each model's inertia_ against k. Notice whether the inertia curve has a usable elbow.
10. Write a plot_faces(faces, labels, n_cols=5) function: reshape the faces to 64 × 64, compute how many rows are needed, create a figure, and for each face add a subplot, show it with imshow in gray, turn the axis off and use its label as the title.
11. Loop over the first 8 cluster indices. For each, build a boolean mask from the best model's labels_, select that cluster's faces from X_train (the original pixels, not the PCA output) and their targets from y_train, and call plot_faces().

### Solution
The author's solution, condensed; the only changes are that the faces of the first 8 clusters are drawn instead of all of them, and the figures get titles. The best number of clusters by silhouette score is quite high. You might have expected it to be 40, since there are 40 different people in the pictures, but the same person may look quite different in different pictures (with or without glasses, or simply shifted left or right). The inertia diagram has no obvious elbow, so the silhouette score decides.

Looking at the clusters, the author finds that about 2 out of 3 are useful: they contain at least 2 pictures, all of the same person. The rest have one or more intruders, or just a single picture. Clustering images this way may be too imprecise to be directly useful when training a model, but it can be tremendously useful when labeling images in a new dataset.

```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedShuffleSplit

olivetti = fetch_olivetti_faces()

strat_split = StratifiedShuffleSplit(n_splits=1, test_size=40, random_state=42)
train_valid_idx, test_idx = next(strat_split.split(olivetti.data,
                                                   olivetti.target))
X_train_valid = olivetti.data[train_valid_idx]
y_train_valid = olivetti.target[train_valid_idx]
X_test = olivetti.data[test_idx]
y_test = olivetti.target[test_idx]

strat_split = StratifiedShuffleSplit(n_splits=1, test_size=80, random_state=43)
train_idx, valid_idx = next(strat_split.split(X_train_valid, y_train_valid))
X_train = X_train_valid[train_idx]
y_train = y_train_valid[train_idx]
X_valid = X_train_valid[valid_idx]
y_valid = y_train_valid[valid_idx]

print(X_train.shape, y_train.shape)
print(X_valid.shape, y_valid.shape)
print(X_test.shape, y_test.shape)

# To speed things up, reduce the data's dimensionality using PCA
pca = PCA(0.99)
X_train_pca = pca.fit_transform(X_train)
X_valid_pca = pca.transform(X_valid)
X_test_pca = pca.transform(X_test)
print("PCA dimensions:", pca.n_components_)

k_range = range(5, 150, 5)
kmeans_per_k = []
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_train_pca)
    kmeans_per_k.append(kmeans)

silhouette_scores = [silhouette_score(X_train_pca, model.labels_)
                     for model in kmeans_per_k]
best_index = np.argmax(silhouette_scores)
best_k = k_range[best_index]
best_score = silhouette_scores[best_index]
print("Best k:", best_k, "with silhouette score", round(float(best_score), 4))

plt.figure(figsize=(8, 3))
plt.plot(k_range, silhouette_scores, "bo-")
plt.xlabel("$k$")
plt.ylabel("Silhouette score")
plt.plot(best_k, best_score, "rs")
plt.grid()

inertias = [model.inertia_ for model in kmeans_per_k]
best_inertia = inertias[best_index]
plt.figure(figsize=(8, 3.5))
plt.plot(k_range, inertias, "bo-")
plt.xlabel("$k$")
plt.ylabel("Inertia")
plt.plot(best_k, best_inertia, "rs")
plt.grid()

best_model = kmeans_per_k[best_index]


def plot_faces(faces, labels, n_cols=5):
    faces = faces.reshape(-1, 64, 64)
    n_rows = (len(faces) - 1) // n_cols + 1
    plt.figure(figsize=(n_cols, n_rows * 1.1))
    for index, (face, label) in enumerate(zip(faces, labels)):
        plt.subplot(n_rows, n_cols, index + 1)
        plt.imshow(face, cmap="gray")
        plt.axis("off")
        plt.title(label)


for cluster_id in np.unique(best_model.labels_)[:8]:
    in_cluster = best_model.labels_ == cluster_id
    faces = X_train[in_cluster]
    labels = y_train[in_cluster]
    print("Cluster", cluster_id, "contains people", labels)
    plot_faces(faces, labels)
```

Expected output: the set shapes are (280, 4096), (80, 4096) and (40, 4096), PCA keeps 199 dimensions, and the best k is 75 with a silhouette score of about 0.215. Most of the 8 clusters drawn hold a single person (for example cluster 1 is four pictures of person 20), while cluster 0 mixes persons 38 and 28 and cluster 6 mixes persons 37, 12 and 2.

## 9. K-means as preprocessing for classifying the Olivetti faces
Source: book exercise 11
Solution: author

Continuing with the Olivetti faces dataset, train a classifier to predict which person is represented in each picture, and evaluate it on the validation set. Next, use k-means as a dimensionality reduction tool, and train a classifier on the reduced set. Search for the number of clusters that allows the classifier to get the best performance: what performance can you reach? What if you append the features from the reduced set to the original features (again, searching for the best number of clusters)?

This problem runs on its own: the starter repeats the split and the PCA reduction from the previous problem. Use a RandomForestClassifier with 150 trees (random_state=42) as the classifier, working on the PCA-reduced images. Print its validation accuracy on the PCA features, on the distances to the centroids of a 75-cluster KMeans (the number of clusters found in the previous problem), for a pipeline of KMeans then random forest with k = 5, 10, ..., 145, and on the PCA features with the 75 cluster distances appended.

### Starter
```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline

# From exercise 10: stratified split into 280 / 80 / 40 images, then PCA
olivetti = fetch_olivetti_faces()
strat_split = StratifiedShuffleSplit(n_splits=1, test_size=40, random_state=42)
train_valid_idx, test_idx = next(strat_split.split(olivetti.data, olivetti.target))
X_train_valid, y_train_valid = olivetti.data[train_valid_idx], olivetti.target[train_valid_idx]
X_test, y_test = olivetti.data[test_idx], olivetti.target[test_idx]
strat_split = StratifiedShuffleSplit(n_splits=1, test_size=80, random_state=43)
train_idx, valid_idx = next(strat_split.split(X_train_valid, y_train_valid))
X_train, y_train = X_train_valid[train_idx], y_train_valid[train_idx]
X_valid, y_valid = X_train_valid[valid_idx], y_train_valid[valid_idx]

pca = PCA(0.99)
X_train_pca = pca.fit_transform(X_train)
X_valid_pca = pca.transform(X_valid)
X_test_pca = pca.transform(X_test)

k_range = range(5, 150, 5)
best_model = KMeans(n_clusters=75, random_state=42).fit(X_train_pca)
```

### Hints
1. Baseline: create a RandomForestClassifier with n_estimators=150 and random_state=42, fit it on the PCA-reduced training set, and print its score() on the PCA-reduced validation set.
2. K-means as dimensionality reduction: call best_model.transform() on the reduced training, validation and test sets. Each image is now described by its distances to the 75 centroids.
3. Fit a new random forest on those distance features and print its validation score.
4. To search for a better number of clusters you do not need GridSearchCV: there is already a validation set and only one hyperparameter, so a plain loop over k_range is simpler.
5. Inside the loop, build a pipeline with make_pipeline: a KMeans with that number of clusters (random_state=42) followed by a random forest. When a KMeans is a pipeline step, its transform() output (the distances) is what the next step receives.
6. Fit the pipeline on the PCA-reduced training set and print k and the pipeline's validation score.
7. For the last question, concatenate the PCA features and the 75 distance features side by side with np.c_, for the training, validation and test sets.
8. Fit one more random forest on the extended training set and print its validation score.

### Solution
The author's solution, condensed. The random forest on the PCA features is the reference. Replacing the features with the distances to the cluster centroids makes things clearly worse, and tuning the number of clusters does not rescue it: the author never gets beyond 80% validation accuracy. The distances to the cluster centroids are not as informative as the original images.

Appending the cluster features to the PCA features is a bit better than the cluster features alone, but still worse than without them. The clusters are not useful to directly train a classifier in this case (but they can still help when labeling new training instances).

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline

# From exercise 10: stratified split into 280 / 80 / 40 images, then PCA
olivetti = fetch_olivetti_faces()
strat_split = StratifiedShuffleSplit(n_splits=1, test_size=40, random_state=42)
train_valid_idx, test_idx = next(strat_split.split(olivetti.data, olivetti.target))
X_train_valid, y_train_valid = olivetti.data[train_valid_idx], olivetti.target[train_valid_idx]
X_test, y_test = olivetti.data[test_idx], olivetti.target[test_idx]
strat_split = StratifiedShuffleSplit(n_splits=1, test_size=80, random_state=43)
train_idx, valid_idx = next(strat_split.split(X_train_valid, y_train_valid))
X_train, y_train = X_train_valid[train_idx], y_train_valid[train_idx]
X_valid, y_valid = X_train_valid[valid_idx], y_train_valid[valid_idx]

pca = PCA(0.99)
X_train_pca = pca.fit_transform(X_train)
X_valid_pca = pca.transform(X_valid)
X_test_pca = pca.transform(X_test)

k_range = range(5, 150, 5)
best_model = KMeans(n_clusters=75, random_state=42).fit(X_train_pca)

clf = RandomForestClassifier(n_estimators=150, random_state=42)
clf.fit(X_train_pca, y_train)
print("PCA features:", clf.score(X_valid_pca, y_valid))

X_train_reduced = best_model.transform(X_train_pca)
X_valid_reduced = best_model.transform(X_valid_pca)
X_test_reduced = best_model.transform(X_test_pca)

clf = RandomForestClassifier(n_estimators=150, random_state=42)
clf.fit(X_train_reduced, y_train)
print("Distances to 75 centroids:", clf.score(X_valid_reduced, y_valid))

for n_clusters in k_range:
    pipeline = make_pipeline(
        KMeans(n_clusters=n_clusters, random_state=42),
        RandomForestClassifier(n_estimators=150, random_state=42)
    )
    pipeline.fit(X_train_pca, y_train)
    print(n_clusters, pipeline.score(X_valid_pca, y_valid))

X_train_extended = np.c_[X_train_pca, X_train_reduced]
X_valid_extended = np.c_[X_valid_pca, X_valid_reduced]
X_test_extended = np.c_[X_test_pca, X_test_reduced]

clf = RandomForestClassifier(n_estimators=150, random_state=42)
clf.fit(X_train_extended, y_train)
print("PCA features + distances:", clf.score(X_valid_extended, y_valid))
```

Expected output: 0.9375 on the PCA features, 0.7375 on the distances to 75 centroids, between 0.40 (k = 5) and a best of 0.80 (k = 140) in the search, and 0.85 with the distances appended to the PCA features.

## 10. A Gaussian mixture model for the Olivetti faces
Source: book exercise 12
Solution: author

Train a Gaussian mixture model on the Olivetti faces dataset. To speed up the algorithm, you should probably reduce the dataset's dimensionality (e.g., use PCA, preserving 99% of the variance). Use the model to generate some new faces (using the sample() method), and visualize them (if you used PCA, you will need to use its inverse_transform() method). Try to modify some images (e.g., rotate, flip, darken) and see if the model can detect the anomalies (i.e., compare the output of the score_samples() method for normal images and for anomalies).

This problem runs on its own: the starter repeats the training split, the PCA reduction and the plot_faces() function from exercise 10. Fit a GaussianMixture with 40 components (random_state=42), generate and plot 20 new faces, build 10 modified faces from the training set (4 rotated, 3 flipped, 3 darkened), plot them, and print score_samples() for the modified faces and for the first 10 training faces.

### Starter
```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedShuffleSplit

# From exercise 10: the 280-image training set, PCA, and plot_faces()
olivetti = fetch_olivetti_faces()
strat_split = StratifiedShuffleSplit(n_splits=1, test_size=40, random_state=42)
train_valid_idx, test_idx = next(strat_split.split(olivetti.data, olivetti.target))
X_train_valid, y_train_valid = olivetti.data[train_valid_idx], olivetti.target[train_valid_idx]
strat_split = StratifiedShuffleSplit(n_splits=1, test_size=80, random_state=43)
train_idx, valid_idx = next(strat_split.split(X_train_valid, y_train_valid))
X_train, y_train = X_train_valid[train_idx], y_train_valid[train_idx]

pca = PCA(0.99)
X_train_pca = pca.fit_transform(X_train)


def plot_faces(faces, labels, n_cols=5):
    faces = faces.reshape(-1, 64, 64)
    n_rows = (len(faces) - 1) // n_cols + 1
    plt.figure(figsize=(n_cols, n_rows * 1.1))
    for index, (face, label) in enumerate(zip(faces, labels)):
        plt.subplot(n_rows, n_cols, index + 1)
        plt.imshow(face, cmap="gray")
        plt.axis("off")
        plt.title(label)
```

### Hints
1. Create a GaussianMixture with n_components=40 and random_state=42 and fit it on the PCA-reduced training set (fit_predict() also returns each image's cluster).
2. Call the model's sample() method with n_samples=20. It returns two arrays: the generated instances, which live in the PCA space, and the index of the Gaussian each one was drawn from.
3. Map the generated instances back to pixel space with the PCA's inverse_transform(), and show them with plot_faces(), using the component indices as titles.
4. Rotated faces: take the first 4 training images, reshape them to 64 × 64, and swap the two image axes with np.transpose (axes 0, 2, 1), which turns each face on its side. Reshape back to 4,096 values per row.
5. Flipped faces: take the first 3 training images, reshape to 64 × 64, and reverse the order of the rows with a step of −1 on the second axis, which turns them upside down. Reshape back.
6. Darkened faces: copy the first 3 training images and multiply the pixel values by 0.3 (the author leaves the very first and last pixel untouched by slicing columns 1 to −1).
7. Stack the three groups into one array of 10 bad faces with np.r_, concatenate the matching targets, and plot them.
8. The mixture model works in PCA space, so run the bad faces through pca.transform() first.
9. Print gm.score_samples() for the transformed bad faces, then for the first 10 rows of the reduced training set, and compare the magnitudes. score_samples() returns the log of the probability density at each instance.

### Solution
The author's solution, condensed. A Gaussian mixture is a generative model, so sample() produces new points in the 199-dimensional PCA space, and inverse_transform() turns them back into images that look like plausible, slightly blurry faces.

For anomaly detection, the modified faces all get an astronomically low log density, tens of millions below zero, while the training faces score around +1,000: the bad faces are all considered highly unlikely by the Gaussian mixture model. The gap is so wide that any reasonable density threshold separates them.

```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedShuffleSplit

# From exercise 10: the 280-image training set, PCA, and plot_faces()
olivetti = fetch_olivetti_faces()
strat_split = StratifiedShuffleSplit(n_splits=1, test_size=40, random_state=42)
train_valid_idx, test_idx = next(strat_split.split(olivetti.data, olivetti.target))
X_train_valid, y_train_valid = olivetti.data[train_valid_idx], olivetti.target[train_valid_idx]
strat_split = StratifiedShuffleSplit(n_splits=1, test_size=80, random_state=43)
train_idx, valid_idx = next(strat_split.split(X_train_valid, y_train_valid))
X_train, y_train = X_train_valid[train_idx], y_train_valid[train_idx]

pca = PCA(0.99)
X_train_pca = pca.fit_transform(X_train)


def plot_faces(faces, labels, n_cols=5):
    faces = faces.reshape(-1, 64, 64)
    n_rows = (len(faces) - 1) // n_cols + 1
    plt.figure(figsize=(n_cols, n_rows * 1.1))
    for index, (face, label) in enumerate(zip(faces, labels)):
        plt.subplot(n_rows, n_cols, index + 1)
        plt.imshow(face, cmap="gray")
        plt.axis("off")
        plt.title(label)


gm = GaussianMixture(n_components=40, random_state=42)
y_pred = gm.fit_predict(X_train_pca)

# Generate new faces
n_gen_faces = 20
gen_faces_reduced, y_gen_faces = gm.sample(n_samples=n_gen_faces)
gen_faces = pca.inverse_transform(gen_faces_reduced)
plot_faces(gen_faces, y_gen_faces)

# Build some anomalies: rotated, flipped and darkened faces
n_rotated = 4
rotated = np.transpose(X_train[:n_rotated].reshape(-1, 64, 64), axes=[0, 2, 1])
rotated = rotated.reshape(-1, 64*64)
y_rotated = y_train[:n_rotated]

n_flipped = 3
flipped = X_train[:n_flipped].reshape(-1, 64, 64)[:, ::-1]
flipped = flipped.reshape(-1, 64*64)
y_flipped = y_train[:n_flipped]

n_darkened = 3
darkened = X_train[:n_darkened].copy()
darkened[:, 1:-1] *= 0.3
y_darkened = y_train[:n_darkened]

X_bad_faces = np.r_[rotated, flipped, darkened]
y_bad = np.concatenate([y_rotated, y_flipped, y_darkened])
plot_faces(X_bad_faces, y_bad)

X_bad_faces_pca = pca.transform(X_bad_faces)
np.set_printoptions(precision=3)
print("Modified faces:")
print(gm.score_samples(X_bad_faces_pca))
print("Training faces:")
print(gm.score_samples(X_train_pca[:10]))
```

Expected output: the modified faces score between about -1.4e+07 and -9.6e+07, while the training faces score between about 1048 and 1171. The first figure shows 20 generated faces and the second the 10 modified ones. NumPy may print a RuntimeWarning about the covariance not being positive-semidefinite during sample(); it is harmless here.

## 11. PCA reconstruction error for anomaly detection on the Olivetti faces
Source: book exercise 13
Solution: author

Some dimensionality reduction techniques can also be used for anomaly detection. For example, take the Olivetti faces dataset and reduce it with PCA, preserving 99% of the variance. Then compute the reconstruction error for each image. Next, take some of the modified images you built in the previous exercise and look at their reconstruction error: notice how much larger it is. If you plot a reconstructed image, you will see why: it tries to reconstruct a normal face.

This problem runs on its own: the starter repeats the training split, the PCA, the plot_faces() function and the 10 modified faces from the previous problems. Write a function reconstruction_errors(pca, X) that returns each image's mean squared reconstruction error, print its mean over the training faces and over the modified faces, and plot the modified faces next to their reconstructions.

### Starter
```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit

# From exercise 10: the 280-image training set, PCA, and plot_faces()
olivetti = fetch_olivetti_faces()
strat_split = StratifiedShuffleSplit(n_splits=1, test_size=40, random_state=42)
train_valid_idx, test_idx = next(strat_split.split(olivetti.data, olivetti.target))
X_train_valid, y_train_valid = olivetti.data[train_valid_idx], olivetti.target[train_valid_idx]
strat_split = StratifiedShuffleSplit(n_splits=1, test_size=80, random_state=43)
train_idx, valid_idx = next(strat_split.split(X_train_valid, y_train_valid))
X_train, y_train = X_train_valid[train_idx], y_train_valid[train_idx]

pca = PCA(0.99)
X_train_pca = pca.fit_transform(X_train)


def plot_faces(faces, labels, n_cols=5):
    faces = faces.reshape(-1, 64, 64)
    n_rows = (len(faces) - 1) // n_cols + 1
    plt.figure(figsize=(n_cols, n_rows * 1.1))
    for index, (face, label) in enumerate(zip(faces, labels)):
        plt.subplot(n_rows, n_cols, index + 1)
        plt.imshow(face, cmap="gray")
        plt.axis("off")
        plt.title(label)


# From exercise 12: 4 rotated, 3 flipped and 3 darkened training faces
rotated = np.transpose(X_train[:4].reshape(-1, 64, 64), axes=[0, 2, 1]).reshape(-1, 64*64)
flipped = X_train[:3].reshape(-1, 64, 64)[:, ::-1].reshape(-1, 64*64)
darkened = X_train[:3].copy()
darkened[:, 1:-1] *= 0.3
X_bad_faces = np.r_[rotated, flipped, darkened]
y_bad = np.concatenate([y_train[:4], y_train[:3], y_train[:3]])
```

### Hints
1. In reconstruction_errors(), project the images down with the PCA's transform() method.
2. Map the projections back to pixel space with inverse_transform(). The result has the same shape as the input but only contains what the kept principal components can express.
3. Subtract the originals from the reconstructions, square, and take the mean along the last axis to get one error per image. Return that array.
4. Call the function on the training set and print the mean of the errors.
5. Call it on the modified faces and print the mean; compare the two numbers.
6. To see why the errors differ, plot the modified faces with plot_faces().
7. Then reconstruct them (transform followed by inverse_transform) and plot the reconstructions the same way.

### Solution
The author's solution, condensed. The PCA was fitted on normal, upright, normally lit faces, so its components can only express such faces. A training image comes back from the round trip almost unchanged. A rotated, flipped or darkened face lies far from the subspace the components span, so its reconstruction error is much larger, about 25 times larger on average here.

The plots show why: the reconstruction of a modified face is the closest thing the PCA can build out of normal face components, so it looks like a smeared upright face rather than the modified image.

```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit

# From exercise 10: the 280-image training set, PCA, and plot_faces()
olivetti = fetch_olivetti_faces()
strat_split = StratifiedShuffleSplit(n_splits=1, test_size=40, random_state=42)
train_valid_idx, test_idx = next(strat_split.split(olivetti.data, olivetti.target))
X_train_valid, y_train_valid = olivetti.data[train_valid_idx], olivetti.target[train_valid_idx]
strat_split = StratifiedShuffleSplit(n_splits=1, test_size=80, random_state=43)
train_idx, valid_idx = next(strat_split.split(X_train_valid, y_train_valid))
X_train, y_train = X_train_valid[train_idx], y_train_valid[train_idx]

pca = PCA(0.99)
X_train_pca = pca.fit_transform(X_train)


def plot_faces(faces, labels, n_cols=5):
    faces = faces.reshape(-1, 64, 64)
    n_rows = (len(faces) - 1) // n_cols + 1
    plt.figure(figsize=(n_cols, n_rows * 1.1))
    for index, (face, label) in enumerate(zip(faces, labels)):
        plt.subplot(n_rows, n_cols, index + 1)
        plt.imshow(face, cmap="gray")
        plt.axis("off")
        plt.title(label)


# From exercise 12: 4 rotated, 3 flipped and 3 darkened training faces
rotated = np.transpose(X_train[:4].reshape(-1, 64, 64), axes=[0, 2, 1]).reshape(-1, 64*64)
flipped = X_train[:3].reshape(-1, 64, 64)[:, ::-1].reshape(-1, 64*64)
darkened = X_train[:3].copy()
darkened[:, 1:-1] *= 0.3
X_bad_faces = np.r_[rotated, flipped, darkened]
y_bad = np.concatenate([y_train[:4], y_train[:3], y_train[:3]])


def reconstruction_errors(pca, X):
    X_pca = pca.transform(X)
    X_reconstructed = pca.inverse_transform(X_pca)
    mse = np.square(X_reconstructed - X).mean(axis=-1)
    return mse


print("Mean reconstruction error, training faces:", reconstruction_errors(pca, X_train).mean())
print("Mean reconstruction error, modified faces:", reconstruction_errors(pca, X_bad_faces).mean())

plot_faces(X_bad_faces, y_bad)
X_bad_faces_pca = pca.transform(X_bad_faces)
X_bad_faces_reconstructed = pca.inverse_transform(X_bad_faces_pca)
plot_faces(X_bad_faces_reconstructed, y_bad)
```

Expected output: about 0.00019 for the training faces and 0.0047 for the modified faces, roughly 25 times larger.
