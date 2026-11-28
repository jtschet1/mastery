# Chapter 7 — Dimensionality Reduction

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problems 1 and 3 were flashcards (a4 and a8 in
additional_exercises.md) and moved here because their answers were code.
Problems 2, 4 and 5 are ours: from-scratch NumPy versions of the chapter's
algorithms, with our solutions. Problems 6 to 10 are the book's two coding
exercises, 9 and 10, split into parts; their solutions are the author's, from
the end of handson-mlp-main/07_dimensionality_reduction.ipynb, condensed into
standalone scripts. One is scaled down: the MDS run in exercise 10 uses 1,000
images instead of 5,000 (the full run takes several minutes), and the
author's PCA + MDS variant is dropped. No book exercise was left out.

## 1. PCA from scratch with SVD
Source: flashcard a4
Solution: ours

Using only NumPy, find the principal components of the 3D dataset built in the starter (200 points lying close to a tilted plane), project the data down to 2 dimensions, and map it back to 3D. Print the first two principal components (one per row), the shape of the 2D projection, and the reconstruction error (the mean squared distance between the original points and the recovered ones). Then check your work against Scikit-Learn's PCA: print whether your components match pca.components_ up to sign.

### Starter
```python
import numpy as np
from sklearn.decomposition import PCA

rng = np.random.default_rng(42)
m = 200
latent = rng.standard_normal((m, 2)) * [3.0, 1.0]        # 2D coordinates on the plane
basis = np.array([[0.8, 0.5, 0.3], [-0.4, 0.8, -0.4]])   # two directions in 3D
X = latent @ basis + 0.1 * rng.standard_normal((m, 3)) + [1.0, 2.0, 3.0]
```

### Hints
1. PCA assumes the data is centered, so compute the mean of each column and subtract it from X.
2. Compute the singular value decomposition of the centered matrix with np.linalg.svd. It returns U, the singular values s, and Vt.
3. The principal components are the columns of V, which means they are the rows of Vt, already sorted from most to least variance.
4. Build the projection matrix W2 by taking the first 2 rows of Vt and transposing them, so the 2 components become columns (shape 3 × 2).
5. Project down: matrix-multiply the centered data by W2. The result has shape 200 × 2.
6. Map back: matrix-multiply the 2D data by the transpose of W2, then add back the mean you subtracted.
7. The reconstruction error is the squared distance between each original point and its recovered point (sum of squares along axis 1), averaged over the points.
8. To check, fit sklearn.decomposition.PCA with n_components=2 on X (it centers the data itself). Its components_ attribute holds one component per row, like Vt[:2], but each row's sign is arbitrary, so compare absolute values with np.allclose.

### Solution
Center the data, compute its singular value decomposition X = UΣVᵀ, and read the principal components from the columns of V, which are the rows of Vᵀ, already ordered by explained variance. The projection is X_d-proj = X·W_d, with X centered and W_d holding the first d columns of V, and the inverse transformation is X_recovered = X_d-proj·W_dᵀ (plus the mean you subtracted). The mean squared distance between the original data and X_recovered is the reconstruction error.

Scikit-Learn's PCA class centers the data for you, and its components_ attribute holds W_dᵀ, one row per principal component. The direction of each unit vector is not guaranteed, which is why the comparison ignores signs.

```python
import numpy as np
from sklearn.decomposition import PCA

rng = np.random.default_rng(42)
m = 200
latent = rng.standard_normal((m, 2)) * [3.0, 1.0]        # 2D coordinates on the plane
basis = np.array([[0.8, 0.5, 0.3], [-0.4, 0.8, -0.4]])   # two directions in 3D
X = latent @ basis + 0.1 * rng.standard_normal((m, 3)) + [1.0, 2.0, 3.0]

mean = X.mean(axis=0)
X_centered = X - mean                     # PCA assumes centered data
U, s, Vt = np.linalg.svd(X_centered)
W2 = Vt[:2].T                             # W_d: the first d = 2 PCs as columns
X2D = X_centered @ W2                     # project down to 2D
X_recovered = X2D @ W2.T + mean           # map back to 3D

print("Principal components (rows):")
print(Vt[:2].round(4))
print("Projection shape:", X2D.shape)
error = np.square(X - X_recovered).sum(axis=1).mean()
print("Reconstruction error:", round(error, 5))

pca = PCA(n_components=2).fit(X)
print("Matches sklearn up to sign:", np.allclose(np.abs(pca.components_), np.abs(Vt[:2])))
```

Expected output: the first component is close to ±[0.80, 0.52, 0.29], the projection shape is (200, 2), the reconstruction error is about 0.01 (the variance of the noise left along the third axis), and the last line prints True.

## 2. Explained variance ratio and choosing the number of dimensions
Source: ours
Solution: ours

Without using Scikit-Learn's PCA for the computation, find how many dimensions are needed to preserve 95% of the variance of the digits dataset (1,797 images of 8 × 8 pixels, so 64 features). Compute each principal component's explained variance ratio from the singular values of the centered data, print the first three ratios, and print the smallest d whose cumulative ratio reaches 0.95. Then confirm with Scikit-Learn in two ways: the cumulative sum of a full PCA's explained_variance_ratio_, and PCA(n_components=0.95).

### Starter
```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

X = load_digits().data    # shape (1797, 64)
```

### Hints
1. Center X by subtracting the column means.
2. Get the singular values s of the centered matrix with np.linalg.svd. You only need s, so you can pass compute_uv=False.
3. The variance along component i is proportional to sᵢ² (it is sᵢ² / (m − 1)). The constant cancels in a ratio, so the explained variance ratio is s² divided by the sum of s².
4. Take the cumulative sum of the ratios with np.cumsum.
5. Compare the cumulative sum with 0.95 to get a boolean array; np.argmax returns the index of the first True. Add 1 because indices start at 0 but a number of dimensions starts at 1.
6. For the first check, fit PCA() with no arguments and apply the same cumsum, argmax, plus 1 recipe to its explained_variance_ratio_.
7. For the second check, fit PCA(n_components=0.95): a float between 0 and 1 is read as the ratio of variance to preserve, and the chosen d ends up in n_components_.

### Solution
The singular values of the centered data matrix carry the variances: the variance of the data along the i-th principal component is sᵢ² / (m − 1). Dividing each by the total gives the explained variance ratio, the proportion of the dataset's variance that lies along each component, which is what PCA stores in explained_variance_ratio_. The smallest d whose cumulative ratio reaches the target is np.argmax(cumsum >= 0.95) + 1.

In practice you would pass the ratio directly, PCA(n_components=0.95), and read n_components_ after fitting.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

X = load_digits().data    # shape (1797, 64)

X_centered = X - X.mean(axis=0)
s = np.linalg.svd(X_centered, compute_uv=False)
ratio = s**2 / np.sum(s**2)
cumsum = np.cumsum(ratio)
d = np.argmax(cumsum >= 0.95) + 1
print("First three ratios:", ratio[:3].round(4))
print("d for 95% variance:", d)

pca = PCA().fit(X)
print("sklearn, from cumsum:", np.argmax(np.cumsum(pca.explained_variance_ratio_) >= 0.95) + 1)
print("sklearn, n_components=0.95:", PCA(n_components=0.95).fit(X).n_components_)
```

Expected output: the first three ratios are [0.1489 0.1362 0.1179], and all three ways give d = 29.

## 3. Incremental PCA on mini-batches and on a memmap
Source: flashcard a8
Solution: ours

Pretend the digits dataset (1,797 × 64) does not fit in memory and reduce it to 20 dimensions with Scikit-Learn in two ways. First, split it into 10 mini-batches and feed them one at a time to an IncrementalPCA, then transform the data and print the reduced shape. Second, save the data to a NumPy memmap file on disk (use the temporary directory from the starter so no file is left behind), reopen it read-only, and fit a second IncrementalPCA on it with a single fit() call and batch_size=200. Print the total explained variance ratio of both, next to that of a regular PCA with 20 components.

### Starter
```python
import os
import tempfile

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA, IncrementalPCA

X_train = load_digits().data    # shape (1797, 64), dtype float64
tmp_dir = tempfile.TemporaryDirectory()
filename = os.path.join(tmp_dir.name, "digits.mmap")
```

### Hints
1. Create an IncrementalPCA with n_components=20.
2. Split the training set into 10 chunks with np.array_split and loop over them, calling partial_fit() on each chunk. Do not call fit(): partial_fit() updates the model with one batch at a time.
3. After the loop, call transform() on the full training set and print the result's shape.
4. For the memmap, create one with np.memmap in mode "write", giving the filename, a dtype and the shape of X_train. Copy the data in by assigning to all its elements with a slice, then call flush() so the bytes reach the disk.
5. Reopen the file with np.memmap in mode "readonly". Only raw bytes were saved, so you must give the same dtype, and reshape to (-1, 64) because without a shape you get a 1D array.
6. Create a second IncrementalPCA with n_components=20 and batch_size=200, and call the ordinary fit() on the memmap. It reads the array batch by batch, so only one batch is in memory at a time.
7. Sum each model's explained_variance_ratio_ and print it; do the same for a regular PCA(n_components=20) fitted on X_train.

### Solution
Use IncrementalPCA and feed it one mini-batch at a time with partial_fit() instead of calling fit() on the whole set. Alternatively, store the data in a NumPy memmap, a binary file on disk that behaves like an in-memory array and loads only the parts that are needed, and call the usual fit() with a batch_size. Only the raw bytes are saved, so when reopening a memmap you must give its dtype and shape (without a shape, np.memmap() returns a 1D array).

Incremental PCA gives an approximation of the regular PCA solution, so the explained variance is very close but not identical. In the book the same code is run on MNIST with n_components=154 and 100 batches.

```python
import os
import tempfile

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA, IncrementalPCA

X_train = load_digits().data    # shape (1797, 64), dtype float64
tmp_dir = tempfile.TemporaryDirectory()
filename = os.path.join(tmp_dir.name, "digits.mmap")

# 1. Mini-batches with partial_fit()
inc_pca = IncrementalPCA(n_components=20)
for X_batch in np.array_split(X_train, 10):
    inc_pca.partial_fit(X_batch)
X_reduced = inc_pca.transform(X_train)
print("Reduced shape:", X_reduced.shape)

# 2. A memmap on disk with fit() and batch_size
X_mmap = np.memmap(filename, dtype="float64", mode="write", shape=X_train.shape)
X_mmap[:] = X_train
X_mmap.flush()
del X_mmap

X_mmap = np.memmap(filename, dtype="float64", mode="readonly").reshape(-1, 64)
inc_pca_mmap = IncrementalPCA(n_components=20, batch_size=200)
inc_pca_mmap.fit(X_mmap)

pca = PCA(n_components=20).fit(X_train)
print("partial_fit:", inc_pca.explained_variance_ratio_.sum().round(4))
print("memmap fit: ", inc_pca_mmap.explained_variance_ratio_.sum().round(4))
print("regular PCA:", pca.explained_variance_ratio_.sum().round(4))

del X_mmap
tmp_dir.cleanup()
```

Expected output: the reduced shape is (1797, 20), and the three explained variance totals are all about 0.89, with the two incremental ones a hair below the regular PCA's 0.8943.

## 4. Gaussian random projection from scratch
Source: ours
Solution: ours

Implement random projection with NumPy on the dataset in the starter (500 instances, 5,000 features) with a tolerance ε = 0.2. Compute the minimum target dimensionality d from the Johnson–Lindenstrauss formula by hand and print it next to the value returned by Scikit-Learn's johnson_lindenstrauss_min_dim(). Then generate a Gaussian random matrix, project the data down to d dimensions, and check that distances were preserved: for every pair of instances compute the ratio of the squared distance after projection to the squared distance before, and print the smallest and largest ratio.

### Starter
```python
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.random_projection import johnson_lindenstrauss_min_dim

rng = np.random.default_rng(42)
m, n, eps = 500, 5_000, 0.2
X = rng.standard_normal((m, n))
```

### Hints
1. The Johnson–Lindenstrauss lemma says d ≥ 4·log(m) / (ε²/2 − ε³/3), with the natural logarithm. Compute the right-hand side with np.log and convert it to an integer (truncating is what Scikit-Learn does).
2. Call johnson_lindenstrauss_min_dim(m, eps=eps) and print both values; they should be equal. Notice that n does not appear in the formula.
3. Generate the projection matrix P with shape (d, n): draw every entry from a standard normal distribution, then divide by the square root of d, so each entry has mean 0 and variance 1/d. That scaling is what keeps the lengths unchanged on average.
4. Project the data by multiplying X by the transpose of P. The result has shape (m, d).
5. pdist(X, "sqeuclidean") returns the squared distance for every pair of rows as one flat array. Compute it for X and for the reduced data.
6. Divide the reduced squared distances by the original ones, and print the minimum and maximum of that ratio. The lemma promises they fall between 1 − ε and 1 + ε with high probability.

### Solution
A random linear projection is very likely to preserve pairwise distances fairly well. The Johnson–Lindenstrauss lemma gives the minimum d that ensures, with high probability, that no squared distance changes by more than a factor of 1 ± ε. It depends only on the number of instances m and on ε, not on the number of features n.

There is no training: the matrix is just random numbers with variance 1/d, and transforming is a single matrix multiplication. This is what GaussianRandomProjection does in fit() and transform(), storing the matrix in components_.

```python
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.random_projection import johnson_lindenstrauss_min_dim

rng = np.random.default_rng(42)
m, n, eps = 500, 5_000, 0.2
X = rng.standard_normal((m, n))

d = int(4 * np.log(m) / (eps**2 / 2 - eps**3 / 3))
print("d by hand:", d, "| sklearn:", johnson_lindenstrauss_min_dim(m, eps=eps))

P = rng.standard_normal((d, n)) / np.sqrt(d)    # Gaussian, mean 0, variance 1/d
X_reduced = X @ P.T
print("Reduced shape:", X_reduced.shape)

ratio = pdist(X_reduced, "sqeuclidean") / pdist(X, "sqeuclidean")
print("Squared distance ratio: min", ratio.min().round(3), "max", ratio.max().round(3))
```

Expected output: d is 1434 both ways, the reduced shape is (500, 1434), and the ratios run from about 0.85 to about 1.16, inside the promised range of 0.8 to 1.2.

## 5. Locally linear embedding from scratch
Source: ours
Solution: ours

Implement LLE with NumPy and use it to unroll the Swiss roll in the starter (1,000 points in 3D) down to 2 dimensions, with k = 10 neighbors. Follow the three steps of the algorithm: find each point's nearest neighbors, find the weights that best reconstruct each point from its neighbors, then find the 2D points that are best reconstructed by those same weights. Print the shape of the embedding and the absolute correlation between each of your two output coordinates and the matching coordinate from Scikit-Learn's LocallyLinearEmbedding (same k). Also draw a scatterplot of your embedding colored by t, the position along the roll.

### Starter
```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_swiss_roll
from sklearn.manifold import LocallyLinearEmbedding

X, t = make_swiss_roll(n_samples=1000, noise=0.2, random_state=42)
k, d = 10, 2
m = len(X)
```

### Hints
1. Step 1, neighbors: compute the m × m matrix of squared distances between all pairs of points (broadcast X against itself, or use sklearn.metrics.pairwise_distances). Sort each row with np.argsort and keep columns 1 to k: column 0 is the point itself.
2. Create an m × m matrix W of zeros to hold the reconstruction weights.
3. Step 2, weights: loop over the points. For point i, subtract x⁽ⁱ⁾ from its k neighbors to get a k × 3 matrix Z of offsets.
4. Compute the local Gram matrix C = Z·Zᵀ (k × k). Minimizing the squared reconstruction error subject to the weights summing to 1 comes down to solving C·w = 1 (a vector of ones) and then rescaling w.
5. Here k = 10 is larger than the 3 input dimensions, so C is singular. Add a small multiple of the identity to it first: 0.001 times the trace of C, which is Scikit-Learn's default regularization.
6. Solve the system with np.linalg.solve, divide w by its sum so the weights sum to 1, and store it in row i of W at the neighbors' columns.
7. Step 3, embedding: with W fixed, the cost ∑ᵢ ‖z⁽ⁱ⁾ − ∑ⱼ wᵢⱼ·z⁽ʲ⁾‖² equals the trace of Zᵀ·M·Z with M = (I − W)ᵀ·(I − W). Build M.
8. The cost is minimized by the eigenvectors of M with the smallest eigenvalues. Use np.linalg.eigh (M is symmetric), which returns eigenvalues in ascending order.
9. The very first eigenvector is constant (eigenvalue ≈ 0, because each row of W sums to 1) and carries no information. Skip it and keep the next d eigenvectors as the columns of the embedding.
10. To compare with Scikit-Learn, fit_transform a LocallyLinearEmbedding with n_components=2, n_neighbors=10 and random_state=42, and use np.corrcoef on each pair of matching columns. Take the absolute value, since the sign of an eigenvector is arbitrary.
11. Plot your two columns with plt.scatter, passing c=t.

### Solution
LLE first measures how each instance linearly relates to its nearest neighbors, then looks for a low-dimensional representation where those local relationships are best preserved. The weights wᵢⱼ minimize the squared distance between x⁽ⁱ⁾ and ∑ⱼ wᵢⱼ·x⁽ʲ⁾, with wᵢⱼ = 0 for non-neighbors and each instance's weights summing to 1; for one point this is a small constrained least-squares problem whose solution is C⁻¹·1, normalized. Then the weights are kept fixed and the positions z⁽ⁱ⁾ become the unknowns; that problem reduces to finding the bottom eigenvectors of (I − W)ᵀ(I − W), dropping the constant one.

The dense m × m eigendecomposition is the step that scales poorly (Scikit-Learn uses sparse matrices and an iterative solver, but the cost still grows quickly with m). Because only local relationships are preserved, the unrolled result is stretched and squeezed in places: distances at larger scales are not kept.

```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_swiss_roll
from sklearn.manifold import LocallyLinearEmbedding

X, t = make_swiss_roll(n_samples=1000, noise=0.2, random_state=42)
k, d = 10, 2
m = len(X)

# Step 1: the k nearest neighbors of each point
sq_dist = np.square(X[:, None, :] - X[None, :, :]).sum(axis=2)
neighbors = np.argsort(sq_dist, axis=1)[:, 1:k + 1]

# Step 2: the weights that best reconstruct each point from its neighbors
W = np.zeros((m, m))
for i in range(m):
    Z = X[neighbors[i]] - X[i]
    C = Z @ Z.T
    C += 1e-3 * np.trace(C) * np.eye(k)     # regularize: C is singular when k > n
    w = np.linalg.solve(C, np.ones(k))
    W[i, neighbors[i]] = w / w.sum()

# Step 3: the low-dimensional points best reconstructed by the same weights
I_minus_W = np.eye(m) - W
M = I_minus_W.T @ I_minus_W
eigenvalues, eigenvectors = np.linalg.eigh(M)
X_unrolled = eigenvectors[:, 1:d + 1]       # skip the constant eigenvector
print("Embedding shape:", X_unrolled.shape)
print("Smallest eigenvalue (should be about 0):", abs(eigenvalues[0]).round(8))

lle = LocallyLinearEmbedding(n_components=d, n_neighbors=k, random_state=42)
X_sklearn = lle.fit_transform(X)
for j in range(d):
    corr = np.corrcoef(X_unrolled[:, j], X_sklearn[:, j])[0, 1]
    print(f"Component {j + 1}: |correlation with sklearn| = {abs(corr):.4f}")

plt.scatter(X_unrolled[:, 0], X_unrolled[:, 1], c=t, cmap="viridis", s=10)
plt.title("Swiss roll unrolled by LLE from scratch")
```

Expected output: the embedding shape is (1000, 2), the smallest eigenvalue is 0 to 8 decimals, and both correlations are 1.0000 (the embedding matches Scikit-Learn's up to sign and scale). The plot shows a flat band whose color changes smoothly from one end to the other.

## 6. Random forest on MNIST with and without PCA
Source: book exercise 9 (part 1 of 2)
Solution: author

Load the MNIST dataset and split it into a training set and a test set (the first 60,000 instances for training, the remaining 10,000 for testing). Train a random forest classifier on the dataset and time how long it takes, then evaluate the resulting model on the test set. Next, use PCA to reduce the dataset's dimensionality, with an explained variance ratio of 95%. Train a new random forest classifier on the reduced dataset and see how long it takes. Was training much faster? Next, evaluate the classifier on the test set. How does it compare to the previous classifier?

Print each training time, the number of dimensions PCA keeps, and each test accuracy. The whole script takes a minute or two, or several minutes on a single slow core.

### Starter
```python
import time

from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:60_000], mnist.target[:60_000]
X_test, y_test = mnist.data[60_000:], mnist.target[60_000:]
```

### Hints
1. Create a RandomForestClassifier with n_estimators=100 and random_state=42.
2. Record time.perf_counter() before and after calling fit() on the training set, and print the difference.
3. Predict on the test set and print the accuracy with accuracy_score.
4. Create a PCA with n_components=0.95 so it keeps just enough components to preserve 95% of the variance, and call fit_transform() on the training set to get the reduced training set. Print n_components_ to see how many dimensions are left.
5. Create a second, identical random forest and time its fit() on the reduced training set.
6. Reduce the test set with the same PCA using transform(), not fit_transform(): the test set must be projected onto the components learned from the training set.
7. Predict on the reduced test set and print the accuracy. Compare both times and both accuracies.

### Solution
The author's solution, condensed. Training on the PCA-reduced data is slower, not faster, even though there are about five times fewer features. As the chapter says, dimensionality reduction does not always lead to faster training: it depends on the dataset, the model and the training algorithm. A decision tree splits on one feature at a time; the original pixels are easy to split on, while the rotated PCA features need deeper trees to separate the classes.

It is common for performance to drop slightly when reducing dimensionality, because some useful signal is lost, but here the drop is rather severe. So PCA really did not help: it slowed down training and reduced performance. Part 2 shows a model for which it does help.

```python
import time

from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:60_000], mnist.target[:60_000]
X_test, y_test = mnist.data[60_000:], mnist.target[60_000:]

rnd_clf = RandomForestClassifier(n_estimators=100, random_state=42)
t0 = time.perf_counter()
rnd_clf.fit(X_train, y_train)
print(f"Random forest, no PCA: trained in {time.perf_counter() - t0:.1f}s")
y_pred = rnd_clf.predict(X_test)
print("  test accuracy:", accuracy_score(y_test, y_pred))

pca = PCA(n_components=0.95)
X_train_reduced = pca.fit_transform(X_train)
print("Dimensions after PCA:", pca.n_components_)

rnd_clf_with_pca = RandomForestClassifier(n_estimators=100, random_state=42)
t0 = time.perf_counter()
rnd_clf_with_pca.fit(X_train_reduced, y_train)
print(f"Random forest, with PCA: trained in {time.perf_counter() - t0:.1f}s")
X_test_reduced = pca.transform(X_test)
y_pred = rnd_clf_with_pca.predict(X_test_reduced)
print("  test accuracy:", accuracy_score(y_test, y_pred))
```

Expected output: accuracy 0.9705 without PCA and 0.9488 with PCA, which keeps 154 dimensions. Times depend on your machine, but the forest on the reduced data takes two to three times longer to train (here about 25 seconds without PCA and 61 seconds with).

## 7. SGDClassifier on MNIST with and without PCA
Source: book exercise 9 (part 2 of 2)
Solution: author

Continue exercise 9: try again with an SGDClassifier. How much does PCA help now? This part runs on its own; the starter repeats the data loading from part 1 and the PCA reduction to 95% explained variance.

Time the training of an SGDClassifier on the original pixels and on the PCA-reduced data, and print each time and each test accuracy. The whole script takes two to four minutes.

### Starter
```python
import time

from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:60_000], mnist.target[:60_000]
X_test, y_test = mnist.data[60_000:], mnist.target[60_000:]

# From part 1: reduce dimensionality, preserving 95% of the variance
pca = PCA(n_components=0.95)
X_train_reduced = pca.fit_transform(X_train)
X_test_reduced = pca.transform(X_test)
```

### Hints
1. Create an SGDClassifier with random_state=42 (the default hinge loss makes it a linear SVM, trained one-versus-the-rest for the 10 digits).
2. Record time.perf_counter() before and after fitting it on the original training set, and print the elapsed time.
3. Predict on the original test set and print the accuracy with accuracy_score.
4. Create a second SGDClassifier with the same random_state and time its fit() on the reduced training set.
5. Predict on the reduced test set and print the accuracy.
6. Compare the two training times and the two accuracies, and contrast them with what happened to the random forest in part 1.

### Solution
The author's solution, condensed. The SGDClassifier takes longer to train on this dataset than the random forest and performs worse, but that is not the point here: the question is how much PCA helps it. For a linear model the cost of each epoch grows with the number of features, so cutting them roughly fivefold gives a large speedup, and here the accuracy even improves slightly.

So PCA can give you a formidable speedup, and if you are lucky a performance boost, but it is really not guaranteed: it depends on the model and the dataset.

```python
import time

from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:60_000], mnist.target[:60_000]
X_test, y_test = mnist.data[60_000:], mnist.target[60_000:]

# From part 1: reduce dimensionality, preserving 95% of the variance
pca = PCA(n_components=0.95)
X_train_reduced = pca.fit_transform(X_train)
X_test_reduced = pca.transform(X_test)

sgd_clf = SGDClassifier(random_state=42)
t0 = time.perf_counter()
sgd_clf.fit(X_train, y_train)
print(f"SGDClassifier, no PCA: trained in {time.perf_counter() - t0:.1f}s")
y_pred = sgd_clf.predict(X_test)
print("  test accuracy:", accuracy_score(y_test, y_pred))

sgd_clf_with_pca = SGDClassifier(random_state=42)
t0 = time.perf_counter()
sgd_clf_with_pca.fit(X_train_reduced, y_train)
print(f"SGDClassifier, with PCA: trained in {time.perf_counter() - t0:.1f}s")
y_pred = sgd_clf_with_pca.predict(X_test_reduced)
print("  test accuracy:", accuracy_score(y_test, y_pred))
```

Expected output: accuracy about 0.867 without PCA and 0.893 with PCA (the author's notebook shows 0.874 and 0.8959; SGD results vary a little between Scikit-Learn versions). Training is about 4 times faster on the reduced data (here about 103 seconds without PCA and 25 seconds with).

## 8. Visualize MNIST with t-SNE
Source: book exercise 10 (part 1 of 3)
Solution: author

Use t-SNE to reduce the first 5,000 images of the MNIST dataset down to 2 dimensions and plot the result using Matplotlib. Use a scatterplot with 10 different colors to represent each image's target class. Then look closer at two digits that overlap, 4 and 9: plot only those two classes from the same embedding, then run t-SNE again on just the 4s and 9s and plot that. Print the shape of each embedding and how long the first t-SNE run took (about a minute on one core).

### Starter
```python
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.manifold import TSNE

mnist = fetch_openml("mnist_784", as_frame=False)
X_sample, y_sample = mnist.data[:5000], mnist.target[:5000]    # targets are strings, "0" to "9"
```

### Hints
1. Create a TSNE with n_components=2, init="random", learning_rate="auto" and random_state=42.
2. Call fit_transform() on the 5,000 images, timing it. t-SNE has no separate transform(): it only embeds the data it is fitted on. Print the result's shape.
3. Open a figure and draw a scatterplot of the two embedding columns. Color by class: convert the string targets to integers with astype and pass them as c, with cmap="jet" and some transparency. Turn the axes off and add a colorbar so you can tell which color is which digit.
4. For the close-up, open a second figure and loop over the two digits "4" and "9". Select the rows where y_sample equals the digit with a boolean mask and scatter them, using the color the jet colormap gives for digit / 9 so the colors match the first plot.
5. Build a mask selecting the instances that are a 4 or a 9 (combine two comparisons with the | operator) and use it to extract X_subset and y_subset.
6. Run a new TSNE with the same settings on X_subset only, and print the shape of the result.
7. Plot this new embedding in a third figure, the same way as the close-up.

### Solution
The author's solution, condensed. Most digits are nicely separated from the others, even though t-SNE was not given the targets: it just identified clusters of similar images. There is still a bit of overlap; for example, the 3s and the 5s overlap a lot, and so do the 4s and the 9s.

Running t-SNE again on just the 4s and 9s gives a cleaner picture of those two, although there is still some overlap: perhaps some 4s really do look like 9s, and vice versa. Part 2 draws the digit images themselves to check.

```python
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.manifold import TSNE

mnist = fetch_openml("mnist_784", as_frame=False)
X_sample, y_sample = mnist.data[:5000], mnist.target[:5000]    # targets are strings, "0" to "9"

tsne = TSNE(n_components=2, init="random", learning_rate="auto",
            random_state=42)
t0 = time.perf_counter()
X_reduced = tsne.fit_transform(X_sample)
print(f"t-SNE took {time.perf_counter() - t0:.1f}s; embedding shape: {X_reduced.shape}")

plt.figure(figsize=(13, 10))
plt.scatter(X_reduced[:, 0], X_reduced[:, 1],
            c=y_sample.astype(np.int8), cmap="jet", alpha=0.5)
plt.axis("off")
plt.colorbar()

# Focus on just the digits 4 and 9
plt.figure(figsize=(9, 9))
cmap = plt.cm.jet
for digit in ("4", "9"):
    plt.scatter(X_reduced[y_sample == digit, 0], X_reduced[y_sample == digit, 1],
                c=[cmap(float(digit) / 9)], alpha=0.5)
plt.axis("off")

# Run t-SNE again on just these 2 digits
idx = (y_sample == "4") | (y_sample == "9")
X_subset = X_sample[idx]
y_subset = y_sample[idx]
tsne_subset = TSNE(n_components=2, init="random", learning_rate="auto",
                   random_state=42)
X_subset_reduced = tsne_subset.fit_transform(X_subset)
print("4s and 9s embedding shape:", X_subset_reduced.shape)

plt.figure(figsize=(9, 9))
for digit in ("4", "9"):
    plt.scatter(X_subset_reduced[y_subset == digit, 0],
                X_subset_reduced[y_subset == digit, 1],
                c=[cmap(float(digit) / 9)], alpha=0.5)
plt.axis("off")
```

Expected output: an embedding of shape (5000, 2) and, for the 4s and 9s, (1030, 2). The first t-SNE run takes from about 10 seconds to a minute depending on your CPU. The first figure shows ten mostly well-separated colored clusters, the second only the 4s and 9s from it, and the third the cleaner two-digit embedding.

## 9. Plot digits and digit images on the t-SNE map
Source: book exercise 10 (part 2 of 3)
Solution: author

Continue exercise 10: instead of plain dots, replace each dot in the scatterplot with the corresponding instance's class (a digit from 0 to 9), or even plot scaled-down versions of the digit images themselves. If you plot all digits the visualization will be too cluttered, so plot an instance only if no other instance has already been plotted at a close distance. You should get a nice visualization with well-separated clusters of digits.

Write a function plot_digits(X, y, min_distance=0.04, images=None, figsize=(13, 10)) that takes a 2D embedding X and the targets y, draws the colored scatterplot, and on top of it writes each instance's digit (or draws its 28 × 28 image when images is given), skipping any instance closer than min_distance to one already drawn. Call it twice on the t-SNE embedding of the first 5,000 MNIST images: once with digits, once with images. This part runs on its own; the starter recomputes the embedding from part 1 (about a minute).

### Starter
```python
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from sklearn.datasets import fetch_openml
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler

mnist = fetch_openml("mnist_784", as_frame=False)
X_sample, y_sample = mnist.data[:5000], mnist.target[:5000]    # targets are strings, "0" to "9"

# From part 1: the 2D t-SNE embedding
tsne = TSNE(n_components=2, init="random", learning_rate="auto",
            random_state=42)
X_reduced = tsne.fit_transform(X_sample)


def plot_digits(X, y, min_distance=0.04, images=None, figsize=(13, 10)):
    ...
```

### Hints
1. Inside the function, first scale the embedding so both coordinates range from 0 to 1, with MinMaxScaler's fit_transform. That way min_distance means the same thing whatever the embedding's scale.
2. Keep an array of the coordinates of everything drawn so far. Start it with one fake point far away, such as [10, 10], so the distance check in the loop never has to deal with an empty array.
3. Create the figure with the given figsize, then draw the scatterplot as in part 1: loop over the unique digits in y and scatter the rows of each one, colored with the jet colormap evaluated at digit / 9.
4. Turn the axes off and grab the current axes with plt.gca(); you need it to add images.
5. Loop over the scaled points with enumerate. For each one, compute its distance to every point drawn so far (np.linalg.norm of the differences, along axis 1) and take the minimum.
6. If that closest distance is larger than min_distance, append this point's coordinates to the drawn-so-far array and draw it; otherwise skip it.
7. Drawing without images: use plt.text at the point's coordinates, with the digit as the string, the digit's colormap color, and a bold font of size 16.
8. Drawing with images: reshape the instance's 784 pixels to 28 × 28, wrap them in an OffsetImage with cmap="binary", put that in an AnnotationBbox positioned at the point's coordinates, and add it to the axes with add_artist.
9. Call plot_digits(X_reduced, y_sample) for the digits version, then again with images=X_sample and a much larger figsize, such as (35, 25), so the thumbnails do not cover each other.
10. Print how many figures are open (len(plt.get_fignums())) as a simple check that both plots were drawn.

### Solution
The author's plot_digits() function, unchanged apart from being part of a script; the author notes that it was inspired by one of Scikit-Learn's examples (plot_lle_digits). The distance bookkeeping is the only subtle part: every drawn point's scaled coordinates are appended to the neighbors array, and a new point is drawn only if it is farther than min_distance from all of them.

With the images drawn, you can see what each region of the map contains: similar-looking digits sit together, and writing style (for example, how inclined a digit is) changes smoothly across a cluster.

```python
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from sklearn.datasets import fetch_openml
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler

mnist = fetch_openml("mnist_784", as_frame=False)
X_sample, y_sample = mnist.data[:5000], mnist.target[:5000]    # targets are strings, "0" to "9"

# From part 1: the 2D t-SNE embedding
tsne = TSNE(n_components=2, init="random", learning_rate="auto",
            random_state=42)
X_reduced = tsne.fit_transform(X_sample)


def plot_digits(X, y, min_distance=0.04, images=None, figsize=(13, 10)):
    # Let's scale the input features so that they range from 0 to 1
    X_normalized = MinMaxScaler().fit_transform(X)
    # Now we create the list of coordinates of the digits plotted so far.
    # We pretend that one is already plotted far away at the start, to
    # avoid `if` statements in the loop below
    neighbors = np.array([[10., 10.]])
    # The rest should be self-explanatory
    plt.figure(figsize=figsize)
    cmap = plt.cm.jet
    digits = np.unique(y)
    for digit in digits:
        plt.scatter(X_normalized[y == digit, 0], X_normalized[y == digit, 1],
                    c=[cmap(float(digit) / 9)], alpha=0.5)
    plt.axis("off")
    ax = plt.gca()  # get current axes
    for index, image_coord in enumerate(X_normalized):
        closest_distance = np.linalg.norm(neighbors - image_coord, axis=1).min()
        if closest_distance > min_distance:
            neighbors = np.r_[neighbors, [image_coord]]
            if images is None:
                plt.text(image_coord[0], image_coord[1], str(int(y[index])),
                         color=cmap(float(y[index]) / 9),
                         fontdict={"weight": "bold", "size": 16})
            else:
                image = images[index].reshape(28, 28)
                imagebox = AnnotationBbox(OffsetImage(image, cmap="binary"),
                                          image_coord)
                ax.add_artist(imagebox)


plot_digits(X_reduced, y_sample)
plot_digits(X_reduced, y_sample, images=X_sample, figsize=(35, 25))
print("Figures drawn:", len(plt.get_fignums()))
```

Expected output: prints Figures drawn: 2. The first figure is the t-SNE scatterplot with a few hundred bold colored digits written on it; the second shows the same map with digit thumbnails, each cluster visibly made of one digit.

## 10. Compare PCA, LLE, MDS and LDA on MNIST
Source: book exercise 10 (part 3 of 3)
Solution: author

Finish exercise 10: try other dimensionality reduction algorithms on the first 5,000 MNIST images, such as PCA, LLE, or MDS, and compare the resulting 2D visualizations with the t-SNE one from parts 1 and 2. Reduce the images to 2D with PCA, with LLE, with PCA (95% variance) followed by LLE, with MDS, and with LDA (which, unlike the others, uses the labels). Time each one, print the times, and plot each result with plot_digits(). This part runs on its own; the starter contains the plot_digits() function from part 2.

Scaled-down target: MDS on 5,000 images takes the author about 13 minutes, so run MDS on the first 1,000 images only. Everything else uses all 5,000.

### Starter
```python
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import MDS, LocallyLinearEmbedding
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

mnist = fetch_openml("mnist_784", as_frame=False)
X_sample, y_sample = mnist.data[:5000], mnist.target[:5000]    # targets are strings, "0" to "9"


# From part 2 (without the images option)
def plot_digits(X, y, min_distance=0.04, figsize=(13, 10)):
    X_normalized = MinMaxScaler().fit_transform(X)
    neighbors = np.array([[10., 10.]])
    plt.figure(figsize=figsize)
    cmap = plt.cm.jet
    for digit in np.unique(y):
        plt.scatter(X_normalized[y == digit, 0], X_normalized[y == digit, 1],
                    c=[cmap(float(digit) / 9)], alpha=0.5)
    plt.axis("off")
    for index, image_coord in enumerate(X_normalized):
        closest_distance = np.linalg.norm(neighbors - image_coord, axis=1).min()
        if closest_distance > min_distance:
            neighbors = np.r_[neighbors, [image_coord]]
            plt.text(image_coord[0], image_coord[1], str(int(y[index])),
                     color=cmap(float(y[index]) / 9),
                     fontdict={"weight": "bold", "size": 16})
```

### Hints
1. Since you will time five reducers the same way, it helps to write a small helper that takes a title, a reducer, X and y, records time.perf_counter(), calls the reducer's fit_transform(), prints the elapsed time, calls plot_digits() on the result and sets the plot's title.
2. LDA is supervised, so its fit_transform() needs the targets; the others ignore them. Give the helper an optional flag for that.
3. PCA: create a PCA with n_components=2 and random_state=42 and run it through the helper. Expect it to take well under a second.
4. LLE: create a LocallyLinearEmbedding with n_components=2 and random_state=42 (the default 5 neighbors) and run it.
5. PCA then LLE: build a pipeline with make_pipeline, chaining a PCA with n_components=0.95 and the same LLE, and run it. A pipeline's fit_transform() runs each step in turn.
6. MDS: create an MDS with n_components=2, normalized_stress=False and random_state=42. Run it on the first 1,000 images and targets only.
7. LDA: create a LinearDiscriminantAnalysis with n_components=2 and run it, passing the targets to fit_transform().
8. Look at the five plots and compare how well the digit clusters separate, and at what cost in time.

### Solution
The author's solution, condensed: the author runs each reducer in its own cell with a timer, and here a small helper does the timing and plotting. The author also runs PCA followed by MDS, which gives the same picture as MDS alone and is not faster, so it is left out.

The author's verdicts: PCA is blazingly fast, but although a few clusters are visible there is way too much overlap. LLE takes more time and the result does not look good at all; applying PCA first changes little except the time. MDS is very slow and all clusters overlap too much. LDA is very fast and looks nice at first, until you realize that several clusters overlap severely. It is pretty clear that t-SNE won this little competition.

```python
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import MDS, LocallyLinearEmbedding
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

mnist = fetch_openml("mnist_784", as_frame=False)
X_sample, y_sample = mnist.data[:5000], mnist.target[:5000]    # targets are strings, "0" to "9"


# From part 2 (without the images option)
def plot_digits(X, y, min_distance=0.04, figsize=(13, 10)):
    X_normalized = MinMaxScaler().fit_transform(X)
    neighbors = np.array([[10., 10.]])
    plt.figure(figsize=figsize)
    cmap = plt.cm.jet
    for digit in np.unique(y):
        plt.scatter(X_normalized[y == digit, 0], X_normalized[y == digit, 1],
                    c=[cmap(float(digit) / 9)], alpha=0.5)
    plt.axis("off")
    for index, image_coord in enumerate(X_normalized):
        closest_distance = np.linalg.norm(neighbors - image_coord, axis=1).min()
        if closest_distance > min_distance:
            neighbors = np.r_[neighbors, [image_coord]]
            plt.text(image_coord[0], image_coord[1], str(int(y[index])),
                     color=cmap(float(y[index]) / 9),
                     fontdict={"weight": "bold", "size": 16})


def reduce_and_plot(title, reducer, X, y, supervised=False):
    t0 = time.perf_counter()
    X_2d = reducer.fit_transform(X, y) if supervised else reducer.fit_transform(X)
    print(f"{title}: {time.perf_counter() - t0:.1f}s")
    plot_digits(X_2d, y)
    plt.title(title)


reduce_and_plot("PCA", PCA(n_components=2, random_state=42), X_sample, y_sample)

lle = LocallyLinearEmbedding(n_components=2, random_state=42)
reduce_and_plot("LLE", lle, X_sample, y_sample)

pca_lle = make_pipeline(PCA(n_components=0.95),
                        LocallyLinearEmbedding(n_components=2, random_state=42))
reduce_and_plot("PCA + LLE", pca_lle, X_sample, y_sample)

# MDS on all 5,000 images takes 10-30 minutes, so use 1,000
mds = MDS(n_components=2, normalized_stress=False, random_state=42)
reduce_and_plot("MDS (1,000 images)", mds, X_sample[:1000], y_sample[:1000])

lda = LinearDiscriminantAnalysis(n_components=2)
reduce_and_plot("LDA", lda, X_sample, y_sample, supervised=True)
```

Expected output: five timing lines and five figures. Here PCA took 0.1s, LLE 1.1s, PCA + LLE 1.1s, MDS on 1,000 images 2.0s and LDA 0.4s; your times will differ but the order of magnitude should not. Scikit-Learn may print a FutureWarning about the default init of MDS. None of the five plots separates the digits as cleanly as t-SNE.
