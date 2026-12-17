# Chapter 7 — Dimensionality Reduction

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md. Cards 4 and 8 asked for code, so they moved to
coding_problems.md (the numbering keeps their gaps).

Revision notes: no card was removed from this file as non-technical (every
card is about an algorithm, a definition or a piece of math). The existing
cards were rewritten to be self-contained (terms defined on first use,
formulas in display blocks, the code in card 9 replaced by prose). New cards
are numbered from 101 upward and sit where they are needed in study order, so
numbers are not in order: 101-107 are `Type: foundation` cards teaching
concepts the other cards rely on, and 108-112 are `Type: scenario` cards
(situations to diagnose). Every card ends with a `### Choices` block for
multiple-choice mode, and several have a `Figure:` drawn by
figures/make_figures.py; like the cards, both were written by Claude, not
the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. In this chapter's vocabulary, what are m, n and d, what is a subspace or hyperplane, and what does it mean to project an instance onto one?
Type: foundation

A dataset is a matrix X with m rows (instances) and n columns (features), so each instance is a point in an n-dimensional space. Dimensionality reduction replaces the n features by d new ones, with d < n.

A subspace is a flat, lower-dimensional slice of that space: a line (1D) or a plane (2D) inside 3D space, for example. A hyperplane is the general word for such a flat slice in any number of dimensions.

Projecting an instance onto a subspace means dropping it perpendicularly onto the subspace, that is, replacing it by the closest point of the subspace. The instance's new features, written z₁, z₂, ..., are the coordinates of that closest point measured along axes that lie inside the subspace. Whatever was perpendicular to the subspace (the dotted lines in the figure) is thrown away: that is the information lost.

Figure: orthogonal_projection.svg | Each 2D instance is dropped perpendicularly onto a line; its position along the line is its single new feature z₁

Pages: 366-368 (Projection)

### Choices
- X has n instances and m features; projecting an instance onto a subspace means deleting the d original features with the smallest variance and keeping the other features unchanged.
+ X has m instances and n features, reduced to d < n; projecting an instance onto a flat lower-dimensional subspace replaces it by the closest point of that subspace, described by coordinates inside it.
- X has m instances and n features, reduced to d < n; projecting an instance onto a subspace means unrolling the curved surface the data lies on, so that distances along the surface are preserved.
- X has m instances and n features, reduced to d > n; projecting an instance means mapping it into a higher-dimensional space, where a straight hyperplane is able to separate the classes.

## 1. What are the two main approaches to dimensionality reduction, and when does simple projection break down?

The two approaches are projection and manifold learning.

Projection relies on the instances lying in or near a lower-dimensional flat subspace, for example a 3D dataset that sits close to a plane. That is common in practice, because many features are nearly constant and others are strongly correlated. Dropping every instance perpendicularly onto the subspace gives its new, lower-dimensional coordinates.

Manifold learning instead models the curved shape the data lies on. A d-dimensional manifold is a part of an n-dimensional space (d < n) that locally resembles a d-dimensional hyperplane but can bend and twist globally, like a sheet of paper (2D) rolled up in 3D.

Projection breaks down when the subspace twists, as in the Swiss roll dataset: flattening it onto a plane squashes different layers on top of one another, so points that are far apart along the sheet land next to each other. Manifold learning algorithms such as LLE, Isomap, t-SNE or UMAP aim to unroll it instead.

Figure: swiss_roll_project_vs_unroll.svg | Color shows position along the roll. Projection mixes the colors (layers squashed); unrolling keeps them in order

Pages: 366, 368-371 (Projection; Manifold Learning)

### Choices
- Feature selection and feature extraction; projection breaks down when the features are strongly correlated, because then no single feature can be dropped without losing the information shared with others.
- Projection and manifold learning; projection breaks down when many features are nearly constant, because the data then sits close to a flat subspace that leaves a projection nothing to remove.
+ Projection and manifold learning; projection breaks down when the data lies on a subspace that twists and turns, like the Swiss roll, because flattening it squashes separate layers together.
- Projection and manifold learning; manifold learning unrolls curved surfaces, while projection breaks down whenever the dataset has more features than instances, because the principal axes cannot be estimated.

## 2. What is the manifold hypothesis, and what extra assumption often comes with it that doesn't always hold?

The manifold hypothesis (or manifold assumption) says that most real-world high-dimensional datasets lie close to a much lower-dimensional manifold, a surface that looks flat locally but may be curved overall. MNIST illustrates it: handwritten digits are made of connected strokes, have white borders and are roughly centered, so they occupy a tiny, constrained corner of the space of all possible 784-pixel images. You have far fewer degrees of freedom when drawing a digit than when generating an arbitrary image.

The companion assumption is that the task (classification or regression) will be simpler in the manifold's low-dimensional coordinates. Sometimes it is: a class boundary that is convoluted on the rolled-up Swiss roll can become a straight line once it is unrolled. But sometimes it is the reverse: a boundary like the plane x₁ = 5 is simple in the original 3D space yet turns into four separate line segments on the unrolled manifold.

So reducing dimensionality usually speeds up training, but it does not guarantee a better or simpler solution; it depends on the dataset.

Pages: 371-372 (Manifold Learning)

### Choices
+ Most real high-dimensional datasets lie close to a much lower-dimensional manifold; the extra assumption is that the task becomes simpler in the manifold's coordinates, which is not always true.
- Most real high-dimensional datasets lie close to a much lower-dimensional manifold; the extra assumption is that the manifold is flat, so a linear projection such as PCA is always enough.
- High-dimensional points are far apart, so data is sparse and models overfit more easily; the extra assumption is that adding training instances fixes it, which fails because the number needed grows exponentially.
- Most real datasets fill the high-dimensional space uniformly; the extra assumption is that a random projection preserves the distances between instances, which only holds for a large enough target dimension.

## 102. What is the variance of a dataset along an axis, and why does it measure how much information a projection onto that axis keeps?
Type: foundation

Take an axis through the data (a direction given by a unit vector u). Projecting each instance onto it gives one number per instance: its position z along the axis. The variance along that axis is the variance of those numbers, the average squared distance from their mean:

```math
variance along u = (1/m) × ∑ᵢ (z⁽ⁱ⁾ − z̄)²     with z⁽ⁱ⁾ = x⁽ⁱ⁾ · u
```

Here m is the number of instances, x⁽ⁱ⁾ the i-th instance, z⁽ⁱ⁾ its position along the axis and z̄ the mean position.

A large variance means the projections are spread out, so different instances stay distinguishable. A tiny variance means everything collapses onto almost the same spot and the differences between instances are erased. The book's image is your shadow: at noon it is a small blob that looks nothing like you (little variance kept), while your shadow on a wall at sunrise is large and recognizable (much variance kept).

The total variance of a dataset is the sum of the variances along any set of n perpendicular axes, so one can speak of the share of the variance that a few axes keep.

Pages: 374-376 (Preserving the Variance)

### Choices
- It is the average distance between each instance and the axis; a large value means the instances are far from the axis, so projecting onto it keeps them well separated.
- It is the mean squared distance between the instances and their projections onto the axis, called the reconstruction error; a large value means the axis keeps a lot of information.
- It is the spread of the projected positions along the axis; a small value means the instances are tightly packed, so the projection is precise and keeps more of the information.
+ It is the spread (mean squared deviation) of the instances' positions once projected onto the axis; a large value means instances stay distinguishable, a small one that they collapse together.

## 3. How does PCA choose the axes it projects onto, and why is preserving variance a sensible criterion?

Principal component analysis (PCA) first finds the axis along which the training set has the most variance (the most spread): that is the first principal component (PC). The second PC is the axis orthogonal (perpendicular) to the first that accounts for the most remaining variance, the third is orthogonal to both, and so on, giving as many PCs as the dataset has dimensions. Projecting onto the first d PCs therefore keeps as much variance as any d-dimensional hyperplane can.

Why variance? An axis that keeps the projected points spread out most likely loses less information than one that crushes them together. There is also an equivalent view: the maximum-variance axis is the one that minimizes the mean squared distance between the original points and their projections onto it. So PCA finds the hyperplane that lies closest to the data.

Figure: pca_variance_axes.svg | The same 2D cloud projected onto three axes: the first PC keeps the most variance, the second PC (perpendicular to it) the least

Pages: 374-376 (Preserving the Variance; Principal Components)

### Choices
- It finds the axes that best separate the classes and keeps the most discriminative ones; projecting onto them keeps the classes as far apart as possible, which loses the least useful information.
- It picks random orthogonal axes; this is sensible because a random linear projection very probably preserves the distances between instances fairly well, so similar instances stay similar.
+ It takes the axis of greatest variance, then the orthogonal axis with the most remaining variance, and so on; the maximum-variance axis is also the one closest to the data in mean squared distance.
- It takes the axis of smallest variance first, then orthogonal axes of increasing variance; low-variance axes are the least noisy, so projecting onto them loses the least information.

## 103. How are the principal components actually computed, and how is the data then projected onto the first d of them?
Type: foundation

The principal components come from a standard matrix factorization called singular value decomposition (SVD). It decomposes the centered training matrix X into a product of three matrices:

```math
X = U Σ Vᵀ          X_d-proj = X W_d
```

The columns of V are unit vectors c₁, c₂, ..., cₙ, one per principal component, already sorted from most to least variance. (U and Σ are the other two factors; Σ is diagonal and holds the singular values, which tell how much variance each component carries.)

To reduce the data to d dimensions, build W_d from the first d columns of V and multiply: X_d-proj = X W_d. Each row of the result holds one instance's d coordinates along the first d principal components. X is m × n, W_d is n × d, so the result is m × d.

One requirement: PCA assumes the data is centered on the origin, so subtract each feature's mean first. Scikit-Learn's PCA class does this for you; if you implement PCA yourself with an SVD routine, you must not forget it.

Pages: 377-378 (Principal Components; Projecting Down to d Dimensions)

### Choices
- By gradient descent on the reconstruction error, one component at a time; the data is then projected by multiplying the reduced matrix by the transpose of W_d, which holds the first d components.
- By singular value decomposition of the raw, uncentered matrix X = U Σ Vᵀ; the principal components are the columns of U, and the projection keeps the d largest singular values in Σ.
- By drawing a random matrix with Gaussian entries of mean 0 and variance 1/d, then multiplying X by its transpose; only the shape of the data is needed, not the data itself.
+ By singular value decomposition of the centered matrix, X = U Σ Vᵀ: the columns of V are the principal components in order, and X is multiplied by W_d, the first d columns of V.

## 5. Why must you retrain a downstream model whenever you refit a PCA transformer, even on nearly the same data?

For each principal component, PCA returns a unit vector pointing along that axis, but the axis has two ends and nothing fixes which way the vector points. Perturb the training set slightly and rerun PCA, and a component can come back pointing the opposite way. Worse, two components whose variances are nearly equal can rotate within the plane they span, or swap places.

The new projection may then produce features with flipped signs, mixed together or in a different order. A model trained on the old PCA output learned what feature 1 or feature 2 meant under the old axes, so it would misread the new ones and its predictions would be badly wrong, with no error raised.

So treat PCA and the model that consumes its output as one unit and always retrain the model entirely whenever the PCA transformer is updated, for example by making them steps of a single pipeline.

Pages: 376 (Principal Components)

### Choices
- Because refitting PCA changes the number of components it keeps for a given variance ratio, so the model would receive inputs of the wrong shape and raise an error.
+ Because the direction of each component's unit vector is not guaranteed: components can flip sign, or rotate or swap when variances are close, so the old model would misread the new features.
- Because PCA is an incremental algorithm whose components drift a little at every mini-batch, so a model trained earlier slowly goes stale unless it is trained online as well.
- Because PCA assumes the data is centered on the origin, and refitting changes the feature means that are subtracted, which shifts every projected instance by a constant offset.

## 104. What is the explained variance ratio of a principal component?
Type: foundation

The explained variance ratio of a principal component is the proportion of the dataset's total variance that lies along that component:

```math
explained variance ratio of PC k = (variance along PC k) / (total variance of the dataset)
```

The ratios of all n components add up to 1, and they come out in decreasing order because the components are sorted by variance. In Scikit-Learn they are in the fitted PCA's explained_variance_ratio_ attribute.

Example from the book: for a 3D dataset lying close to a plane, the first two ratios are about 0.82 and 0.11. So 82% of the variance lies along the first PC, 11% along the second, and only about 7% is left for the third, which therefore probably carries little information and can be dropped.

Adding up the first d ratios (the cumulative explained variance) tells you what share of the variance a projection onto the first d components keeps. That is the basis of rules like "keep 95% of the variance".

Pages: 379 (Explained Variance Ratio)

### Choices
- The proportion of the principal components that are kept after projection, d divided by n; a ratio of 0.95 means that 95% of the original axes survive.
- The mean squared distance between the original data and the data rebuilt by the inverse transformation, divided by the total variance; it measures what a component loses.
+ The proportion of the dataset's total variance that lies along that component; the ratios are sorted in decreasing order and their running total gives the variance kept by the first d components.
- The proportion of the downstream model's accuracy that is attributable to that component, estimated by dropping the component and measuring how much the model's score falls.

## 6. What are the main ways to choose the number of dimensions d when using PCA?

- Keep enough variance, say 95%: fit PCA with all components, add up the explained variance ratios in order, and take the smallest d whose cumulative total reaches the target. On MNIST (784 features) that gives d = 154.
- More simply, in Scikit-Learn pass the ratio itself: PCA(n_components=0.95) picks d during fit() and stores it in n_components_.
- Plot the cumulative explained variance against d and look for the elbow, the point where the curve stops growing fast. On MNIST, going down to about 100 dimensions would not lose much.
- When PCA is preprocessing for a supervised model, treat d as a hyperparameter: put PCA and the model in one pipeline and search over d, keeping whatever makes the final model perform best. In the book's quick search a random forest on MNIST did best with only 57 dimensions; a linear model needs more (about 75).
- For visualization, simply use 2 or 3.

Fewer dimensions mean a smaller, faster model, but shrink too far and you lose too much signal and the model underfits.

Figure: explained_variance_elbow.svg | Cumulative explained variance on MNIST: the elbow is well below 154, the number of dimensions needed for 95%

Pages: 379-383 (Explained Variance Ratio; Choosing the Right Number of Dimensions)

### Choices
- Use the Johnson-Lindenstrauss equation, which gives the smallest d that keeps squared distances within a tolerance ε; it depends on the number of instances, not on the number of features.
- Always keep the components whose explained variance ratio is above 5%, since any component below that threshold is noise; the number kept is then the same for every dataset.
- Plot the model's inertia against d and take the elbow, or keep the d with the highest silhouette score; for visualization keep as many dimensions as reach 95% of the variance.
+ Keep the smallest d reaching a target share of variance such as 95%, look for the elbow of the cumulative explained variance curve, tune d as a hyperparameter of the pipeline, or use 2 or 3 for visualization.

## 105. What are PCA's inverse transformation and the reconstruction error?
Type: foundation

After PCA has reduced a dataset to d dimensions, the inverse transformation maps the reduced data back to the original n dimensions (decompression):

```math
X_recovered = X_d-proj W_dᵀ
```

X_d-proj is the reduced m × d dataset and W_d the n × d matrix of the first d principal components; multiplying by its transpose turns each instance's d coordinates back into n feature values (Scikit-Learn's inverse_transform() also adds back the feature means).

This does not return the original data: whatever lay along the dropped components is gone. The recovered points are the projections of the originals onto the PCA hyperplane, expressed in the original coordinates. The reconstruction error is the mean squared distance between the original data and the recovered data. It is small when little variance was dropped.

Example: MNIST reduced from 784 to 154 features (95% of the variance) is under 20% of its original size, and the decompressed digits show a slight loss of quality but are still mostly intact.

Figure: pca_reconstruction.svg | Top: original MNIST digits. Bottom: the same digits compressed to 154 features and decompressed with the inverse transformation

Pages: 383-384 (PCA for Compression)

### Choices
+ The inverse transformation multiplies the reduced data by W_dᵀ to return to n dimensions, giving data close to the original; the reconstruction error is the mean squared distance between original and recovered data.
- The inverse transformation multiplies the reduced data by W_dᵀ and recovers the original data exactly; the reconstruction error is the rounding error of that matrix product, which is practically zero.
- The inverse transformation recomputes the SVD on the reduced data to recover the dropped components; the reconstruction error is the share of variance carried by the first d components.
- The inverse transformation multiplies the reduced data by the pseudoinverse of a random matrix, which is slow to compute; the reconstruction error is the largest change in distance between two instances.

## 7. What is randomized PCA, when is it much faster, and how does Scikit-Learn's PCA pick its solver by default?

Randomized PCA is a stochastic algorithm that quickly finds an approximation of just the first d principal components, instead of computing all n of them exactly. In Scikit-Learn you select it with svd_solver="randomized".

Its computational complexity, with m instances, n features and d target dimensions, compares with the full SVD like this:

```math
randomized PCA: O(m × d²) + O(d³)        full SVD: O(m × n²) + O(n³)
```

So it is dramatically faster when d is much smaller than n. It still needs the whole dataset in memory, and it slows down if d is large.

The default, svd_solver="auto", decides as follows:
- if the data has few features (n < 1,000) and at least 10 times more samples (m > 10n), it uses the "covariance_eigh" solver, which is very fast in that regime;
- otherwise, if max(m, n) > 500 and n_components is an integer below 80% of min(m, n), it uses "randomized";
- otherwise it computes a full SVD.

Set svd_solver="full" to force a full SVD, trading compute time for a slightly more precise result.

Pages: 384, 386 (Randomized PCA; Incremental PCA)

### Choices
- An algorithm that feeds the training set to PCA one mini-batch at a time, so it is much faster when the data does not fit in memory; Scikit-Learn switches to it by default above 500 instances.
+ A stochastic algorithm that approximates the first d principal components in O(m × d²) + O(d³), much faster than full SVD when d is far below n; the default "auto" solver picks it in some cases.
- A stochastic algorithm that approximates the first d principal components in O(m × n²) + O(n³), much faster than full SVD when m is far below n; it is never chosen unless requested.
- An algorithm that projects the data with a random Gaussian matrix instead of computing components, so training needs only the data's shape; Scikit-Learn uses it by default for sparse inputs.

## 106. What is incremental PCA, and how do you feed it a dataset that doesn't fit in memory?
Type: foundation

Regular and randomized PCA both need the whole training set in memory. Incremental PCA (IPCA) removes that requirement: you split the training set into mini-batches and feed them to the algorithm one at a time, and it updates its estimate of the principal components after each one. That makes it suitable for training sets too large for memory and for online use, where PCA is updated on the fly as new instances arrive. The price is speed: when the data does fit in memory, regular PCA is faster.

Two ways to feed it with Scikit-Learn's IncrementalPCA class:
- Loop over the mini-batches yourself and call partial_fit() on each one (not fit() on the whole set).
- Store the data in a memory-mapped file (NumPy's memmap class), which lets you treat a large binary file on disk as if it were an array in memory, loading only the parts being used. Because IncrementalPCA only touches a small part of the array at any time, you can then call the usual fit() with a batch_size.

A memmap file holds only raw binary data, so you must give the data type and shape when loading it.

Pages: 385-386 (Incremental PCA)

### Choices
- A PCA variant that adds one principal component at a time until a target variance is reached; you feed it the full dataset once and it stops by itself at the right d.
- A stochastic PCA variant that approximates only the first d components to save time; the whole dataset must still be loaded in memory, but training is far faster when d is small.
+ A PCA variant trained on one mini-batch at a time, for data too big for memory or for online use; call partial_fit() per batch, or call fit() on a memory-mapped array.
- A PCA variant whose random sparse matrix needs very little memory; nothing has to be loaded, because building the matrix only requires knowing the shape of the dataset.

## 9. Why does random projection work, and how does the Johnson–Lindenstrauss result pick the target number of dimensions?

Random projection multiplies the data by a random matrix to go from n to d dimensions, with no learning at all. It works because, as Johnson and Lindenstrauss proved, a random linear projection is very likely to preserve the distances between instances fairly well: similar instances stay similar and very different ones stay very different.

Their lemma gives the minimum d that ensures, with high probability, that no squared distance between two instances changes by more than a tolerance ε:

```math
d ≥ 4 × log(m) / (ε²/2 − ε³/3)
```

m is the number of instances, ε the tolerance (0.1 means 10%), and log the natural logarithm. The number of features n does not appear. Example: m = 5,000 and ε = 0.1 give d = 7,300, whether the data had 20,000 features or 2 million.

The projection matrix P has shape d × n, each entry drawn from a Gaussian with mean 0 and variance 1/d; the reduced data is X Pᵀ. "Training" only needs the data's shape, so it is almost instantaneous. The price: it loses a bit more signal than PCA.

Figure: jl_min_dim.svg | The minimum d grows only with the logarithm of m, and shrinks quickly when a larger distortion ε is tolerated

Pages: 386-388 (Random Projection)

### Choices
- Because random axes capture, on average, as much variance as principal components; the lemma gives the d that preserves 95% of the variance, which depends on the number of features n only.
- Because a random linear projection very likely preserves distances; the lemma gives the minimum d from the number of features n and the tolerance ε, regardless of how many instances there are.
- Because it models how each instance relates linearly to its nearest neighbors and preserves those local relationships; the lemma gives the number of neighbors k needed for a tolerance ε.
+ Because a random linear projection very likely preserves distances between instances; the lemma gives the minimum d from the number of instances m and the tolerance ε, regardless of n.

## 10. Compare Scikit-Learn's GaussianRandomProjection and SparseRandomProjection.

Both are random projection transformers and work the same way. On fit(), each uses the Johnson–Lindenstrauss equation to pick the target dimensionality d (tune it with the tolerance eps, default 0.1, or force it with n_components), then generates a random d × n matrix; transform() multiplies the data by it.

The difference is the matrix. GaussianRandomProjection fills it with Gaussian values. SparseRandomProjection's matrix is mostly zeros: its density r, the fraction of nonzero entries, defaults to 1/√n (with 20,000 features, only about 1 cell in 141 is nonzero), and each nonzero entry is +v or −v with equal probability:

```math
r = 1/√n          v = 1/√(d × r)
```

So the sparse version uses far less memory (about 25 MB instead of almost 1.2 GB in the book's example), is faster both to generate the matrix and to transform, keeps sparse inputs sparse, and preserves distances nearly as well. It is usually the better choice, especially for large or sparse datasets.

Neither has a cheap inverse: you must multiply the reduced data by the transpose of the matrix's pseudoinverse, which is very slow to compute for a large matrix.

Pages: 388-389 (Random Projection)

### Choices
- Both pick d the same way, but the Gaussian version learns its matrix from the data while the sparse version draws it at random, so the sparse one trains faster but distorts distances far more.
+ Both pick d the same way and project identically, but the sparse version's random matrix is mostly zeros, so it needs far less memory, runs faster and is usually preferable, with comparable quality.
- Both project identically, but the sparse version only accepts sparse inputs and the Gaussian version only dense ones; on dense data the Gaussian version is the faster and lighter of the two.
- The Gaussian version is a randomized PCA that approximates the first d principal components, while the sparse version is a true random projection; only the Gaussian one has a cheap inverse transform.

## 107. What are an instance's k-nearest neighbors, and why do manifold learning algorithms rely on them?
Type: foundation

The k-nearest neighbors of an instance are the k other training instances closest to it, usually by straight-line (Euclidean) distance in the original feature space. k is a hyperparameter; the book's LLE example uses k = 10.

Manifold learning algorithms rely on neighborhoods because of what a manifold is: a shape that may be curved overall but looks flat when you zoom in on a small patch. Between an instance and its nearest neighbors, straight-line distance is trustworthy, since the patch is nearly flat. Between far-apart instances it is not: two points on different layers of a Swiss roll are close in a straight line but far apart along the sheet.

So these algorithms only trust local information and stitch it together. LLE describes each instance as a weighted combination of its neighbors. Isomap links each instance to its nearest neighbors to build a graph and measures distances along the graph's paths. The curse of dimensionality is the caveat: in very high dimensions even the nearest neighbors can be far away.

Pages: 365, 392-394 (The Curse of Dimensionality; LLE; Other Dimensionality Reduction Techniques)

### Choices
- They are the k training instances closest to it; manifold methods rely on them because distances between far-apart instances are the reliable ones, while nearby distances are dominated by noise.
- They are the k features most correlated with the instance's label; manifold methods rely on them to choose the axes that keep the classes as far apart as possible.
+ They are the k training instances closest to it; manifold methods rely on them because a manifold is nearly flat locally, so nearby distances are reliable while long straight-line distances are not.
- They are the k centroids closest to it; manifold methods rely on them because replacing each instance by its distances to the centroids gives a new low-dimensional representation.

## 11. Walk through how locally linear embedding (LLE) reduces dimensionality.

Locally linear embedding (LLE) is a nonlinear dimensionality reduction technique: a manifold learning method that does not use a projection. It works in two steps.

1. For each training instance x⁽ⁱ⁾, find its k nearest neighbors, then find the weights wᵢⱼ that best reconstruct x⁽ⁱ⁾ as a weighted sum of those neighbors. The weights of non-neighbors are fixed at 0 and each instance's weights must sum to 1. These weights encode the local geometry.
2. Keep the weights fixed and find low-dimensional points z⁽ⁱ⁾ (d coordinates each) such that each z⁽ⁱ⁾ is as close as possible to the same weighted sum of its neighbors' images.

```math
Step 1:  Ŵ = argmin over W of  ∑ᵢ ‖ x⁽ⁱ⁾ − ∑ⱼ wᵢⱼ x⁽ʲ⁾ ‖²
Step 2:  Ẑ = argmin over Z of  ∑ᵢ ‖ z⁽ⁱ⁾ − ∑ⱼ ŵᵢⱼ z⁽ʲ⁾ ‖²
```

Step 1 fixes the instances and optimizes the weights; step 2 does the reverse.

Because it only preserves local relationships, LLE is good at unrolling twisted manifolds when there is not too much noise, but distances at larger scales are not preserved (the unrolled Swiss roll comes out as a stretched band, not a rectangle). Step 2 costs O(d × m²), so LLE scales poorly to very large datasets.

Figure: lle_steps.svg | Left: weights rebuild an instance from its neighbors. Middle: the same weights position its image in low dimension. Right: LLE's result on the Swiss roll

Pages: 390-393 (LLE)

### Choices
- It links each instance to its nearest neighbors to form a graph, then finds low-dimensional positions that preserve the number of nodes on the shortest path between every pair of instances.
- It finds weights that rebuild each instance from its nearest neighbors, then projects the data onto the d axes of greatest variance of the weight matrix, which preserves large-scale distances well.
- It finds low-dimensional positions at random, then repeatedly adjusts the weights linking each instance to its nearest neighbors until similar instances are close and dissimilar ones are far apart.
+ It finds weights that rebuild each instance as a linear combination of its nearest neighbors, then, keeping those weights fixed, finds low-dimensional positions that the same weights rebuild best.

## 12. Briefly contrast MDS, Isomap, t-SNE and LDA as dimensionality reduction techniques.

- Multidimensional scaling (MDS) tries to preserve the distances between instances. Random projection does that too, but only for high-dimensional data; MDS also works on low-dimensional data.
- Isomap connects each instance to its nearest neighbors to build a graph, then tries to preserve the geodesic distances, meaning distances measured along the shortest path through that graph rather than in a straight line. It works best on a smooth, low-dimensional manifold with a single global structure, like the Swiss roll.
- t-distributed stochastic neighbor embedding (t-SNE) tries to keep similar instances close and dissimilar ones apart. It is mostly used to visualize clusters in 2D or 3D, and is not meant as preprocessing for a model.
- Linear discriminant analysis (LDA) is a linear classifier that learns the most discriminative axes between the classes; projecting onto them keeps the classes as far apart as possible, a good step before another classifier. Unlike the others it uses the labels.

UMAP is a popular alternative to t-SNE for visualization: t-SNE is better at preserving local structure such as clusters, UMAP tries to preserve both local and global structure and scales better.

Figure: geodesic_vs_euclidean.svg | A and B are close in a straight line (what MDS preserves) but far apart along the neighbor graph (what Isomap preserves)

Pages: 393-395 (Other Dimensionality Reduction Techniques)

### Choices
- MDS preserves geodesic distances through a neighbor graph, Isomap preserves straight-line distances, t-SNE learns the most discriminative axes between classes, and LDA keeps similar instances close for visualization.
- MDS keeps similar instances close for visualization, Isomap projects onto the axes of greatest variance, t-SNE preserves distances between instances, and LDA unrolls manifolds without using the labels.
+ MDS preserves distances between instances, Isomap preserves geodesic distances through a neighbor graph, t-SNE keeps similar instances close (for visualization), and LDA projects onto the axes that best separate the classes.
- MDS, Isomap and t-SNE all preserve the weights that rebuild each instance from its neighbors, differing only in the number of neighbors, while LDA is an unsupervised linear projection like PCA.

## 108. You implement PCA yourself with an SVD routine, on features that all take large positive values, and the first component just points from the origin toward the middle of the data. What went wrong?
Type: scenario

You forgot to center the data. PCA assumes the dataset is centered on the origin: the principal components are meant to describe how instances vary around their mean, so each feature's mean must be subtracted before the SVD.

Reasoning step by step:
1. The SVD knows nothing about means. Fed the raw matrix, it finds the directions along which the rows are largest measured from the origin, not from the center of the cloud.
2. If every feature is large and positive, the dominant such direction is simply the one from the origin to the cloud's center. It says where the data is, not how it varies.
3. The following components are then forced to be orthogonal to that useless direction, so they are distorted too, and the "variance" kept per component is misleading.

Fix: subtract the per-feature mean of the training set from X, run the SVD on the centered matrix, and project the centered data onto the first d columns of V. Use the same training means to center new data. Scikit-Learn's PCA class does all of this automatically, which is why the problem only shows up in hand-written implementations or other libraries.

Pages: 377-378 (Principal Components; Using Scikit-Learn)

### Choices
- The features were not scaled to unit variance, so the feature with the largest range dominates; the first component always points toward the mean until every feature is standardized.
+ The data was not centered: PCA assumes it is centered on the origin, so the mean of each feature must be subtracted before the SVD, as Scikit-Learn's PCA class does automatically.
- The SVD returned the components in increasing order of variance, so the first row is the least informative axis; reading the components from the last row backward fixes it.
- The direction of a principal component is not guaranteed, so the first component came out flipped; multiplying it by −1 makes it point along the true axis of greatest variance.

## 109. Your training set is 400 GB on disk and the machine has 64 GB of RAM. A colleague suggests randomized PCA "because it's the fast one". What's wrong with that, and what do you do?
Type: scenario

Randomized PCA is fast, but speed is not the constraint here: memory is. Like regular PCA, randomized PCA requires the whole training set to fit in memory, so it cannot even start on 400 GB with 64 GB of RAM.

What randomized PCA buys is a lower compute cost, O(m × d²) + O(d³) instead of O(m × n²) + O(n³), by approximating only the first d components. That helps when d is much smaller than n and the data is in memory.

What to do instead:
1. Use incremental PCA, which is trained on one mini-batch at a time. Either load the data chunk by chunk and call partial_fit() on each chunk, or store it as a memory-mapped file and call fit() with a batch size, letting NumPy load only the part in use.
2. Transform the data in chunks too.
3. Accept that it is slower than regular PCA would be in memory.

If the dataset also has a huge number of features (tens of thousands or more), consider random projection: it never looks at the data to build its matrix, so it needs only the dataset's shape.

Pages: 384-387 (Randomized PCA; Incremental PCA; Random Projection)

### Choices
- Randomized PCA only approximates the components, so its result is too imprecise for large data; force a full SVD with svd_solver="full", which handles any dataset size exactly.
- Randomized PCA needs labels to pick its random directions; use LLE instead, since its cost grows only linearly with the number of instances and it works one neighborhood at a time.
- Nothing is wrong: randomized PCA reads the data one mini-batch at a time, which is exactly why it is fast, so it will handle 400 GB as long as d stays small.
+ Randomized PCA still needs the whole dataset in memory; use incremental PCA, feeding mini-batches with partial_fit() or fitting on a memory-mapped array, at the cost of slower training.

## 110. You have 5,000 documents, each a sparse vector of 2,000,000 word-count features. PCA runs out of memory. Which method fits, how many dimensions do you keep, and does the answer change if the vocabulary doubles?
Type: scenario

Use random projection, in its sparse form.

1. Why not PCA: with millions of features even randomized PCA can take too long and need too much memory. Random projection needs no training on the data at all: it only draws a random matrix from the dataset's shape, then one matrix multiplication reduces the data.
2. How many dimensions: the Johnson–Lindenstrauss equation gives the minimum d that keeps squared distances within a tolerance ε. With m = 5,000 instances and ε = 0.1 (10%):

```math
d ≥ 4 × log(5,000) / (0.1²/2 − 0.1³/3) ≈ 7,300
```

3. Does a bigger vocabulary change d? No. The equation uses only m and ε, not the number of features n. Going from 2 to 4 million features still gives 7,300. Adding documents would raise it, but only logarithmically.
4. Which class: SparseRandomProjection. Its matrix is mostly zeros, so it takes far less memory and time than the Gaussian version, it keeps sparse inputs sparse, and its quality is comparable.

Trade-offs: random projection loses a bit more signal than PCA, and you can tolerate a larger ε to get a smaller d. Treat ε (or d) as a hyperparameter and tune it by cross-validation.

Pages: 386-389 (Random Projection)

### Choices
- Incremental PCA, keeping the 154 dimensions that hold 95% of the variance; doubling the vocabulary doubles the number of dimensions needed, since the variance is spread over twice as many features.
- Sparse random projection down to about 7,300 dimensions for a 10% tolerance; doubling the vocabulary doubles the required dimensions, since the bound is proportional to the number of features.
+ Sparse random projection down to about 7,300 dimensions for a 10% tolerance; doubling the vocabulary changes nothing, since the bound depends on the number of instances and the tolerance only.
- LLE with 10 neighbors down to 2 dimensions, since text lies on a twisted manifold; doubling the vocabulary changes nothing, because LLE's cost depends on the number of features only.

## 111. PCA reduces your 3D dataset to 2D while keeping most of the variance, yet a classifier trained on the 2D data does much worse than on the 3D data. A plot shows a Swiss roll. What is happening and what do you try?
Type: scenario

High retained variance does not mean the structure that matters was kept. PCA is a projection onto a flat plane, and the Swiss roll is a 2D sheet rolled up in 3D with no useless dimension to remove. Flattening it squashes different layers of the roll on top of one another.

Step by step:
1. Along the sheet, two instances can be far apart (different turns of the roll) while being close in straight-line 3D distance.
2. A projection keeps straight-line structure, so those instances land next to each other in 2D. If the classes depend on position along the roll, the classes now overlap.
3. Variance only measures spread, so the squashed picture can still have plenty of it.

What to try: a manifold learning algorithm that unrolls the sheet instead of flattening it, such as LLE (good at unrolling twisted manifolds when noise is low) or Isomap (preserves distances along the manifold). Then judge the result the way that matters here: by the downstream classifier's performance.

One caution: unrolling is not guaranteed to make the task simpler. If the class boundary were a plain vertical plane in 3D, such as x₁ = 5, it would be easier to learn in the original space, and the right move would be not to reduce at all.

Figure: swiss_roll_project_vs_unroll.svg | Middle: what a projection does to the roll. Right: what unrolling does

Pages: 368-372, 390 (Manifold Learning; LLE)

### Choices
+ Projecting a rolled-up manifold onto a plane squashes separate layers together, mixing instances that are far apart along the sheet; try a manifold learning method such as LLE or Isomap and compare downstream accuracy.
- PCA's components flipped sign between fitting and transforming, so the classifier misreads its inputs; refit the PCA transformer and the classifier together in a single pipeline.
- Two dimensions are too few to hold 95% of the variance of a 3D dataset; let PCA choose the number of components from a variance ratio, which will unroll the sheet correctly.
- The curse of dimensionality makes the 2D instances too sparse for the classifier; project to an even lower dimension, or gather exponentially more training instances to restore the density.

## 112. A teammate always sets PCA to keep 95% of the variance before any classifier, saying 95% is the right amount. On MNIST that gives 154 dimensions. How do you challenge this?
Type: scenario

95% is a convenient default, not an optimum. The explained variance says how much spread the projection keeps; it says nothing directly about how well the next model will do. When PCA is a preprocessing step for a supervised model, the number of dimensions d is a hyperparameter like any other, and the right value depends on the model.

How to do it properly:
1. Put PCA and the classifier in one pipeline, so that both are refit together.
2. Search over d (and the classifier's own hyperparameters) with cross-validation, for example a randomized search.
3. Keep the value that gives the best validation performance.

The book's quick search on MNIST found that a random forest did best with just 57 dimensions, far below 154. A random forest is a powerful model; a linear model such as a linear classifier trained by stochastic gradient descent needs more dimensions, about 75. Both are still well under the 95% rule.

The trade-off to keep in mind: fewer dimensions give a smaller model and faster training and inference, but if you shrink too much you lose too much signal and the model underfits. Also check the baseline without PCA: reduction usually speeds up training but does not always improve the result.

Pages: 379-383 (Choosing the Right Number of Dimensions)

### Choices
- The rule is right for classifiers but the number is wrong: the variance to keep should be 99%, because every percent of variance dropped costs about one percent of accuracy.
- The rule should be replaced by the Johnson-Lindenstrauss equation, which gives the exact number of principal components needed from the number of instances, whatever the classifier.
- The rule is fine, since explained variance measures exactly the information a classifier uses; the 154 dimensions it gives on MNIST are therefore the best choice for any model.
+ The number of dimensions is a hyperparameter to tune by cross-validation in a pipeline with the classifier; on MNIST a random forest did best with 57 dimensions, a linear model with about 75.
