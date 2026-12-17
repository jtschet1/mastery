# Chapter 8 — Unsupervised Learning Techniques

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md. The chapter's coding practice is in coding_problems.md.

Revision notes: no card was removed from this file as non-technical (every
card is about an algorithm, a definition or a piece of math). The existing
cards 1-11 were rewritten to be self-contained (terms defined on first use,
formulas in display blocks, the code snippets in cards 2, 6 and 8 replaced by
prose). New cards are numbered from 101 upward and sit where they are needed
in study order, so numbers are not in order: 101-109 and 111-114 are
`Type: foundation` cards teaching concepts the other cards rely on, 110 is
an ordinary new card, and 115-120 are `Type: scenario` cards (situations to
diagnose). Every card ends with a `### Choices` block for multiple-choice
mode, and many have a `Figure:` drawn by figures/make_figures.py; like the
cards, both were written by Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. In clustering vocabulary, what are a cluster, a centroid, a cluster label, hard versus soft clustering, and an affinity?
Type: foundation

- A cluster is a group of similar instances found by the algorithm. There is no universal definition: some algorithms look for instances gathered around a central point, others for continuous regions of densely packed instances of any shape.
- A centroid is the central point of a cluster. In k-means it is the mean of the cluster's instances.
- An instance's cluster label is just the index of the cluster the algorithm assigned it to (0, 1, 2, ...). It is not a class label: nobody provided it, and the numbering is arbitrary. Clustering is unsupervised.
- Hard clustering assigns each instance to exactly one cluster.
- Soft clustering gives each instance one score per cluster instead, such as its distance to each centroid or the probability that it belongs to each cluster.
- An affinity is any measure of how well an instance fits a cluster, for example a similarity that is high near the centroid and falls off with distance.

Example: with 5 clusters, hard clustering returns one index per instance, such as 1; soft clustering returns 5 numbers, such as the distances 2.81, 0.33, 2.90, 1.49, 2.89.

Pages: 400, 403, 405, 407, 410 (Clustering Algorithms: k-means and DBSCAN; k-Means Clustering)

### Choices
- A cluster label is the class a human gave the instance; hard clustering uses those labels as targets, while soft clustering ignores them and returns only the cluster's centroid.
+ A centroid is a cluster's central point and a cluster label is the index of an instance's assigned cluster; hard clustering gives one cluster per instance, soft clustering a score (affinity) per cluster.
- A centroid is the instance farthest from the others and a cluster label is its distance to them; hard clustering gives a score per cluster, soft clustering exactly one cluster per instance.
- A centroid is a cluster's central point and a cluster label is the index of the nearest instance; hard clustering needs a fixed number of clusters, soft clustering finds that number by itself.

## 1. Walk through the k-means algorithm. Why is it guaranteed to converge, and what can still go wrong?

K-means looks for k centroids and assigns each instance to the closest one. If you knew the centroids, labeling the instances would be easy; if you knew the labels, each centroid would be the mean of its instances. Knowing neither, start by placing k centroids at random (for example on k instances picked at random), then alternate two steps until the centroids stop moving:
1. Assign each instance to the cluster whose centroid is closest.
2. Move each centroid to the mean of the instances assigned to it.

Why it converges: neither step can increase the mean squared distance between the instances and their closest centroids, and that quantity cannot be negative, so the algorithm must stop after a finite (usually small) number of steps.

What can go wrong: it may converge to a local optimum, a poor solution that depends on where the centroids started, for instance two centroids sharing one blob while another centroid covers two blobs. The remedies are a smarter initialization or several runs from different starts, keeping the best.

It is fast: its cost is generally linear in the number of instances m, clusters k and dimensions n.

Figure: kmeans_steps.svg | From random centroids (X marks): assign instances, move centroids to the means, and repeat until nothing moves

Pages: 411-412, 414, 416 (The k-means algorithm; Centroid initialization methods)

### Choices
- Start from random cluster parameters; alternate estimating each instance's probability of belonging to each cluster and updating every cluster's mean, covariance and weight; it always reaches the global optimum.
- Count the instances within a distance ε of each instance; chain together the instances that have enough neighbors; it converges in one pass but needs the number of clusters in advance.
+ Start from random centroids; alternate assigning instances to the closest centroid and moving centroids to their instances' mean; the squared distances can only decrease, but it may stop at a local optimum.
- Start from random centroids; alternate assigning instances to the closest centroid and moving centroids to their instances' mean; the squared distances can rise or fall, so convergence needs a decaying learning rate.

## 102. What is a k-means model's inertia, and what is it used for?
Type: foundation

Inertia is k-means' performance measure: the sum, over all instances, of the squared distance between the instance and its closest centroid.

```math
inertia = ∑ᵢ ‖ x⁽ⁱ⁾ − c⁽ⁱ⁾ ‖²
```

x⁽ⁱ⁾ is the i-th instance and c⁽ⁱ⁾ the centroid closest to it. Low inertia means instances sit close to their centroids, that is, tight clusters.

What it is for: comparing several k-means solutions that have the same k. K-means runs from several random starts and keeps the run with the lowest inertia. In the book's five-blob example the good solution has inertia 211.6, while two unlucky runs give 219.6 and 600.4.

What it is not for: choosing k by taking the minimum. Inertia keeps falling as k grows, because more centroids always put every instance closer to one (653.2 for k = 3, 211.7 for k = 5, 127.1 for k = 8 on the same data).

In Scikit-Learn it is the fitted model's inertia_ attribute, and score() returns the negative inertia, because a score must follow the rule that greater is better.

Pages: 416-417, 419 (Centroid initialization methods; Finding the optimal number of clusters)

### Choices
+ The sum of squared distances between each instance and its closest centroid; lower means tighter clusters, so it ranks runs that share the same k, but it always falls as k grows.
- The sum of squared distances between each pair of centroids; higher means better separated clusters, so the best number of clusters is the one that maximizes it.
- The mean over all instances of (b − a) / max(a, b), comparing distances to the instance's own cluster and to the next closest; it ranges from −1 to +1.
- The sum of squared distances between each instance and its closest centroid; lower means tighter clusters, so the best number of clusters is simply the one that minimizes it.

## 2. What's the difference between a k-means model's predict() and transform() methods, and what is transform() useful for?

predict() does hard clustering: it returns, for each instance, the index of the closest centroid. The boundaries between the regions assigned to each centroid form what is called a Voronoi tessellation. After fitting, the training instances' cluster indices are in labels_ and the centroids in cluster_centers_.

transform() is a form of soft clustering: it returns the distance from each instance to every centroid, an m × k matrix (m instances, k clusters). For example, with 5 centroids one instance might get 2.81, 0.33, 2.90, 1.49, 2.89, so predict() would return index 1 for it.

What transform() is useful for:
- Nonlinear dimensionality reduction: each instance's n features are replaced by k distances. With k smaller than n the dataset shrinks, yet often keeps enough information for later processing.
- Feature engineering: the distances, or similarities computed from them, can be added as extra features for another model.
- Choosing which instances to label by hand: in each column of the distance matrix, the smallest entry points to the instance closest to that centroid, a good representative of its cluster.

Pages: 407-408, 410, 434-435 (k-Means Clustering; Using Clustering for Semi-Supervised Learning)

### Choices
- predict() returns the probability that each instance belongs to each cluster, while transform() returns the single most likely cluster; transform() is used to assign new instances.
- predict() returns the index of the closest centroid, while transform() moves each instance onto its centroid; transform() is used to replace every pixel by its cluster's mean color.
- predict() returns the distance to every centroid, while transform() returns the index of the closest one; transform() is used to find which cluster new instances belong to.
+ predict() returns the index of the closest centroid, while transform() returns the distance to every centroid; the distances serve for dimensionality reduction, extra features, or finding representative instances.

## 3. How does k-means++ initialization work, and how does Scikit-Learn's KMeans initialize centroids by default?

K-means can get stuck in a poor solution when its starting centroids are badly placed. K-means++ is a smarter initialization that tends to pick starting centroids far from one another:
1. Pick the first centroid uniformly at random among the instances.
2. Pick the next centroid among the instances, choosing instance x⁽ⁱ⁾ with the probability below.
3. Repeat step 2 until there are k centroids, then run regular k-means.

```math
P(choose x⁽ⁱ⁾) = D(x⁽ⁱ⁾)² / ∑ⱼ D(x⁽ʲ⁾)²
```

D(x) is the distance from x to the closest centroid already chosen. Squaring it makes far-away instances much more likely to be picked, and an instance that is already a centroid has probability 0.

Spread-out starting centroids are far more likely to find every important cluster (like spreading out fishing boats to find more schools of fish), so far fewer restarts are needed, which more than pays for the extra work.

Scikit-Learn's KMeans uses k-means++ by default, in a greedy variant that samples several candidates at each step and keeps the best; the number of runs, n_init, then defaults to 1, versus 10 with purely random initialization. If you already know roughly where the centroids are, you can pass them directly.

Pages: 416-418 (Centroid initialization methods)

### Choices
- It places every centroid on a random instance, runs k-means 10 times and keeps the lowest inertia; Scikit-Learn uses this random initialization by default, with a single run.
+ It picks the first centroid at random, then each next one with probability proportional to its squared distance to the closest chosen centroid; Scikit-Learn uses a greedy variant by default, with a single run.
- It picks the first centroid at random, then each next one with probability inversely proportional to its distance to the closest chosen centroid; Scikit-Learn uses it by default, with 10 runs.
- It moves the centroids only slightly at each step, using a small random mini-batch of instances; Scikit-Learn uses this by default when the dataset does not fit in memory.

## 110. How do accelerated (Elkan) k-means and mini-batch k-means speed up k-means?

Both are variants of the basic algorithm that attack its cost in different ways.

Accelerated k-means (Elkan's algorithm) avoids many unnecessary distance calculations. It exploits the triangle inequality (the straight line is the shortest path: AC ≤ AB + BC) and keeps track of lower and upper bounds on the distances between instances and centroids, so it can often tell that a centroid cannot be the closest one without computing the distance. It gives the same kind of result as regular k-means. It helps on some large datasets with many clusters, but it does not always speed things up and can even slow training significantly, depending on the dataset.

Mini-batch k-means does not use the full dataset at each iteration. It takes a small random batch of instances and moves the centroids just slightly each time. This speeds up the algorithm and makes it possible to cluster huge datasets that do not fit in memory, for instance by reading them from a memory-mapped file on disk. Feeding batches by hand with partial_fit() is also possible but means doing the multiple initializations and keeping the best one yourself.

Pages: 418-419 (Accelerated k-means and mini-batch k-means)

### Choices
- Elkan's variant picks starting centroids that are far apart, reducing the number of restarts; mini-batch k-means runs several initializations in parallel and keeps the one with the lowest inertia.
- Elkan's variant uses small random batches and moves the centroids slightly each iteration; mini-batch k-means skips distance computations by using the triangle inequality and distance bounds.
+ Elkan's variant skips needless distance computations using the triangle inequality and distance bounds; mini-batch k-means uses small batches, moving centroids slightly each iteration, so it can handle data too big for memory.
- Elkan's variant builds a tree summarizing the data so that instances need not be stored; mini-batch k-means merges the nearest pair of clusters at each iteration until k remain.

## 103. What are the silhouette coefficient, the silhouette score and a silhouette diagram?
Type: foundation

An instance's silhouette coefficient measures how well it sits in its cluster:

```math
silhouette coefficient = (b − a) / max(a, b)
```

a is the mean distance from the instance to the other instances of its own cluster (the mean intra-cluster distance). b is the mean distance to the instances of the next closest cluster, the one other than its own for which this mean is smallest.

It ranges from −1 to +1. Close to +1: the instance is well inside its cluster and far from the others (a much smaller than b). Close to 0: it is near a cluster boundary. Close to −1: it may be in the wrong cluster (it is closer to another cluster's instances than to its own).

The silhouette score is the mean silhouette coefficient over all instances. Unlike inertia it does not automatically improve as k grows, so plotting it against k and looking for a peak is a more precise (but more expensive) way to choose k than the elbow.

A silhouette diagram plots every instance's coefficient, sorted by cluster and by value: one knife shape per cluster, whose height is the cluster's size and whose width shows its coefficients (wider is better). A cluster whose instances mostly fall short of the mean score is a bad cluster.

Figure: silhouette_ab.svg | For one instance (red): a averages the blue distances, b averages the orange ones; a farther cluster is ignored

Pages: 424-426 (Finding the optimal number of clusters)

### Choices
- The coefficient is (a − b) / max(a, b), with a the mean distance to the instance's own cluster and b to the next closest; near +1 the instance is probably in the wrong cluster.
- The coefficient is the squared distance from an instance to its closest centroid; the score is the sum over all instances, and it always falls as the number of clusters grows.
+ The coefficient is (b − a) / max(a, b), with a the mean distance to the instance's own cluster and b to the next closest; the score is its mean, and the diagram shows every coefficient per cluster.
- The coefficient is (b − a) / max(a, b), with a the distance to the instance's own centroid and b the distance to the farthest centroid; the score is the largest coefficient found.

## 4. What are k-means' main limitations, and what should you do to the features before running it?

- You must choose the number of clusters k, and a wrong k merges distinct clusters or chops real ones into pieces.
- It can converge to a poor local optimum, so it needs several runs or a smart initialization.
- It assigns instances by their distance to the centroids alone, which implicitly assumes roughly round clusters of similar size and density. It behaves poorly when clusters have very different sizes or densities, or nonspherical shapes such as elongated ellipsoids. On such data a solution with lower inertia can even be a worse clustering.
- It prefers clusters of similar sizes: when clustering an image's pixels by color, a small but vividly colored object may not get a cluster of its own unless k is large.

Before running it, scale the input features. Otherwise a feature with a large range dominates the distances, the clusters are very stretched along it, and k-means performs poorly. Scaling does not guarantee round clusters, but it generally helps.

Alternatives: for ellipsoidal clusters a Gaussian mixture model works much better; for clusters of arbitrary shape, try a density-based algorithm such as DBSCAN.

Figure: kmeans_vs_gmm.svg | Three ellipsoidal clusters of different sizes and orientations: k-means cuts across them, a Gaussian mixture recovers them

Pages: 419, 428, 430, 432 (Finding the optimal number of clusters; Limits of k-Means; Using Clustering for Image Segmentation)

### Choices
- It cannot scale to large datasets, costing about O(m²n), and it is sensitive to its neighborhood radius; reduce the features with PCA first, so that distances are computed faster.
- You must choose k, and it handles any cluster shape but only when densities are equal; remove the outliers from the features first, since a single outlier prevents convergence.
- It cannot assign new instances to clusters and it treats low-density points as anomalies; standardize the features first, so that every cluster ends up with the same number of instances.
+ You must choose k, it can hit poor local optima, and it does badly on clusters of different sizes, densities or nonspherical shapes; scale the features first, or clusters get stretched.

## 104. What is semi-supervised learning, and in what ways can clustering help when only a few instances are labeled?
Type: foundation

Semi-supervised learning is training with plenty of unlabeled instances and very few labeled ones, the usual situation when labels must be produced by hand. The aim is to make the unlabeled instances useful anyway.

Clustering helps in two ways:
- Choosing what to label. Cluster the training set into as many clusters as your labeling budget, and label the instance closest to each centroid (the representative instance) instead of random instances. Each label then stands for a whole group of similar instances.
- Label propagation. Copy each cluster's label to the other, unlabeled instances of that cluster, then train a supervised model on this much larger labeled set. Some propagated labels will be wrong, mostly for instances far from their centroid, so it can help to propagate only to the instances closest to each centroid (for example the closest 50%) and drop the rest.

Scikit-Learn also has classes that propagate labels automatically from a similarity matrix between all instances, and a self-training classifier that repeatedly trains, labels the unlabeled instances it is most confident about, and retrains.

Pages: 434-435, 437, 439 (Using Clustering for Semi-Supervised Learning)

### Choices
+ Training with few labeled and many unlabeled instances; clustering helps pick representative instances (closest to centroids) to label, and lets each cluster's label be propagated to its unlabeled members.
- Training with no labels at all; clustering helps by replacing the missing labels with cluster indices, which a classifier can then predict exactly as if they were the true classes.
- Training in which an expert labels the instances the model is least certain about; clustering helps by measuring that uncertainty as each instance's distance to the nearest decision boundary.
- Training with few labeled and many unlabeled instances; clustering helps by discarding the unlabeled instances that lie closest to a centroid, since those carry the least new information.

## 105. How does uncertainty sampling, the most common active learning strategy, work?
Type: foundation

Active learning is when a human expert interacts with the learning algorithm, providing labels for specific instances when the algorithm asks for them. The point is to spend a limited labeling effort on the instances that will teach the model the most. Uncertainty sampling is one of the most common strategies:

1. Train the model on the labeled instances gathered so far, and use it to make predictions on all the unlabeled instances.
2. Give the expert the instances the model is most uncertain about, that is, those where its estimated probability for the predicted class is lowest.
3. Add the new labels, retrain, and repeat until the improvement in performance stops being worth the labeling effort.

Example: a classifier that says 51% for one instance and 99% for another learns little from being told the second label; the first one sits near its decision boundary, so its label is the informative one.

Other strategies choose the instances that would change the model the most, that would reduce its validation error the most, or that different models (say a support vector machine and a random forest) disagree on.

Pages: 440 (Using Clustering for Semi-Supervised Learning)

### Choices
- Train on the labeled instances, predict on the unlabeled ones, add the predictions the model is most confident about as new labels with no expert involved, and repeat until none can be added.
+ Train on the labeled instances, predict on the unlabeled ones, have an expert label those where the model's estimated probability is lowest, and repeat until gains no longer justify the effort.
- Cluster the unlabeled instances, have an expert label the instance closest to each centroid, then copy each of those labels to every other instance of the same cluster.
- Train on the labeled instances, predict on the unlabeled ones, have an expert label those where the model's estimated probability is highest, and repeat until every prediction is confident.

## 5. Walk through how DBSCAN forms clusters and flags anomalies. When does it work well, and when does it struggle?

DBSCAN (density-based spatial clustering of applications with noise) defines clusters as continuous regions of high density. It has two hyperparameters: a radius ε (eps) and a count min_samples.

1. For each instance, count how many instances lie within distance ε of it. That region is its ε-neighborhood.
2. An instance with at least min_samples instances in its ε-neighborhood, itself included, is a core instance: it sits in a dense region.
3. All instances in a core instance's neighborhood belong to the same cluster. Since a neighborhood can contain other core instances, a long chain of neighboring core instances forms one single cluster.
4. Any instance that is not a core instance and has no core instance in its neighborhood is an anomaly (labeled −1).

Strengths: it finds any number of clusters of any shape, without being told how many; it is robust to outliers; it has just two hyperparameters. It works well when clusters are separated by low-density regions.

Weaknesses: it struggles when density varies a lot between clusters or when there is no sufficiently low-density region around some clusters, and at roughly O(m²n) it does not scale well to large datasets. Hierarchical DBSCAN (HDBSCAN) is often better at finding clusters of varying densities.

Figure: dbscan_concepts.svg | With min_samples = 4: core instances (blue), instances that are not core but lie in a core instance's neighborhood (orange), and an anomaly (red)

Pages: 441-442, 445-446 (DBSCAN)

### Choices
- It centers a circle on each instance and repeatedly shifts it to the mean of the instances inside, until it settles on a density peak; instances whose circles end together form a cluster.
- It marks instances with at least min_samples neighbors within ε as anomalies and groups all the others by their closest centroid; it needs the number of clusters and scales linearly.
+ It marks instances with at least min_samples neighbors within ε as core, chains neighboring core instances into clusters, and flags instances with no core neighbor as anomalies; it struggles with varying densities.
- It merges the nearest pair of clusters at each step, starting from single instances, until every instance is in one tree; cutting the tree at height ε gives the clusters.

## 6. Scikit-Learn's DBSCAN has no predict() method. What does a fitted DBSCAN expose, and how can you assign new instances to clusters?

After fitting, a DBSCAN model exposes each training instance's cluster index in labels_ (−1 for anomalies), the indices of the core instances in core_sample_indices_, and the core instances themselves in components_.

It cannot say which cluster a new instance belongs to. That is deliberate: different classification algorithms suit different tasks, so the choice is left to you. You train a classifier on the clustering result, using the cluster indices as targets.

A typical choice is a k-nearest neighbors classifier, which predicts for a new instance the majority label among the k training instances closest to it. Train it on the core instances and their cluster labels (or on all instances, or all but the anomalies; it depends on the task).

One catch: such a classifier always picks some cluster, even for an instance far from all of them, because its training set contains no anomalies. To flag those, also ask for the distance to the nearest training instance and label the new instance an anomaly (−1) when that distance exceeds a maximum, for example 0.2.

Pages: 442, 444-445 (DBSCAN)

### Choices
- It exposes the centroids of the clusters; new instances are assigned to the closest centroid, and those farther than ε from every centroid are labeled as anomalies.
+ It exposes the labels, the core instances and their indices; to handle new instances, train a classifier such as k-nearest neighbors on them, with a maximum distance beyond which an instance is an anomaly.
- It exposes each cluster's weight, mean and covariance matrix; new instances are assigned to the cluster with the highest probability, and low-density ones are labeled as anomalies.
- It exposes the labels, the core instances and their indices; new instances must be added to the training set and DBSCAN refit from scratch, since no classifier can be trained on cluster indices.

## 112. How do agglomerative clustering and BIRCH work, and what is each good for?
Type: foundation

Agglomerative clustering builds a hierarchy of clusters from the bottom up. Every instance starts as its own cluster; at each iteration the nearest pair of clusters is merged, like tiny bubbles on water attaching to each other until one big group remains. Recording every merge gives a binary tree of clusters whose leaves are the individual instances.
- Good for: clusters of various shapes; it works with any pairwise distance; and the tree is informative, since you can read off clusters at any scale instead of committing to one.
- Scaling: it scales to large numbers of instances only if you give it a connectivity matrix, a sparse m × m matrix saying which pairs of instances are neighbors. Without one it does not scale well.

BIRCH (balanced iterative reducing and clustering using hierarchies) was designed for very large datasets. During training it builds a tree structure holding just enough information to assign each new instance to a cluster quickly, without storing all the instances.
- Good for: huge datasets with limited memory; it can be faster than batch k-means with similar results.
- Limit: the number of features must not be too large (fewer than about 20).

Pages: 446-447 (Other Clustering Algorithms)

### Choices
- Agglomerative clustering splits the whole dataset in two repeatedly from the top down; BIRCH passes messages between instances until each one elects an exemplar, and it suits small datasets only.
- Agglomerative clustering summarizes the data in a compact tree so that it can handle huge datasets; BIRCH merges the nearest pair of clusters repeatedly and works with any pairwise distance.
- Agglomerative clustering shifts a circle around each instance toward higher density; BIRCH reduces a similarity matrix to a low-dimensional embedding and then runs k-means inside that space.
+ Agglomerative clustering repeatedly merges the nearest pair of clusters, giving a tree of clusters; BIRCH builds a compact tree summarizing the data, so it handles huge datasets with few features in limited memory.

## 113. How do mean-shift, affinity propagation and spectral clustering work?
Type: foundation

Mean-shift places a circle centered on each instance, computes the mean of the instances inside it, and shifts the circle to that mean; it repeats until every circle stops moving. Circles climb toward higher density until each sits on a local density maximum, and instances whose circles settle in the same place form a cluster. Like DBSCAN it finds any number of clusters of any shape and relies on local density, with a single hyperparameter (the circles' radius, called the bandwidth). Unlike DBSCAN it tends to chop clusters into pieces when their density varies internally. Cost: O(m²n).

Affinity propagation has instances repeatedly exchange messages until each has elected an instance (possibly itself) to represent it. The elected instances are called exemplars; an exemplar and its voters form a cluster. Exemplars tend to lie near cluster centers, as in k-means, but the number of clusters is found during training, and clusters of different sizes are handled well. Cost: O(m²).

Spectral clustering takes a similarity matrix between the instances, reduces it to a low-dimensional embedding, then runs another clustering algorithm (k-means in Scikit-Learn) in that space. It captures complex cluster structures and can cut graphs, but it scales poorly and dislikes clusters of very different sizes.

Pages: 447-448 (Other Clustering Algorithms)

### Choices
- Mean-shift embeds a similarity matrix in low dimension and clusters there; affinity propagation shifts circles toward density peaks; spectral clustering elects exemplars by passing messages between instances.
+ Mean-shift moves a circle from each instance toward a local density peak; affinity propagation has instances vote for exemplars by exchanging messages; spectral clustering embeds a similarity matrix in low dimension, then clusters there.
- Mean-shift moves each centroid to the mean of its assigned instances; affinity propagation copies labels to similar unlabeled instances; spectral clustering merges the nearest pair of clusters at each step.
- Mean-shift moves a circle from each instance away from dense regions to find the boundaries; affinity propagation needs the number of clusters; spectral clustering scales to very large datasets.

## 114. What are anomaly detection and density estimation, and how are they connected?
Type: foundation

Anomaly detection (also called outlier detection) is the task of learning what normal data looks like and then using that to detect abnormal instances. The abnormal instances are called anomalies or outliers; the normal ones are inliers. Typical uses are detecting fraud or defective products, and removing outliers from a dataset before training another model.

Density estimation is the task of estimating the probability density function of the random process that generated the dataset: a function over the feature space that is high where instances are common and low where they are rare.

The connection: once you have an estimated density, anomalies are simply the instances located in very low-density regions, places where the process almost never produces data. So a density estimator such as a Gaussian mixture model is also an anomaly detector: compute each instance's density and flag those below a threshold.

Clustering gives a cruder version of the same idea: an instance with low affinity to every cluster is likely to be an anomaly.

Pages: 399, 404 (Unsupervised Learning Techniques; Clustering Algorithms: k-means and DBSCAN)

### Choices
- Anomaly detection groups similar instances into clusters; density estimation counts the instances within a radius ε of each instance; the two are connected because large clusters are the anomalous ones.
- Anomaly detection learns what normal data looks like to flag abnormal instances; density estimation estimates the probability density function of the process behind the data; high-density instances are the likely anomalies.
+ Anomaly detection learns what normal data looks like to flag abnormal instances; density estimation estimates the probability density function of the process behind the data; instances in very low-density regions are likely anomalies.
- Anomaly detection needs labeled examples of anomalies to train a classifier; density estimation reduces the number of features; the two are connected because fewer features make anomalies easier to label.

## 106. What is a Gaussian distribution in several dimensions, and what do its mean and covariance matrix control?
Type: foundation

A Gaussian (normal) distribution is the bell-shaped distribution. In one dimension it has two parameters, the mean μ (where the bell is centered) and the standard deviation σ (how wide it is):

```math
f(x) = 1 / (σ √(2π)) × exp( −(x − μ)² / (2σ²) )
```

In n dimensions the bell becomes a hill, and instances drawn from it form a cloud that typically looks like an ellipsoid. It has two parameters:
- The mean μ, a vector of n numbers: the center of the cloud.
- The covariance matrix Σ, an n × n matrix: the cloud's size, shape and orientation. Its diagonal entries are the variances along each coordinate axis (how far the cloud spreads along that feature). Its off-diagonal entries are the covariances between pairs of features: when they are zero the ellipsoid's axes are parallel to the coordinate axes; when they are not, the ellipsoid is tilted.

Special cases: equal variances and zero covariances give a round (spherical) cloud; unequal variances with zero covariances give an axis-aligned ellipsoid; nonzero covariances give a tilted one.

The notation x ~ 𝒩(μ, Σ) means that x is sampled from the Gaussian with mean μ and covariance matrix Σ.

Figure: covariance_types.svg | Ellipses stand for Gaussians: round (equal variances), axis-aligned (diagonal covariance matrix), identical, and free tilted shapes

Pages: 449, 455 (Gaussian Mixtures)

### Choices
- A bell-shaped distribution; its mean sets the cloud's size and its covariance matrix sets the cloud's center, with off-diagonal entries giving the probability of each cluster.
+ A bell-shaped distribution whose samples form an ellipsoidal cloud; its mean is the cloud's center and its covariance matrix sets the cloud's size, shape and orientation.
- A distribution that is flat inside an ellipsoid and zero outside; its mean is the ellipsoid's center and its covariance matrix lists the distances between all pairs of instances.
- A bell-shaped distribution whose samples form a round cloud in every case; its mean is the cloud's center and its covariance matrix holds only the common radius.

## 107. What is a probability density function (PDF), and why is a density not a probability?
Type: foundation

A probability density function describes a continuous random variable. Its value at a point tells how concentrated the probability is around that point: high where outcomes are common, low where they are rare.

A density is not a probability:
- For a continuous variable, the probability of hitting any exact value is zero. Probabilities belong to regions, not points.
- The probability that the outcome falls in a region is the integral of the PDF over that region (the area under the curve in one dimension).
- The integral over the whole space is 1.
- A density can be any positive value, including values above 1. A very narrow bell must be very tall for its area to equal 1.

Example: a Gaussian mixture's score_samples() method returns the log of the PDF at each instance; values like −2.61 or −3.57. Taking the exponential gives the densities themselves. A greater score means a denser location, which is all that anomaly detection needs: it compares densities and never has to turn them into probabilities.

Pages: 399, 452-453 (Unsupervised Learning Techniques; Gaussian Mixtures)

### Choices
- A function giving the probability of each exact value of a continuous variable; its values lie between 0 and 1 and add up to 1 over all the possible values.
- A function of the model's parameters with the data held fixed, telling how plausible each parameter value is; it need not integrate to 1 over the parameter values.
- A function giving the probability that a continuous variable is below each value; it rises from 0 to 1, and its slope at a point is the probability of that point.
+ A function whose integral over a region gives the probability of falling in that region; it integrates to 1 over the whole space, but its value at a point can exceed 1.

## 108. What generative process does a Gaussian mixture model assume, and what parameters must be estimated?
Type: foundation

A Gaussian mixture model with k clusters assumes each instance was produced in two random steps:
1. Pick a cluster at random among the k clusters. Cluster j is picked with probability ϕ⁽ʲ⁾, called the cluster's weight; the weights sum to 1. The index of the cluster picked for instance i is written z⁽ⁱ⁾.
2. Sample the instance's location x⁽ⁱ⁾ from that cluster's Gaussian distribution, which has mean μ⁽ʲ⁾ and covariance matrix Σ⁽ʲ⁾.

```math
z⁽ⁱ⁾ = j with probability ϕ⁽ʲ⁾          x⁽ⁱ⁾ ~ 𝒩(μ⁽ʲ⁾, Σ⁽ʲ⁾)
```

You observe only the locations x⁽ⁱ⁾. You are not told which cluster produced each instance (z⁽ⁱ⁾ is hidden), nor the parameters. Training means estimating, from the data alone, the weights ϕ⁽¹⁾ to ϕ⁽ᵏ⁾, the means μ⁽¹⁾ to μ⁽ᵏ⁾ and the covariance matrices Σ⁽¹⁾ to Σ⁽ᵏ⁾. In the simplest variant you must supply k.

Example: data made of two clusters of 500 instances and one of 250 has true weights 0.4, 0.4 and 0.2; a fitted model recovers about 0.40, 0.39 and 0.21.

Because the model describes how data is produced, it is a generative model: run the two steps and you get new instances.

Pages: 449-450, 452 (Gaussian Mixtures)

### Choices
- Each instance is placed at the mean of its k nearest neighbors, then Gaussian noise is added; the parameters to estimate are the neighborhood radius ε and the minimum number of samples.
+ Each instance picks a cluster j with probability equal to its weight ϕ⁽ʲ⁾, then is sampled from that cluster's Gaussian; the weights, means and covariance matrices must all be estimated.
- Each instance is sampled from one Gaussian, then assigned to the closest of k centroids; the parameters to estimate are the k centroids, the clusters all having the same round shape.
- Each instance picks a cluster with equal probability 1/k, then is sampled from that cluster's Gaussian; only the means must be estimated, since weights and covariances are fixed in advance.

## 7. How does the expectation-maximization (EM) algorithm fit a Gaussian mixture model, and how does it compare with k-means?

A Gaussian mixture's clusters each have a weight ϕ (the share of instances it generates), a mean μ (its center) and a covariance matrix Σ (its size, shape and orientation). EM estimates them all. It starts from random cluster parameters, then repeats two steps until convergence:
- Expectation step: using the current parameters, estimate for each instance the probability that it belongs to each cluster. These probabilities are called the clusters' responsibilities for the instance.
- Maximization step: update each cluster's weight, mean and covariance matrix using all the instances, each weighted by the cluster's responsibility for it. A cluster's update is driven mostly by the instances it is most responsible for.

Compared with k-means: same alternation (assign instances, then update clusters), but EM uses soft assignments (a probability per cluster) where k-means uses hard ones (the closest centroid), and it learns each cluster's size, shape, orientation and weight, not just its center. EM can be seen as a generalization of k-means.

Like k-means, EM can converge to a poor solution, so run it several times and keep the best. In Scikit-Learn's GaussianMixture the number of runs, n_init, defaults to 1, so raise it.

Figure: em_responsibilities.svg | Two clusters in one dimension. Top: each cluster's weighted Gaussian. Bottom: the responsibilities, the share of an instance at x credited to each cluster

Pages: 450-451 (Gaussian Mixtures)

### Choices
- It alternates assigning every instance to its single closest cluster center and moving each center to the mean of its instances; unlike k-means, it also needs the neighborhood radius ε.
- It alternates a maximization step that assigns each instance to its most likely cluster and an expectation step that reduces the number of clusters; unlike k-means, it always finds the global optimum.
- It alternates estimating each instance's probability of belonging to each cluster and updating only the cluster means with hard assignments; like k-means, it assumes round clusters of equal weight.
+ It alternates estimating each instance's probability of belonging to each cluster (expectation) and updating every cluster's weight, mean and covariance with those probabilities (maximization); k-means uses hard assignments and learns centers only.

## 8. Besides hard clustering, what can you do with a fitted Gaussian mixture model, and how would you use it to detect anomalies?

- Soft clustering: predict_proba() gives the probability that each instance belongs to each cluster (predict() gives only the most likely cluster).
- Generating data: a Gaussian mixture is a generative model, so sample() draws new instances from it, along with the cluster each came from.
- Density estimation: score_samples() returns the log of the probability density at each instance's location. The greater the score, the denser the region.

Anomaly detection uses the density: any instance in a low-density region is considered an anomaly. You choose the density threshold. If, say, 2% of products are known to be defective, set the threshold at the 2nd percentile of the training instances' densities, so that about 2% of instances fall below it and get flagged.

Tuning the threshold is the usual precision/recall trade-off. Too many false positives (good products flagged as defective)? Lower the threshold. Too many false negatives (defective products not flagged)? Raise it.

One caveat: the model tries to fit all the data, outliers included. Too many of them bias its idea of normal, and some outliers then look normal. Fit once, remove the most extreme outliers, and fit again on the cleaned data.

Figure: gmm_density_anomalies.svg | A fitted Gaussian mixture: density contours, the three cluster means, and the 2% of instances with the lowest density flagged as anomalies (stars)

Pages: 452-453, 458-459, 461 (Gaussian Mixtures; Using Gaussian Mixtures for Anomaly Detection)

### Choices
- Soft clustering and sampling of new instances; for anomaly detection, flag the instances whose distance to the nearest cluster mean exceeds ε, raising ε when there are too many false negatives.
- Soft clustering, sampling and density estimation; for anomaly detection, flag the instances whose density is above a threshold, lowering the threshold when there are too many false positives.
+ Soft clustering, sampling of new instances and density estimation; for anomaly detection, flag the instances whose density is below a threshold, lowering the threshold when there are too many false positives.
- Soft clustering and dimensionality reduction; for anomaly detection, flag the instances whose reconstruction error is above a threshold, since the model rebuilds normal instances far better than anomalies.

## 9. What does a Gaussian mixture's covariance_type hyperparameter control, and why might you change it from the default?

Each cluster of a Gaussian mixture has a covariance matrix that sets its size, shape and orientation. The covariance_type hyperparameter constrains those matrices, and therefore the shapes the clusters can take:
- "full" (the default): each cluster has its own unconstrained covariance matrix, so any ellipsoidal shape, size and orientation.
- "tied": all clusters share one covariance matrix, so they all have the same shape, size and orientation.
- "diag": any ellipsoidal shape and size, but the ellipsoid's axes must be parallel to the coordinate axes (diagonal covariance matrices).
- "spherical": round clusters, though with different diameters (different variances).

Why constrain? Fewer parameters to learn. When there are many dimensions, many clusters or few instances, the EM algorithm struggles to converge to a good solution, and limiting the range of shapes makes the task easier.

It is also cheaper. With m instances, n dimensions and k clusters:

```math
"spherical" or "diag": O(k m n)          "tied" or "full": O(k m n² + k n³)
```

So the unconstrained types do not scale to large numbers of features.

Figure: covariance_types.svg | The cluster shapes each setting allows

Pages: 455-456, 458 (Gaussian Mixtures)

### Choices
- It sets how many times EM is restarted from different random parameters, the best run being kept; raise it from its default of 1 because EM can converge to poor solutions.
- It constrains the clusters' weights: "tied" forces equal weights and "full" frees them; constraining helps when clusters have very different numbers of instances or densities.
- It constrains the clusters' shapes: "spherical" is the default and "full" forces identical ellipsoids; freeing the shapes means fewer parameters, which helps EM converge with few instances.
+ It constrains the clusters' covariance matrices and hence their shapes, from "full" (any ellipsoid, the default) down to "spherical"; constraining means fewer parameters, which helps EM converge and costs less.

## 109. What is the difference between probability and likelihood, and what are maximum likelihood and maximum a-posteriori estimation?
Type: foundation

Take a statistical model f(x; θ), where x is an outcome and θ the model's parameters.
- Probability describes how plausible an outcome x is when the parameters θ are known. Fix θ and f becomes a probability density function of x.
- Likelihood describes how plausible parameter values θ are once the outcome x has been observed. Fix x and the same f becomes the likelihood function of θ.

```math
ℒ(θ | x) = f(x; θ)
```

The likelihood function is not a probability distribution: a PDF integrates to 1 over all x, but the likelihood integrated over all θ can be any positive value.

Maximum likelihood estimation (MLE) picks the θ that maximizes the likelihood of the observed data. In practice one maximizes the log of the likelihood: the logarithm is strictly increasing, so the maximum is at the same θ, and it turns the product of the likelihoods of independent instances into a sum, since log(ab) = log(a) + log(b).

Maximum a-posteriori (MAP) estimation is used when a prior distribution g(θ) over the parameters exists: maximize ℒ(θ|x) × g(θ) instead. Since the prior constrains the parameters, MAP is like a regularized MLE.

Figure: pdf_vs_likelihood.svg | The book's toy model, two Gaussians centered at −4 and +1 whose common standard deviation is θ. Left: the PDF for θ = 1.3. Right: the likelihood of θ after observing x = 2.5, maximal near θ = 1.66

Pages: 463, 465-466 (Selecting the Number of Clusters)

### Choices
- Probability and likelihood are the same function of x with θ fixed, both integrating to 1; maximum likelihood picks the most probable outcome x, and MAP picks the second most probable one.
- Probability rates parameters θ given an observed outcome; likelihood rates outcomes x given θ; maximum likelihood minimizes the likelihood, and MAP divides it by a prior over θ.
+ Probability rates outcomes x given known parameters θ; likelihood rates parameters θ given an observed outcome; maximum likelihood picks the θ maximizing the likelihood, and MAP also multiplies in a prior over θ.
- Probability rates outcomes x given known parameters θ; likelihood rates parameters θ given an observed outcome and integrates to 1 over θ; maximum likelihood averages θ under that distribution.

## 10. How do the BIC and AIC use the maximized likelihood to choose a Gaussian mixture's number of clusters?

Inertia and the silhouette score are not reliable for Gaussian mixtures, because they assume roughly spherical clusters of similar sizes. Instead, fit a model for each candidate number of clusters k and pick the one that minimizes an information criterion:

```math
BIC = log(m) × p − 2 × log(L̂)
AIC = 2 × p − 2 × log(L̂)
```

m is the number of instances. p is the number of parameters the model learned (more clusters means more weights, means and covariance entries). L̂ is the maximized value of the model's likelihood function: the likelihood of the data under the fitted parameters, a measure of how well the model fits.

Reading the formulas: the term −2 × log(L̂) rewards a good fit (it gets smaller as the fit improves), and the first term penalizes having many parameters. Adding clusters always improves the fit, so without the penalty you would always choose the largest k. Lower is better for both.

BIC and AIC often select the same model. When they differ, BIC's penalty is heavier (it grows with log(m)), so it tends to pick a simpler model that fits the data a little less well, especially on large datasets.

Figure: bic_aic_vs_k.svg | Both criteria fall steeply until k = 3, the true number of clusters, then creep back up as extra clusters add parameters without improving the fit much

Pages: 461-462, 466 (Selecting the Number of Clusters)

### Choices
- Both subtract a penalty for the number of parameters from the fit term, and the model with the highest value wins; the AIC's penalty grows with the number of instances, so it picks simpler models.
+ Both add a penalty growing with the number of parameters to −2 × log(L̂), which rewards fit, and the lowest value wins; the BIC's penalty also grows with log(m), so it tends to pick simpler models.
- Both measure the mean squared distance between each instance and its cluster's mean, and the elbow of the curve wins; the BIC divides it by the number of clusters.
- Both add a penalty growing with the number of parameters to −2 × log(L̂), and the lowest value wins; the two always select the same model, since they differ by a constant.

## 111. What is a Bayesian Gaussian mixture model, and how does it remove the need to choose the number of clusters?
Type: foundation

A Bayesian Gaussian mixture model (Scikit-Learn's BayesianGaussianMixture class) is a variant of the Gaussian mixture that can give weights equal or close to zero to clusters it does not need. Instead of searching for the best number of clusters by hand, you set the number of components to a value you have good reason to believe is larger than the true number, and the algorithm eliminates the unnecessary clusters automatically.

Example: on a dataset made of three Gaussian clusters, asking for 10 components gives the weights 0.40, 0.21, 0.39, 0, 0, 0, 0, 0, 0, 0. Three clusters carry everything; the other seven are switched off.

Two cautions:
- You still need some minimal knowledge of the problem to choose an upper bound that is high enough.
- It is still a mixture of Gaussians, so it still looks for ellipsoids. On the two interleaved crescents of the moons dataset it finds eight ellipsoidal clusters instead of two. The density estimate is not bad, so it could still serve for anomaly detection, but the clustering is wrong. For clusters of arbitrary shape use a density-based algorithm such as DBSCAN.

Pages: 468-469 (Bayesian Gaussian Mixture Models)

### Choices
- A Gaussian mixture fitted once per candidate number of clusters, keeping the fit with the lowest BIC; it works for clusters of any shape, including interleaved crescents.
- A Gaussian mixture that starts with one cluster and splits clusters until the likelihood stops improving; you set a lower bound on the number of clusters and it only adds what is needed.
+ A Gaussian mixture that can give near-zero weights to unneeded clusters; you set the number of components above the expected number of clusters and it eliminates the surplus automatically.
- A Gaussian mixture whose clusters all share one covariance matrix, which leaves fewer parameters to learn; you set the exact number of clusters and it learns only their means.

## 11. Besides Gaussian mixtures, which anomaly and novelty detection algorithms does Scikit-Learn offer, and how does each one work?

- Fast-MCD (minimum covariance determinant; the EllipticEnvelope class): assumes the inliers come from one single Gaussian distribution (not a mixture) and that the dataset is contaminated with outliers. It estimates the Gaussian's elliptic envelope while ignoring the instances most likely to be outliers, which gives a better envelope. Useful for cleaning up a dataset.
- Isolation forest: builds a forest of random trees. At each node it picks a random feature and a random threshold between that feature's minimum and maximum, splitting the data in two, until every instance is isolated. Anomalies lie far from the rest, so on average across the trees they are isolated in fewer splits. Efficient, especially in high dimensions.
- Local outlier factor (LOF): compares the density of instances around a given instance with the density around its nearest neighbors. An anomaly is often more isolated than its neighbors are.
- One-class SVM: a kernelized support vector machine implicitly maps instances to a high-dimensional space; with only one class, it separates the instances from the origin there, which in the original space amounts to a small region enclosing all the instances. A new instance outside it is an anomaly. Better suited to novelty detection; does not scale to large datasets.
- PCA or any reducer with an inverse transformation: an anomaly's reconstruction error is usually much larger than a normal instance's.

Figure: isolation_forest.svg | Random splits (blue lines) isolate the far-away anomaly after 2 cuts, but need 9 to isolate an instance in the middle of the crowd

Pages: 471-472 (Other Algorithms for Anomaly and Novelty Detection)

### Choices
+ Fast-MCD fits one Gaussian envelope while ignoring likely outliers; isolation forest isolates anomalies in few random splits; LOF compares local densities; one-class SVM encloses the data in a small region; PCA flags large reconstruction errors.
- Fast-MCD isolates anomalies in few random splits; isolation forest fits one Gaussian envelope around the inliers; LOF encloses the data in a small region; one-class SVM compares each instance's local density with its neighbors'.
- Fast-MCD fits a mixture of Gaussians; isolation forest flags the instances that need the most random splits to be isolated; LOF flags instances denser than their neighbors; one-class SVM needs labeled anomalies.
- Fast-MCD merges the nearest pair of clusters; isolation forest elects exemplars by passing messages; LOF shifts circles toward density peaks; one-class SVM embeds a similarity matrix; PCA flags small reconstruction errors.

## 115. You cluster customers with k-means on two features, annual income in dollars (20,000 to 200,000) and age in years (18 to 90). The clusters come out as horizontal bands of income, ignoring age. Why, and what do you do?
Type: scenario

The features were not scaled, so income dominates every distance.

Step by step:
1. K-means assigns each instance to the closest centroid, and closeness is plain straight-line distance over all features.
2. Income differences are in the tens of thousands, age differences in the tens. A 5,000-dollar gap counts as much as 5,000 years of age would, so age contributes essentially nothing to any distance.
3. The algorithm therefore sees a cloud enormously stretched along the income axis and slices it into consecutive income ranges. Whatever structure exists along age is invisible to it.

Fix: scale the input features before running k-means (for example standardize each one to mean 0 and standard deviation 1), ideally in the same pipeline so that new customers are scaled the same way. Then a typical difference in age weighs about as much as a typical difference in income.

What scaling does not promise: it does not guarantee nice round clusters. If, after scaling, the real groups are elongated or have very different sizes or densities, k-means will still handle them poorly and a Gaussian mixture or DBSCAN may suit better. But scaling generally helps k-means, and without it the result is mostly an artifact of the units.

Pages: 430 (Limits of k-Means)

### Choices
- K-means found a local optimum because of an unlucky initialization; increase the number of initializations and keep the solution with the lowest inertia, which will bring the age structure back.
- The number of clusters is too small for age to matter; raise k until the inertia stops decreasing, at which point the clusters will be split along the age feature as well.
+ The features were not scaled, so the large-range income dominates the distances and the clusters are stretched along it; scale the features before k-means, which generally helps without guaranteeing round clusters.
- K-means cannot use two features with different units; cluster on income alone, then run a second k-means on age inside each income cluster to recover the age groups.

## 116. To choose k for k-means, a colleague trains models for k = 2 to 10 and picks k = 10 because it has the lowest inertia. What is wrong, and how should k be chosen?
Type: scenario

Inertia is the wrong tool for comparing models with different k, because it decreases every time k increases. The more centroids there are, the closer each instance is to its nearest one, whether or not the extra clusters mean anything. On the book's five-blob dataset the inertia is 653.2 for k = 3, 211.7 for k = 5 and 127.1 for k = 8: the lowest value belongs to a model that chops good clusters into pieces. Taken to the extreme, one centroid per instance gives an inertia of zero.

Better ways:
1. Elbow rule: plot inertia against k and look for the bend, where it stops dropping fast. Any lower k is much worse; any higher k helps little. It is coarse: on that dataset the elbow is at k = 4, though there are five blobs.
2. Silhouette score: plot the mean silhouette coefficient against k and look for the peak. It does not automatically improve with k. There it shows that k = 4 is very good, that k = 5 is good too, and that both beat 6 or 7, which the inertia plot could not show.
3. Silhouette diagrams: look at each cluster's coefficients. A cluster where most instances fall short of the mean score is a bad one; and you may prefer the k that gives clusters of similar sizes (k = 5 here) even if its score is slightly lower.

Figure: kmeans_choose_k.svg | Left: inertia only ever falls. Right: the silhouette score has a peak

Pages: 419-420, 424-426 (Finding the optimal number of clusters)

### Choices
- Inertia rises with k, so the lowest value simply means too few clusters; choose the k with the highest inertia, or the k where the silhouette score is closest to zero.
- Inertia is unreliable because k-means is random; rerun every model with more initializations and then keep the k with the lowest inertia, which will then be the correct choice.
- Inertia compares models fairly, but only on held-out data; compute it on a validation set and take the lowest value, since extra clusters stop helping on instances not used in training.
+ Inertia always decreases as k grows, so its minimum just favors the largest k; look for the elbow of the inertia curve, or better, the peak of the silhouette score, and check the silhouette diagrams.

## 117. Your data has three elongated, tilted clusters of different sizes and densities. K-means with k = 3 cuts one cluster in two, and a rerun with lower inertia looks even worse. What is happening and what do you use instead?
Type: scenario

K-means is being asked for something it cannot do. It assigns each instance to the nearest centroid, so the boundary between two clusters is always the straight line halfway between their centroids. That implicitly assumes round clusters of similar size and density. With stretched, tilted clusters, the far end of one cluster is closer to a neighbor's centroid than to its own, so it gets chopped off (in the book's example, 25% of the middle cluster goes to its neighbor).

Why lower inertia is not better here: inertia only measures how close instances are to their centroids. Splitting a long cluster in two and merging two others can reduce it while being a terrible clustering. Inertia rewards compact round groups, not correct ones.

What to use: a Gaussian mixture model. Each of its clusters has its own mean, covariance matrix (size, shape, orientation) and weight, so ellipsoidal clusters of different sizes and densities are exactly what it models.

Two follow-ups:
- Choose the number of clusters with the BIC or AIC, not inertia or the silhouette score, which are unreliable when clusters are not spherical or differ in size.
- Run EM several times (raise n_init) and keep the best solution.

If the clusters were not even ellipsoidal (crescents, rings), a Gaussian mixture would fail too, and DBSCAN would be the tool.

Figure: kmeans_vs_gmm.svg | The same three clusters split by k-means (left) and recovered by a Gaussian mixture (right)

Pages: 428, 449, 461 (Limits of k-Means; Gaussian Mixtures; Selecting the Number of Clusters)

### Choices
+ K-means assigns by distance to centroids, which suits round clusters of similar size, and inertia rewards compactness, not correctness; use a Gaussian mixture, choosing its number of clusters with the BIC or AIC.
- K-means is stuck in a local optimum; keep rerunning it with more initializations, because the run with the lowest inertia is by definition the best clustering of the data.
- K-means needs more clusters for elongated data; raise k until the silhouette score peaks, then use that same score to compare it fairly with a Gaussian mixture.
- K-means fails because the densities differ; use mean-shift, which follows local density and never splits a cluster that has internal variations in density.

## 118. You run DBSCAN with eps = 0.05 and min_samples = 5 on 1,000 points forming two interleaved crescents. It returns seven clusters and marks dozens of points as anomalies. What is happening and what do you change?
Type: scenario

The neighborhoods are too small for the density of the data.

Step by step:
1. An instance is a core instance only if at least min_samples = 5 instances (itself included) lie within eps = 0.05 of it.
2. With such a small radius, many points in thinner stretches of the crescents have fewer than 5 neighbors, so they are not core instances.
3. A cluster is a chain of neighboring core instances. Wherever the chain of core instances is interrupted, the crescent breaks into separate clusters: hence seven clusters instead of two.
4. Points that are not core and have no core instance in their neighborhood are labeled −1: hence the many anomalies.

Fix: widen the neighborhoods. Raising eps to 0.2 makes almost every point a core instance, the chains run the whole length of each crescent, and the result is the two crescents with no anomalies. (Lowering min_samples acts in the same direction.)

Do not overshoot: if eps is larger than the gap between the two crescents, core instances of one become neighbors of the other and everything merges into one cluster. DBSCAN's result is sensitive to eps.

A structural limit: one eps applies everywhere, so if clusters have very different densities no single value suits them all. HDBSCAN is often better in that case.

Figure: dbscan_eps.svg | The same 1,000 points with eps = 0.05 (fragmented, many anomalies) and eps = 0.2 (two clean clusters)

Pages: 441-442, 445-446 (DBSCAN)

### Choices
- DBSCAN was not told the number of clusters, so it guessed seven; set the number of clusters to 2 and it will merge the fragments and reassign the anomalies to them.
- The neighborhoods are too large, so separate dense regions are being split apart; decrease eps below 0.05 until the seven clusters merge into two and the anomalies vanish.
- DBSCAN looks for round clusters and cannot follow crescents, so it cuts them into blobs; switch to k-means with k = 2, which handles interleaved shapes and reports no anomalies.
+ The neighborhoods are too small, so few points are core instances and the chains of core instances break; increase eps (to 0.2 here), but not so far that the two crescents merge.

## 119. You fit a Gaussian mixture with 10 clusters and default settings on 300 instances with 50 features. Each run gives different clusters, some covering only a handful of points. What is going on and what do you try?
Type: scenario

Two separate problems: too many parameters for the data, and a single unlucky run.

1. Count the parameters. By default each cluster has its own unconstrained ("full") covariance matrix. With n = 50 features, a symmetric covariance matrix has 50 × 51 / 2 = 1,275 free entries, plus 50 for the mean. Ten clusters means over 13,000 parameters, estimated from 300 instances. The book's warning applies in full: with many dimensions, many clusters or few instances, EM struggles to converge to a good solution.
2. Count the runs. EM, like k-means, can converge to a poor solution depending on its random start, and the default is a single run (n_init = 1). Different seeds then give different answers.

What to try:
- Constrain the covariance matrices to cut the number of parameters: "spherical" (round clusters, one variance each), "diag" (axis-aligned ellipsoids, 50 variances each) or "tied" (one shared matrix). This also lowers the training cost from O(kmn² + kn³) to O(kmn) for the first two.
- Raise n_init (the book uses 10) and keep the best run; check that it converged.
- Reduce the difficulty: fewer clusters (compare values of k with the BIC or AIC, which penalize parameters), or fewer dimensions, for example with PCA first.

Pages: 451, 455-456, 458 (Gaussian Mixtures)

### Choices
- The features are not scaled, so one of them dominates the distances to the centroids; standardize the features and the ten clusters will come out round and identical on every run.
+ There are far too many parameters for 300 instances and EM is run only once; constrain the covariance type, raise n_init, and consider fewer clusters or fewer dimensions.
- The model is underfitting because ten clusters are too few for 50 features; add clusters until the likelihood stops rising, which also makes the runs agree with one another.
- Gaussian mixtures are deterministic, so differing runs mean the data contains outliers; raise the density threshold until the small clusters disappear, then fit again.

## 120. You have 1,400 unlabeled digit images and a budget to label only 50. Labeling 50 random images and training logistic regression gives 75.8% test accuracy. How can clustering push this toward the 90.9% of a fully labeled training set?
Type: scenario

Spend the 50 labels where they count, then spread them.

1. Label representative images, not random ones. Run k-means with k = 50 on the training set. For each cluster, find the image closest to its centroid and label those 50 by hand. Each label now stands for a whole group of similar images. Training on these 50: 83.4%, up from 75.8%, with the same labeling effort.
2. Propagate the labels. Give every image in a cluster the label of that cluster's representative. Now all 1,400 images carry a label, most of them correct. Training on that: 86.9%.
3. Propagate only where it is safe. Images far from their centroid are the likeliest to be near a cluster boundary or outliers, so their propagated label is the least trustworthy. Keep, in each cluster, only the 50% of images closest to the centroid and drop the rest. Training on this partially propagated set: 88.4%. The propagated labels that remain are about 98.9% accurate.

So with 50 hand labels (about 5 per digit) the model gets close to the fully supervised 90.9%.

A possible next step is a few rounds of active learning: train, find the images the model is least sure about, have those labeled, and repeat.

Pages: 434-435, 437-438, 440 (Using Clustering for Semi-Supervised Learning)

### Choices
- Cluster into 10 clusters, one per digit, and use each image's cluster index as its label for all 1,400 images, so that no manual labeling is needed at all.
- Cluster into 50 clusters, label the image farthest from each centroid since outliers are the most informative, then copy that label to every image in its cluster.
+ Cluster into 50 clusters, label the image closest to each centroid, propagate each label to its cluster, and keep only the instances closest to the centroids, dropping likely outliers.
- Cluster into 50 clusters, label 50 random images, then discard every cluster that contains no labeled image, so that the model trains only on regions where labels exist.
