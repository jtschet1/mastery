# Chapter 8 — Unsupervised Learning Techniques

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. Answers below
are the author's, from the exercise solutions at the end of
`handson-mlp-main/08_unsupervised_learning.ipynb`, converted to plain text
for the flashcard app.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

Revision notes: card 2 ("What are some of the main applications of
clustering algorithms?") was removed because it is a list of applications,
not an algorithm, definition or piece of math; the numbering keeps its gap.
The remaining questions and answers are still the author's, word for word.
The `### Choices` block under each card (the multiple-choice options) and the
`Figure:` lines (figures drawn by figures/make_figures.py) were added by
Claude, not by the author.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; the full text, hints and solutions are in coding_problems.md.

- 10. Cluster the Olivetti faces with k-means (stratified
  train/validation/test split, pick a good number of clusters) and inspect
  the clusters.
- 11. Classify Olivetti faces, then try k-means as a dimensionality
  reduction step (tuning the number of clusters), and try appending the
  cluster features to the originals.
- 12. Fit a Gaussian mixture to Olivetti faces (after PCA to 99% variance),
  generate new faces with sample(), and use score_samples() to spot
  rotated/flipped/darkened images.
- 13. Use PCA reconstruction error to detect those modified faces as
  anomalies.

## 1. How would you define clustering? Can you name a few clustering algorithms?

In Machine Learning, clustering is the unsupervised task of grouping similar instances together. The notion of similarity depends on the task at hand: for example, in some cases two nearby instances will be considered similar, while in others similar instances may be far apart as long as they belong to the same densely packed group. Popular clustering algorithms include K-Means, DBSCAN, agglomerative clustering, BIRCH, Mean-Shift, affinity propagation, and spectral clustering.

Pages: 400, 405, 446-448 (Clustering Algorithms: k-means and DBSCAN; Other Clustering Algorithms)

### Choices
- The supervised task of assigning each instance to one of several known classes, learned from labeled examples; algorithms include logistic regression, SVMs, random forests and k-nearest neighbors classifiers.
- The unsupervised task of estimating the probability density function of the process that generated the data; algorithms include Gaussian mixtures, isolation forests, local outlier factor and one-class SVMs.
+ The unsupervised task of grouping similar instances together, where similarity depends on the task; algorithms include k-means, DBSCAN, agglomerative clustering, BIRCH, mean-shift, affinity propagation and spectral clustering.
- The unsupervised task of grouping the instances that lie closest to a common centroid, which is the universal definition of a cluster; algorithms include k-means, PCA, LLE, t-SNE and random projection.

## 3. Describe two techniques to select the right number of clusters when using k-means.

The elbow rule is a simple technique to select the number of clusters when using K-Means: just plot the inertia (the mean squared distance from each instance to its nearest centroid) as a function of the number of clusters, and find the point in the curve where the inertia stops dropping fast (the "elbow"). This is generally close to the optimal number of clusters. Another approach is to plot the silhouette score as a function of the number of clusters. There will often be a peak, and the optimal number of clusters is generally nearby. The silhouette score is the mean silhouette coefficient over all instances. This coefficient varies from +1 for instances that are well inside their cluster and far from other clusters, to –1 for instances that are very close to another cluster. You may also plot the silhouette diagrams and perform a more thorough analysis.

Figure: kmeans_choose_k.svg | On the book's five-blob dataset: the inertia curve bends at k = 4 (the elbow), and the silhouette score peaks at k = 4 with k = 5 next best

Pages: 419-420, 424-426 (Finding the optimal number of clusters)

### Choices
- Pick the k with the lowest inertia, since inertia measures clustering quality directly, or pick the k with the lowest silhouette score, since a low score means tightly packed clusters.
+ Plot the inertia against k and pick the elbow where it stops dropping fast, or plot the silhouette score against k and pick a value near its peak, possibly checking silhouette diagrams.
- Plot the BIC or the AIC against k and pick the minimum, or fit a Bayesian Gaussian mixture with a large k and let it give near-zero weights to the unneeded clusters.
- Plot the cumulative explained variance against k and pick the elbow where it stops growing fast, or keep the smallest k that preserves 95% of the dataset's variance.

## 4. What is label propagation? Why would you implement it, and how?

Labeling a dataset is costly and time-consuming. Therefore, it is common to have plenty of unlabeled instances, but few labeled instances. Label propagation is a technique that consists in copying some (or all) of the labels from the labeled instances to similar unlabeled instances. This can greatly extend the number of labeled instances, and thereby allow a supervised algorithm to reach better performance (this is a form of semi-supervised learning). One approach is to use a clustering algorithm such as K-Means on all the instances, then for each cluster find the most common label or the label of the most representative instance (i.e., the one closest to the centroid) and propagate it to the unlabeled instances in the same cluster.

Pages: 434, 437 (Using Clustering for Semi-Supervised Learning)

### Choices
- Asking a human expert to label the instances the model is least certain about, to spend a small labeling budget well: train, predict on the unlabeled data, have the least confident predictions labeled, and repeat.
- Copying each cluster's centroid to its instances as new features, to shrink a large dataset cheaply: cluster everything, then replace every instance by its distances to all of the centroids.
- Passing class probabilities backward through a classifier to correct wrong labels: train on all the labeled data, then flip every label whose predicted probability falls below a chosen threshold.
+ Copying labels from labeled instances to similar unlabeled ones, to enlarge a small labeled set cheaply: for example cluster everything, then give each cluster's most common or most representative label to its unlabeled members.

## 5. Can you name two clustering algorithms that can scale to large datasets? And two that look for regions of high density?

K-Means and BIRCH scale well to large datasets. DBSCAN and Mean-Shift look for regions of high density.

Pages: 428, 441, 446-447 (Limits of k-Means; DBSCAN; Other Clustering Algorithms)

### Choices
- DBSCAN and mean-shift scale well to large datasets; k-means and BIRCH look for regions of high density.
+ K-means and BIRCH scale well to large datasets; DBSCAN and mean-shift look for regions of high density.
- K-means and affinity propagation scale well to large datasets; spectral clustering and BIRCH look for regions of high density.
- Spectral clustering and mean-shift scale well to large datasets; k-means and Gaussian mixtures look for regions of high density.

## 6. Can you think of a use case where active learning would be useful? How would you implement it?

Active learning is useful whenever you have plenty of unlabeled instances but labeling is costly. In this case (which is very common), rather than randomly selecting instances to label, it is often preferable to perform active learning, where human experts interact with the learning algorithm, providing labels for specific instances when the algorithm requests them. A common approach is uncertainty sampling (see the Active Learning section in chapter 8).

Pages: 440 (Using Clustering for Semi-Supervised Learning)

### Choices
- When unlabeled data is plentiful but labeling is costly: cluster the data and copy each cluster's most common label to all of its unlabeled instances, so that no expert has to be consulted again.
- When data arrives as a continuous stream: the model is updated on the fly with each new mini-batch of labeled instances, so it adapts to change without being retrained from scratch.
+ When unlabeled data is plentiful but labeling is costly: rather than labeling random instances, experts label the specific ones the algorithm requests, commonly those it is most uncertain about (uncertainty sampling).
- When labeled data is plentiful: the model asks experts to recheck the instances it is most confident about, since confident mistakes are the ones that damage training the most.

## 7. What is the difference between anomaly detection and novelty detection?

Many people use the terms anomaly detection and novelty detection interchangeably, but they are not exactly the same. In anomaly detection, the algorithm is trained on a dataset that may contain outliers, and the goal is typically to identify these outliers (within the training set), as well as outliers among new instances. In novelty detection, the algorithm is trained on a dataset that is presumed to be "clean," and the objective is to detect novelties strictly among new instances. Some algorithms work best for anomaly detection (e.g., Isolation Forest), while others are better suited for novelty detection (e.g., one-class SVM).

Pages: 461, 471-472 (Using Gaussian Mixtures for Anomaly Detection; Other Algorithms for Anomaly and Novelty Detection)

### Choices
- Anomaly detection assumes a clean training set and flags only new instances; novelty detection trains on data that may contain outliers and aims to find them within the training set itself.
- Anomaly detection finds instances in low-density regions, while novelty detection finds new clusters that appear over time; both assume that the training set is free of outliers.
- Anomaly detection is supervised and needs labeled examples of anomalies, while novelty detection is unsupervised; algorithms such as the isolation forest serve both tasks equally well.
+ Anomaly detection trains on data that may contain outliers and aims to find them, there and in new data; novelty detection assumes a clean training set and looks for novelties only among new instances.

## 8. What is a Gaussian mixture? What tasks can you use it for?

A Gaussian mixture model (GMM) is a probabilistic model that assumes that the instances were generated from a mixture of several Gaussian distributions whose parameters are unknown. In other words, the assumption is that the data is grouped into a finite number of clusters, each with an ellipsoidal shape (but the clusters may have different ellipsoidal shapes, sizes, orientations, and densities), and we don't know which cluster each instance belongs to. This model is useful for density estimation, clustering, and anomaly detection.

Pages: 448-449 (Other Clustering Algorithms; Gaussian Mixtures)

### Choices
+ A probabilistic model assuming the instances come from a mixture of several Gaussian distributions with unknown parameters, giving ellipsoidal clusters; it is useful for density estimation, clustering and anomaly detection.
- A model assuming that all the inliers come from one single Gaussian distribution, whose elliptic envelope it estimates while ignoring the likely outliers; it is useful mainly for cleaning up a dataset.
- A clustering model that assigns each instance to the nearest of k centroids, assuming round clusters of similar size; it is useful for clustering, color segmentation and dimensionality reduction.
- A probabilistic model assuming the instances come from several Gaussian distributions that all share one mean, giving clusters of arbitrary shape; it is useful for classification and for regression.

## 9. Can you name two techniques to find the right number of clusters when using a Gaussian mixture model?

One way to find the right number of clusters when using a Gaussian mixture model is to plot the Bayesian information criterion (BIC) or the Akaike information criterion (AIC) as a function of the number of clusters, then choose the number of clusters that minimizes the BIC or AIC. Another technique is to use a Bayesian Gaussian mixture model, which automatically selects the number of clusters.

Figure: bic_aic_vs_k.svg | BIC and AIC for Gaussian mixtures with 1 to 8 clusters on a dataset of three ellipsoidal clusters: both are lowest at k = 3

Pages: 461-462, 466, 468 (Selecting the Number of Clusters; Bayesian Gaussian Mixture Models)

### Choices
- Plot the inertia against the number of clusters and choose the elbow, or plot the silhouette score and choose the number of clusters near its peak.
- Plot the BIC or the AIC against the number of clusters and choose the maximum, or run the EM algorithm several times with n_init and keep the best run.
+ Plot the BIC or the AIC against the number of clusters and choose the minimum, or use a Bayesian Gaussian mixture model, which selects the number of clusters automatically.
- Count the clusters that DBSCAN finds on the same data, or add clusters until the likelihood stops rising, since the likelihood cannot be inflated by extra parameters.
