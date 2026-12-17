# Chapter 7 — Dimensionality Reduction

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. Answers below
are the author's, from the exercise solutions at the end of
`handson-mlp-main/07_dimensionality_reduction.ipynb`, converted to plain
text for the flashcard app.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

Revision notes: no card was removed from this file (all eight questions are
technical). The questions and answers are still the author's, word for word.
The `### Choices` block under each card (the multiple-choice options) and the
`Figure:` lines (figures drawn by figures/make_figures.py) were added by
Claude, not by the author.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; the full text, hints and solutions are in coding_problems.md.

- 9. Time a random forest on MNIST with and without PCA (95% variance) and
  compare accuracy; then repeat with an SGDClassifier.
- 10. Use t-SNE to reduce the first 5,000 MNIST images to 2D and plot them
  by class; compare with PCA, LLE, and MDS.

## 1. What are the main motivations for reducing a dataset’s dimensionality? What are the main drawbacks?

The main motivations for dimensionality reduction are:
- To speed up a subsequent training algorithm (in some cases it may even remove noise and redundant features, making the training algorithm perform better)
- To visualize the data and gain insights on the most important features
- To save space (compression)

The main drawbacks are:
- Some information is lost, possibly degrading the performance of subsequent training algorithms.
- It can be computationally intensive.
- It adds some complexity to your Machine Learning pipelines.
- Transformed features are often hard to interpret.

Pages: 363-364, 383 (Dimensionality Reduction; PCA for Compression)

### Choices
- It always improves accuracy by removing noise and makes the model easier to interpret, but it is slow to compute, needs labels, and cannot be applied to new instances afterwards.
+ It speeds up training, allows visualization and saves space, but it loses some information, can be compute-intensive, complicates the pipeline and gives features that are hard to interpret.
- It constrains the model so that it overfits less and generalizes better, but it adds a little bias, one more hyperparameter to tune, and makes training slower on large datasets.
- It speeds up training and saves space, and its only real drawback is the extra compute, since a good method such as PCA keeps everything needed to rebuild the data exactly.

## 2. What is the curse of dimensionality?

The curse of dimensionality refers to the fact that many problems that do not exist in low-dimensional space arise in high-dimensional space. In Machine Learning, one common manifestation is the fact that randomly sampled high-dimensional vectors are generally far from one another, increasing the risk of overfitting and making it very difficult to identify patterns without having plenty of training data.

Figure: curse_distance.svg | The average distance between two random points of a unit hypercube grows like √(n/6): 0.52 in 2D, 0.66 in 3D, about 408 in a million dimensions

Pages: 364-365 (The Curse of Dimensionality)

### Choices
- It is the manifold hypothesis: most real-world high-dimensional datasets lie close to a much lower-dimensional manifold, so their dimensionality can usually be reduced without losing much information.
- Training time grows linearly with the number of features, so high-dimensional datasets take longer to process, although with enough compute the models are just as accurate as in low dimensions.
+ Problems absent in low dimensions arise in high ones: randomly sampled points are far from one another, so data is sparse, overfitting is more likely and patterns need far more data to find.
- In high dimensions random points crowd close together near the center of the space, so all instances look alike and distance-based models can no longer tell them apart.

## 3. Once a dataset’s dimensionality has been reduced, is it possible to reverse the operation? If so, how? If not, why?

Once a dataset's dimensionality has been reduced using one of the algorithms we discussed, it is almost always impossible to perfectly reverse the operation, because some information gets lost during dimensionality reduction. Moreover, while some algorithms (such as PCA) have a simple reverse transformation procedure that can reconstruct a dataset relatively similar to the original, other algorithms (such as t-SNE) do not.

Figure: pca_reconstruction.svg | MNIST digits compressed by PCA to 154 features, then decompressed: close to the originals, not identical

Pages: 383-384 (PCA for Compression)

### Choices
- Yes, exactly: the principal components are orthogonal unit vectors, so multiplying the reduced data by the transposed projection matrix recovers every original value without error, whatever d is.
- No, not even approximately: once features have been dropped there is no way to map the reduced data back to the original space, for PCA just as for t-SNE.
- Yes for manifold methods such as t-SNE and LLE, which learn an invertible mapping, but not for PCA, whose projection discards the low-variance axes for good.
+ Almost never perfectly, since information is lost; PCA has a simple inverse transformation that rebuilds data close to the original, while other algorithms such as t-SNE have none.

## 4. Can PCA be used to reduce the dimensionality of a highly nonlinear dataset?

PCA can be used to significantly reduce the dimensionality of most datasets, even if they are highly nonlinear, because it can at least get rid of useless dimensions. However, if there are no useless dimensions—as in the Swiss roll dataset—then reducing dimensionality with PCA will lose too much information. You want to unroll the Swiss roll, not squash it.

Figure: swiss_roll_project_vs_unroll.svg | The Swiss roll has no useless dimension: projecting it squashes its layers together, whereas unrolling keeps them apart

Pages: 366, 368-369 (Projection; Manifold Learning)

### Choices
+ Yes, it can still remove useless dimensions from most datasets, but if there are none, as in the Swiss roll, it squashes the data and loses too much information instead of unrolling it.
- No: PCA is a linear projection, so on any nonlinear dataset it fails outright, and you must always replace it with a manifold learning algorithm such as LLE.
- Yes, without restriction: because the principal components follow the directions of greatest variance, projecting onto them unrolls curved manifolds such as the Swiss roll.
- Yes, provided the data is centered first: PCA's one assumption is that the dataset is centered on the origin, and once that holds the shape of the data no longer matters.

## 5. Suppose you perform PCA on a 1,000-dimensional dataset, setting the explained variance ratio to 95%. How many dimensions will the resulting dataset have?

That's a trick question: it depends on the dataset. Let's look at two extreme examples. First, suppose the dataset is composed of points that are almost perfectly aligned. In this case, PCA can reduce the dataset down to just one dimension while still preserving 95% of the variance. Now imagine that the dataset is composed of perfectly random points, scattered all around the 1,000 dimensions. In this case roughly 950 dimensions are required to preserve 95% of the variance. So the answer is, it depends on the dataset, and it could be any number between 1 and 950. Plotting the explained variance as a function of the number of dimensions is one way to get a rough idea of the dataset's intrinsic dimensionality.

Pages: 379-380 (Choosing the Right Number of Dimensions)

### Choices
- Exactly 950, because preserving 95% of the variance means keeping 95% of the principal components, whatever the dataset looks like.
- About 200, since keeping 95% of the variance shrinks any dataset to roughly a fifth of its original size, as it does for MNIST (784 features down to 154).
+ It depends on the dataset: anywhere from 1 dimension if the points are almost perfectly aligned to about 950 if they are scattered at random across all 1,000 dimensions.
- It depends only on the number of instances: the Johnson-Lindenstrauss equation gives the minimum number of dimensions for a 5% tolerance, whatever the number of features.

## 6. In what cases would you use regular PCA, incremental PCA, randomized PCA, or random projection?

Regular PCA is the default, but it works only if the dataset fits in memory. Incremental PCA is useful for large datasets that don't fit in memory, but it is slower than regular PCA, so if the dataset fits in memory you should prefer regular PCA. Incremental PCA is also useful for online tasks, when you need to apply PCA on the fly, every time a new instance arrives. Randomized PCA is useful when you want to considerably reduce dimensionality and the dataset fits in memory; in this case, it is much faster than regular PCA. Finally, Random Projection is great for very high-dimensional datasets.

Pages: 384-387 (Randomized PCA; Incremental PCA; Random Projection)

### Choices
- Regular PCA for small datasets; incremental PCA for the fastest training in memory; randomized PCA when the data does not fit in memory; random projection for data lying on a twisted manifold.
- Randomized PCA by default, since it is both exact and faster; regular PCA for online learning; incremental PCA for very high-dimensional data; random projection when the data fits in memory.
- Regular PCA when the data is linear; incremental PCA to add components one at a time; randomized PCA for sparse data; random projection only when the dataset has few features.
+ Regular PCA by default if the data fits in memory; incremental PCA if it does not, or for online use; randomized PCA to reduce dimensionality a lot, fast, in memory; random projection for very high-dimensional data.

## 7. How can you evaluate the performance of a dimensionality reduction algorithm on your dataset?

Intuitively, a dimensionality reduction algorithm performs well if it eliminates a lot of dimensions from the dataset without losing too much information. One way to measure this is to apply the reverse transformation and measure the reconstruction error. However, not all dimensionality reduction algorithms provide a reverse transformation. Alternatively, if you are using dimensionality reduction as a preprocessing step before another Machine Learning algorithm (e.g., a Random Forest classifier), then you can simply measure the performance of that second algorithm; if dimensionality reduction did not lose too much information, then the algorithm should perform just as well as when using the original dataset.

Pages: 381-383 (Choosing the Right Number of Dimensions; PCA for Compression)

### Choices
- Check that the cumulative explained variance ratio reaches 100%, since an algorithm that keeps less than all of the variance has failed, and count how many dimensions were removed.
+ Apply the reverse transformation and measure the reconstruction error, or, when it is a preprocessing step, measure how well the downstream model performs compared with using the original data.
- Compute the silhouette score of the reduced data, which compares each instance's distance to its own cluster with its distance to the nearest other cluster; the higher, the better the reduction.
- Measure the reconstruction error, which every algorithm provides through its inverse transform; the downstream model's performance says nothing about the quality of the reduction itself.

## 8. Does it make any sense to chain two different dimensionality reduction algorithms?

It can absolutely make sense to chain two different dimensionality reduction algorithms. A common example is using PCA or Random Projection to quickly get rid of a large number of useless dimensions, then applying another much slower dimensionality reduction algorithm, such as LLE. This two-step approach will likely yield roughly the same performance as using LLE only, but in a fraction of the time.

Pages: 386-387, 390, 393 (Incremental PCA; Random Projection; LLE)

### Choices
- No: the second algorithm can only lose more information, so a chain always does worse than running the slower, more precise algorithm alone on the original data.
- Yes: run LLE first to unroll the manifold cheaply, then PCA to repair the distortions, because on large datasets LLE is the fast step and PCA the slow one.
+ Yes: for example PCA or random projection quickly removes many useless dimensions, then a much slower algorithm such as LLE finishes, with roughly the same result in a fraction of the time.
- Yes, but only for two linear methods: a manifold method cannot follow a projection, because any projection destroys the local neighborhoods that manifold learning depends on.
