# Chapter 4 — Training Models

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. Answers below
are the author's, from the exercise solutions at the end of
`handson-mlp-main/04_training_linear_models.ipynb`, converted to plain text
for the flashcard app.

Revision: no card was removed (all eleven questions are technical). The
author's answers are unchanged. The `### Choices` block under each card
(multiple-choice options) and the figures (figures/make_figures.py) were
written by Claude, not the author. Foundation cards for the concepts these
questions assume (gradient, learning rate, convexity, epochs and batches,
learning curves, regularization, early stopping, softmax) are in
additional_exercises.md.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; see the book for the full text. Each one is a problem in
coding_problems.md, with the author's solution from the same notebook.

- 12. Implement batch gradient descent with early stopping for softmax
  regression using only NumPy, and try it on the iris dataset.

## 1. Which linear regression training algorithm can you use if you have a training set with millions of features?

If you have a training set with millions of features you can use Stochastic Gradient Descent or Mini-batch Gradient Descent, and perhaps Batch Gradient Descent if the training set fits in memory. But you cannot use the Normal Equation or the SVD approach because the computational complexity grows quickly (more than quadratically) with the number of features.

Pages: 255-256, 261, 268-269 (Computational Complexity; Batch Gradient Descent; Mini-Batch Gradient Descent)

### Choices
+ Stochastic or mini-batch gradient descent, or batch gradient descent if the data fits in memory; the normal equation and SVD get far too slow as features grow.
- The normal equation, because its cost grows only linearly with the number of features; gradient descent gets far too slow as the number of features grows.
- The SVD approach, because the pseudoinverse is always defined; both gradient descent and the normal equation fail once there are more features than instances.
- Only batch gradient descent, because stochastic and mini-batch gradient descent need every feature of the training set in memory at each step.

## 2. Suppose the features in your training set have very different scales. Which algorithms might suffer from this, and how? What can you do about it?

If the features in your training set have very different scales, the cost function will have the shape of an elongated bowl, so the Gradient Descent algorithms will take a long time to converge. To solve this you should scale the data before training the model. Note that the Normal Equation or SVD approach will work just fine without scaling. Moreover, regularized models may converge to a suboptimal solution if the features are not scaled: since regularization penalizes large weights, features with smaller values will tend to be ignored compared to features with larger values.

Figure: feature_scaling.svg | Same cost, same algorithm: with unscaled features the bowl is elongated and gradient descent crawls along the flat valley

Pages: 259-260, 282 (Gradient Descent; Ridge Regression)

### Choices
- The normal equation and SVD suffer, because the matrix to invert becomes singular; standardize the features first. Gradient descent is not affected by feature scales.
- Only regularized models suffer, because the penalty ignores large features; remove the penalty. Gradient descent converges equally fast at any scale.
+ Gradient descent suffers, because the cost becomes an elongated bowl and convergence is slow, and regularized models may ignore small-valued features; scale the features first.
- Gradient descent suffers, because the cost stops being convex and gets local minima, and regularized models diverge; lower the learning rate until training is stable.

## 3. Can gradient descent get stuck in a local minimum when training a logistic regression model?

Gradient Descent cannot get stuck in a local minimum when training a Logistic Regression model because the cost function is convex. Convex means that if you draw a straight line between any two points on the curve, the line never crosses the curve.

Figure: gd_pitfalls.svg | A non-convex cost has local minima and plateaus; a convex one has a single global minimum

Pages: 258-259, 295-296 (Gradient Descent; Training and Cost Function)

### Choices
- Yes: the sigmoid makes the cost function non-convex, so the result depends on the random initialization and several restarts are needed.
- Yes, but only with stochastic gradient descent, whose random steps can trap it in a local minimum that batch gradient descent would avoid.
- No: the model has a closed-form solution, so gradient descent is only used as a check and always lands exactly on that solution.
+ No: the log loss cost function is convex, so it has no local minima, only one global minimum that gradient descent approaches.

## 4. Do all gradient descent algorithms lead to the same model, provided you let them run long enough?

If the optimization problem is convex (such as Linear Regression or Logistic Regression), and assuming the learning rate is not too high, then all Gradient Descent algorithms will approach the global optimum and end up producing fairly similar models. However, unless you gradually reduce the learning rate, Stochastic GD and Mini-batch GD will never truly converge; instead, they will keep jumping back and forth around the global optimum. This means that even if you let them run for a very long time, these Gradient Descent algorithms will produce slightly different models.

Pages: 258-259, 264, 268-269 (Gradient Descent; Stochastic Gradient Descent; Mini-Batch Gradient Descent)

### Choices
- Yes: on a convex problem every variant reaches exactly the same parameters, whatever the learning rate, as long as it runs for enough epochs.
+ Nearly: on a convex problem they all approach the global optimum, but stochastic and mini-batch keep bouncing around it unless the learning rate is gradually reduced.
- No: batch gradient descent keeps bouncing around the optimum, while stochastic and mini-batch settle exactly on it once every instance has been seen.
- No: each variant minimizes a different cost function, so even on a convex problem they converge to different optima that can be far apart.

## 5. Suppose you use batch gradient descent and you plot the validation error at every epoch. If you notice that the validation error consistently goes up, what is likely going on? How can you fix this?

If the validation error consistently goes up after every epoch, then one possibility is that the learning rate is too high and the algorithm is diverging. If the training error also goes up, then this is clearly the problem and you should reduce the learning rate. However, if the training error is not going up, then your model is overfitting the training set and you should stop training.

Pages: 257-258, 263, 290 (Gradient Descent; Batch Gradient Descent; Early Stopping)

### Choices
- The model is underfitting; whether or not the training error also rises, you should train for more epochs with a larger learning rate.
- The regularization is too strong; if the training error is also going up you should stop training early, otherwise increase the regularization hyperparameter.
+ If the training error also rises, the learning rate is too high and should be reduced; if not, the model is overfitting and training should stop.
- If the training error also rises, the model is overfitting and training should stop; if not, the learning rate is too high and should be reduced.

## 6. Is it a good idea to stop mini-batch gradient descent immediately when the validation error goes up?

Due to their random nature, neither Stochastic Gradient Descent nor Mini-batch Gradient Descent is guaranteed to make progress at every single training iteration. So if you immediately stop training when the validation error goes up, you may stop much too early, before the optimum is reached. A better option is to save the model at regular intervals; then, when it has not improved for a long time (meaning it will probably never beat the record), you can revert to the best saved model.

Figure: early_stopping.svg | Early stopping keeps the model from the epoch with the lowest validation error (smooth here because this is batch gradient descent)

Pages: 264, 290-292 (Stochastic Gradient Descent; Early Stopping)

### Choices
- Yes: once the validation error rises the model has started to overfit, and every further step can only make the validation error worse.
+ No: its steps are noisy, so one rise may be a blip; keep saving the best model and stop only after no improvement for a long time, then roll back.
- No: with mini-batches the validation error is meaningless, so you should stop when the training error on the current mini-batch stops going down.
- Yes, provided the learning rate is constant: without a learning schedule the validation error can no longer come back down once it has gone up.

## 7. Which gradient descent algorithm (among those we discussed) will reach the vicinity of the optimal solution the fastest? Which will actually converge? How can you make the others converge as well?

Stochastic Gradient Descent has the fastest training iteration since it considers only one training instance at a time, so it is generally the first to reach the vicinity of the global optimum (or Mini-batch GD with a very small mini-batch size). However, only Batch Gradient Descent will actually converge, given enough training time. As mentioned, Stochastic GD and Mini-batch GD will bounce around the optimum, unless you gradually reduce the learning rate.

Figure: gd_paths.svg | Batch gradient descent stops at the minimum; stochastic and mini-batch get near it fast but keep walking around

Pages: 263-264, 268 (Stochastic Gradient Descent; Mini-Batch Gradient Descent)

### Choices
- Batch gets near the optimum fastest because its steps are exact; stochastic is the one that truly converges; batch converges too with a larger learning rate.
- Mini-batch with a large batch gets there fastest; none of them truly converges on its own; all three need early stopping in order to converge.
- Stochastic gets near the optimum fastest; stochastic and mini-batch truly converge while batch bounces around; batch converges if you shuffle the training set.
+ Stochastic (or mini-batch with tiny batches) gets near the optimum fastest; only batch truly converges; the others converge if you gradually reduce the learning rate.

## 8. Suppose you are using polynomial regression. You plot the learning curves and you notice that there is a large gap between the training error and the validation error. What is happening? What are three ways to solve this?

If the validation error is much higher than the training error, this is likely because your model is overfitting the training set. One way to try to fix this is to reduce the polynomial degree: a model with fewer degrees of freedom is less likely to overfit. Another thing you can try is to regularize the model—for example, by adding an ℓ₂ penalty (Ridge) or an ℓ₁ penalty (Lasso) to the cost function. This will also reduce the degrees of freedom of the model. Lastly, you can try to increase the size of the training set.

Figure: learning_curves.svg | Left: an underfitting model. Right: an overfitting model, with a gap between the two curves

Pages: 278, 280-281 (Learning Curves; Regularized Linear Models)

### Choices
+ The model is overfitting; reduce the polynomial degree, add regularization such as a ridge or lasso penalty, or get more training data.
- The model is underfitting; raise the polynomial degree, remove any regularization, or add more informative features to the training set.
- The model is overfitting; raise the polynomial degree, reduce the regularization hyperparameter, or train for more epochs on the same data.
- The learning rate is too high; reduce it, scale the features, or switch from batch gradient descent to mini-batch gradient descent.

## 9. Suppose you are using ridge regression and you notice that the training error and the validation error are almost equal and fairly high. Would you say that the model suffers from high bias or high variance? Should you increase the regularization hyperparameter α or reduce it?

If both the training error and the validation error are almost equal and fairly high, the model is likely underfitting the training set, which means it has a high bias. You should try reducing the regularization hyperparameter α.

Pages: 277-279, 282 (Learning Curves; Ridge Regression)

### Choices
- High variance: the model is overfitting the training set, so you should increase α to constrain it more.
- High bias: the model is underfitting the training set, so you should increase α to make it more flexible.
+ High bias: the model is underfitting the training set, so you should reduce α to regularize it less.
- High variance: the two errors are nearly equal, so you should reduce α and gather more training data.

## 10. Why would you want to use: a. Ridge regression instead of plain linear regression (i.e., without any regularization)? b. Lasso instead of ridge regression? c. Elastic net instead of lasso regression?

- A model with some regularization typically performs better than a model without any regularization, so you should generally prefer Ridge Regression over plain Linear Regression.
- Lasso Regression uses an ℓ₁ penalty, which tends to push the weights down to exactly zero. This leads to sparse models, where all weights are zero except for the most important weights. This is a way to perform feature selection automatically, which is good if you suspect that only a few features actually matter. When you are not sure, you should prefer Ridge Regression.
- Elastic Net is generally preferred over Lasso since Lasso may behave erratically in some cases (when several features are strongly correlated or when there are more features than training instances). However, it does add an extra hyperparameter to tune. If you want Lasso without the erratic behavior, you can just use Elastic Net with an l1_ratio close to 1.

Figure: ridge_vs_lasso.svg | As α grows, ridge shrinks every weight smoothly while lasso sets the least useful weights exactly to zero

Pages: 285, 289-290 (Lasso Regression; Elastic Net Regression)

### Choices
- Ridge trains faster than plain regression; lasso gives smaller but nonzero weights; elastic net removes the need to tune any regularization hyperparameter.
- Ridge gives a sparse model; lasso keeps all features with small weights; elastic net is preferred when there are far more instances than features.
- Some regularization usually helps; lasso shrinks all weights evenly without zeroing any; elastic net is lasso plus early stopping, so it never overfits.
+ Some regularization usually helps; lasso zeroes useless weights, giving feature selection; elastic net avoids lasso's erratic behavior with correlated or very many features.

## 11. Suppose you want to classify pictures as outdoor/indoor and daytime/nighttime. Should you implement two logistic regression classifiers or one softmax regression classifier?

If you want to classify pictures as outdoor/indoor and daytime/nighttime, since these are not exclusive classes (i.e., all four combinations are possible) you should train two Logistic Regression classifiers.

Pages: 293, 302 (Logistic Regression; Softmax Regression)

### Choices
- One softmax regression classifier with four classes, because softmax can output several classes at once for the same picture.
+ Two logistic regression classifiers, because the two labels are not mutually exclusive: all four combinations can occur, and softmax predicts only one class.
- Two softmax regression classifiers, because logistic regression cannot output probabilities, and each label here needs an estimated probability.
- One logistic regression classifier with a single output, because outdoor pictures are almost always daytime, so one label determines the other.
