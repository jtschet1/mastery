# Chapter 4 — Training Models

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md. The cards that asked for code (2 and 7) moved to
coding_problems.md, so the numbering here has gaps.

Revision: no card was removed from this file (all were technical). New
cards are numbered from 101 upward and are placed where they are needed,
so numbers are not in file order. Cards marked `Type: foundation`
(101, 102, 104-116) teach a concept that other cards, including the
author's exercises, rely on; cards marked `Type: scenario` (117-122) are
practice situations to diagnose; 103 is an ordinary new card. The older
cards (1, 3-6, 8, 9) were rewritten to define their terms, with formulas
in display blocks, and card 3 lost its code snippet. Every `### Choices`
block (multiple-choice options) and every figure (figures/make_figures.py,
computed from small synthetic datasets) was written by Claude, not the
author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. How does a linear regression model make a prediction, and what are its parameters?
Type: foundation

It computes a weighted sum of the input features and adds a constant.

```math
ŷ = θ₀ + θ₁x₁ + θ₂x₂ + ⋯ + θₙxₙ = θ · x
```

- ŷ is the predicted value, n the number of features, and xᵢ the value of the ith feature.
- θ₁ to θₙ are the feature weights: how much the prediction moves when that feature increases by 1.
- θ₀ is the bias term (also called the intercept): the prediction when every feature is 0.

Together θ₀ to θₙ are the model's parameters, collected in the parameter vector θ. They are what training has to find. The short form θ · x is a dot product: multiply matching entries and add them up. It works because x is given an extra first entry x₀ that is always 1, so θ₀ × 1 supplies the bias. With θ and x written as column vectors the same thing is written θᵀx.

Example: with θ₀ = 4 and θ₁ = 3, an instance with x₁ = 2 gets ŷ = 4 + 3 × 2 = 10.

Pages: 248-249 (Linear Regression)

### Choices
- It passes a weighted sum of the features through an S-shaped function to get a value between 0 and 1; its parameters are the feature weights only.
- It averages the targets of the closest training instances; its only parameter is the number of neighbors, which is chosen before training.
+ It computes a weighted sum of the features plus a constant; its parameters are one weight per feature and the bias term, also called the intercept.
- It computes a weighted sum of the features plus a constant; its parameters are the learning rate and the number of epochs used during training.

## 102. What does it mean to train a linear regression model, and what is the MSE cost function?
Type: foundation

Training means finding the parameter values that make the model fit the training set best. To do that you need a single number that says how badly a given θ fits: a cost function. Training is then the search for the θ that minimizes it.

For linear regression the cost is the mean squared error (MSE):

```math
MSE(θ) = (1/m) × Σᵢ (θᵀx⁽ⁱ⁾ − y⁽ⁱ⁾)²        (sum over the m training instances)
```

- m is the number of training instances.
- x⁽ⁱ⁾ is the feature vector of the ith instance and y⁽ⁱ⁾ its target value.
- θᵀx⁽ⁱ⁾ − y⁽ⁱ⁾ is the prediction error on that instance. Squaring makes every error positive and punishes large errors much more than small ones.

The usual performance measure for regression is the RMSE, the square root of the MSE. Minimizing the MSE is simpler and leads to the same θ, because whatever minimizes a positive function also minimizes its square root.

A general point hides here: the function a model is trained on (easy to optimize) is often not the metric it is finally judged by. Classifiers, for example, are trained on the log loss but evaluated with precision and recall.

Pages: 249-250 (Linear Regression)

### Choices
+ Training searches for the parameters that minimize a cost function over the training set; the MSE is the average of the squared prediction errors.
- Training searches for the parameters that maximize a cost function over the training set; the MSE is the average of the absolute prediction errors.
- Training searches for the hyperparameters that minimize the error on the test set; the MSE is the square root of the average squared prediction error.
- Training searches for the parameters that minimize a cost function over the training set; the MSE is the largest squared prediction error among all instances.

## 1. State the normal equation for linear regression, and explain why Scikit-Learn's LinearRegression computes a pseudoinverse instead of solving it directly.

The normal equation is a closed-form solution: a formula that gives the parameter vector minimizing the MSE directly, with no iterations.

```math
θ̂ = (XᵀX)⁻¹ Xᵀ y
```

- θ̂ is the value of θ that minimizes the cost function.
- X is the matrix of training instances, one row per instance, with an extra first column of 1s for the bias term: m rows, n + 1 columns.
- y is the vector of the m target values.
- Xᵀ is the transpose of X and ⁻¹ means matrix inverse.

Scikit-Learn's LinearRegression instead computes θ̂ = X⁺y, where X⁺ is the pseudoinverse of X (the Moore-Penrose inverse). X⁺ is obtained from the singular value decomposition (SVD), which factors X into three matrices UΣVᵀ; then X⁺ = VΣ⁺Uᵀ, where Σ⁺ is Σ with its tiny values set to zero, the other values replaced by their inverses, and the result transposed.

Two reasons: it is more efficient than the normal equation, and it always works. XᵀX cannot be inverted when there are fewer instances than features (m < n) or when some features are redundant, but the pseudoinverse is always defined.

Pages: 250-251, 253, 255 (The Normal Equation)

### Choices
- θ̂ = (XᵀX)⁻¹Xᵀy; the pseudoinverse is used because it handles nonlinear data, which the normal equation cannot fit, at the cost of being slower to compute.
- θ̂ = θ − η∇MSE(θ); the pseudoinverse is used because it needs no learning rate and so cannot diverge, unlike the normal equation's repeated steps.
+ θ̂ = (XᵀX)⁻¹Xᵀy; the pseudoinverse is used because it is more efficient and is always defined, even when XᵀX cannot be inverted.
- θ̂ = (XXᵀ)⁻¹Xy; the pseudoinverse is used because it scales linearly with the number of features, so it handles millions of features easily.

## 103. How do the normal equation, the SVD approach and gradient descent scale with the number of features n and the number of instances m?

The closed-form methods are limited by the number of features, not by the number of instances.

- Normal equation: it inverts XᵀX, an (n + 1) × (n + 1) matrix, which costs about O(n^2.4) to O(n³). Doubling the number of features multiplies the time by roughly 5.3 to 8.
- SVD approach (Scikit-Learn's LinearRegression): about O(n²). Doubling the features multiplies the time by roughly 4.
- Both are linear in the number of instances, O(m), so large training sets are fine as long as they fit in memory. Both get very slow when n is large (say 100,000 features).
- Gradient descent scales well with the number of features: with hundreds of thousands of features it is much faster than either closed-form method. Batch gradient descent is slow when m is large, because every step uses the whole training set; stochastic and mini-batch gradient descent are fast for large m too, and can work out-of-core (without the whole training set in memory).

After training there is almost no difference: all of them end up with very similar models, and predictions cost time linear in both the number of instances to predict and the number of features.

Pages: 255-256, 261, 269 (Computational Complexity; Batch Gradient Descent; Mini-Batch Gradient Descent)

### Choices
- The closed-form methods are linear in the number of features but slow with many instances; gradient descent is slow with many features but fast with many instances.
+ The closed-form methods are linear in the number of instances but slow with many features; gradient descent copes well with many features, and its stochastic variants with many instances.
- All three are quadratic in the number of features and linear in the number of instances, so the choice between them only depends on the available memory.
- The closed-form methods are fast with many features and many instances but need tuning; gradient descent is slower in both cases but has no hyperparameters.

## 104. What is gradient descent, and what is the gradient it follows?
Type: foundation

Gradient descent is a generic optimization algorithm: it tweaks the parameters step by step so as to lower a cost function. The picture is being lost on a mountain in fog: you feel the slope under your feet and step in the steepest downhill direction, again and again, until the ground is flat.

The slope is the gradient. For one parameter θⱼ, the partial derivative of the cost says how much the cost changes when θⱼ changes a little while the others stay fixed. The gradient vector collects the partial derivatives for all parameters; it points in the direction of steepest increase, uphill. So each step subtracts it:

```math
θ(next step) = θ − η × ∇MSE(θ)
∇MSE(θ) = (2/m) × Xᵀ(Xθ − y)        (for linear regression)
```

- ∇MSE(θ) is the gradient vector of the cost at the current θ.
- η (eta) is the learning rate, which scales the step.
- Xθ − y is the vector of prediction errors on the training set, X the matrix of instances and m their number.

You start from random parameter values (random initialization) and repeat. Steps shrink naturally as the slope flattens, and when the gradient is zero you are at a minimum.

Pages: 256-257, 260-261 (Gradient Descent; Batch Gradient Descent)

### Choices
- An algorithm that computes the best parameters in a single step by setting the gradient to zero and solving the resulting equation with a matrix inverse.
- An iterative algorithm that repeatedly moves the parameters along the gradient of the cost function, the direction of steepest increase, until the cost stops growing.
- An iterative algorithm that tries random changes to the parameters and keeps a change whenever it lowers the cost function, without using any slopes.
+ An iterative algorithm that repeatedly moves the parameters against the gradient of the cost function, the vector of partial derivatives that points uphill.

## 105. What is the learning rate, and what goes wrong when it is too small or too large?
Type: foundation

The learning rate η is a hyperparameter that sets the size of each gradient descent step: the step is η times the gradient.

Figure: learning_rate.svg | The same starting point with three learning rates: crawling, converging, and diverging

- Too small: every step is tiny, so the algorithm needs a great many iterations to reach the minimum. It gets there, but slowly.
- Too large: a step can jump across the valley and land on the other side, possibly higher than where it started. Repeated, the parameters swing further out each time and the algorithm diverges, with larger and larger values.
- About right: the cost drops quickly and settles in a few steps.

To choose it, you can run a grid search over learning rates while limiting the number of epochs, so that values converging too slowly are eliminated. To know when to stop, set a very large number of epochs and interrupt training when the gradient vector's norm becomes smaller than a tiny number ε, called the tolerance: a near-zero gradient means the minimum has (almost) been reached.

Pages: 257-258, 261, 263 (Gradient Descent; Batch Gradient Descent)

### Choices
+ It scales the size of each step; too small and convergence takes very many iterations, too large and the steps overshoot the minimum and can diverge.
- It scales the size of each step; too small and the steps overshoot the minimum and can diverge, too large and convergence takes very many iterations.
- It sets how many instances are used per step; too small and the path becomes erratic, too large and each step becomes very slow to compute.
- It sets how strongly large weights are penalized; too small and the model overfits the training set, too large and the model underfits it.

## 106. What is a convex cost function, and why does convexity matter for gradient descent?
Type: foundation

A function is convex when, for any two points on its curve, the straight segment joining them is never below the curve. Geometrically it is a bowl. The consequence that matters: a convex function has no local minima, just one global minimum.

Figure: gd_pitfalls.svg | Left: a non-convex cost with a local minimum and a plateau. Right: a convex cost

Without convexity, gradient descent has two classic problems. Depending on the random starting point it can roll into a local minimum, a dip that is not as good as the global minimum, and stay there because the slope is zero. Or it can start on a plateau, where the slope is almost zero, and take a very long time to cross it.

The MSE of a linear regression model is convex, and so is the log loss of logistic regression. Both are also smooth, with a slope that never changes abruptly. Together these facts give a guarantee: gradient descent approaches the global minimum as closely as you like, provided the learning rate is not too high and you wait long enough. Where you start does not matter.

Pages: 258-259, 296 (Gradient Descent; Training and Cost Function)

### Choices
- A function whose slope is the same everywhere; it matters because gradient descent then takes steps of constant size and reaches the minimum in a known number of steps.
+ A function where the segment joining any two points of the curve never goes below it; it has a single global minimum, so gradient descent cannot get trapped.
- A function where the segment joining any two points of the curve never goes above it; it has a single global maximum, so gradient descent cannot diverge.
- A function with several minima of equal depth; it matters because gradient descent then reaches an equally good solution from any starting point.

## 109. Why should features be scaled before running gradient descent?
Type: foundation

Because the shape of the cost function depends on the scales of the features, and gradient descent is slow on a badly shaped bowl.

When all features have a similar scale, the MSE bowl is round: the downhill direction points straight at the minimum, and gradient descent goes there directly. When one feature has much smaller values than another, the bowl is stretched into a long, narrow valley along that feature's parameter (it takes a larger change in that parameter to affect the cost).

Figure: feature_scaling.svg | Round bowl with scaled features (left); elongated bowl when feature 1 is much smaller than feature 2 (right)

On the stretched bowl the steepest slope points across the valley, almost at right angles to the direction of the minimum. Gradient descent first drops quickly to the valley floor, then makes a long march along an almost flat valley. It still reaches the minimum, but it takes much longer.

The fix is to give all features a similar scale before training, for example by standardizing them (subtract the mean, divide by the standard deviation). The closed-form methods (normal equation, SVD) do not need this. Regularized models do, for a different reason: the penalty on the weights is sensitive to feature scales.

Pages: 259-260, 282 (Gradient Descent; Ridge Regression)

### Choices
- With features on different scales the cost function stops being convex, so gradient descent can get stuck in a local minimum instead of the global one.
- With features on different scales the gradient becomes exactly zero for the small features, so their weights are never updated and stay at their initial values.
+ With features on different scales the cost bowl is elongated, so gradient descent heads across the valley first and then crawls along it, converging slowly.
- With features on different scales the normal equation becomes too slow, so gradient descent has to be used and needs a much larger learning rate.

## 107. What are batch, stochastic and mini-batch gradient descent, and what is an epoch?
Type: foundation

They differ only in how much of the training set is used to compute the gradient at each step.

- Batch gradient descent uses the whole training set at every step. The gradient is exact and the path is smooth, but each step is slow when the set is large.
- Stochastic gradient descent (SGD) picks one random instance at each step and computes the gradient from it alone. Steps are very fast and only one instance needs to be in memory, so huge training sets are possible. But the path is erratic: the cost bounces up and down and decreases only on average.
- Mini-batch gradient descent uses a small random set of instances (a mini-batch) at each step. It is less erratic than SGD and gets a speed boost from hardware optimized for matrix operations, especially GPUs.

Figure: gd_paths.svg | Paths in parameter space: batch stops at the minimum, the other two reach its neighborhood and keep wandering

An epoch is one round through the training set. For batch gradient descent that is a single step; for SGD, by convention, it is a round of m steps, where m is the number of instances.

The randomness cuts both ways: it helps jump out of local minima on irregular cost functions, but it also means SGD and mini-batch never settle at the minimum unless the learning rate is gradually reduced.

Pages: 261, 263-264, 266, 268 (Batch Gradient Descent; Stochastic Gradient Descent; Mini-Batch Gradient Descent)

### Choices
- Batch uses one random instance per step, stochastic uses a small random subset, and mini-batch uses the whole training set; an epoch is a single gradient step.
- Batch uses the whole training set per step, stochastic uses a random subset of the features, and mini-batch uses a few features; an epoch is one pass through the features.
- Batch uses the whole training set per step, stochastic uses one random instance, and mini-batch uses a small random subset; an epoch is the number of instances in a mini-batch.
+ Batch uses the whole training set per step, stochastic uses one random instance, and mini-batch uses a small random subset; an epoch is one round through the training set.

## 108. What is a learning schedule, and why does stochastic gradient descent need one?
Type: foundation

A learning schedule is the function that determines the learning rate at each iteration, instead of keeping it constant. The usual shape starts with a large learning rate and shrinks it over time.

Stochastic gradient descent needs it because of a dilemma. With a constant learning rate its random steps never die down: it gets close to the minimum and then keeps bouncing around it, so the final parameters are good but not optimal. Shrinking the steps removes the bouncing. Large steps at the start make quick progress and help escape local minima; smaller and smaller steps later let the algorithm settle at the minimum. The idea resembles simulated annealing, named after the slow cooling of molten metal.

A simple schedule, with t the iteration number and t₀, t₁ two hyperparameters:

```math
η(t) = t₀ / (t + t₁)
```

The speed of the decrease matters:
- Reduced too quickly: the algorithm may get stuck in a local minimum, or end up frozen halfway to the minimum.
- Reduced too slowly: it may jump around the minimum for a long time and still be suboptimal if training is halted early.

Pages: 264-265 (Stochastic Gradient Descent)

### Choices
- A rule that increases the mini-batch size during training; it is needed because single-instance gradients are too noisy to ever point toward the minimum.
+ A function that sets the learning rate at each iteration, usually shrinking it; it lets the algorithm settle at the minimum instead of bouncing around it forever.
- A function that sets the learning rate at each iteration, usually growing it; it lets the algorithm speed up once it is close enough to the minimum.
- A rule that stops training when the validation error starts to rise; it is needed because the random steps would otherwise overfit the training set.

## 3. How does polynomial regression let a linear model fit nonlinear data, and what exactly does PolynomialFeatures add?

The trick is to change the data, not the model: add powers of each feature as new features, then train an ordinary linear model on the extended feature set. With one feature x and degree 2, the model learns ŷ = θ₀ + θ₁x + θ₂x². That is a curve in x, yet it is still a weighted sum of its inputs (x and x²), so the model stays linear in its parameters and every linear training method still applies.

Scikit-Learn's PolynomialFeatures transformer with degree d adds the powers of each feature and also all the products of features up to degree d. With features a and b and degree 3, it adds a², b², a³, b³ and the combinations ab, a²b and ab². Those combinations let the model find relationships between features, which plain linear regression cannot.

Beware the growth. The number of features after the transformation is:

```math
(n + d)! / (d! × n!)        for n original features and degree d
```

where n! is the factorial 1 × 2 × ⋯ × n. With n = 2 and d = 3 that is 10 (counting the constant column of 1s). High degrees explode in size and overfit easily.

Pages: 270, 272, 274 (Polynomial Regression)

### Choices
+ It adds powers and products of the features as new features and trains a linear model on them; the model stays linear in its parameters.
- It replaces the weighted sum by a product of the features raised to learned exponents; the model becomes nonlinear in its parameters and needs a special solver.
- It adds powers of each feature but no products between features, then trains a linear model; feature interactions therefore remain out of its reach.
- It fits a separate straight line to each region of the input space and joins the pieces; the model stays linear within each region.

## 110. What are underfitting and overfitting, and how can you tell which one a model suffers from?
Type: foundation

Underfitting: the model is too simple to capture the structure in the data. It does poorly on the training data and just as poorly on new data. Example: a straight line fitted to data generated by a quadratic curve.

Overfitting: the model is so flexible that it fits the noise in its particular training set. It does very well on the training data and noticeably worse on new data. Example: a 300-degree polynomial that wiggles through every training point.

Figure: poly_fits.svg | Quadratic data fitted with a line (underfits), a quadratic (right complexity) and a high-degree polynomial (overfits)

The test is to compare performance on the training data with performance on data held out from training (cross-validation or a validation set):
- Good on training, poor on held-out data: overfitting.
- Poor on both: underfitting.

The remedies point in opposite directions. Underfitting calls for a more complex model or better features; adding training instances will not help. Overfitting calls for a simpler or more constrained (regularized) model, or more training data.

Pages: 274-277 (Learning Curves)

### Choices
- Underfitting: good on training data but poor on held-out data. Overfitting: poor on both. More training data is the standard remedy for underfitting.
- Underfitting: the learning rate is too low to converge. Overfitting: the learning rate is too high and training diverges. Compare the cost at successive epochs.
+ Underfitting: poor on both training and held-out data. Overfitting: good on training data but clearly worse on held-out data. Compare the two errors.
- Underfitting: poor on both training and held-out data. Overfitting: good on both, but the model is larger than necessary. Compare the number of parameters.

## 111. What are learning curves, and how do you read underfitting and overfitting from them?
Type: foundation

Learning curves plot a model's training error and validation error as training progresses: either against the training iteration, or against the size of the training set (retraining the model on larger and larger subsets). Two curves, one for each error.

Figure: learning_curves.svg | Left: both curves plateau high and close together (underfitting). Right: low training error and a gap (overfitting)

How the curves behave as the training set grows: the training error starts at zero (one or two points can be fitted perfectly) and rises, because noise and model limits make a perfect fit impossible. The validation error starts high (a model trained on a few points generalizes badly) and falls as the model learns.

- Underfitting: both curves reach a plateau, close to each other and fairly high. Adding training instances will not help; a better model or better features will.
- Overfitting: the training error is much lower, and there is a gap between the curves: the model does better on training data than on validation data. With a much larger training set the curves would keep getting closer, so more data is one remedy.

Pages: 276-278, 280 (Learning Curves)

### Choices
- Plots of the cost against each parameter's value; underfitting shows as a flat curve, and overfitting as a curve with several separate minima.
- Plots of training and validation error against training set size or iteration; underfitting shows as a gap between the curves, and overfitting as two close, high plateaus.
+ Plots of training and validation error against training set size or iteration; underfitting shows as two close, high plateaus, and overfitting as a gap between the curves.
- Plots of precision and recall against the decision threshold; underfitting shows as low recall, and overfitting as a precision that falls when recall rises.

## 4. What are the three components of a model's generalization error in the bias/variance trade-off, and how does model complexity affect them?

A model's generalization error (its error on new data) can be expressed as the sum of three very different errors.

- Bias: error from wrong assumptions, such as assuming the data is linear when it is actually quadratic. A high-bias model is likely to underfit the training data.
- Variance: error from the model's excessive sensitivity to small variations in the training data. Train it on a slightly different sample and you get a noticeably different model. Models with many degrees of freedom, such as a high-degree polynomial, tend to have high variance and thus overfit.
- Irreducible error: the noisiness of the data itself. Only cleaning the data reduces it (fixing broken sensors, removing outliers).

Figure: bias_variance.svg | As complexity grows, bias falls and variance rises; their sum is lowest somewhere in between (schematic)

Increasing a model's complexity typically increases its variance and reduces its bias. Reducing its complexity, or regularizing it more, increases its bias and reduces its variance. You cannot push both down at once with the same knob, hence "trade-off": you look for the complexity where the total is lowest.

This bias has nothing to do with the bias term (intercept) of a linear model.

Pages: 279 (Learning Curves)

### Choices
- Bias, variance and irreducible error; a more complex model typically has higher bias and lower variance, while the irreducible error shrinks as training data is added.
- Training error, validation error and test error; a more complex model lowers all three until the learning rate becomes too high for it to converge.
- Bias, variance and irreducible error; a more complex model typically lowers both bias and variance, which is why complex models always generalize better.
+ Bias, variance and irreducible error; a more complex model typically has lower bias and higher variance, while the irreducible error comes from noise in the data.

## 112. What is regularization, and how is a linear model regularized?
Type: foundation

To regularize a model is to constrain it so that it has fewer degrees of freedom, which makes it harder for it to overfit. For a polynomial model, lowering the degree is one way. For a linear model, the usual way is to constrain its weights: a penalty that grows with the size of the weights is added to the cost function, so the learning algorithm must fit the data while also keeping the weights small.

```math
cost during training = MSE(θ) + α × (penalty on the weights θ₁ ⋯ θₙ)
```

- α is a hyperparameter that sets how hard you regularize: 0 means no regularization; very large values push all weights toward zero, leaving a flat line through the data's mean.
- The bias term θ₀ is not penalized.
- The penalty is typically built from a norm of the weight vector: the sum of squared weights (squared ℓ2 norm, used by ridge regression) or the sum of absolute weights (ℓ1 norm, used by lasso regression).

Two rules go with it. The penalty belongs to training only: evaluate the trained model with the plain, unregularized error. And scale the features first, because the penalty is sensitive to feature scales.

Why bother for a model as simple as a line? When inputs are nearly colinear, plain linear regression is numerically unstable: tiny changes in the training set change the model a lot. Regularization stabilizes it.

Pages: 280-282 (Regularized Linear Models; Ridge Regression)

### Choices
- Adding more training instances so the model cannot memorize them; for a linear model this means duplicating instances with small random noise added to the features.
- Constraining a model to reduce underfitting; for a linear model a penalty on small weights is added to the cost function, both during training and at evaluation.
+ Constraining a model to reduce overfitting; for a linear model a penalty on large weights is added to the cost function during training only.
- Rescaling every feature to zero mean and unit variance so that gradient descent converges faster; for a linear model this is done before training only.

## 5. Write the ridge and lasso cost functions, and explain why lasso drives some weights exactly to zero while ridge only shrinks them.

Both add a penalty on the feature weights to the MSE; they differ in the norm used.

```math
Ridge:  J(θ) = MSE(θ) + (α/m) × Σᵢ θᵢ²        (squared ℓ2 norm)
Lasso:  J(θ) = MSE(θ) + 2α × Σᵢ |θᵢ|          (ℓ1 norm)
```

Both sums run over the feature weights θ₁ to θₙ, so the bias term θ₀ is not penalized; α sets the strength and m is the number of training instances.

The difference in behavior comes from the penalty's slope, which is the pull it exerts on each weight:
- Ridge: the slope is 2αθᵢ/m, proportional to the weight itself. The pull fades as a weight gets small, so weights shrink toward zero but are never eliminated.
- Lasso: the slope is 2α × sign(θᵢ), the same size however small the weight already is. A weight whose feature barely helps reduce the MSE keeps being pushed until it reaches exactly 0.

Figure: ridge_vs_lasso.svg | The weights of six features as α grows (three useful, three useless)

So lasso performs automatic feature selection and outputs a sparse model, with few nonzero weights. A side effect: the lasso cost is not differentiable at 0, so gradient descent uses a subgradient there, and because the pull never fades it bounces around the optimum unless the learning rate is gradually reduced. Ridge's fading gradients let it converge more smoothly.

Pages: 281, 285-289 (Ridge Regression; Lasso Regression)

### Choices
- Ridge penalizes the sum of absolute weights and lasso the sum of squared weights; the squared penalty pulls hardest on small weights, so lasso zeroes them.
+ Ridge penalizes the sum of squared weights and lasso the sum of absolute weights; lasso's pull stays constant as a weight shrinks, so useless weights reach exactly zero.
- Ridge penalizes the sum of squared weights and lasso the sum of absolute weights; ridge's pull stays constant as a weight shrinks, so ridge zeroes the useless weights.
- Ridge penalizes the sum of squared weights and lasso the number of nonzero weights; lasso therefore removes a fixed number of features chosen before training.

## 6. How do you set the regularization strength in Scikit-Learn's Ridge, Lasso, ElasticNet, SGDRegressor and LogisticRegression, and what are the gotchas?

The same idea (a penalty times a strength) is exposed through different hyperparameters.

- Ridge and Lasso: alpha. A higher alpha means stronger regularization; 0 means none.
- ElasticNet: alpha plus l1_ratio, the mix ratio r between the two penalties. r = 0 is pure ridge, r = 1 is pure lasso. Elastic net is the middle ground: its penalty is a weighted sum of both.
- SGDRegressor: penalty selects the type ("l2", "l1" or none) and alpha the strength. Gotcha: its ℓ2 term is alpha times the squared ℓ2 norm with no division by m, the number of training instances. To match ridge regression with alpha = 0.1 you must pass alpha = 0.1 / m.
- LogisticRegression: C, which is the inverse of the strength. A higher C means less regularization. An ℓ2 penalty is applied by default, so a default model is already regularized.

Two more points: scale the features first (for example by standardizing them), since these penalties are sensitive to feature scales; and RidgeCV, LassoCV and ElasticNetCV tune alpha with built-in cross-validation much faster than a general grid search.

Pages: 282, 284, 289-290, 301 (Ridge Regression; Lasso Regression; Elastic Net Regression; Decision Boundaries)

### Choices
- Higher alpha means weaker regularization in Ridge and Lasso; in LogisticRegression, C plays the same role as alpha, so a higher C also means weaker regularization.
- Higher alpha means stronger regularization in all five classes, with identical scaling everywhere; LogisticRegression applies no penalty unless one is requested.
+ Higher alpha means stronger regularization in Ridge, Lasso, ElasticNet and SGDRegressor (whose ℓ2 term is not divided by m); in LogisticRegression, a higher C means weaker regularization.
- Higher alpha means stronger regularization in Ridge and Lasso; in ElasticNet, l1_ratio sets the strength, and in LogisticRegression a higher C means stronger regularization.

## 113. What is early stopping, and why does it count as regularization?
Type: foundation

Early stopping means halting an iterative training algorithm, such as gradient descent, as soon as the validation error reaches its minimum, instead of training until the training error stops improving.

Figure: early_stopping.svg | Training error keeps falling; validation error falls, bottoms out, then rises again

The reason it works: as the epochs go by, a complex model first learns the real structure, so both training and validation errors fall. After a while the validation error stops decreasing and starts to go back up while the training error keeps falling. From that point the extra training is fitting noise: the model has started to overfit. Stopping at the minimum keeps the model from that moment.

It is regularization because it limits how far the parameters can travel to fit the training data, which constrains the model without adding any penalty term to the cost.

With stochastic or mini-batch gradient descent the validation curve is not smooth, so a single rise may be a blip. In practice you keep a copy of the best model seen so far, stop only after the validation error has stayed above its minimum for some time, and roll back to that best copy.

One caveat: the validation error sometimes comes back down again later (double descent), which is fairly common with large neural networks.

Pages: 290-292 (Early Stopping)

### Choices
- Stopping training when the gradient becomes smaller than a tolerance; it regularizes because a tiny gradient means the weights have become small.
- Stopping training when the training error reaches its minimum; it regularizes because the model then fits the training set as closely as it can.
- Stopping training after a fixed, small number of epochs chosen in advance; it regularizes because the learning rate has no time to decay.
+ Stopping training when the validation error reaches its minimum; it regularizes because training is cut off before the model starts to overfit.

## 114. What is the logistic (sigmoid) function, and what is a logit?
Type: foundation

The logistic function, written σ, squashes any real number into a value between 0 and 1, which lets a score be read as a probability.

```math
σ(t) = 1 / (1 + exp(−t))
```

Figure: sigmoid.svg | The logistic function: S-shaped, 0.5 at t = 0, flattening toward 0 and 1

It is a sigmoid function, meaning S-shaped. Very negative inputs give values near 0, very positive inputs give values near 1, and σ(0) = 0.5 exactly. So σ(t) is at least 0.5 exactly when t is at least 0.

The input t is called the logit. The name comes from the logit function, which is the inverse of the logistic function:

```math
logit(p) = log(p / (1 − p))
```

Feed a probability p to the logit function and you get back the score t that produces it. The ratio p / (1 − p) compares the probability of the positive class with that of the negative class, so the logit is also called the log-odds. Example: p = 0.8 gives 0.8 / 0.2 = 4, and log(4) ≈ 1.39; indeed σ(1.39) ≈ 0.8.

Pages: 293-295 (Estimating Probabilities)

### Choices
- The logistic function maps a probability to a real-valued score, log(p / (1 − p)); the logit is the probability between 0 and 1 that it takes as input.
+ The logistic function maps any real score t to a value between 0 and 1, 1 / (1 + exp(−t)); the logit is that score t, the log-odds.
- The logistic function exponentiates several scores and divides each by their sum so they add up to 1; the logit is the largest of those outputs.
- The logistic function maps any real score t to a value between −1 and 1, with value 0 at t = 0; the logit is the output it produces.

## 8. Walk through logistic regression: how it estimates a probability, how it turns that into a class, and what cost function trains it.

Logistic regression is a binary classifier built on a linear model.

1. Estimate a probability. Compute the same weighted sum as linear regression, t = θᵀx (the logit), then pass it through the logistic function: p̂ = σ(θᵀx) = 1 / (1 + exp(−θᵀx)). The result lies between 0 and 1 and is the estimated probability of the positive class.
2. Predict a class. Predict 1 if p̂ ≥ 0.5, otherwise 0. Since σ(t) ≥ 0.5 exactly when t ≥ 0, that means predicting positive when θᵀx is positive. The decision boundary, where θᵀx = 0, is therefore linear.
3. Train with the log loss, the average cost over the m training instances:

```math
J(θ) = −(1/m) × Σᵢ [ y⁽ⁱ⁾ log(p̂⁽ⁱ⁾) + (1 − y⁽ⁱ⁾) log(1 − p̂⁽ⁱ⁾) ]
```

Here y⁽ⁱ⁾ is the label (1 or 0) and p̂⁽ⁱ⁾ the estimated probability for instance i. Only one of the two terms is active: a positive instance costs −log(p̂), a negative one −log(1 − p̂).

Figure: log_loss.svg | Cost of one instance as a function of the estimated probability

The cost is near 0 for confident correct predictions and grows very large for confident wrong ones. There is no closed-form solution, but the log loss is convex, so gradient descent finds the global minimum. Its gradient has the same shape as the MSE's: for each instance, the prediction error σ(θᵀx) − y times the feature values, averaged over the training set.

Pages: 293-296, 299 (Estimating Probabilities; Training and Cost Function; Decision Boundaries)

### Choices
- It passes a weighted sum of the features through the logistic function, predicts positive when the probability is at least 50%, and is trained with the normal equation on the MSE.
- It computes one score per class, normalizes their exponentials into probabilities, predicts the most likely class, and is trained by minimizing the mean squared error.
- It passes a weighted sum of the features through the logistic function, predicts positive when the weighted sum is negative, and is trained by maximizing the log loss.
+ It passes a weighted sum of the features through the logistic function, predicts positive when the probability is at least 50%, and is trained by minimizing the log loss.

## 115. What does the softmax function do?
Type: foundation

It turns a list of real-valued scores, one per class, into a list of probabilities: all positive, summing to 1, and in the same order as the scores.

```math
p̂ₖ = exp(sₖ) / Σⱼ exp(sⱼ)        (sum over all K classes)
```

- sₖ is the score of class k, K is the number of classes, and p̂ₖ is the estimated probability of class k.
- Step 1, exponentiate every score: this makes everything positive and stretches the differences between scores.
- Step 2, normalize: divide each exponential by the sum of all of them, so the results add up to 1.

Figure: softmax.svg | Scores −1, 2 and 3 become probabilities of about 1.3%, 26.5% and 72.1%

Worked example with scores (−1, 2, 3): the exponentials are about 0.37, 7.39 and 20.09, their sum is 27.84, and the probabilities are 0.013, 0.265 and 0.721. The class with the highest score always gets the highest probability, so picking the most probable class is the same as picking the highest score. The scores fed to softmax are generally called logits.

It is also called the normalized exponential. With two classes it reduces to the logistic function applied to the difference of the two scores.

Pages: 301-302 (Softmax Regression)

### Choices
+ It exponentiates each class's score and divides by the sum of all the exponentials, giving positive probabilities that add up to 1.
- It squashes each class's score separately into a value between 0 and 1, giving independent probabilities that need not add up to 1.
- It divides each class's score by the sum of all the scores, giving values that add up to 1 but can be negative for some classes.
- It returns 1 for the class with the highest score and 0 for all the other classes, giving a hard choice rather than probabilities.

## 116. What is the cross-entropy cost function, and what does it measure?
Type: foundation

Cross entropy measures how well a set of estimated class probabilities matches the target classes. It is the cost function for classifiers that output one probability per class.

```math
J(Θ) = −(1/m) × Σᵢ Σₖ yₖ⁽ⁱ⁾ log(p̂ₖ⁽ⁱ⁾)        (sums over the m instances and the K classes)
```

- p̂ₖ⁽ⁱ⁾ is the estimated probability that instance i belongs to class k.
- yₖ⁽ⁱ⁾ is the target probability: 1 if instance i belongs to class k, otherwise 0.
- Θ is the matrix holding all the model's parameters.

Because yₖ is 0 for every class except the true one, only one term per instance survives: the cost of an instance is −log of the probability the model gave to its true class. Give the true class 0.72 and the cost is about 0.33; give it 0.013 and the cost is about 4.3. So the function penalizes the model when it estimates a low probability for the target class, and nothing else.

With two classes (K = 2) it is equivalent to the log loss of logistic regression.

The name comes from information theory: cross entropy is the average number of bits you send per message when your code is built for an assumed distribution q while the messages actually follow p, H(p, q) = −Σ p(x) log q(x). It exceeds the true entropy by the Kullback-Leibler divergence when the assumption is wrong.

Pages: 302-303 (Softmax Regression)

### Choices
- The average squared difference between the estimated probabilities and the 0/1 targets, summed over all the classes; it penalizes every wrong probability equally.
- The average of −log of the highest estimated probability of each instance; it penalizes a model that is unsure, whichever class turns out to be right.
- The fraction of instances whose most probable class is not the true class; it penalizes wrong predictions but ignores how confident the model was.
+ The average of −log of the probability the model gave to each instance's true class; it penalizes a low estimated probability for the target class.

## 9. How does softmax regression compute class probabilities, and what cost function and gradient are used to train it?

Softmax regression (multinomial logistic regression) generalizes logistic regression to several classes directly, without combining binary classifiers.

1. Scores. Each class k has its own parameter vector θ⁽ᵏ⁾ (the rows of a parameter matrix Θ) and gets a linear score, sₖ(x) = θ⁽ᵏ⁾ᵀx, computed exactly like a linear regression prediction.
2. Probabilities. The softmax function exponentiates the scores and divides by their sum, so the probabilities are positive and sum to 1.
3. Prediction. The class with the highest probability, which is simply the class with the highest score (the argmax).

```math
p̂ₖ = exp(sₖ(x)) / Σⱼ exp(sⱼ(x))
J(Θ) = −(1/m) × Σᵢ Σₖ yₖ⁽ⁱ⁾ log(p̂ₖ⁽ⁱ⁾)
∇J for class k = (1/m) × Σᵢ (p̂ₖ⁽ⁱ⁾ − yₖ⁽ⁱ⁾) x⁽ⁱ⁾
```

Training minimizes the cross entropy J(Θ), where yₖ⁽ⁱ⁾ is 1 if instance i belongs to class k and 0 otherwise, so it penalizes a low probability for the target class. The gradient for class k has the familiar shape: the error in that class's probability, times the instance's features, averaged over the m instances. Compute it for every class and run gradient descent.

It predicts exactly one class per instance, so it suits mutually exclusive classes only. Decision boundaries between any two classes are linear, and the predicted class can have a probability below 50% (33% where three classes meet).

Pages: 301-304 (Softmax Regression)

### Choices
- It trains one logistic regression per class against all the others, picks the class whose detector scores highest, and trains each detector separately with the log loss.
+ It computes one linear score per class, turns the scores into probabilities with the softmax function, predicts the highest, and is trained by minimizing the cross entropy.
- It computes one linear score per class, turns each score into a probability with the logistic function, predicts every class above 50%, and is trained with the log loss.
- It computes one linear score per class, turns the scores into probabilities with the softmax function, predicts the highest, and is trained with the normal equation.

## 117. You train a classifier with stochastic gradient descent on a dataset whose rows are sorted by label (all class 0 first, then class 1, then class 2), going through the rows in order. The model ends up predicting mostly the last class. What went wrong?
Type: scenario

The instances were not presented in random order, which breaks an assumption stochastic gradient descent depends on.

1. Each SGD step uses the gradient from one instance, which is a noisy estimate of the gradient of the true cost. The estimates are only right on average if the instances are independent and identically distributed (IID): each step's instance must be a fair draw from the whole training set.
2. With rows sorted by label, a long run of steps sees only class 0, so the parameters are pulled toward "everything is class 0". Then comes a long run of class 1, which undoes that and optimizes for class 1, and so on.
3. Training ends just after the run on the last class, so the model is tuned to that class. It never settled near the global minimum of the cost over all classes.

The fix is to shuffle: pick each instance at random, or shuffle the training set at the start of every epoch (features and labels together, so they stay matched). Then every stretch of steps contains a mix of classes and the parameters are pulled toward the global optimum on average.

The same reason explains why a shuffled training set is welcome in the first place, and why some datasets (such as the iris data, which is stored sorted by species) must be shuffled before use.

Pages: 267, 297 (Stochastic Gradient Descent; Decision Boundaries)

### Choices
- The learning rate was too high for the last class, so its gradients dominated; lowering the learning rate for the final third of the rows fixes the imbalance.
- The cost function is not convex with three classes, so the model fell into the local minimum of the last class; several random restarts would fix it.
+ The steps did not see instances in random order, so the model optimized for one label after another; shuffling the instances during training fixes it.
- The features of the three classes were on different scales, so the last class produced larger gradients; standardizing each class separately fixes it.

## 118. You train linear regression with stochastic gradient descent at a constant learning rate. The training cost drops fast, then keeps jittering around the same level forever. A colleague concludes the implementation is buggy. Is it?
Type: scenario

No. This is exactly how stochastic gradient descent behaves with a constant learning rate, on a problem that is perfectly healthy.

1. The cost of linear regression (the MSE) is convex, so there is one global minimum and nothing to get stuck in. The fast initial drop shows the algorithm found its neighborhood.
2. Each step follows the gradient of a single random instance. Even exactly at the minimum of the average cost, an individual instance's gradient is not zero, so the step moves the parameters away again. The next instance pulls somewhere else.
3. With a constant step size these kicks never shrink. The parameters bounce around the minimum indefinitely, and the cost jitters with them. When you stop, the parameters are good but not optimal.

What to do:
- Gradually reduce the learning rate with a learning schedule. Steps become smaller and smaller, and the algorithm settles at the minimum. Not too fast (it may freeze before arriving) and not too slowly (it keeps jumping around for a long time).
- Or use mini-batches: averaging the gradient over several instances makes the walk less erratic, so it stays closer to the minimum. It still needs the schedule to converge fully.
- Batch gradient descent would stop at the minimum, at the price of using the whole training set at every step.

A real bug would look different: a cost that climbs steadily is divergence (learning rate too high).

Pages: 264, 268 (Stochastic Gradient Descent; Mini-Batch Gradient Descent)

### Choices
- Yes: on a convex cost every variant of gradient descent must reach the minimum and stop, so a cost that keeps jittering means the gradient is computed incorrectly.
- No: the jitter means the model reached a local minimum, which is normal for the MSE; restart from another random initialization to find a better one.
+ No: single-instance gradients are noisy, so with a constant learning rate the parameters keep bouncing around the minimum; gradually reducing the learning rate lets them settle.
- No: the jitter means the learning rate is too small to make progress; increase it steadily during training so the steps grow until the cost becomes smooth.

## 119. On 1,000 training instances, ridge regression with α = 0.1 (closed form) gives sensible weights. To use SGD instead, you set an ℓ2 penalty with the same α = 0.1, and the weights come out far smaller and the fit much worse. Why, and what value should you use?
Type: scenario

The two α values are not on the same scale, so the SGD model is regularized about a thousand times harder.

1. The ridge cost function is MSE(θ) + (α/m) × Σ θᵢ². The penalty is divided by m, the number of training instances.
2. Scikit-Learn's SGD regressor with an ℓ2 penalty adds α times the squared ℓ2 norm of the weights, with no division by m.
3. So the same number means different things. SGD with α = 0.1 corresponds to ridge with α = 0.1 × m = 100. With a penalty that strong, the weights are pulled close to zero and the model underfits: predictions flatten toward the mean.

The fix: divide by the number of instances. To reproduce ridge regression with α = 0.1 on m = 1,000 instances, give the SGD regressor α = 0.1 / 1,000 = 0.0001.

The general lesson is that a regularization hyperparameter only has meaning together with the exact cost function it multiplies. Lasso's factor is different again (2α, not divided by m), and logistic regression uses C, the inverse of the strength.

Pages: 281, 284-285 (Ridge Regression; Lasso Regression)

### Choices
+ The SGD version's ℓ2 penalty is not divided by the number of instances, so α = 0.1 there acts like ridge with α = 100; use α = 0.1 / 1,000.
- The SGD version's ℓ2 penalty is divided by the number of instances twice, so α = 0.1 there is far too weak; use α = 0.1 × 1,000.
- The SGD version penalizes the bias term as well as the weights, which shifts every prediction toward zero; keep α = 0.1 and disable the intercept.
- The SGD version needs unscaled features to match the closed form, since scaling changes the weights; keep α = 0.1 and remove the scaler.

## 120. Your learning curves show training RMSE and validation RMSE both flattening out at about 1.7, almost touching, while the noise level suggests about 1.0 is achievable. A colleague proposes collecting ten times more data. Will it help? What would?
Type: scenario

It will not help. Two close, high plateaus are the signature of underfitting, and underfitting is not cured by data.

1. Read the training curve. It rose and flattened at 1.7: the model cannot fit even the data it was trained on. That is high bias, a model too simple (or too constrained) for the structure in the data.
2. Read the validation curve. It fell and flattened at the same level, with no gap. No gap means the model behaves the same on seen and unseen data, so there is no overfitting to reduce.
3. Extrapolate. Both curves are flat: adding instances changes neither. With ten times the data you would get the same 1.7.

What does help is anything that reduces bias:
- A more complex model (for example, add polynomial features if the relationship is curved).
- Better, more informative features.
- Less regularization, if the model is regularized (a smaller α).

More data becomes the right move in the opposite picture: training error well below validation error, with a gap that is still closing as the training set grows. That is overfitting, and there the curves keep getting closer with more data.

Pages: 277-279 (Learning Curves)

### Choices
- Yes: both errors are high, which means the model has seen too few examples; with ten times the data both curves will come down toward 1.0.
- No: the model is overfitting, so more data is wasted; the remedy is stronger regularization or a lower polynomial degree to close the gap.
- No: the learning rate is too high, which is what keeps both errors at 1.7; the remedy is a smaller learning rate and more epochs.
+ No: two close, high plateaus mean underfitting, which more data cannot fix; use a more complex model, better features, or less regularization.

## 121. A logistic regression model in Scikit-Learn scores 99% accuracy on the training set and 85% on the validation set, with C = 100. A colleague suggests raising C to 1,000 "to regularize more". What is wrong, and what do you do?
Type: scenario

The diagnosis is right (overfitting) but the knob is being turned the wrong way.

1. Diagnose. A model that does much better on training data than on validation data is overfitting: high variance. It needs to be constrained more.
2. Know the knob. In Scikit-Learn's logistic regression the hyperparameter is not α but its inverse, C. The higher C is, the less the model is regularized. Raising C from 100 to 1,000 would loosen the model further and most likely widen the gap.
3. Act. Decrease C (try 10, 1, 0.1), and pick the value with the best validation performance. An ℓ2 penalty is applied by default; C = 100 simply made it weak.

Things to check alongside:
- The features should be scaled, because the penalty is sensitive to feature scales: without scaling, features with small values tend to be ignored relative to features with large values.
- If only a few features matter, an ℓ1 penalty would drive the useless weights to zero.
- More training data also reduces overfitting.

How to remember the direction: α multiplies the penalty, so big α means a strong penalty; C is its inverse, so big C means a weak penalty.

Pages: 276, 301, 304 (Learning Curves; Decision Boundaries; Softmax Regression)

### Choices
- The model is underfitting, so regularization should be reduced, not increased; lower C toward zero until the training accuracy starts to fall.
+ C is the inverse of the regularization strength, so raising it regularizes less; the model is overfitting, so C should be decreased instead.
- C is the regularization strength, so raising it is correct, but 1,000 is too small a step; raise C by several orders of magnitude at once.
- C only matters for softmax regression with three or more classes; for a binary model the gap can only be closed by changing the decision threshold.

## 122. You have 5 features and 200 training instances. To capture nonlinear effects you add polynomial features of degree 10 and fit a plain linear regression. Training error is almost zero and validation error is enormous. Explain what happened with numbers, and fix it.
Type: scenario

The feature expansion created far more parameters than there are training instances.

1. Count the features. Degree d polynomial features on n original features produce (n + d)! / (d! × n!) columns. With n = 5 and d = 10 that is 15! / (10! × 5!) = 3,003 (including the constant column).
2. Compare with the data. About 3,000 weights are being fitted to 200 instances. With that many degrees of freedom the model can pass through every training point, noise included, so the training error is close to zero.
3. Read the symptom. Near-zero training error with a huge validation error is overfitting in its purest form: very high variance. Between the training points the high-degree terms swing wildly.

Fixes, roughly in order:
- Reduce the degree. Degree 2 gives 21 columns and degree 3 gives 56, both manageable with 200 instances.
- Regularize. Keep some polynomial features but fit ridge regression (or lasso, which sets the weights of useless terms to zero) instead of plain linear regression. Scale the features first, since high powers have wildly different scales.
- Get more training data, if possible.
- Choose the degree and the regularization strength by comparing validation errors or learning curves, not training error.

Pages: 274, 278, 280-282, 285 (Polynomial Regression; Learning Curves; Regularized Linear Models; Ridge Regression; Lasso Regression)

### Choices
- The expansion produced 50 features (5 × 10), too few to model the data, so the model underfits; raise the degree or add more original features.
- The expansion produced about 3,000 features for 200 instances, so gradient descent diverged; lower the learning rate and train for more epochs on the same features.
+ The expansion produced about 3,000 features for 200 instances, so the model overfits badly; lower the degree, add regularization on scaled features, or get more data.
- The expansion produced 100,000 features (10 to the power 5), so the normal equation ran out of memory; switch to stochastic gradient descent on the same features.
