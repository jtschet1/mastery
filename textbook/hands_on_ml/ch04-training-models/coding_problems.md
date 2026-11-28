# Chapter 4 — Training Models

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problem 9 is the book's only coding exercise for
this chapter (exercise 12), with the author's solution condensed from the end
of handson-mlp-main/04_training_linear_models.ipynb into one script (the
final, regularized early-stopping version; the decision-boundary plot is left
out). Problems 2 and 7 used to be flashcards (additional exercises 2 and 7)
and keep those cards' explanations in their solutions. Problems 1, 3, 4, 5, 6
and 8 are ours, written by Claude from the chapter's text to cover its
algorithms at a low level; their solutions are ours too. No book exercise was
left out.

## 1. Linear regression in closed form: normal equation, SVD and pseudoinverse
Source: ours
Solution: ours

Fit a linear regression on the generated data below (y = 4 + 3x + Gaussian noise, 200 instances) four ways, and print the two parameters (bias, then weight) each time:

- with the normal equation, θ̂ = (XᵀX)⁻¹Xᵀy;
- with the pseudoinverse built by hand from the singular value decomposition of X;
- with np.linalg.pinv();
- with Scikit-Learn's LinearRegression (print intercept_ and coef_).

All four should agree. Finally, use the normal-equation parameters to predict y for x = 0 and x = 2 and print the two predictions.

### Starter
```python
import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(seed=42)
m = 200                                    # number of instances
X = 2 * rng.random((m, 1))                 # column vector
y = 4 + 3 * X + rng.standard_normal((m, 1))  # column vector
```

### Hints
1. Build X_b by putting a column of m ones in front of X (np.c_ with np.ones), so the bias term becomes just another weight.
2. Normal equation: invert X_bᵀX_b with np.linalg.inv, then multiply by X_bᵀ and by y using the @ operator. The result is a 2 × 1 column: bias on top, weight below.
3. For the SVD route, call np.linalg.svd on X_b with full_matrices=False. It returns U, the singular values s as a 1D array, and Vᵀ.
4. Build the inverted singular values: 1/s where s is larger than a tiny threshold (say 1e-10), and 0 elsewhere. np.where does this in one line.
5. The pseudoinverse is X⁺ = V Σ⁺ Uᵀ: Vᵀ transposed, times a diagonal matrix of the inverted singular values (np.diag), times U transposed. Multiply it by y to get θ̂.
6. Check it against np.linalg.pinv(X_b) @ y, which does the same thing in one call.
7. Fit a LinearRegression on X and y (the plain X, without the ones column: it adds the bias itself), and read intercept_ and coef_.
8. Print the four results; flatten the column vectors with ravel() so each prints on one line.
9. For the predictions, build X_new as a 2 × 1 array holding 0 and 2, add the ones column the same way, and multiply by the normal-equation θ̂.

### Solution
The normal equation gives the MSE-minimizing parameter vector in closed form. X is the m × (n + 1) matrix of training instances with an extra column of 1s for the bias term, and y is the vector of targets.

LinearRegression doesn't solve the normal equation: it is based on scipy.linalg.lstsq(), which computes θ̂ = X⁺y, where X⁺ is the Moore–Penrose pseudoinverse. X⁺ comes from the singular value decomposition X = UΣVᵀ: X⁺ = VΣ⁺Uᵀ, where Σ⁺ is Σ with values below a tiny threshold set to zero, the others inverted, and the result transposed. This is more efficient, and X⁺ is always defined, whereas XᵀX can't be inverted when m < n or some features are redundant. After fitting, the bias is in intercept_ and the feature weights are in coef_.

```python
import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(seed=42)
m = 200                                    # number of instances
X = 2 * rng.random((m, 1))                 # column vector
y = 4 + 3 * X + rng.standard_normal((m, 1))  # column vector

X_b = np.c_[np.ones((m, 1)), X]            # add x0 = 1 to each instance

theta_normal = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y

U, s, Vt = np.linalg.svd(X_b, full_matrices=False)
s_inv = np.where(s > 1e-10, 1 / s, 0.0)    # invert the non-negligible values
theta_svd = Vt.T @ np.diag(s_inv) @ U.T @ y

theta_pinv = np.linalg.pinv(X_b) @ y

lin_reg = LinearRegression()
lin_reg.fit(X, y)

print("normal equation: ", theta_normal.ravel())
print("SVD by hand:     ", theta_svd.ravel())
print("np.linalg.pinv:  ", theta_pinv.ravel())
print("LinearRegression:", lin_reg.intercept_, lin_reg.coef_.ravel())

X_new = np.array([[0.0], [2.0]])
X_new_b = np.c_[np.ones((2, 1)), X_new]
print("predictions for x = 0 and x = 2:", (X_new_b @ theta_normal).ravel())
```

Expected output: all four methods give a bias of 3.69084138 and a weight of 3.32960458 (the noise moves them away from the true 4 and 3), and the predictions are 3.69084138 for x = 0 and 10.35005055 for x = 2.

## 2. Batch gradient descent for linear regression
Source: flashcard a2
Solution: ours

Train a linear regression with batch gradient descent in NumPy, on the same generated data as problem 1 (y = 4 + 3x + noise). Start from random parameters, use a learning rate of 0.1, run 1,000 epochs, and print the final θ (it should match the normal equation's answer, about 3.69 and 3.33).

Then do it again without guessing the number of epochs: allow up to 100,000 epochs but stop as soon as the norm of the gradient vector drops below 1e-8. Print how many epochs that took and the final θ.

### Starter
```python
import numpy as np

rng = np.random.default_rng(seed=42)
m = 200
X = 2 * rng.random((m, 1))
y = 4 + 3 * X + rng.standard_normal((m, 1))
X_b = np.c_[np.ones((m, 1)), X]            # X plus a bias column of 1s

eta = 0.1                                  # learning rate
```

### Hints
1. Create a fresh random generator with seed 42 and draw the initial θ from a standard normal distribution, with shape (2, 1): one bias and one weight, as a column.
2. Loop over 1,000 epochs. Each epoch uses the whole training set, which is why it's called batch gradient descent.
3. Inside the loop, compute the prediction errors X_b @ θ − y (an m × 1 column).
4. The gradient of the MSE is 2/m times X_b transposed times those errors: for each parameter, the errors multiplied by that parameter's feature, averaged over all instances and doubled.
5. The gradient points uphill, so step the other way: θ becomes θ minus the learning rate times the gradient.
6. After the loop, print θ flattened.
7. For the second run, reinitialize θ the same way and loop up to 100,000 epochs.
8. Compute the gradient as before, then check its norm with np.linalg.norm; if it is below 1e-8 you are essentially at the minimum, so break out of the loop before updating.
9. Otherwise take the gradient step. After the loop, print the epoch at which it stopped and θ.

### Solution
The gradient of the MSE cost in vectorized form is ∇θMSE(θ) = (2/m)·Xᵀ(Xθ − y): for each parameter θⱼ, the prediction errors multiplied by feature j, averaged over all m instances and doubled (X includes the bias column of 1s). The gradient points uphill, so each step goes the opposite way: θ ← θ − η·∇θMSE(θ), where η is the learning rate.

It's called batch GD because every step uses the whole training set. Rather than guessing n_epochs, you can set it very high and stop as soon as the gradient vector's norm drops below a small tolerance ε, which means you're essentially at the minimum.

```python
import numpy as np

rng = np.random.default_rng(seed=42)
m = 200
X = 2 * rng.random((m, 1))
y = 4 + 3 * X + rng.standard_normal((m, 1))
X_b = np.c_[np.ones((m, 1)), X]            # X plus a bias column of 1s

eta = 0.1                                  # learning rate

n_epochs = 1000
rng = np.random.default_rng(seed=42)
theta = rng.standard_normal((2, 1))        # random init: bias + 1 weight
for epoch in range(n_epochs):
    gradients = 2 / m * X_b.T @ (X_b @ theta - y)
    theta = theta - eta * gradients
print("after 1000 epochs:", theta.ravel())

epsilon = 1e-8
rng = np.random.default_rng(seed=42)
theta = rng.standard_normal((2, 1))
for epoch in range(100_000):
    gradients = 2 / m * X_b.T @ (X_b @ theta - y)
    if np.linalg.norm(gradients) < epsilon:
        break
    theta = theta - eta * gradients
print("stopped at epoch", epoch, "with theta", theta.ravel())
```

Expected output: after 1,000 epochs θ is [3.69084138 3.32960458], the same as the normal equation. The tolerance version stops at epoch 532 with θ ≈ [3.69084141 3.32960456].

## 3. Stochastic gradient descent with a learning schedule
Source: ours
Solution: ours

Implement stochastic gradient descent for linear regression in NumPy on the same generated data (y = 4 + 3x + noise). Run 50 epochs of m steps each. At every step, pick one training instance at random, compute the gradient on that single instance, and update θ using a learning rate that decays according to the schedule η(t) = t0 / (t + t1) with t0 = 5 and t1 = 50, where t counts all the steps taken so far. Print the final θ.

Then train Scikit-Learn's SGDRegressor on the same data (no regularization, starting learning rate 0.01, up to 1,000 epochs, stop when the loss improves by less than 1e-5 for 100 epochs, random_state=42) and print its intercept_ and coef_. Both should land near the closed-form answer (3.69, 3.33) but not exactly on it.

### Starter
```python
import numpy as np
from sklearn.linear_model import SGDRegressor

rng = np.random.default_rng(seed=42)
m = 200
X = 2 * rng.random((m, 1))
y = 4 + 3 * X + rng.standard_normal((m, 1))
X_b = np.c_[np.ones((m, 1)), X]

n_epochs = 50
t0, t1 = 5, 50                             # learning schedule hyperparameters
```

### Hints
1. Write a function learning_schedule(t) that returns t0 / (t + t1). It starts at 0.1 and shrinks as t grows, which lets the algorithm settle instead of bouncing around the minimum forever.
2. Create a fresh generator with seed 42 and draw the initial θ with shape (2, 1) from a standard normal distribution.
3. Loop over the epochs, and inside that over m iterations (by convention an epoch is m steps, even though instances are drawn at random).
4. Draw a random index between 0 and m − 1 with the generator's integers method.
5. Slice out that one instance from X_b and y using a slice of length 1 (index : index + 1), so both stay 2D and the matrix products still work.
6. Compute the gradient on that single instance: 2 times xᵢ transposed times (xᵢ @ θ − yᵢ). There is no division by m, since the batch has one instance.
7. Compute the learning rate from the schedule, passing the global step count epoch × m + iteration.
8. Update θ by subtracting the learning rate times the gradient. After both loops, print θ flattened.
9. For Scikit-Learn, create an SGDRegressor with max_iter=1000, tol=1e-5, penalty=None, eta0=0.01, n_iter_no_change=100 and random_state=42.
10. Fit it on X and y.ravel() (it expects 1D targets), then print intercept_ and coef_.

### Solution
Each step uses one random instance, so a step costs almost nothing and the algorithm can handle huge training sets, but the path to the minimum is noisy and with a constant learning rate it would never settle. Gradually reducing the learning rate (a learning schedule) fixes that: big steps at first to make quick progress and escape local minima, then smaller and smaller ones. Because instances are drawn at random, some are used several times per epoch and others not at all.

SGDRegressor does the same thing with its own default schedule; it expects 1D targets, hence y.ravel().

```python
import numpy as np
from sklearn.linear_model import SGDRegressor

rng = np.random.default_rng(seed=42)
m = 200
X = 2 * rng.random((m, 1))
y = 4 + 3 * X + rng.standard_normal((m, 1))
X_b = np.c_[np.ones((m, 1)), X]

n_epochs = 50
t0, t1 = 5, 50                             # learning schedule hyperparameters


def learning_schedule(t):
    return t0 / (t + t1)


rng = np.random.default_rng(seed=42)
theta = rng.standard_normal((2, 1))        # random initialization

for epoch in range(n_epochs):
    for iteration in range(m):
        random_index = rng.integers(m)
        xi = X_b[random_index : random_index + 1]
        yi = y[random_index : random_index + 1]
        gradients = 2 * xi.T @ (xi @ theta - yi)   # no division by m
        eta = learning_schedule(epoch * m + iteration)
        theta = theta - eta * gradients
print("SGD by hand: ", theta.ravel())

sgd_reg = SGDRegressor(max_iter=1000, tol=1e-5, penalty=None, eta0=0.01,
                       n_iter_no_change=100, random_state=42)
sgd_reg.fit(X, y.ravel())                  # fit() expects 1D targets
print("SGDRegressor:", sgd_reg.intercept_, sgd_reg.coef_)
```

Expected output: SGD by hand ends at about [3.698 3.307]; SGDRegressor gives an intercept of about 3.689 and a coefficient of about 3.331. Both are near, but not exactly at, the closed-form [3.691 3.330].

## 4. Mini-batch gradient descent
Source: ours
Solution: ours

Implement mini-batch gradient descent for linear regression in NumPy on the same generated data (y = 4 + 3x + noise). Use mini-batches of 20 instances and 50 epochs. At the start of every epoch, shuffle the training set, then walk through it one mini-batch at a time so that each instance is used exactly once per epoch. Use the decaying learning rate η(t) = t0 / (t + t1) with t0 = 200 and t1 = 1000, where t is the number of steps taken so far (counting from 1). Print the final θ, which should be close to the closed-form answer (3.69, 3.33).

### Starter
```python
import numpy as np

rng = np.random.default_rng(seed=42)
m = 200
X = 2 * rng.random((m, 1))
y = 4 + 3 * X + rng.standard_normal((m, 1))
X_b = np.c_[np.ones((m, 1)), X]

n_epochs = 50
minibatch_size = 20
t0, t1 = 200, 1000                         # learning schedule hyperparameters
```

### Hints
1. Write learning_schedule(t) returning t0 / (t + t1), as in stochastic gradient descent.
2. Create a fresh generator with seed 42, draw the initial θ with shape (2, 1), and set a step counter t to 0.
3. Loop over the epochs. At the top of each epoch, get a random ordering of the indices 0..m − 1 with the generator's permutation method, and use it to index X_b and y, giving shuffled copies of both (shuffled the same way, so instances and targets stay paired).
4. Loop over the start positions 0, 20, 40, ... using range with a step of minibatch_size.
5. Increment the step counter, then slice the next mini-batch out of the shuffled X_b and y.
6. Compute the gradient on the mini-batch: 2 divided by the mini-batch size, times the mini-batch inputs transposed, times (inputs @ θ − targets). It is the batch formula with the mini-batch standing in for the full set.
7. Get the learning rate from the schedule for step t and subtract learning rate times gradient from θ.
8. After the loops, print θ flattened.

### Solution
Mini-batch gradient descent sits between the other two: each step computes the gradient on a small random set of instances. Its path is less erratic than stochastic gradient descent's, so it ends up closer to the minimum, and each step is a matrix operation that hardware (especially a GPU) can run efficiently. Shuffling once per epoch and then slicing guarantees every instance is seen exactly once per epoch, which is how deep learning data loaders work too.

```python
import numpy as np

rng = np.random.default_rng(seed=42)
m = 200
X = 2 * rng.random((m, 1))
y = 4 + 3 * X + rng.standard_normal((m, 1))
X_b = np.c_[np.ones((m, 1)), X]

n_epochs = 50
minibatch_size = 20
t0, t1 = 200, 1000                         # learning schedule hyperparameters


def learning_schedule(t):
    return t0 / (t + t1)


rng = np.random.default_rng(seed=42)
theta = rng.standard_normal((2, 1))
t = 0
for epoch in range(n_epochs):
    shuffled_indices = rng.permutation(m)
    X_b_shuffled = X_b[shuffled_indices]
    y_shuffled = y[shuffled_indices]
    for start in range(0, m, minibatch_size):
        t += 1
        xi = X_b_shuffled[start : start + minibatch_size]
        yi = y_shuffled[start : start + minibatch_size]
        gradients = 2 / minibatch_size * xi.T @ (xi @ theta - yi)
        eta = learning_schedule(t)
        theta = theta - eta * gradients
print("mini-batch GD:", theta.ravel())
```

Expected output: θ ≈ [3.619 3.236], close to the closed-form [3.691 3.330] but still bouncing around it a little.

## 5. Polynomial regression and learning curves
Source: ours
Solution: ours

The data below is quadratic: y = 0.5x² + x + 2 + Gaussian noise, 200 instances.

First, fit it with a pipeline made of PolynomialFeatures (degree 2, no bias column) and LinearRegression, and print the fitted intercept and the two coefficients. They should be close to 2, 1 and 0.5.

Then use Scikit-Learn's learning_curve() function to compare two models: a plain LinearRegression (underfits) and a degree-10 polynomial regression (overfits). For each, use 40 training-set sizes spread evenly from 1% to 100% of the training folds, 5-fold cross-validation, and RMSE as the metric. Print, for each model, the mean training RMSE and mean validation RMSE at the largest training size, and plot both pairs of curves.

### Starter
```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

rng = np.random.default_rng(seed=42)
m = 200
X = 6 * rng.random((m, 1)) - 3
y = 0.5 * X ** 2 + X + 2 + rng.standard_normal((m, 1))
```

### Hints
1. Build the degree-2 model with make_pipeline: a PolynomialFeatures with degree=2 and include_bias=False (LinearRegression fits its own intercept), then a LinearRegression. Fit it on X and y.
2. The fitted LinearRegression is the last step of the pipeline; index the pipeline with −1 to reach it and print its intercept_ and coef_. The coefficients come in the order x, x².
3. Create the two models to compare in a dictionary: a plain LinearRegression, and a pipeline of PolynomialFeatures with degree=10 (no bias column) followed by LinearRegression.
4. Create a figure with two side-by-side axes, and loop over the models together with the axes.
5. For each model, call learning_curve with the model, X, y, train_sizes set to 40 evenly spaced fractions from 0.01 to 1.0 (np.linspace), cv=5 and scoring="neg_root_mean_squared_error". It returns the actual training sizes, the training scores and the validation scores, each score array having one row per size and one column per fold.
6. The scores are negative RMSEs (Scikit-Learn scorers are "greater is better"), so negate them, and average over the folds with mean(axis=1).
7. Print the last element of each averaged array: the errors when training on the largest size.
8. Plot training error and validation error against the training sizes on that model's axes, with a legend, a title, and the same y-limits on both plots so they can be compared.

### Solution
Polynomial regression is plain linear regression trained on an expanded feature set: PolynomialFeatures adds the powers of each feature (and the products of features, when there are several), so the model stays linear in its parameters but becomes nonlinear in the original inputs.

learning_curve() trains the model on growing subsets of the training folds and evaluates each one on both its training subset and the validation fold. Reading the result: for the linear model both errors plateau close together and fairly high, the signature of underfitting (adding data won't help; a better model will). For the degree-10 model the training error is much lower and there is a gap between the curves, the signature of overfitting; here the gap is small because 200 instances is already plenty for this model.

```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

rng = np.random.default_rng(seed=42)
m = 200
X = 6 * rng.random((m, 1)) - 3
y = 0.5 * X ** 2 + X + 2 + rng.standard_normal((m, 1))

poly_reg = make_pipeline(PolynomialFeatures(degree=2, include_bias=False),
                         LinearRegression())
poly_reg.fit(X, y)
print("degree 2 fit:", poly_reg[-1].intercept_, poly_reg[-1].coef_)

models = {
    "linear": LinearRegression(),
    "degree 10": make_pipeline(
        PolynomialFeatures(degree=10, include_bias=False), LinearRegression()),
}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for (name, model), ax in zip(models.items(), axes):
    train_sizes, train_scores, valid_scores = learning_curve(
        model, X, y, train_sizes=np.linspace(0.01, 1.0, 40), cv=5,
        scoring="neg_root_mean_squared_error")
    train_errors = -train_scores.mean(axis=1)
    valid_errors = -valid_scores.mean(axis=1)
    print(f"{name}: train RMSE {train_errors[-1]:.3f}, "
          f"valid RMSE {valid_errors[-1]:.3f}")
    ax.plot(train_sizes, train_errors, "r-+", label="train")
    ax.plot(train_sizes, valid_errors, "b-", label="valid")
    ax.set(title=name, xlabel="Training set size", ylabel="RMSE", ylim=(0, 2.5))
    ax.legend()
```

Expected output: the degree 2 fit prints an intercept of about 2.005 and coefficients of about 1.110 and 0.505. Linear: train RMSE 1.616, valid RMSE 1.638 (both high and close together: underfitting). Degree 10: train RMSE 0.967, valid RMSE 1.032 (lower training error, with a gap).

## 6. Ridge regression in closed form
Source: ours
Solution: ours

Implement ridge regression with its closed-form solution, θ̂ = (XᵀX + αA)⁻¹Xᵀy, where A is the identity matrix except for a 0 in the top-left corner so that the bias term is not regularized. Use the small noisy linear dataset below (20 instances) and α = 0.1. Print θ̂ and the prediction for x = 1.5.

Then check your result against Ridge(alpha=0.1, solver="cholesky"), printing its intercept_, coef_ and prediction for x = 1.5; the numbers should match. Finally, to see the effect of regularization, print the weight (slope) the closed form gives for α = 0, 0.1, 10 and 100.

### Starter
```python
import numpy as np
from sklearn.linear_model import Ridge

rng = np.random.default_rng(seed=42)
m = 20
X = 3 * rng.random((m, 1))
y = 1 + 0.5 * X + rng.standard_normal((m, 1)) / 1.5
X_b = np.c_[np.ones((m, 1)), X]
```

### Hints
1. Write a function ridge_closed_form(X_b, y, alpha), since you will call it for several values of α.
2. Inside, build A as an identity matrix with as many rows as X_b has columns (np.eye), then set its top-left element to 0: that entry corresponds to the bias, which must not be penalized.
3. Return the inverse of (X_bᵀX_b + αA), times X_bᵀ, times y. np.linalg.inv works; np.linalg.solve(X_bᵀX_b + αA, X_bᵀy) gives the same answer and is the numerically nicer way.
4. Call it with α = 0.1 and print the flattened result.
5. Predict for x = 1.5 by multiplying the row [1, 1.5] (bias input first) by θ̂.
6. Create Ridge(alpha=0.1, solver="cholesky"), fit it on the plain X and y, and print intercept_, coef_ and predict([[1.5]]).
7. Loop over α = 0, 0.1, 10, 100, call your function, and print the second parameter (the slope). It should shrink toward 0 as α grows.

### Solution
Ridge regression adds an ℓ2 penalty on the weights to the MSE, which keeps the weights small. Like linear regression it has a closed-form solution; the only change to the normal equation is the αA term, which also makes the matrix invertible even when XᵀX is not. The bias is excluded from the penalty, hence the 0 in A's top-left corner. Scikit-Learn's Ridge minimizes the sum of squared errors plus α times the sum of squared weights, which leads to exactly this formula, so the results match to many decimals. With α = 0 you get plain linear regression; as α grows the slope is squeezed toward 0 and the model approaches a flat line through the data's mean.

```python
import numpy as np
from sklearn.linear_model import Ridge

rng = np.random.default_rng(seed=42)
m = 20
X = 3 * rng.random((m, 1))
y = 1 + 0.5 * X + rng.standard_normal((m, 1)) / 1.5
X_b = np.c_[np.ones((m, 1)), X]


def ridge_closed_form(X_b, y, alpha):
    A = np.eye(X_b.shape[1])
    A[0, 0] = 0                            # don't regularize the bias term
    return np.linalg.solve(X_b.T @ X_b + alpha * A, X_b.T @ y)


theta = ridge_closed_form(X_b, y, alpha=0.1)
print("closed form:", theta.ravel())
print("prediction for 1.5:", (np.array([[1.0, 1.5]]) @ theta).ravel())

ridge_reg = Ridge(alpha=0.1, solver="cholesky")
ridge_reg.fit(X, y)
print("Ridge:", ridge_reg.intercept_, ridge_reg.coef_.ravel())
print("Ridge prediction for 1.5:", ridge_reg.predict([[1.5]]).ravel())

for alpha in (0, 0.1, 10, 100):
    slope = ridge_closed_form(X_b, y, alpha)[1, 0]
    print(f"alpha={alpha}: slope {slope:.4f}")
```

Expected output: closed form [1.23749481 0.40443361] and prediction 1.84414523, identical for Ridge. Slopes: 0.4074 for α = 0, 0.4044 for α = 0.1, 0.2365 for α = 10 and 0.0495 for α = 100.

## 7. Early stopping loop around an SGDRegressor
Source: flashcard a7
Solution: ours

Implement basic early stopping by hand. The data below is quadratic with noise, split into 50 training and 50 validation instances, then expanded to 90 polynomial features and standardized, so the model can overfit badly. Train an SGDRegressor (no regularization, eta0=0.002, random_state=42) one epoch at a time for 500 epochs. After each epoch, measure the RMSE on the validation set, and keep a copy of the best model seen so far together with its epoch and validation RMSE.

Print the best epoch and best validation RMSE, then the validation RMSE of the model after the last epoch, to show what rolling back to the best model buys you.

### Starter
```python
from copy import deepcopy

import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(seed=42)
m = 100
X = 6 * rng.random((m, 1)) - 3
y = 0.5 * X ** 2 + X + 2 + rng.standard_normal((m, 1))
X_train, y_train = X[: m // 2], y[: m // 2, 0]
X_valid, y_valid = X[m // 2 :], y[m // 2 :, 0]

preprocessing = make_pipeline(PolynomialFeatures(degree=90, include_bias=False),
                              StandardScaler())
X_train_prep = preprocessing.fit_transform(X_train)
X_valid_prep = preprocessing.transform(X_valid)
```

### Hints
1. Create the SGDRegressor with penalty=None, eta0=0.002 and random_state=42.
2. Initialize the best validation RMSE to infinity, so the first epoch always counts as an improvement.
3. Loop over 500 epochs.
4. Each epoch, call partial_fit on the prepared training inputs and targets. It runs a single round of training and continues from where the previous call left off; fit would restart from scratch every time.
5. Predict on the prepared validation inputs and compute the RMSE against y_valid with root_mean_squared_error.
6. If that error is lower than the best so far, record it as the new best, remember the epoch, and save a deepcopy of the model. A deep copy keeps the learned parameters; sklearn.base.clone would only copy the hyperparameters and give you an untrained model.
7. After the loop, print the best epoch and its RMSE.
8. Print the RMSE of the final model on the validation set (its value from the last pass through the loop) for comparison, and check that best_model reproduces the best RMSE.

### Solution
Train one epoch at a time, measure the validation RMSE, and keep a copy of the best model seen so far.

partial_fit() runs a single round of training and continues where the previous call left off, whereas fit() would restart training and reset the learning schedule's iteration counter. deepcopy() copies the learned parameters as well as the hyperparameters; sklearn.base.clone() copies only the hyperparameters, giving an untrained model. This loop never actually stops early: it trains for all epochs and lets you roll back to best_model afterward. That is the safer variant, since with stochastic or mini-batch gradient descent the validation curve is noisy and one bad epoch doesn't mean the minimum has been reached.

```python
from copy import deepcopy

import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(seed=42)
m = 100
X = 6 * rng.random((m, 1)) - 3
y = 0.5 * X ** 2 + X + 2 + rng.standard_normal((m, 1))
X_train, y_train = X[: m // 2], y[: m // 2, 0]
X_valid, y_valid = X[m // 2 :], y[m // 2 :, 0]

preprocessing = make_pipeline(PolynomialFeatures(degree=90, include_bias=False),
                              StandardScaler())
X_train_prep = preprocessing.fit_transform(X_train)
X_valid_prep = preprocessing.transform(X_valid)

sgd_reg = SGDRegressor(penalty=None, eta0=0.002, random_state=42)
n_epochs = 500
best_valid_rmse = float("inf")

for epoch in range(n_epochs):
    sgd_reg.partial_fit(X_train_prep, y_train)
    y_valid_predict = sgd_reg.predict(X_valid_prep)
    val_error = root_mean_squared_error(y_valid, y_valid_predict)
    if val_error < best_valid_rmse:
        best_valid_rmse = val_error
        best_epoch = epoch
        best_model = deepcopy(sgd_reg)

print(f"best epoch: {best_epoch}, validation RMSE {best_valid_rmse:.4f}")
print(f"last epoch: {epoch}, validation RMSE {val_error:.4f}")
print("best_model RMSE:", round(root_mean_squared_error(
    y_valid, best_model.predict(X_valid_prep)), 4))
```

Expected output: best epoch 20 with a validation RMSE of 2.6047; after the last epoch (499) the validation RMSE has climbed back up to 4.1250; best_model reproduces 2.6047.

## 8. Logistic regression from scratch
Source: ours
Solution: ours

Train a binary logistic regression classifier with batch gradient descent, using only NumPy for the model. The task: detect Iris virginica from the petal width alone (iris dataset, all 150 instances). Start with θ at zero, use a learning rate of 1.0 and 50,000 epochs.

Print the final θ (bias and weight), the final log loss, the decision boundary (the petal width at which the estimated probability is exactly 50%), and the estimated probabilities for petal widths of 1.5 cm and 1.7 cm. Then fit Scikit-Learn's LogisticRegression without regularization (C=np.inf) and print its intercept_ and coef_ to compare.

### Starter
```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

iris = load_iris(as_frame=True)
X = iris.data[["petal width (cm)"]].values              # shape (150, 1)
y = (iris.target == 2).values.astype(float).reshape(-1, 1)  # 1.0 = virginica
m = len(X)
X_b = np.c_[np.ones((m, 1)), X]
```

### Hints
1. Write a sigmoid function: 1 / (1 + exp(−t)). It squashes any score into a probability between 0 and 1.
2. Initialize θ as a (2, 1) array of zeros, and set the learning rate and number of epochs.
3. Loop over the epochs. Compute the estimated probabilities for all instances: the sigmoid of X_b @ θ.
4. Compute the gradient of the log loss: 1/m times X_b transposed times (probabilities − y). It has the same shape as the MSE gradient: prediction errors times inputs.
5. Take the gradient step: subtract the learning rate times the gradient from θ.
6. After training, recompute the probabilities and the log loss: minus the mean of y·log(p̂) + (1 − y)·log(1 − p̂).
7. The model predicts 50% exactly where the score θ₀ + θ₁x equals 0, so the decision boundary is x = −θ₀/θ₁.
8. For the two new petal widths, build a 2 × 2 matrix with a ones column and the widths, multiply by θ and apply the sigmoid.
9. Fit LogisticRegression(C=np.inf) on X and y.ravel() and print intercept_ and coef_. C is the inverse of the regularization strength, so an infinite C switches the default ℓ2 penalty off.

### Solution
Logistic regression computes a linear score t = θᵀx (the logit) and passes it through the sigmoid function σ(t) = 1 / (1 + exp(−t)) to get a probability. Training minimizes the log loss, J(θ) = −(1/m)·∑[y·log(p̂) + (1 − y)·log(1 − p̂)]. There is no closed-form solution, but the cost is convex, so gradient descent with ∇θJ(θ) = (1/m)·Xᵀ(σ(Xθ) − y) is guaranteed to approach the global minimum.

The petal width isn't scaled here, so convergence is slow (hence the 50,000 epochs), but each epoch is one tiny matrix product. The comparison uses C=np.inf because LogisticRegression applies an ℓ2 penalty by default, which would give smaller parameters than plain gradient descent on the log loss.

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

iris = load_iris(as_frame=True)
X = iris.data[["petal width (cm)"]].values              # shape (150, 1)
y = (iris.target == 2).values.astype(float).reshape(-1, 1)  # 1.0 = virginica
m = len(X)
X_b = np.c_[np.ones((m, 1)), X]


def sigmoid(t):
    return 1 / (1 + np.exp(-t))


eta = 1.0
n_epochs = 50_000
theta = np.zeros((2, 1))
for epoch in range(n_epochs):
    proba = sigmoid(X_b @ theta)
    gradients = 1 / m * X_b.T @ (proba - y)
    theta = theta - eta * gradients

proba = sigmoid(X_b @ theta)
log_loss = -(y * np.log(proba) + (1 - y) * np.log(1 - proba)).mean()
print("theta:", theta.ravel())
print("log loss:", round(log_loss, 4))
print("decision boundary (cm):", round(-theta[0, 0] / theta[1, 0], 3))

X_new_b = np.array([[1.0, 1.5], [1.0, 1.7]])
print("P(virginica) at 1.5 and 1.7 cm:", sigmoid(X_new_b @ theta).ravel().round(3))

log_reg = LogisticRegression(C=np.inf)     # no regularization
log_reg.fit(X, y.ravel())
print("LogisticRegression:", log_reg.intercept_, log_reg.coef_.ravel())
```

Expected output: θ ≈ [-21.126 12.947], log loss 0.1114, decision boundary 1.632 cm, probabilities 0.154 at 1.5 cm and 0.708 at 1.7 cm. LogisticRegression gives nearly the same parameters: intercept ≈ -21.137, coefficient ≈ 12.955.

## 9. Softmax regression with batch gradient descent and early stopping, NumPy only
Source: book exercise 12
Solution: author

Implement batch gradient descent with early stopping for softmax regression without using Scikit-Learn, only NumPy. Use it on a classification task such as the iris dataset.

Concretely: use the petal length and petal width of the iris dataset (Scikit-Learn is allowed for loading the data only) and all three classes. By hand, add the bias feature, split the data randomly into 60% training, 20% validation and 20% test, one-hot encode the targets, and standardize the features using the training set's statistics. Train with batch gradient descent (learning rate 0.5) on the cross-entropy loss plus an ℓ2 penalty (1/C)·½·∑θ² with C = 100, not penalizing the bias terms. Measure the regularized loss on the validation set at every epoch and stop as soon as it goes up. Print the validation loss every 1,000 epochs, the epoch at which training stopped, and the final accuracy on the validation and test sets.

### Starter
```python
import numpy as np
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = iris["target"].values
```

### Hints
1. Add the bias feature by hand: put a column of ones in front of X (np.c_ with np.ones).
2. Work out the split sizes: 20% of the instances for the test set, 20% for validation, the rest for training.
3. Shuffle by hand: create a generator with seed 42, get a random permutation of all the indices, and use the first train_size indices for the training set, the last test_size for the test set, and the ones in between for the validation set. Index both the inputs and y.
4. Write to_one_hot(y): build an identity matrix with one row per class (np.diag of ones, with y.max() + 1 classes) and index its rows with y. Each instance gets the row of its class, a one-hot vector. Apply it to the training, validation and test targets.
5. Standardize: compute the mean and standard deviation of each feature on the training set, skipping the bias column, then subtract the mean and divide by the standard deviation in all three sets (again leaving the bias column alone).
6. Write softmax(logits): exponentiate the scores, sum the exponentials across each row keeping the dimensions, and divide, so each row is positive and sums to 1.
7. Set the number of inputs (3: two features plus the bias) and outputs (3 classes), then the hyperparameters: learning rate 0.5, up to 50,001 epochs, a tiny epsilon of 1e-5 to avoid log(0), C = 100, and a best loss of infinity.
8. Initialize Θ randomly from a standard normal distribution with shape (n_inputs, n_outputs): one column of parameters per class.
9. In each epoch, compute the training logits X_train @ Θ and the class probabilities with softmax.
10. Still in the loop, compute the validation probabilities, then the cross entropy: minus the one-hot targets times the log of the probabilities (plus epsilon), summed across each row and averaged over the instances.
11. Add the ℓ2 loss: half the sum of the squares of Θ without its first row (the bias row), times 1/C.
12. Print the epoch and total loss every 1,000 epochs.
13. Early stopping: if the total loss is lower than the best so far, record it; otherwise print the previous epoch with the best loss, print the current epoch, and break.
14. Compute the gradient: 1/m times X_train transposed times (probabilities − one-hot targets). Then add the penalty's gradient, which is (1/C)·Θ for every row except the bias row; stacking a row of zeros on top of (1/C)·Θ[1:] with np.r_ does it.
15. Update Θ by subtracting the learning rate times the gradients.
16. After training, predict on the validation set: logits, softmax, argmax along each row, and the mean of (prediction == target) is the accuracy. Do the same on the test set.

### Solution
This is the author's solution (the final version, with ℓ2 regularization and early stopping), condensed into one script. Everything Scikit-Learn would normally do is done by hand: the bias column, the random split, the one-hot encoding and the standardization.

The model has one parameter vector per class, stored as the columns of Θ. The scores X @ Θ go through the softmax function, which exponentiates and normalizes them into probabilities. The cost is the cross entropy, J(Θ) = −(1/m)·∑ᵢ∑ₖ yₖ⁽ⁱ⁾·log(p̂ₖ⁽ⁱ⁾), and its gradient is (1/m)·Xᵀ(P̂ − Y): the same errors-times-inputs shape as linear and logistic regression. The author's advice for the training loop: it is easy to mix up the order of the terms or the indices, so when unsure, write down the shape of each term and check that the code matches. Early stopping here just means measuring the validation loss at every iteration and stopping when it starts growing, which is fine for batch gradient descent because its loss curve is smooth.

```python
import numpy as np
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = iris["target"].values

X_with_bias = np.c_[np.ones(len(X)), X]

test_ratio = 0.2
validation_ratio = 0.2
total_size = len(X_with_bias)

test_size = int(total_size * test_ratio)
validation_size = int(total_size * validation_ratio)
train_size = total_size - test_size - validation_size

rng = np.random.default_rng(seed=42)
rnd_indices = rng.permutation(total_size)

X_train = X_with_bias[rnd_indices[:train_size]]
y_train = y[rnd_indices[:train_size]]
X_valid = X_with_bias[rnd_indices[train_size:-test_size]]
y_valid = y[rnd_indices[train_size:-test_size]]
X_test = X_with_bias[rnd_indices[-test_size:]]
y_test = y[rnd_indices[-test_size:]]


def to_one_hot(y):
    return np.diag(np.ones(y.max() + 1))[y]


Y_train_one_hot = to_one_hot(y_train)
Y_valid_one_hot = to_one_hot(y_valid)
Y_test_one_hot = to_one_hot(y_test)

mean = X_train[:, 1:].mean(axis=0)
std = X_train[:, 1:].std(axis=0)
X_train[:, 1:] = (X_train[:, 1:] - mean) / std
X_valid[:, 1:] = (X_valid[:, 1:] - mean) / std
X_test[:, 1:] = (X_test[:, 1:] - mean) / std


def softmax(logits):
    exps = np.exp(logits)
    exp_sums = exps.sum(axis=1, keepdims=True)
    return exps / exp_sums


n_inputs = X_train.shape[1]  # == 3 (2 features plus the bias term)
n_outputs = len(np.unique(y_train))  # == 3 (there are 3 iris classes)

eta = 0.5  # learning rate
n_epochs = 50_001
m = len(X_train)  # number of instances
epsilon = 1e-5
C = 100  # regularization hyperparameter
best_loss = np.inf

rng = np.random.default_rng(seed=42)
Theta = rng.standard_normal((n_inputs, n_outputs))

for epoch in range(n_epochs):
    logits = X_train @ Theta
    Y_proba = softmax(logits)
    Y_proba_valid = softmax(X_valid @ Theta)
    xentropy_losses = -(Y_valid_one_hot * np.log(Y_proba_valid + epsilon))
    l2_loss = 1 / 2 * (Theta[1:] ** 2).sum()
    total_loss = xentropy_losses.sum(axis=1).mean() + 1 / C * l2_loss
    if epoch % 1000 == 0:
        print(epoch, total_loss.round(4))
    if total_loss < best_loss:
        best_loss = total_loss
    else:
        print(epoch - 1, best_loss.round(4))
        print(epoch, total_loss.round(4), "early stopping!")
        break
    error = Y_proba - Y_train_one_hot
    gradients = 1 / m * X_train.T @ error
    gradients += np.r_[np.zeros([1, n_outputs]), 1 / C * Theta[1:]]
    Theta = Theta - eta * gradients

y_predict = softmax(X_valid @ Theta).argmax(axis=1)
print("validation accuracy:", (y_predict == y_valid).mean())

y_predict = softmax(X_test @ Theta).argmax(axis=1)
print("test accuracy:", (y_predict == y_test).mean())
```

Expected output: the loss is 3.0065 at epoch 0, training stops early at epoch 403 with a best validation loss of 0.2711, and the accuracy is about 0.967 (29 of 30) on both the validation set and the test set.
