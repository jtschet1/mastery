# Chapter 1 — The Machine Learning Landscape

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). The book's exercises for this chapter are all
conceptual questions (they are flashcards, in exercises.md), and none of the
chapter's flashcards asked for code, so nothing was moved here. All four
problems and their solutions are ours: the first rebuilds the chapter's one
code example (Example 1-1, life satisfaction versus GDP per capita, using the
author's data file), and the others implement by hand the ideas the chapter
only describes: model-based learning, instance-based learning, and
overfitting with holdout validation.

## 1. Train a linear model to predict life satisfaction
Source: ours
Solution: ours

Recreate the chapter's Example 1-1 from memory with Scikit-Learn. The Starter
loads the author's lifesat.csv (27 countries, with columns "Country",
"GDP per capita (USD)" and "Life satisfaction"), caching it under datasets/.
Draw a scatterplot of life satisfaction against GDP per capita, fit a linear
regression that predicts life satisfaction from GDP per capita, and print the
learned intercept θ0 and slope θ1. Then print the model's prediction for
Puerto Rico, whose GDP per capita was 33,442.8 USD in 2020, and draw the
fitted line over the scatterplot.

### Starter
```python
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

csv_path = Path("datasets/lifesat/lifesat.csv")
if not csv_path.is_file():
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/ageron/data/raw/main/lifesat/lifesat.csv"
    urllib.request.urlretrieve(url, csv_path)
lifesat = pd.read_csv(csv_path)
```

### Hints
1. Import matplotlib.pyplot and LinearRegression from sklearn.linear_model.
2. Build X as a 2D array: select the GDP column with double brackets (a
   one-column DataFrame) and take its values. Scikit-Learn wants one row per
   instance and one column per feature, even with a single feature.
3. Build y the same way from the life satisfaction column.
4. Draw the scatterplot with the DataFrame's plot method, kind scatter,
   naming the x and y columns. Set the axis limits to 23,500-62,500 and 4-9.
5. Create a LinearRegression model and call its fit method on X and y. That
   is the whole training step.
6. Print the intercept (the intercept_ attribute) and the slope (the coef_
   attribute). Learned parameters end with an underscore. Because y is 2D,
   intercept_ is a 1-element array and coef_ is a 1×1 array.
7. Put Puerto Rico's GDP in a 2D list (one row, one column) and print what
   the predict method returns for it.
8. To draw the line, predict at the two ends of the x axis and plot those two
   points joined by a line.

### Solution
This is model-based learning in its smallest form: choose a model family (a
line, life_satisfaction = θ0 + θ1 × GDP_per_capita), let the training
algorithm find the parameter values that minimize a cost function on the
training data (LinearRegression minimizes the mean squared error), then use
the fitted model to predict new cases (inference). Every Scikit-Learn
predictor follows the same three steps: construct, fit(X, y), predict(X_new).

The only trap is shapes: X must be 2D, which is why the column is selected
with double brackets and why the new instance is written as a list inside a
list.

```python
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

csv_path = Path("datasets/lifesat/lifesat.csv")
if not csv_path.is_file():
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/ageron/data/raw/main/lifesat/lifesat.csv"
    urllib.request.urlretrieve(url, csv_path)
lifesat = pd.read_csv(csv_path)

import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

X = lifesat[["GDP per capita (USD)"]].values
y = lifesat[["Life satisfaction"]].values

# Visualize the data
lifesat.plot(kind="scatter", grid=True,
             x="GDP per capita (USD)", y="Life satisfaction")
plt.axis([23_500, 62_500, 4, 9])

# Select a linear model and train it
model = LinearRegression()
model.fit(X, y)
print("theta0:", model.intercept_[0])
print("theta1:", model.coef_[0, 0])

# Make a prediction for Puerto Rico
X_new = [[33_442.8]]  # Puerto Rico's GDP per capita in 2020
print(model.predict(X_new))

# Draw the fitted line on top of the scatterplot
xs = np.array([[23_500], [62_500]])
plt.plot(xs, model.predict(xs), "b")
```

Expected output: theta0 ≈ 3.749, theta1 ≈ 6.78e-05, and the prediction
[[6.01610329]], plus a scatterplot with the fitted line.

## 2. Simple linear regression from scratch
Source: ours
Solution: ours

Fit the same line as in problem 1 without Scikit-Learn. Using only NumPy and
the lifesat data loaded by the Starter, compute the slope θ1 and intercept θ0
that minimize the mean squared error of life_satisfaction = θ0 + θ1 × GDP,
using the closed-form formulas for one feature. Print θ0, θ1, the training
MSE, and the prediction for Puerto Rico (GDP per capita 33,442.8). The
parameters must match Scikit-Learn's from problem 1.

### Starter
```python
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

csv_path = Path("datasets/lifesat/lifesat.csv")
if not csv_path.is_file():
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/ageron/data/raw/main/lifesat/lifesat.csv"
    urllib.request.urlretrieve(url, csv_path)
lifesat = pd.read_csv(csv_path)
```

### Hints
1. Pull the GDP column and the life satisfaction column out as two 1D NumPy
   arrays, x and y.
2. Compute the mean of x and the mean of y.
3. The best slope is the covariance of x and y divided by the variance of x:
   the sum of (x − x_mean) × (y − y_mean), divided by the sum of
   (x − x_mean)².
4. The best line always passes through the point of means, so the intercept
   is y_mean − θ1 × x_mean.
5. Write a predict function that returns θ0 + θ1 × x_new.
6. The cost function is the mean squared error: average the squared
   differences between the predictions for x and the targets y. Print it.
7. Print the parameters and the prediction for 33,442.8.

### Solution
Training a model means finding the parameters that minimize a cost function.
For a line and the MSE cost, calculus gives the answer directly: setting the
derivative of the MSE with respect to θ0 to zero shows the line must pass
through (x_mean, y_mean), and doing the same for θ1 gives
θ1 = Σ(x − x_mean)(y − y_mean) / Σ(x − x_mean)². This is exactly what
LinearRegression computes (chapter 4 generalizes it to many features with the
Normal equation).

```python
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

csv_path = Path("datasets/lifesat/lifesat.csv")
if not csv_path.is_file():
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/ageron/data/raw/main/lifesat/lifesat.csv"
    urllib.request.urlretrieve(url, csv_path)
lifesat = pd.read_csv(csv_path)

x = lifesat["GDP per capita (USD)"].values
y = lifesat["Life satisfaction"].values

x_mean, y_mean = x.mean(), y.mean()
theta1 = ((x - x_mean) * (y - y_mean)).sum() / ((x - x_mean) ** 2).sum()
theta0 = y_mean - theta1 * x_mean
print("theta0:", theta0)
print("theta1:", theta1)

def predict(x_new):
    return theta0 + theta1 * x_new

mse = np.mean((predict(x) - y) ** 2)
print("training MSE:", mse)
print("Puerto Rico:", predict(33_442.8))
```

Expected output: theta0 ≈ 3.74905, theta1 ≈ 6.7789e-05, training MSE ≈
0.1539, Puerto Rico ≈ 6.0161 (the same parameters as problem 1).

## 3. k-nearest neighbors regression from scratch
Source: ours
Solution: ours

Replace the linear model with instance-based learning. Using NumPy and the
lifesat data loaded by the Starter, write a function
knn_predict(X_train, y_train, x_new, k=3) that finds the k training countries
whose GDP per capita is closest to x_new and returns the mean of their life
satisfaction (and the indices of those neighbors). Print the three nearest
countries to Puerto Rico (GDP per capita 33,442.8) and your prediction, then
check it against Scikit-Learn's KNeighborsRegressor with n_neighbors=3.

### Starter
```python
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

csv_path = Path("datasets/lifesat/lifesat.csv")
if not csv_path.is_file():
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/ageron/data/raw/main/lifesat/lifesat.csv"
    urllib.request.urlretrieve(url, csv_path)
lifesat = pd.read_csv(csv_path)
```

### Hints
1. Build X as a 2D array with the single GDP feature and y as a 1D array of
   life satisfaction values.
2. Inside knn_predict, compute the Euclidean distance from x_new to every
   training row: subtract, square, sum over the feature axis, square root.
3. Use argsort on the distances and keep the first k indices: those are the
   nearest neighbors.
4. Return the mean of the targets at those indices, together with the
   indices.
5. Call the function for Puerto Rico's GDP, print the neighbor rows with the
   DataFrame's iloc, and print the prediction.
6. Create a KNeighborsRegressor with 3 neighbors, fit it on X and y, and
   print its prediction for the same input (as a 2D input). The two numbers
   should be equal.

### Solution
An instance-based learner has no parameters to fit: "training" just stores
the examples, and all the work happens at prediction time, when the model
compares the new instance to the stored ones with a similarity measure (here
Euclidean distance) and averages the targets of the most similar ones. A
model-based learner does the opposite: all the work goes into fitting a few
parameters, and predicting is one formula.

Puerto Rico's three nearest neighbors by GDP are Poland (6.1), Portugal (5.4)
and Estonia (5.7), whose mean is 5.73, a little lower than the linear model's
6.02.

```python
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

csv_path = Path("datasets/lifesat/lifesat.csv")
if not csv_path.is_file():
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/ageron/data/raw/main/lifesat/lifesat.csv"
    urllib.request.urlretrieve(url, csv_path)
lifesat = pd.read_csv(csv_path)

from sklearn.neighbors import KNeighborsRegressor

X = lifesat[["GDP per capita (USD)"]].values
y = lifesat["Life satisfaction"].values

def knn_predict(X_train, y_train, x_new, k=3):
    distances = np.sqrt(((X_train - x_new) ** 2).sum(axis=1))
    nearest = np.argsort(distances)[:k]
    return y_train[nearest].mean(), nearest

x_new = np.array([33_442.8])  # Puerto Rico's GDP per capita in 2020
prediction, nearest = knn_predict(X, y, x_new, k=3)
print(lifesat.iloc[nearest])
print("by hand:", prediction)

model = KNeighborsRegressor(n_neighbors=3)
model.fit(X, y)
print("sklearn:", model.predict([x_new])[0])
```

Expected output: the rows for Poland, Portugal and Estonia, then 5.7333 from
both the by-hand function and Scikit-Learn.

## 4. Overfitting, underfitting and holdout validation
Source: ours
Solution: ours

Show underfitting and overfitting with numbers. With NumPy's
default_rng(42), generate 60 points: x uniform between −3 and 3, and
y = 0.5x² + x + 2 plus Gaussian noise with standard deviation 1. Split them
by hand into 40 training points and 20 validation points (shuffle the indices
with the same generator). For polynomial degrees 1, 2, 5 and 15, fit a
polynomial to the training points and print its RMSE on the training set and
on the validation set. Finally print the degree with the lowest validation
RMSE.

### Hints
1. Create the generator with np.random.default_rng(42). Draw x with its
   uniform method, then compute y from the quadratic and add noise drawn with
   its normal method. Draw in that order (x first, then the noise) to
   reproduce the expected numbers.
2. Get a shuffled array of the indices 0 to 59 with the generator's
   permutation method. The first 40 are the training indices, the last 20 the
   validation indices. Index x and y with them.
3. Write a small rmse function: square the errors, average, square root.
4. Loop over the degrees. np.polyfit(x_train, y_train, degree) returns the
   least-squares polynomial coefficients; the degree is the hyperparameter
   that controls how complex the model is.
5. Evaluate the fitted polynomial with np.polyval on the training x and on
   the validation x, and compute both RMSEs.
6. Store each validation RMSE in a dictionary keyed by degree and print a
   line per degree.
7. Pick the dictionary key with the smallest value and print it: that is
   model selection by holdout validation.

### Solution
The training error can only go down as the model gets more complex, so it
cannot tell you which model is best: a degree-15 polynomial has enough freedom
to chase the noise. The validation set, which the model never saw during
training, exposes that. The line (degree 1) underfits: it is bad on both
sets. Degree 15 overfits: it has the best training error and a much worse
validation error. Degree 2, the true shape of the data, wins on the
validation set.

In a real project you would then retrain the chosen model on training plus
validation data and measure its generalization error once on a separate test
set, because the validation score of the winner is itself slightly
optimistic (you picked it for being the best).

```python
import numpy as np

rng = np.random.default_rng(42)
m = 60
x = rng.uniform(-3, 3, size=m)
y = 0.5 * x**2 + x + 2 + rng.normal(0, 1, size=m)  # quadratic + noise

# Holdout validation: shuffle the indices, keep 40 to train, 20 to validate
indices = rng.permutation(m)
train_idx, val_idx = indices[:40], indices[40:]
x_train, y_train = x[train_idx], y[train_idx]
x_val, y_val = x[val_idx], y[val_idx]

def rmse(y_pred, y_true):
    return np.sqrt(np.mean((y_pred - y_true) ** 2))

results = {}
for degree in (1, 2, 5, 15):
    coefs = np.polyfit(x_train, y_train, degree)
    train_rmse = rmse(np.polyval(coefs, x_train), y_train)
    val_rmse = rmse(np.polyval(coefs, x_val), y_val)
    results[degree] = val_rmse
    print(f"degree {degree:2d}: train RMSE {train_rmse:.3f}, "
          f"validation RMSE {val_rmse:.3f}")

best_degree = min(results, key=results.get)
print("best degree by validation RMSE:", best_degree)
```

Expected output:
degree 1: train RMSE 1.496, validation RMSE 1.392;
degree 2: train RMSE 0.813, validation RMSE 0.597;
degree 5: train RMSE 0.777, validation RMSE 0.613;
degree 15: train RMSE 0.653, validation RMSE 1.424;
best degree by validation RMSE: 2.
