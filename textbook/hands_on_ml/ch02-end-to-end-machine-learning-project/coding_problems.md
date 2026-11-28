# Chapter 2 — End-to-End Machine Learning Project

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problems 6 to 12 are the book's seven
end-of-chapter exercises; the solutions to book exercises 1 to 6 are the
author's (from the end of his chapter 2 notebook, condensed into standalone
scripts), and the solution to book exercise 7, which the author leaves
open-ended, is ours, on the Bike Sharing dataset the book suggests. Problems
2 and 4 were flashcards (additional cards 5 and 16) whose answers were
essentially code; their explanations are kept in the Solution text. Problems
1, 3 and 5 are ours, with our solutions: they implement by hand three things
the chapter uses through library calls. No book exercise was left out. All
problems use the chapter's California housing data except the last one.

## 1. A stable test split by hashing identifiers
Source: ours
Solution: ours

A random split changes every time the dataset is refreshed. Implement the
chapter's hash-based split instead. Write is_id_in_test_set(identifier,
test_ratio), which returns True when the CRC32 hash of the identifier (as a
64-bit integer) falls in the lowest test_ratio share of the 32-bit hash
range, and split_data_with_id_hash(data, test_ratio, id_column), which
returns (train_set, test_set). Use the row index of the housing data as the
identifier, split with a 20% test ratio, and print the two set sizes and the
test fraction. Then show the split is stable: split only the first 16,000
rows (an "older" version of the dataset) and print whether every old test row
is still in the test set of the full split, and how many old training rows
ended up in the new test set.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
```

### Hints
1. Import crc32 from zlib.
2. In is_id_in_test_set, convert the identifier to np.int64 (crc32 needs
   bytes, and a NumPy integer exposes its 8 bytes), hash it, and compare the
   result with test_ratio × 2³². CRC32 values are spread evenly over 0 to
   2³² − 1, so about test_ratio of all identifiers fall below that bound.
3. In split_data_with_id_hash, take the id column and apply a function to
   each id that calls is_id_in_test_set. The result is a boolean Series.
4. Return the rows where the mask is False (training set) and the rows where
   it is True (test set), using loc.
5. The housing data has no id column, so call reset_index() to turn the row
   index into a column named index, and split on it.
6. Print the lengths and the test set's share of all rows.
7. For the stability check, slice the first 16,000 rows with iloc and split
   them the same way.
8. Build a Python set of the ids in the full split's test set. Check that all
   the old test ids are in it, and count how many old training ids are in it
   (it should be zero).

### Solution
Whether an instance goes to the test set depends only on its own identifier,
not on a random draw or on which other rows exist. So when new rows arrive,
old rows never change sides: the test set keeps about 20% of the new
instances and never contains an instance that was previously in the training
set. Fixing the random seed cannot give you that, because a refreshed dataset
shuffles differently.

Using the row index as the identifier is only safe if new data is appended at
the end and no row is ever deleted. Otherwise build an identifier from stable
features (the chapter suggests combining a district's latitude and longitude).

```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()

from zlib import crc32

def is_id_in_test_set(identifier, test_ratio):
    return crc32(np.int64(identifier)) < test_ratio * 2**32

def split_data_with_id_hash(data, test_ratio, id_column):
    ids = data[id_column]
    in_test_set = ids.apply(lambda id_: is_id_in_test_set(id_, test_ratio))
    return data.loc[~in_test_set], data.loc[in_test_set]

housing_with_id = housing_full.reset_index()  # adds an "index" column
train_set, test_set = split_data_with_id_hash(housing_with_id, 0.2, "index")
print("train:", len(train_set), "test:", len(test_set))
print("test fraction:", round(len(test_set) / len(housing_with_id), 4))

# Stability check: split an older, smaller version of the dataset
old = housing_with_id.iloc[:16_000]
old_train, old_test = split_data_with_id_hash(old, 0.2, "index")
new_test_ids = set(test_set["index"])
print("old test rows still in test set:",
      all(id_ in new_test_ids for id_ in old_test["index"]))
print("old train rows that leaked into test set:",
      sum(id_ in new_test_ids for id_ in old_train["index"]))
```

Expected output: train: 16512 test: 4128, test fraction: 0.2, old test rows
still in test set: True, old train rows that leaked into test set: 0.

## 2. Stratified train/test split on income categories
Source: flashcard a5
Solution: ours

Median income is a very important predictor of housing prices, so the test
set should have the same income distribution as the whole dataset. Bin
median_income into five categories with edges 0, 1.5, 3.0, 4.5, 6 and
infinity (labels 1 to 5) in a new income_cat column. Make two 80/20 splits
with random_state=42: one stratified on income_cat and one purely random.
Print a table with, for each income category, its percentage in the full
dataset, in the stratified test set and in the random test set, and the
relative error of each test set compared with the full dataset. Finally drop
income_cat from the stratified sets.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
```

### Hints
1. Import train_test_split from sklearn.model_selection.
2. A continuous attribute cannot be stratified on directly. Use pd.cut on
   median_income with the bin edges 0, 1.5, 3.0, 4.5, 6 and np.inf and the
   labels 1 to 5, and store the result as the income_cat column.
3. Call train_test_split on the whole DataFrame with test_size 0.2,
   random_state 42 and the stratify argument set to the income_cat column.
   That is the stratified split.
4. Call it again without stratify for the purely random split.
5. Write a helper that returns each category's share of a DataFrame: the
   value counts of income_cat divided by the number of rows.
6. Build a DataFrame with three columns (overall, stratified test set, random
   test set) from that helper, and sort it by index.
7. Add two error columns: each test set's proportion divided by the overall
   proportion, minus 1.
8. Print the table multiplied by 100 and rounded to two decimals.
9. Loop over the stratified train and test sets and drop the income_cat
   column, which was only needed for the split.

### Solution
Stratified sampling divides the population into homogeneous subgroups
(strata) and draws the right number of instances from each, so the test set
keeps the full dataset's proportions for an attribute you know matters. It
helps most when the dataset is small relative to its number of attributes,
where a purely random split can be skewed.

A continuous attribute must first be binned into a modest number of
categories, so that each stratum has plenty of instances; then the category
column is passed as stratify. Drop the helper column afterwards so the model
never sees it. In the output, the stratified test set matches the overall
proportions almost exactly, while the random one is off by several percent in
some categories.

```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()

from sklearn.model_selection import train_test_split

housing_full["income_cat"] = pd.cut(housing_full["median_income"],
                                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                    labels=[1, 2, 3, 4, 5])

strat_train_set, strat_test_set = train_test_split(
    housing_full, test_size=0.2, stratify=housing_full["income_cat"],
    random_state=42)
train_set, test_set = train_test_split(housing_full, test_size=0.2,
                                       random_state=42)

def income_cat_proportions(data):
    return data["income_cat"].value_counts() / len(data)

compare_props = pd.DataFrame({
    "Overall %": income_cat_proportions(housing_full),
    "Stratified %": income_cat_proportions(strat_test_set),
    "Random %": income_cat_proportions(test_set),
}).sort_index()
compare_props["Strat. Error %"] = (compare_props["Stratified %"] /
                                   compare_props["Overall %"] - 1)
compare_props["Rand. Error %"] = (compare_props["Random %"] /
                                  compare_props["Overall %"] - 1)
print((compare_props * 100).round(2))

# The helper column has done its job
for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)
print("income_cat" in strat_train_set.columns)
```

Expected output: a five-row table. Overall % is 3.98, 31.88, 35.06, 17.63,
11.44; the stratified errors are all below 0.4% in absolute value (0.36,
−0.02, −0.01, 0.03, −0.08), while the random errors are 6.45, −3.59, −1.53,
4.42, 5.63. The last line printed is False.

## 3. k-fold cross-validation from scratch
Source: ours
Solution: ours

Write your own version of cross_val_score for RMSE. The Starter builds X and
y from the numerical housing columns (after a shuffled 80/20 split) and a
decision tree pipeline. Fill in my_cross_val_rmse(model, X, y, k): split the
row indices into k consecutive folds, and for each fold train a fresh copy of
the model on the other k − 1 folds and compute its RMSE on the held-out fold.
Print the tree's RMSE on the full training set, your 10 fold RMSEs with their
mean and standard deviation, and whether they match Scikit-Learn's
cross_val_score with KFold(n_splits=10) and the
neg_root_mean_squared_error scorer.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor

train_set, _ = train_test_split(housing_full, test_size=0.2, random_state=42)
X = train_set.drop(["median_house_value", "ocean_proximity"], axis=1).values
y = train_set["median_house_value"].values
tree_reg = make_pipeline(SimpleImputer(strategy="median"),
                         DecisionTreeRegressor(random_state=42))

def my_cross_val_rmse(model, X, y, k):
    ...  # return a NumPy array of k validation RMSEs
```

### Hints
1. Inside the function, make the array of row indices 0 to n − 1 and cut it
   into k nearly equal consecutive pieces with np.array_split. Each piece is
   one validation fold.
2. Loop over the fold number i. The validation indices are piece i; the
   training indices are all the other pieces concatenated.
3. Clone the model with sklearn.base.clone so every fold starts from an
   unfitted copy with the same hyperparameters, and fit the clone on the
   training rows.
4. Predict the validation rows, subtract the true targets, and compute the
   RMSE: square root of the mean squared error. Append it to a list.
5. Return the list as a NumPy array.
6. Outside the function, fit the pipeline on all of X and y and print its
   RMSE on that same data.
7. Call your function with k=10, and print the scores, their mean and their
   standard deviation.
8. Call cross_val_score with cv=KFold(n_splits=10) and
   scoring="neg_root_mean_squared_error". Scikit-Learn scorers are utilities
   (greater is better), so flip the sign.
9. Compare the two arrays with np.allclose and print the result.

### Solution
The tree's training RMSE is exactly 0, which almost certainly means it
badly overfits. Cross-validation shows the real picture without touching the
test set: each of the k models is evaluated on data it never saw, giving k
scores, hence both a mean (about 68,000 here) and a standard deviation that
tells you how precise that estimate is. The price is training k models.

KFold without shuffling uses the same consecutive folds as np.array_split
(the first n mod k folds get one extra row), and the tree has a fixed
random_state, so the by-hand scores match Scikit-Learn's exactly. Consecutive
folds are only fair because train_test_split already shuffled the rows; the
raw housing file is ordered geographically.

```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor

train_set, _ = train_test_split(housing_full, test_size=0.2, random_state=42)
X = train_set.drop(["median_house_value", "ocean_proximity"], axis=1).values
y = train_set["median_house_value"].values
tree_reg = make_pipeline(SimpleImputer(strategy="median"),
                         DecisionTreeRegressor(random_state=42))

def my_cross_val_rmse(model, X, y, k):
    folds = np.array_split(np.arange(len(X)), k)
    rmses = []
    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        fold_model = clone(model)
        fold_model.fit(X[train_idx], y[train_idx])
        errors = fold_model.predict(X[val_idx]) - y[val_idx]
        rmses.append(np.sqrt(np.mean(errors ** 2)))
    return np.array(rmses)

tree_reg.fit(X, y)
train_rmse = np.sqrt(np.mean((tree_reg.predict(X) - y) ** 2))
print("training RMSE:", train_rmse)

my_rmses = my_cross_val_rmse(tree_reg, X, y, k=10)
print("my fold RMSEs:", my_rmses.round(0))
print(f"mean {my_rmses.mean():.0f}, std {my_rmses.std():.0f}")

sk_rmses = -cross_val_score(tree_reg, X, y, cv=KFold(n_splits=10),
                            scoring="neg_root_mean_squared_error")
print("matches Scikit-Learn:", np.allclose(my_rmses, sk_rmses))
```

Expected output: training RMSE: 0.0; fold RMSEs between about 66,000 and
71,000; mean 68036, std 1373; matches Scikit-Learn: True.

## 4. Grid-search a pipeline's preprocessing and model together
Source: flashcard a16
Solution: ours

The Starter rebuilds the chapter's stratified training set (housing,
housing_labels) and its preprocessing ColumnTransformer, whose "geo"
transformer is a ClusterSimilarity with an n_clusters hyperparameter. Build a
pipeline with a "preprocessing" step followed by a "random_forest" step
(RandomForestRegressor with n_estimators=30 and random_state=42, to keep it
fast). Grid-search it with 3-fold cross-validation and RMSE scoring over two
grids explored one after the other: n_clusters in [5, 8, 10] with
max_features in [4, 6, 8], then n_clusters in [10, 15] with max_features in
[6, 8, 10]. Fit on the first 5,000 training rows only. Print the best
parameters, the best cross-validated RMSE, the five best rows of the results
(n_clusters, max_features, mean RMSE), and the best pipeline's predictions
for training rows 5000 to 5002.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
housing_full["income_cat"] = pd.cut(housing_full["median_income"],
                                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                    labels=[1, 2, 3, 4, 5])
strat_train_set, strat_test_set = train_test_split(
    housing_full, test_size=0.2, stratify=housing_full["income_cat"],
    random_state=42)
for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)
housing = strat_train_set.drop("median_house_value", axis=1)
housing_labels = strat_train_set["median_house_value"].copy()

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
        StandardScaler())

log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler())
cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))
default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler())
preprocessing = ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                               "households", "median_income"]),
        ("geo", ClusterSimilarity(n_clusters=10, gamma=1., random_state=42),
         ["latitude", "longitude"]),
        ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
    ],
    remainder=default_num_pipeline)  # one column remaining: housing_median_age
```

### Hints
1. Import RandomForestRegressor and GridSearchCV.
2. Create a Pipeline from two named steps: ("preprocessing", preprocessing)
   and ("random_forest", the forest).
3. Write param_grid as a list of two dictionaries; GridSearchCV explores each
   dictionary's combinations in turn.
4. Name a nested hyperparameter by joining the names on the way down with
   double underscores: the pipeline step preprocessing, then its transformer
   geo, then n_clusters. The forest's max_features is reached through the
   random_forest step the same way.
5. Create the GridSearchCV with the pipeline, the grid, cv=3 and
   scoring="neg_root_mean_squared_error", and fit it on the first 5,000 rows
   of housing and housing_labels (use iloc).
6. Print best_params_ and minus best_score_ (the score is a negative RMSE).
7. Wrap cv_results_ in a DataFrame and sort it by mean_test_score,
   descending. Keep the two param_... columns and mean_test_score, rename
   them, and flip the sign of the score before printing the head.
8. best_estimator_ is the best pipeline, already retrained on all the data
   given to fit (refit=True by default). Call its predict on three raw rows:
   the pipeline preprocesses them itself.

### Solution
Pass GridSearchCV the whole pipeline and a param_grid (a dict, or a list of
dicts explored one after the other). Nested hyperparameters are named by
joining names with double underscores, so preprocessing__geo__n_clusters is
the n_clusters of the transformer named geo inside the step named
preprocessing. Here that is (3×3 + 2×3) = 15 combinations × 3 folds = 45
training runs, plus one final refit. Tuning preprocessing together with the
model matters because their hyperparameters interact, and because the
preprocessing is then refit inside every fold, so nothing leaks from the
validation folds.

To read the results: best_params_ is the winning combination,
best_estimator_ the best pipeline retrained on the full data given to fit
(refit=True by default), and cv_results_ every score (wrap it in a
DataFrame). If the best value sits at the edge of the grid, search beyond it:
here n_clusters=15 is the largest value tried, so larger values deserve a
look.

```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
housing_full["income_cat"] = pd.cut(housing_full["median_income"],
                                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                    labels=[1, 2, 3, 4, 5])
strat_train_set, strat_test_set = train_test_split(
    housing_full, test_size=0.2, stratify=housing_full["income_cat"],
    random_state=42)
for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)
housing = strat_train_set.drop("median_house_value", axis=1)
housing_labels = strat_train_set["median_house_value"].copy()

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
        StandardScaler())

log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler())
cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))
default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler())
preprocessing = ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                               "households", "median_income"]),
        ("geo", ClusterSimilarity(n_clusters=10, gamma=1., random_state=42),
         ["latitude", "longitude"]),
        ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
    ],
    remainder=default_num_pipeline)  # one column remaining: housing_median_age

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

full_pipeline = Pipeline([
    ("preprocessing", preprocessing),
    ("random_forest", RandomForestRegressor(n_estimators=30, random_state=42)),
])
param_grid = [
    {"preprocessing__geo__n_clusters": [5, 8, 10],
     "random_forest__max_features": [4, 6, 8]},
    {"preprocessing__geo__n_clusters": [10, 15],
     "random_forest__max_features": [6, 8, 10]},
]
grid_search = GridSearchCV(full_pipeline, param_grid, cv=3,
                           scoring="neg_root_mean_squared_error")
grid_search.fit(housing.iloc[:5000], housing_labels.iloc[:5000])

print("best params:", grid_search.best_params_)
print("best CV RMSE:", round(-grid_search.best_score_))

cv_res = pd.DataFrame(grid_search.cv_results_)
cv_res = cv_res.sort_values(by="mean_test_score", ascending=False)
cv_res = cv_res[["param_preprocessing__geo__n_clusters",
                 "param_random_forest__max_features", "mean_test_score"]]
cv_res.columns = ["n_clusters", "max_features", "mean_rmse"]
cv_res["mean_rmse"] = -cv_res["mean_rmse"].round().astype(np.int64)
print(cv_res.head())

best_pipeline = grid_search.best_estimator_  # refit on all 5,000 rows
print(best_pipeline.predict(housing.iloc[5000:5003]).round(-2))
```

Expected output: best params n_clusters 15 and max_features 6, best CV RMSE
48731; the top five rows have mean RMSEs 48731, 49194, 49435, 49910, 49910;
predictions [275600. 244600. 214700.]. Takes about 15 seconds.

## 5. Bootstrap a 95% confidence interval for the test RMSE
Source: ours
Solution: ours

A single test RMSE says nothing about how precise it is. The Starter trains a
quick model and gives you its test predictions (final_predictions) and the
true values (y_test). Compute the test RMSE, then a 95% confidence interval
for it with the percentile bootstrap, written by hand in NumPy: with
default_rng(42), draw 2,000 resamples of the squared errors (same size, with
replacement), compute the RMSE of each, and take the 2.5th and 97.5th
percentiles. Print your interval, then the one from scipy.stats.bootstrap
with confidence_level=0.95 and random_state=42.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()

from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

train_set, test_set = train_test_split(housing_full, test_size=0.2,
                                       random_state=42)
drop_cols = ["median_house_value", "ocean_proximity"]
final_model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestRegressor(n_estimators=30, random_state=42))
final_model.fit(train_set.drop(drop_cols, axis=1),
                train_set["median_house_value"])
y_test = test_set["median_house_value"].values
final_predictions = final_model.predict(test_set.drop(drop_cols, axis=1))
```

### Hints
1. Define a function rmse(squared_errors) that returns the square root of
   their mean. Working from squared errors makes each bootstrap sample a
   simple resampling of one array.
2. Compute the squared errors between predictions and targets, and print the
   RMSE of the whole test set.
3. Create the random generator with seed 42, and an empty array for 2,000
   bootstrap RMSEs.
4. In a loop of 2,000 iterations, draw n random integer positions between 0
   and n − 1 (n is the test set size); repeats are allowed, which is what
   sampling with replacement means. Index the squared errors with them and
   store the RMSE of that sample.
5. The 95% interval runs from the 2.5th to the 97.5th percentile of the 2,000
   values (np.percentile).
6. For SciPy, call stats.bootstrap with the data wrapped in a list (it
   expects a sequence of samples), the rmse function as the statistic, the
   confidence level and the random state.
7. Read the bounds from the result's confidence_interval attribute and print
   them.

### Solution
The bootstrap treats the test set as a stand-in for the population: resample
it with replacement many times, recompute the statistic each time, and the
spread of those values estimates how much the RMSE would vary across test
sets. The middle 95% of them is the confidence interval. It matters when the
point estimate alone is not convincing, say when the new model is only
slightly better than the one in production.

SciPy's default method is BCa (bias-corrected and accelerated), a refinement
of the plain percentile method, so its interval is shifted slightly but
agrees closely. Evaluate on the test set once, at the very end, and resist
tweaking hyperparameters afterwards to make this number look better.

```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()

from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

train_set, test_set = train_test_split(housing_full, test_size=0.2,
                                       random_state=42)
drop_cols = ["median_house_value", "ocean_proximity"]
final_model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestRegressor(n_estimators=30, random_state=42))
final_model.fit(train_set.drop(drop_cols, axis=1),
                train_set["median_house_value"])
y_test = test_set["median_house_value"].values
final_predictions = final_model.predict(test_set.drop(drop_cols, axis=1))

def rmse(squared_errors):
    return np.sqrt(np.mean(squared_errors))

squared_errors = (final_predictions - y_test) ** 2
print("test RMSE:", round(rmse(squared_errors)))

# By hand: percentile bootstrap
rng = np.random.default_rng(42)
n = len(squared_errors)
boot_rmses = np.empty(2000)
for i in range(2000):
    sample = squared_errors[rng.integers(0, n, size=n)]
    boot_rmses[i] = rmse(sample)
lower, upper = np.percentile(boot_rmses, [2.5, 97.5])
print(f"by hand: [{lower:.0f}, {upper:.0f}]")

# With SciPy (uses the slightly more refined BCa method by default)
boot_result = stats.bootstrap([squared_errors], rmse,
                              confidence_level=0.95, random_state=42)
rmse_lower, rmse_upper = boot_result.confidence_interval
print(f"scipy:   [{rmse_lower:.0f}, {rmse_upper:.0f}]")
```

Expected output: test RMSE: 51469; by hand: [49016, 53826]; scipy: [49272,
54075].

## 6. StandardScalerClone with inverse_transform and feature names
Source: book exercise 6
Solution: author

Try to implement the StandardScalerClone class again from scratch, then add
support for the inverse_transform() method: executing
scaler.inverse_transform(scaler.fit_transform(X)) should return an array very
close to X. Then add support for feature names: set feature_names_in_ in the
fit() method if the input is a DataFrame. This attribute should be a NumPy
array of column names. Lastly, implement the get_feature_names_out() method:
it should have one optional input_features=None argument. If passed, the
method should check that its length matches n_features_in_, and it should
match feature_names_in_ if it is defined; then input_features should be
returned. If input_features is None, then the method should either return
feature_names_in_ if it is defined or np.array(["x0", "x1", ...]) with length
n_features_in_ otherwise.

The class takes one hyperparameter, with_mean=True (subtract the mean or
not). Test it: run Scikit-Learn's check_estimator on an instance, check the
scaling on a random 1000×3 array (seed 42) with and without with_mean, check
the round trip through inverse_transform, and check the feature names with
and without a DataFrame input. Print "All checks passed" at the end.

### Starter
```python
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.estimator_checks import check_estimator
from sklearn.utils.validation import check_is_fitted, validate_data
```

### Hints
1. Declare the class with TransformerMixin first and BaseEstimator second as
   base classes. The mixin provides fit_transform; BaseEstimator provides
   get_params and set_params.
2. The constructor takes with_mean=True and only stores it under the same
   name. No variable-length positional or keyword arguments, and no
   validation there.
3. In fit(X, y=None), pass X through validate_data(self, X, ensure_2d=True).
   It checks that X is a finite 2D float array, and it also records
   n_features_in_ and, when X is a DataFrame, feature_names_in_ (a NumPy
   array of column names), so you get that part of the exercise for free.
4. Still in fit, set n_features_in_ from the number of columns, store the
   column means in mean_ if with_mean is on, and the column standard
   deviations in scale_.
5. Replace any zero in scale_ with 1 so constant columns do not cause a
   division by zero, and return self.
6. In transform, first call check_is_fitted(self), then validate X again with
   reset=False, which checks that the number of features (and the names)
   match what fit saw instead of overwriting them.
7. Subtract mean_ if with_mean is on, then divide by scale_ and return.
8. inverse_transform undoes that in reverse order after the same two checks:
   multiply by scale_, then add mean_.
9. In get_feature_names_out, when input_features is None, return
   feature_names_in_ if the attribute exists (getattr with a default), and
   otherwise the generated names x0, x1, ... up to n_features_in_.
10. When input_features is given, raise a ValueError if its length differs
    from n_features_in_, or if feature_names_in_ exists and differs from it;
    otherwise return input_features.
11. Test: call check_estimator on a new instance; it raises if any
    Scikit-Learn API rule is broken.
12. Create a 1000×3 random array with default_rng(seed=42). Assert that
    fit_transform equals (X − mean) / std computed with NumPy, and that with
    with_mean=False it equals X / std.
13. Assert that inverse_transform of fit_transform gives X back (allclose).
14. Assert that get_feature_names_out() gives x0, x1, x2, and that passing
    three names returns those names.
15. Fit a two-column DataFrame with columns a and b and assert that both
    feature_names_in_ and get_feature_names_out() are a, b.

### Solution
This is the author's solution. The learned state (mean_, scale_,
n_features_in_) is set in fit and ends with an underscore; transform and
inverse_transform only read it. validate_data (Scikit-Learn 1.6+) does the
input checking and is also what sets feature_names_in_ when the input is a
DataFrame, which is why fit never assigns it explicitly. With reset=False it
checks new data against what fit saw.

check_estimator runs Scikit-Learn's whole battery of API checks against the
class. It prints a SkipTestWarning about array API input, which is harmless.
Note that inverse_transform as written assumes with_mean=True (mean_ is only
set in that case).

```python
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.estimator_checks import check_estimator
from sklearn.utils.validation import check_is_fitted, validate_data

class StandardScalerClone(TransformerMixin, BaseEstimator):
    def __init__(self, with_mean=True):  # no *args or **kwargs!
        self.with_mean = with_mean

    def fit(self, X, y=None):
        X = validate_data(self, X, ensure_2d=True)
        self.n_features_in_ = X.shape[1]
        if self.with_mean:
            self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0, ddof=0)
        self.scale_[self.scale_ == 0] = 1  # Avoid division by zero
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, ensure_2d=True, reset=False)
        if self.with_mean:
            X = X - self.mean_
        return X / self.scale_

    def inverse_transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, ensure_2d=True, reset=False)
        return X * self.scale_ + self.mean_

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return getattr(self, "feature_names_in_",
                           [f"x{i}" for i in range(self.n_features_in_)])
        else:
            if len(input_features) != self.n_features_in_:
                raise ValueError("Invalid number of features")
            if hasattr(self, "feature_names_in_") and not np.all(
                self.feature_names_in_ == input_features
            ):
                raise ValueError("input_features ≠ feature_names_in_")
            return input_features

# Does it respect the Scikit-Learn API?
check_estimator(StandardScalerClone())

rng = np.random.default_rng(seed=42)
X = rng.random((1000, 3))

scaler = StandardScalerClone()
X_scaled = scaler.fit_transform(X)
assert np.allclose(X_scaled, (X - X.mean(axis=0)) / X.std(axis=0))

scaler = StandardScalerClone(with_mean=False)
X_scaled_uncentered = scaler.fit_transform(X)
assert np.allclose(X_scaled_uncentered, X / X.std(axis=0))

scaler = StandardScalerClone()
X_back = scaler.inverse_transform(scaler.fit_transform(X))
assert np.allclose(X, X_back)

assert np.all(scaler.get_feature_names_out() == ["x0", "x1", "x2"])
assert np.all(scaler.get_feature_names_out(["a", "b", "c"]) == ["a", "b", "c"])

df = pd.DataFrame({"a": rng.random(100), "b": rng.random(100)})
scaler = StandardScalerClone()
X_scaled = scaler.fit_transform(df)
assert np.all(scaler.feature_names_in_ == ["a", "b"])
assert np.all(scaler.get_feature_names_out() == ["a", "b"])

print("All checks passed")
```

Expected output: All checks passed (after a harmless SkipTestWarning).

## 7. Try a support vector machine regressor
Source: book exercise 1
Solution: author

Try a support vector machine regressor (sklearn.svm.SVR) with various
hyperparameters, such as kernel="linear" (with various values for the C
hyperparameter) or kernel="rbf" (with various values for the C and gamma
hyperparameters). Note that support vector machines don't scale well to large
datasets, so you should probably train your model on just the first 5,000
instances of the training set and use only 3-fold cross-validation, or else
it will take hours. Don't worry about what the hyperparameters mean for now.
How does the best SVR predictor perform?

Concretely: the Starter rebuilds the chapter's training set (housing,
housing_labels) and preprocessing. Put the preprocessing and an SVR in a
pipeline and grid-search it with RMSE scoring: for the linear kernel, C in
[10, 30, 100, 300, 1000, 3000, 10000, 30000]; for the RBF kernel, C in [1,
3, 10, 30, 100, 300, 1000] and gamma in [0.01, 0.03, 0.1, 0.3, 1, 3]. Print
the best cross-validated RMSE and the best hyperparameters. It takes about a
minute and a half.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
housing_full["income_cat"] = pd.cut(housing_full["median_income"],
                                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                    labels=[1, 2, 3, 4, 5])
strat_train_set, strat_test_set = train_test_split(
    housing_full, test_size=0.2, stratify=housing_full["income_cat"],
    random_state=42)
for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)
housing = strat_train_set.drop("median_house_value", axis=1)
housing_labels = strat_train_set["median_house_value"].copy()

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
        StandardScaler())

log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler())
cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))
default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler())
preprocessing = ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                               "households", "median_income"]),
        ("geo", ClusterSimilarity(n_clusters=10, gamma=1., random_state=42),
         ["latitude", "longitude"]),
        ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
    ],
    remainder=default_num_pipeline)  # one column remaining: housing_median_age
```

### Hints
1. Import GridSearchCV and SVR.
2. Write param_grid as a list of two dictionaries, one per kernel, because
   gamma only applies to the RBF kernel. The keys are the SVR's
   hyperparameters prefixed with the pipeline step name and a double
   underscore (svr__kernel, svr__C, svr__gamma). The kernel entry is a
   one-element list.
3. Build a Pipeline with the steps ("preprocessing", preprocessing) and
   ("svr", SVR()).
4. Create a GridSearchCV over that pipeline with cv=3 and
   scoring="neg_root_mean_squared_error".
5. Fit it on the first 5,000 rows of housing and housing_labels (iloc).
6. Print minus best_score_: that is the best mean RMSE over the 3 folds.
7. Print best_params_, and check whether the best C sits at the edge of the
   values you tried.

### Solution
This is the author's solution. The grid has 8 linear combinations and 7 × 6 =
42 RBF combinations, each trained 3 times. The best SVR (linear kernel) gets
an RMSE of about 70,000, much worse than the chapter's RandomForestRegressor
(about 47,000 in cross-validation), though to be fair it was trained on much
less data.

The linear kernel beats the RBF kernel on this grid, with C = 10,000, near
the top of the values tested. When the best value is at or near the edge of
the grid, launch the search again with higher values (dropping the smallest
ones), because higher values may well be better. The RBF kernel's C
values stop at 1,000, which turns out to be far too low; the randomized
search in the next problem finds that out.

```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
housing_full["income_cat"] = pd.cut(housing_full["median_income"],
                                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                    labels=[1, 2, 3, 4, 5])
strat_train_set, strat_test_set = train_test_split(
    housing_full, test_size=0.2, stratify=housing_full["income_cat"],
    random_state=42)
for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)
housing = strat_train_set.drop("median_house_value", axis=1)
housing_labels = strat_train_set["median_house_value"].copy()

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
        StandardScaler())

log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler())
cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))
default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler())
preprocessing = ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                               "households", "median_income"]),
        ("geo", ClusterSimilarity(n_clusters=10, gamma=1., random_state=42),
         ["latitude", "longitude"]),
        ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
    ],
    remainder=default_num_pipeline)  # one column remaining: housing_median_age

from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR

param_grid = [
        {'svr__kernel': ['linear'], 'svr__C': [10., 30., 100., 300., 1000.,
                                               3000., 10000., 30000.0]},
        {'svr__kernel': ['rbf'], 'svr__C': [1.0, 3.0, 10., 30., 100., 300.,
                                            1000.0],
         'svr__gamma': [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
    ]

svr_pipeline = Pipeline([("preprocessing", preprocessing), ("svr", SVR())])
grid_search = GridSearchCV(svr_pipeline, param_grid, cv=3,
                           scoring='neg_root_mean_squared_error')
grid_search.fit(housing.iloc[:5000], housing_labels.iloc[:5000])
svr_grid_search_rmse = -grid_search.best_score_
print("Best CV RMSE:", svr_grid_search_rmse)
print("Best params:", grid_search.best_params_)
```

Expected output: best CV RMSE ≈ 70060 with {'svr__C': 10000.0,
'svr__kernel': 'linear'}.

## 8. Replace GridSearchCV with RandomizedSearchCV
Source: book exercise 2
Solution: author

Try replacing the GridSearchCV with a RandomizedSearchCV.

Concretely: search the same preprocessing + SVR pipeline as in book exercise
1 (the Starter rebuilds the data and preprocessing), on the first 5,000
training rows with 3-fold cross-validation and RMSE scoring, but sample 50
random combinations: kernel from ["linear", "rbf"], C from a log-uniform
distribution between 20 and 200,000, and gamma from an exponential
distribution with scale 1. Use random_state=42. Print the best
cross-validated RMSE and the best hyperparameters. Also print the share of
100,000 samples of expon(scale=1) that fall between 0.105 and 2.29. It takes
about a minute and a half.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
housing_full["income_cat"] = pd.cut(housing_full["median_income"],
                                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                    labels=[1, 2, 3, 4, 5])
strat_train_set, strat_test_set = train_test_split(
    housing_full, test_size=0.2, stratify=housing_full["income_cat"],
    random_state=42)
for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)
housing = strat_train_set.drop("median_house_value", axis=1)
housing_labels = strat_train_set["median_house_value"].copy()

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
        StandardScaler())

log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler())
cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))
default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler())
preprocessing = ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                               "households", "median_income"]),
        ("geo", ClusterSimilarity(n_clusters=10, gamma=1., random_state=42),
         ["latitude", "longitude"]),
        ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
    ],
    remainder=default_num_pipeline)  # one column remaining: housing_median_age
```

### Hints
1. Import expon and loguniform from scipy.stats, RandomizedSearchCV from
   sklearn.model_selection, and SVR.
2. Build the same Pipeline as before: preprocessing, then an SVR step named
   svr.
3. Write one dictionary of distributions. For the kernel give a list (the
   search picks uniformly from lists). For C give loguniform(20, 200_000):
   you have no idea of the right scale, and log-uniform explores each order
   of magnitude equally. For gamma give expon(scale=1.0), which concentrates
   samples around a scale you roughly believe in.
4. gamma is simply ignored when the sampled kernel is linear, so a single
   dictionary is fine.
5. Create the RandomizedSearchCV with the pipeline, param_distributions,
   n_iter=50, cv=3, the negative RMSE scoring and random_state=42.
6. Fit on the first 5,000 rows, then print minus best_score_ and
   best_params_.
7. To see what expon(scale=1) explores, draw 100,000 samples with its rvs
   method and print the fraction between 0.105 and 2.29.

### Solution
This is the author's solution. With 50 iterations (the same number of
candidates as the grid search's 50 combinations) the randomized search finds
a much better model: an RBF kernel with a very large C, at an RMSE of about
56,000 instead of 70,000. Randomized search tends to find better
hyperparameters than grid search in the same amount of time, because every
iteration tries a new value of every hyperparameter instead of revisiting a
few fixed ones. It is still far from the random forest's performance.

The expon(scale=1) distribution for gamma means the search mostly tried
values of roughly that scale: about 80% of the samples are between 0.1 and
2.3. The loguniform distribution for C explores the range from 20 to 200 just
as much as 2,000 to 20,000 or 20,000 to 200,000, which is what you want when
you do not know the right scale in advance.

```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
housing_full["income_cat"] = pd.cut(housing_full["median_income"],
                                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                    labels=[1, 2, 3, 4, 5])
strat_train_set, strat_test_set = train_test_split(
    housing_full, test_size=0.2, stratify=housing_full["income_cat"],
    random_state=42)
for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)
housing = strat_train_set.drop("median_house_value", axis=1)
housing_labels = strat_train_set["median_house_value"].copy()

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
        StandardScaler())

log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler())
cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))
default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler())
preprocessing = ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                               "households", "median_income"]),
        ("geo", ClusterSimilarity(n_clusters=10, gamma=1., random_state=42),
         ["latitude", "longitude"]),
        ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
    ],
    remainder=default_num_pipeline)  # one column remaining: housing_median_age

from scipy.stats import expon, loguniform
from sklearn.model_selection import RandomizedSearchCV
from sklearn.svm import SVR

svr_pipeline = Pipeline([("preprocessing", preprocessing), ("svr", SVR())])

# Note: gamma is ignored when kernel is "linear"
param_distribs = {
        'svr__kernel': ['linear', 'rbf'],
        'svr__C': loguniform(20, 200_000),
        'svr__gamma': expon(scale=1.0),
    }

rnd_search = RandomizedSearchCV(svr_pipeline,
                                param_distributions=param_distribs,
                                n_iter=50, cv=3,
                                scoring='neg_root_mean_squared_error',
                                random_state=42)
rnd_search.fit(housing.iloc[:5000], housing_labels.iloc[:5000])

svr_rnd_search_rmse = -rnd_search.best_score_
print("Best CV RMSE:", svr_rnd_search_rmse)
print("Best params:", rnd_search.best_params_)

# About 80% of the gamma samples drawn from expon(scale=1) fall in 0.1-2.3
s = expon(scale=1).rvs(100_000, random_state=42)
print("Share of gamma samples in [0.105, 2.29]:",
      ((s > 0.105) & (s < 2.29)).sum() / 100_000)
```

Expected output: Best CV RMSE ≈ 56152 with svr__C ≈ 157055, svr__gamma ≈
0.265, svr__kernel 'rbf'; share of gamma samples ≈ 0.80066.

## 9. Add a SelectFromModel transformer to the pipeline
Source: book exercise 3
Solution: author

Try adding a SelectFromModel transformer in the preparation pipeline to
select only the most important attributes.

Concretely: build a pipeline with the chapter's preprocessing, then a
SelectFromModel based on a RandomForestRegressor(random_state=42) that keeps
the features whose importance is at least 0.005, then an SVR with the best
hyperparameters found in book exercise 2 (the Starter provides them as
best_svr_params, so this problem runs on its own). Evaluate it with 3-fold
cross-validation (RMSE) on the first 5,000 training rows and print summary
statistics of the three scores. Then fit the pipeline on those rows and print
how many features the selector kept.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
housing_full["income_cat"] = pd.cut(housing_full["median_income"],
                                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                    labels=[1, 2, 3, 4, 5])
strat_train_set, strat_test_set = train_test_split(
    housing_full, test_size=0.2, stratify=housing_full["income_cat"],
    random_state=42)
for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)
housing = strat_train_set.drop("median_house_value", axis=1)
housing_labels = strat_train_set["median_house_value"].copy()

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
        StandardScaler())

log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler())
cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))
default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler())
preprocessing = ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                               "households", "median_income"]),
        ("geo", ClusterSimilarity(n_clusters=10, gamma=1., random_state=42),
         ["latitude", "longitude"]),
        ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
    ],
    remainder=default_num_pipeline)  # one column remaining: housing_median_age

from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVR

# Best SVR hyperparameters found by the randomized search of book exercise 2
best_svr_params = dict(C=157055.10989448498, gamma=0.26497040005002437,
                       kernel="rbf")
```

### Hints
1. SelectFromModel wraps an estimator that exposes feature importances (or
   coefficients). In fit it trains that estimator; in transform it keeps only
   the columns whose importance reaches the threshold.
2. Build a Pipeline with three steps: the preprocessing, a selector step
   holding SelectFromModel(RandomForestRegressor(random_state=42),
   threshold=0.005), and an svr step holding an SVR built by unpacking
   best_svr_params as keyword arguments.
3. Call cross_val_score on the pipeline with the first 5,000 rows of housing
   and housing_labels, the negative RMSE scoring and cv=3. Flip the sign.
4. Wrap the scores in a pandas Series and print its describe().
5. Fit the pipeline on the same rows, then index it by step name to get the
   fitted selector and call its get_support() method, which returns a boolean
   mask over the preprocessed features.
6. Print how many entries of the mask are True, out of its length.

### Solution
This is the author's solution, plus two lines of ours that report how many
features were kept. Because the selector is a pipeline step, the random
forest that ranks the features is retrained inside every cross-validation
fold, on that fold's training part only, so the selection never sees the
validation data.

Feature selection does not help here: the mean RMSE is about 56,600, a touch
worse than the 56,150 without it. It only drops 3 of the 23 preprocessed
features (there are 23 rather than the chapter's 24 because none of the first
5,000 rows is in the ISLAND category). Maybe the threshold is not optimal;
it could be tuned with a randomized or grid search like any other
hyperparameter (selector__threshold).

```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
housing_full["income_cat"] = pd.cut(housing_full["median_income"],
                                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                    labels=[1, 2, 3, 4, 5])
strat_train_set, strat_test_set = train_test_split(
    housing_full, test_size=0.2, stratify=housing_full["income_cat"],
    random_state=42)
for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)
housing = strat_train_set.drop("median_house_value", axis=1)
housing_labels = strat_train_set["median_house_value"].copy()

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
        StandardScaler())

log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler())
cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))
default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler())
preprocessing = ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                               "households", "median_income"]),
        ("geo", ClusterSimilarity(n_clusters=10, gamma=1., random_state=42),
         ["latitude", "longitude"]),
        ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
    ],
    remainder=default_num_pipeline)  # one column remaining: housing_median_age

from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVR

# Best SVR hyperparameters found by the randomized search of book exercise 2
best_svr_params = dict(C=157055.10989448498, gamma=0.26497040005002437,
                       kernel="rbf")

selector_pipeline = Pipeline([
    ('preprocessing', preprocessing),
    ('selector', SelectFromModel(RandomForestRegressor(random_state=42),
                                 threshold=0.005)),  # min feature importance
    ('svr', SVR(**best_svr_params)),
])

selector_rmses = -cross_val_score(selector_pipeline,
                                  housing.iloc[:5000],
                                  housing_labels.iloc[:5000],
                                  scoring="neg_root_mean_squared_error",
                                  cv=3)
print(pd.Series(selector_rmses).describe())

# How many features survive the selection?
selector_pipeline.fit(housing.iloc[:5000], housing_labels.iloc[:5000])
support = selector_pipeline["selector"].get_support()
print("features kept:", support.sum(), "of", len(support))
```

Expected output: the three RMSEs have mean ≈ 56623, min ≈ 54243 and max ≈
58771; features kept: 20 of 23.

## 10. A custom transformer that adds a k-nearest neighbors feature
Source: book exercise 4
Solution: author

Try creating a custom transformer that trains a k-nearest neighbors regressor
(sklearn.neighbors.KNeighborsRegressor) in its fit() method, and outputs the
model's predictions in its transform() method. The KNN regressor should use
only the latitude and longitude as input and predict the median income. Next,
add this new transformer to the preprocessing pipeline. This will add a
feature representing the smoothed median income over the nearby districts.

Concretely: write the transformer, apply it on its own to the latitude,
longitude and median_income columns of the training set (3 neighbors,
distance weights) and print the first rows of its output and its output
feature names. Then replace the "geo" transformer of the chapter's
preprocessing with it, put the new preprocessing in a pipeline with an SVR
using the best hyperparameters from book exercise 2 (best_svr_params in the
Starter), and print summary statistics of its 3-fold cross-validated RMSEs on
the first 5,000 training rows.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
housing_full["income_cat"] = pd.cut(housing_full["median_income"],
                                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                    labels=[1, 2, 3, 4, 5])
strat_train_set, strat_test_set = train_test_split(
    housing_full, test_size=0.2, stratify=housing_full["income_cat"],
    random_state=42)
for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)
housing = strat_train_set.drop("median_house_value", axis=1)
housing_labels = strat_train_set["median_house_value"].copy()

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
        StandardScaler())

log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler())
cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))
default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler())
preprocessing = ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                               "households", "median_income"]),
        ("geo", ClusterSimilarity(n_clusters=10, gamma=1., random_state=42),
         ["latitude", "longitude"]),
        ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
    ],
    remainder=default_num_pipeline)  # one column remaining: housing_median_age

from sklearn.base import MetaEstimatorMixin, clone
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

# Best SVR hyperparameters found by the randomized search of book exercise 2
best_svr_params = dict(C=157055.10989448498, gamma=0.26497040005002437,
                       kernel="rbf")
```

### Hints
1. The author generalizes the exercise: a transformer that accepts any
   regressor and a list of target feature names, predicts those targets from
   the other input columns, and appends the predictions as new columns. Name
   it FeatureFromRegressor and inherit from BaseEstimator, TransformerMixin
   and MetaEstimatorMixin (the last one marks it as wrapping another
   estimator).
2. The constructor stores regressor and target_features, nothing else.
3. In fit(X, y=None): if X has a columns attribute, save the column names as
   feature_names_in_ (a list) and use X as is; otherwise wrap X in a
   DataFrame.
4. Compute input_features_: every column that is not a target feature (here
   latitude and longitude).
5. Clone the regressor into regressor_ (fit must never modify a constructor
   argument) and fit the clone to predict the target columns from the input
   feature columns. Return self.
6. In transform(X): rebuild a DataFrame from X (keeping its column names if
   it has any), and predict from the input feature columns with regressor_.
7. If the predictions are 1D, reshape them into one column. Put them in a
   DataFrame with column names pred_ followed by each target name, and the
   same index as the input.
8. Return the input columns and the prediction columns concatenated side by
   side.
9. get_feature_names_out(input_features=None) returns feature_names_in_ plus
   the pred_ names.
10. Create a KNeighborsRegressor with 3 neighbors and distance weights, wrap
    it in the transformer with median_income as the only target feature, and
    print the head of fit_transform on the three geo columns of housing, then
    the output feature names.
11. To swap it into the preprocessing, rebuild the list of (name,
    transformer, columns) triplets from preprocessing.transformers, cloning
    each transformer.
12. Find the position of the triplet named geo and replace it with ("geo",
    your transformer, the three column names latitude, longitude and
    median_income).
13. Build a new ColumnTransformer from that list. No remainder is passed, so
    unlisted columns are dropped.
14. Build a Pipeline of the new preprocessing and an SVR built from
    best_svr_params, cross-validate it on the first 5,000 rows with cv=3 and
    negative RMSE scoring, flip the sign, and print the describe() of the
    scores.

### Solution
This is the author's solution. Rather than hard-code a k-nearest neighbors
regressor, the transformer accepts any regressor, clones it in fit(), and
trains the clone to predict the target features (median income) from the
remaining input columns (latitude and longitude). Because the regressor is a
constructor argument stored under its own name, get_params() and set_params()
expose its hyperparameters as regressor__n_neighbors and so on, which is what
makes them tunable in the next problem.

On the training data, a district is its own nearest neighbor at distance
zero, so with distance weights its prediction is just its own median income
unless other districts share its coordinates; the smoothing only shows on
unseen districts. The result is poor: an RMSE of about 68,800, against about
56,150 with the cluster similarity features. Apparently those were much
better, but the KNN hyperparameters have not been tuned yet. Note that the
rebuilt ColumnTransformer has no remainder, so housing_median_age is dropped
too.

```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
housing_full["income_cat"] = pd.cut(housing_full["median_income"],
                                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                    labels=[1, 2, 3, 4, 5])
strat_train_set, strat_test_set = train_test_split(
    housing_full, test_size=0.2, stratify=housing_full["income_cat"],
    random_state=42)
for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)
housing = strat_train_set.drop("median_house_value", axis=1)
housing_labels = strat_train_set["median_house_value"].copy()

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
        StandardScaler())

log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler())
cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))
default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler())
preprocessing = ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                               "households", "median_income"]),
        ("geo", ClusterSimilarity(n_clusters=10, gamma=1., random_state=42),
         ["latitude", "longitude"]),
        ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
    ],
    remainder=default_num_pipeline)  # one column remaining: housing_median_age

from sklearn.base import MetaEstimatorMixin, clone
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

# Best SVR hyperparameters found by the randomized search of book exercise 2
best_svr_params = dict(C=157055.10989448498, gamma=0.26497040005002437,
                       kernel="rbf")

class FeatureFromRegressor(BaseEstimator, TransformerMixin, MetaEstimatorMixin):
    def __init__(self, regressor, target_features):
        self.regressor = regressor
        self.target_features = target_features

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = list(X.columns)
            X_df = X
        else:
            X_df = pd.DataFrame(X)

        self.input_features_ = [c for c in X_df.columns
                                if c not in self.target_features]
        self.regressor_ = clone(self.regressor)
        self.regressor_.fit(X_df[self.input_features_],
                            X_df[self.target_features])
        return self

    def transform(self, X):
        columns = X.columns if hasattr(X, "columns") else None
        X_df = pd.DataFrame(X, columns=columns)
        preds = self.regressor_.predict(X_df[self.input_features_])
        if preds.ndim == 1:
            preds = preds.reshape(-1, 1)
        extra_columns = [f"pred_{t}" for t in self.target_features]
        preds_df = pd.DataFrame(preds, columns=extra_columns, index=X_df.index)
        return pd.concat([X_df, preds_df], axis=1)

    def get_feature_names_out(self, input_features=None):
        extra_columns = [f"pred_{t}" for t in self.target_features]
        return self.feature_names_in_ + extra_columns

knn_reg = KNeighborsRegressor(n_neighbors=3, weights="distance")
knn_transformer = FeatureFromRegressor(knn_reg, ["median_income"])

# Swap the "geo" cluster-similarity transformer for the new one
transformers = [(name, clone(transformer), columns)
                for name, transformer, columns in preprocessing.transformers]
geo_index = [name for name, _, _ in transformers].index("geo")
transformers[geo_index] = ("geo", knn_transformer,
                           ["latitude", "longitude", "median_income"])
new_geo_preprocessing = ColumnTransformer(transformers)

new_geo_pipeline = Pipeline([
    ('preprocessing', new_geo_preprocessing),
    ('svr', SVR(**best_svr_params)),
])

# Try the transformer on its own
geo_features = housing[["latitude", "longitude", "median_income"]]
print(knn_transformer.fit_transform(geo_features, housing_labels).head())
print(knn_transformer.get_feature_names_out())

new_pipe_rmses = -cross_val_score(new_geo_pipeline,
                                  housing.iloc[:5000],
                                  housing_labels.iloc[:5000],
                                  scoring="neg_root_mean_squared_error",
                                  cv=3)
print(pd.Series(new_pipe_rmses).describe())
```

Expected output: five rows with a pred_median_income column (3.347233 for the
first row), the names ['latitude', 'longitude', 'median_income',
'pred_median_income'], then RMSEs with mean ≈ 68782, min ≈ 66161 and max ≈
71037.

## 11. Explore preparation options with RandomizedSearchCV
Source: book exercise 5
Solution: author

Automatically explore some preparation options using RandomizedSearchCV.

Concretely: this continues book exercise 4. The Starter contains everything
it needs from that exercise: the FeatureFromRegressor transformer and
new_geo_pipeline (preprocessing with the KNN feature, then an SVR). Run a
randomized search over that pipeline that tunes the preparation and the model
together: the KNN regressor's n_neighbors (1 to 29) and weights ("distance"
or "uniform"), the SVR's C (log-uniform between 20 and 200,000) and gamma
(exponential with scale 1). Use 50 iterations, 3-fold cross-validation, RMSE
scoring and random_state=42, on the first 5,000 training rows. Print the
best cross-validated RMSE and the best hyperparameters. It takes about two
minutes.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
housing_full["income_cat"] = pd.cut(housing_full["median_income"],
                                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                    labels=[1, 2, 3, 4, 5])
strat_train_set, strat_test_set = train_test_split(
    housing_full, test_size=0.2, stratify=housing_full["income_cat"],
    random_state=42)
for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)
housing = strat_train_set.drop("median_house_value", axis=1)
housing_labels = strat_train_set["median_house_value"].copy()

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
        StandardScaler())

log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler())
cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))
default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler())
preprocessing = ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                               "households", "median_income"]),
        ("geo", ClusterSimilarity(n_clusters=10, gamma=1., random_state=42),
         ["latitude", "longitude"]),
        ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
    ],
    remainder=default_num_pipeline)  # one column remaining: housing_median_age

from sklearn.base import MetaEstimatorMixin, clone
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

# Best SVR hyperparameters found by the randomized search of book exercise 2
best_svr_params = dict(C=157055.10989448498, gamma=0.26497040005002437,
                       kernel="rbf")

class FeatureFromRegressor(BaseEstimator, TransformerMixin, MetaEstimatorMixin):
    def __init__(self, regressor, target_features):
        self.regressor = regressor
        self.target_features = target_features

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = list(X.columns)
            X_df = X
        else:
            X_df = pd.DataFrame(X)

        self.input_features_ = [c for c in X_df.columns
                                if c not in self.target_features]
        self.regressor_ = clone(self.regressor)
        self.regressor_.fit(X_df[self.input_features_],
                            X_df[self.target_features])
        return self

    def transform(self, X):
        columns = X.columns if hasattr(X, "columns") else None
        X_df = pd.DataFrame(X, columns=columns)
        preds = self.regressor_.predict(X_df[self.input_features_])
        if preds.ndim == 1:
            preds = preds.reshape(-1, 1)
        extra_columns = [f"pred_{t}" for t in self.target_features]
        preds_df = pd.DataFrame(preds, columns=extra_columns, index=X_df.index)
        return pd.concat([X_df, preds_df], axis=1)

    def get_feature_names_out(self, input_features=None):
        extra_columns = [f"pred_{t}" for t in self.target_features]
        return self.feature_names_in_ + extra_columns

knn_reg = KNeighborsRegressor(n_neighbors=3, weights="distance")
knn_transformer = FeatureFromRegressor(knn_reg, ["median_income"])

# Swap the "geo" cluster-similarity transformer for the new one
transformers = [(name, clone(transformer), columns)
                for name, transformer, columns in preprocessing.transformers]
geo_index = [name for name, _, _ in transformers].index("geo")
transformers[geo_index] = ("geo", knn_transformer,
                           ["latitude", "longitude", "median_income"])
new_geo_preprocessing = ColumnTransformer(transformers)

new_geo_pipeline = Pipeline([
    ('preprocessing', new_geo_preprocessing),
    ('svr', SVR(**best_svr_params)),
])
```

### Hints
1. Import expon and loguniform from scipy.stats, and RandomizedSearchCV.
2. Work out the name of the KNN regressor's hyperparameters from the
   outside in: the pipeline step preprocessing, the ColumnTransformer entry
   geo, that transformer's constructor argument regressor, then the
   hyperparameter itself, all joined by double underscores.
3. Write the distributions dictionary: range(1, 30) for n_neighbors, the list
   of the two weights options, loguniform(20, 200_000) for svr__C and
   expon(scale=1.0) for svr__gamma.
4. Create a RandomizedSearchCV on new_geo_pipeline with those distributions,
   n_iter=50, cv=3, negative RMSE scoring and random_state=42.
5. Fit it on the first 5,000 rows of housing and housing_labels.
6. Print minus best_score_ and best_params_.

### Solution
This is the author's solution. Preparation choices are hyperparameters like
any other: because the preprocessing is a step of the pipeline, and every
transformer and wrapped estimator exposes its parameters through
get_params(), a search can reach
preprocessing__geo__regressor__n_neighbors just as easily as svr__C.

The search improves the KNN-feature pipeline from an RMSE of about 68,800 to
about 64,600 (it prefers many neighbors, which smooths the income more), but
that is still well short of the 56,150 obtained with the cluster similarity
features. Those are definitely better than the KNN feature here, though you
could try having both, or training on the full training set.

```python
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))

housing_full = load_housing_data()
housing_full["income_cat"] = pd.cut(housing_full["median_income"],
                                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                    labels=[1, 2, 3, 4, 5])
strat_train_set, strat_test_set = train_test_split(
    housing_full, test_size=0.2, stratify=housing_full["income_cat"],
    random_state=42)
for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)
housing = strat_train_set.drop("median_house_value", axis=1)
housing_labels = strat_train_set["median_house_value"].copy()

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
        StandardScaler())

log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler())
cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"))
default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler())
preprocessing = ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                               "households", "median_income"]),
        ("geo", ClusterSimilarity(n_clusters=10, gamma=1., random_state=42),
         ["latitude", "longitude"]),
        ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
    ],
    remainder=default_num_pipeline)  # one column remaining: housing_median_age

from sklearn.base import MetaEstimatorMixin, clone
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

# Best SVR hyperparameters found by the randomized search of book exercise 2
best_svr_params = dict(C=157055.10989448498, gamma=0.26497040005002437,
                       kernel="rbf")

class FeatureFromRegressor(BaseEstimator, TransformerMixin, MetaEstimatorMixin):
    def __init__(self, regressor, target_features):
        self.regressor = regressor
        self.target_features = target_features

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = list(X.columns)
            X_df = X
        else:
            X_df = pd.DataFrame(X)

        self.input_features_ = [c for c in X_df.columns
                                if c not in self.target_features]
        self.regressor_ = clone(self.regressor)
        self.regressor_.fit(X_df[self.input_features_],
                            X_df[self.target_features])
        return self

    def transform(self, X):
        columns = X.columns if hasattr(X, "columns") else None
        X_df = pd.DataFrame(X, columns=columns)
        preds = self.regressor_.predict(X_df[self.input_features_])
        if preds.ndim == 1:
            preds = preds.reshape(-1, 1)
        extra_columns = [f"pred_{t}" for t in self.target_features]
        preds_df = pd.DataFrame(preds, columns=extra_columns, index=X_df.index)
        return pd.concat([X_df, preds_df], axis=1)

    def get_feature_names_out(self, input_features=None):
        extra_columns = [f"pred_{t}" for t in self.target_features]
        return self.feature_names_in_ + extra_columns

knn_reg = KNeighborsRegressor(n_neighbors=3, weights="distance")
knn_transformer = FeatureFromRegressor(knn_reg, ["median_income"])

# Swap the "geo" cluster-similarity transformer for the new one
transformers = [(name, clone(transformer), columns)
                for name, transformer, columns in preprocessing.transformers]
geo_index = [name for name, _, _ in transformers].index("geo")
transformers[geo_index] = ("geo", knn_transformer,
                           ["latitude", "longitude", "median_income"])
new_geo_preprocessing = ColumnTransformer(transformers)

new_geo_pipeline = Pipeline([
    ('preprocessing', new_geo_preprocessing),
    ('svr', SVR(**best_svr_params)),
])

from scipy.stats import expon, loguniform
from sklearn.model_selection import RandomizedSearchCV

param_distribs = {
    "preprocessing__geo__regressor__n_neighbors": range(1, 30),
    "preprocessing__geo__regressor__weights": ["distance", "uniform"],
    "svr__C": loguniform(20, 200_000),
    "svr__gamma": expon(scale=1.0),
}

new_geo_rnd_search = RandomizedSearchCV(new_geo_pipeline,
                                        param_distributions=param_distribs,
                                        n_iter=50,
                                        cv=3,
                                        scoring='neg_root_mean_squared_error',
                                        random_state=42)
new_geo_rnd_search.fit(housing.iloc[:5000], housing_labels.iloc[:5000])

new_geo_rnd_search_rmse = -new_geo_rnd_search.best_score_
print("Best CV RMSE:", new_geo_rnd_search_rmse)
print("Best params:", new_geo_rnd_search.best_params_)
```

Expected output: Best CV RMSE ≈ 64573 with n_neighbors 20, weights
'distance', svr__C ≈ 55456 and svr__gamma ≈ 0.00698.

## 12. An end-to-end regression project on the Bike Sharing dataset
Source: book exercise 7
Solution: ours

Tackle a regression task of your choice by following the process you learned
in this chapter. The book suggests the Bike Sharing dataset, where the
objective is to predict the number of bikes rented within a period of time,
based on the day of the week, the time, and the weather conditions; that is
the one used here.

Concretely: load it with fetch_openml("Bike_Sharing_Demand", version=2,
as_frame=True) (17,379 hourly rows; the target column is count; season,
holiday, workingday and weather are categorical; it downloads once and is
cached). Follow the chapter's steps in one script: set aside a 20% test set
(random_state=42); print the correlations of the numerical columns with the
target on the training set; build a preprocessing ColumnTransformer; compare
a Ridge regression, a decision tree and a random forest (30 trees) with
3-fold cross-validated RMSE; fine-tune the random forest with a 5-iteration
randomized search; then evaluate the final model once on the test set and
print its RMSE with a 95% bootstrap confidence interval. Target: a test RMSE
under 50 rentals per hour (the hourly count ranges from 1 to 977, with a mean
around 190). It takes about two minutes.

### Hints
1. Load the dataset and take its frame attribute. Split it with
   train_test_split (test_size 0.2, random_state 42) before looking at
   anything else.
2. Explore the training set only: print corr(numeric_only=True) for the
   count column, sorted. Temperature and hour correlate positively, humidity
   negatively.
3. Separate the training predictors (drop count) from the labels.
4. Demand is far from linear in the hour (two rush-hour peaks) and in the
   weekday, so treat both as categories: one-hot encode hour and weekday.
   One-hot encode the four category columns too, selecting them with
   make_column_selector(dtype_include="category"). Standardize the remaining
   numerical columns (year, month, temp, feel_temp, humidity, windspeed).
   Put the three in a ColumnTransformer.
5. The count has a long right tail, so train on its logarithm: write a
   make_model helper that wraps a pipeline (preprocessing, then a regressor)
   in a TransformedTargetRegressor with func=np.log1p and
   inverse_func=np.expm1. Predictions come back in the original units.
6. Build three models with the helper: Ridge, DecisionTreeRegressor and
   RandomForestRegressor with 30 trees (seed the last two).
7. For each, run cross_val_score with cv=3 and negative RMSE scoring, flip
   the sign, and print the mean and standard deviation.
8. Fine-tune the forest with RandomizedSearchCV, 5 iterations, 3 folds. The
   parameter names go through the wrapper's regressor attribute and then the
   pipeline step that make_pipeline named randomforestregressor. Sample
   max_features from randint(15, 50) and n_estimators from randint(30, 60).
9. Print the best parameters and best CV RMSE, and take best_estimator_ as
   the final model.
10. Split the test set into predictors and labels, predict once, and print
    the RMSE with root_mean_squared_error.
11. For the confidence interval, compute the squared errors and pass them to
    scipy.stats.bootstrap with an rmse function (square root of the mean),
    confidence_level 0.95 and random_state 42. Print the interval.

### Solution
This solution is ours (the author gives none for this open-ended exercise).
It walks the chapter's checklist in miniature: frame the problem (supervised
regression, RMSE in rentals per hour), get the data and split off a test set
immediately, explore only the training set, prepare the data in a
ColumnTransformer, shortlist models with cross-validation, fine-tune the
best one, and evaluate once on the test set with a confidence interval.

Two preparation choices do most of the work. One-hot encoding the hour and
the weekday lets even the linear model learn a separate level for each hour
instead of a straight line through the day. Training on log(1 + count) with
TransformedTargetRegressor tames the target's long right tail and keeps
predictions positive. The linear model still underfits because demand depends
on combinations (hour × working day), which the trees pick up on their own.
A random split is used to follow the chapter; since this is a time series,
a stricter evaluation would hold out the most recent months instead.

```python
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import randint
from sklearn.compose import (ColumnTransformer, TransformedTargetRegressor,
                             make_column_selector)
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import (RandomizedSearchCV, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# 1-2. Frame the problem and get the data: predict the hourly rental count
bikes = fetch_openml("Bike_Sharing_Demand", version=2, as_frame=True).frame
print(bikes.shape)
train_set, test_set = train_test_split(bikes, test_size=0.2, random_state=42)

# 3. Explore the training set only
print(train_set.corr(numeric_only=True)["count"].sort_values(ascending=False))

X_train = train_set.drop("count", axis=1)
y_train = train_set["count"]

# 4. Prepare the data: one-hot encode the categories, and also the hour and
# the weekday, since demand is not a linear function of either
num_attribs = ["year", "month", "temp", "feel_temp", "humidity", "windspeed"]
preprocessing = ColumnTransformer([
    ("cyc", OneHotEncoder(handle_unknown="ignore"), ["hour", "weekday"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"),
     make_column_selector(dtype_include="category")),
    ("num", StandardScaler(), num_attribs),
])

def make_model(regressor):
    # counts have a long right tail: train on log(1 + count)
    return TransformedTargetRegressor(
        make_pipeline(preprocessing, regressor),
        func=np.log1p, inverse_func=np.expm1)

# 5. Shortlist models with cross-validation
models = {
    "ridge": make_model(Ridge()),
    "tree": make_model(DecisionTreeRegressor(random_state=42)),
    "forest": make_model(RandomForestRegressor(n_estimators=30,
                                               random_state=42)),
}
for name, model in models.items():
    rmses = -cross_val_score(model, X_train, y_train, cv=3,
                             scoring="neg_root_mean_squared_error")
    print(f"{name}: CV RMSE {rmses.mean():.1f} (std {rmses.std():.1f})")

# 6. Fine-tune the best one, then evaluate once on the test set
param_distribs = {
    "regressor__randomforestregressor__max_features": randint(15, 50),
    "regressor__randomforestregressor__n_estimators": randint(30, 60),
}
rnd_search = RandomizedSearchCV(models["forest"], param_distribs, n_iter=5,
                                cv=3, scoring="neg_root_mean_squared_error",
                                random_state=42)
rnd_search.fit(X_train, y_train)
print("best params:", rnd_search.best_params_)
print(f"best CV RMSE: {-rnd_search.best_score_:.1f}")

final_model = rnd_search.best_estimator_
X_test, y_test = test_set.drop("count", axis=1), test_set["count"]
final_predictions = final_model.predict(X_test)
print(f"test RMSE: {root_mean_squared_error(y_test, final_predictions):.1f}")

def rmse(squared_errors):
    return np.sqrt(np.mean(squared_errors))

squared_errors = (final_predictions - y_test.values) ** 2
boot_result = stats.bootstrap([squared_errors], rmse, confidence_level=0.95,
                              random_state=42)
print("95% CI:", np.round(boot_result.confidence_interval, 1))
```

Expected output: shape (17379, 13); ridge: CV RMSE 99.3, tree: 65.2, forest:
50.1; best params max_features 43 and n_estimators 44 with best CV RMSE 49.5;
test RMSE: 44.2 with 95% CI [41.7 47.7].
