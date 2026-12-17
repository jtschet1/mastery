# Chapter 2 — End-to-End Machine Learning Project

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's exercises for this chapter are all
hands-on coding (listed in exercises.md), so all of this chapter's cards
are here. Two cards whose answers were code (5 and 16) moved to
coding_problems.md; the remaining cards keep their numbers.

Later revision: four non-technical cards were removed (1, the list of
project steps; 2, framing the business problem; 19, deployment options;
20, monitoring and maintenance), because the deck is for algorithms,
definitions and mathematical ideas. The code listings inside the remaining
old cards were replaced by explanations, formulas and figures. New cards
are numbered from 101 upward, and file order is study order, so numbers are
not in sequence. Cards marked `Type: foundation` teach a concept that other
cards rely on; cards marked `Type: scenario` describe a situation from
practice to diagnose or decide on. The figures and the "### Choices"
multiple-choice options are Claude's too.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. What is the root mean squared error (RMSE)? Write the formula and say what each symbol means.
Type: foundation

The RMSE is the typical performance measure for regression. It gives an idea of how much error the system typically makes in its predictions, in the same units as the target, with a higher weight given to large errors.

```math
RMSE(X, y, h) = √( (1/m) × Σᵢ ( h(x⁽ⁱ⁾) − y⁽ⁱ⁾ )² )
```

- m is the number of instances in the dataset you are measuring on.
- x⁽ⁱ⁾ is the feature vector of the i-th instance (all its feature values, without the label), and y⁽ⁱ⁾ is its label, the desired output.
- X is the matrix holding all the feature vectors, one row per instance; y is the vector of all the labels.
- h is the system's prediction function, also called the hypothesis. Its output ŷ⁽ⁱ⁾ = h(x⁽ⁱ⁾) is the prediction, so h(x⁽ⁱ⁾) − y⁽ⁱ⁾ is the prediction error for instance i.

Recipe: take each error, square it, average the squares over the m instances, take the square root. Example: a district predicted at 158,400 with a true value of 156,400 has an error of 2,000.

Pages: 105-107 (Select a Performance Measure)

### Choices
- The average of the absolute prediction errors over the m instances, where h is the prediction function, x⁽ⁱ⁾ a feature vector and y⁽ⁱ⁾ its label.
- The square root of the largest squared prediction error among the m instances, where h is the label vector and y⁽ⁱ⁾ a prediction.
+ The square root of the average squared prediction error over the m instances, where h is the prediction function, x⁽ⁱ⁾ a feature vector and y⁽ⁱ⁾ its label.
- The share of the targets' variance that the predictions explain over the m instances, where h is the prediction function and y⁽ⁱ⁾ a label.

## 3. Compare RMSE and MAE as regression performance measures: what does each compute, and when would you prefer MAE?

MAE is the mean absolute error: the average of |prediction − target| over all instances. RMSE is the root mean squared error: square each error, average, then take the square root. Both are in the same units as the target.

```math
MAE(X, y, h) = (1/m) × Σᵢ | h(x⁽ⁱ⁾) − y⁽ⁱ⁾ |
```

Here m is the number of instances, h(x⁽ⁱ⁾) the prediction for instance i, and y⁽ⁱ⁾ its label.

The difference is how they treat big errors. RMSE squares each error first, so one large error counts far more than several small ones. Example: errors of 1, 1, 1, 1, 10 give MAE = 2.8 but RMSE ≈ 4.56; the single outlier dominates the RMSE.

Figure: rmse_vs_mae.svg | Same five errors: the one outlier pulls the RMSE much further up than the MAE

RMSE is the usual default and works very well when outliers are exponentially rare, as in a bell-shaped distribution. Prefer MAE when the data has many outliers, so a few extreme errors don't dominate the score.

Pages: 105, 107-108 (Select a Performance Measure)

### Choices
- MAE squares the errors before averaging and RMSE averages their absolute values, so MAE is more sensitive to outliers; prefer MAE when outliers are rare.
+ MAE averages the absolute errors and RMSE takes the root of the average squared error, so RMSE weighs large errors more; prefer MAE when there are many outliers.
- MAE averages the absolute errors and RMSE takes the root of the average squared error, so MAE weighs large errors more; prefer MAE when the errors are bell-shaped.
- MAE reports the single largest absolute error and RMSE the typical one, so MAE describes the worst case; prefer MAE when the worst prediction matters most.

## 102. What is a norm, and how do the ℓ1, ℓ2, ℓ0 and ℓ∞ norms differ? How does this explain RMSE and MAE?
Type: foundation

A norm is a way to measure the size of a vector, and so the distance between two vectors, such as the vector of predictions and the vector of targets.

```math
‖v‖ₖ = ( |v₁|ᵏ + |v₂|ᵏ + ... + |vₙ|ᵏ )^(1/k)
```

v is a vector with n elements v₁ to vₙ, and k is the norm index.

- ℓ2 (k = 2), the Euclidean norm: the root of the sum of squares, the straight-line distance. RMSE corresponds to it.
- ℓ1 (k = 1), the Manhattan norm: the sum of absolute values, the distance when you can only travel along city blocks. MAE corresponds to it.
- ℓ0 gives the number of nonzero elements in the vector.
- ℓ∞ gives the largest absolute value in the vector.

The rule to remember: the higher the norm index, the more it focuses on large values and neglects small ones. That is why RMSE (index 2) is more sensitive to outliers than MAE (index 1).

Figure: norms.svg | For v = (4, 3): ℓ1 = 7 (along the blocks), ℓ2 = 5 (straight line), ℓ∞ = 4 (largest component)

Pages: 107-108 (Select a Performance Measure)

### Choices
- ℓ1 is the root of the sum of squares (RMSE), ℓ2 the sum of absolute values (MAE), ℓ0 the largest absolute value, ℓ∞ the count of nonzero elements.
- ℓ1 is the sum of absolute values (RMSE), ℓ2 the root of the sum of squares (MAE); a lower index focuses more on large values.
+ ℓ1 is the sum of absolute values (MAE), ℓ2 the root of the sum of squares (RMSE), ℓ0 the count of nonzero elements, ℓ∞ the largest absolute value.
- ℓ1 is the mean of the values, ℓ2 their standard deviation, ℓ0 their minimum and ℓ∞ their maximum; RMSE and MAE are the ℓ2 and ℓ1 of the labels.

## 103. What do multiple regression, univariate regression and multivariate regression mean?
Type: foundation

The three terms count different things, which is why they are easy to mix up.

- Multiple regression: the model uses multiple input features to make a prediction. Predicting a district's median house price from its population, median income and so on is multiple regression.
- Univariate regression: the model predicts a single value per instance. One price per district makes the housing task univariate.
- Multivariate regression: the model predicts several values per instance, for example a district's median price and its median rent together.

So multiple is about the number of inputs, while univariate and multivariate are about the number of outputs. The housing problem is a multiple, univariate regression task. It is also supervised (each instance comes with its label, the price) and suited to batch learning (no continuous flow of new data, and the data fits in memory).

Pages: 104-105 (Frame the Problem)

### Choices
+ Multiple regression uses several input features; univariate regression predicts one value per instance; multivariate regression predicts several values per instance.
- Multiple regression predicts several values per instance; univariate regression uses one input feature; multivariate regression uses several input features.
- Multiple regression trains several models and averages them; univariate regression trains one model; multivariate regression trains one model per feature.
- Multiple regression uses several input features; univariate regression predicts a number; multivariate regression predicts a class out of several.

## 104. What do the standard deviation, the median and the percentiles of a feature tell you?
Type: foundation

They summarize how a feature's values are spread.

- The standard deviation, written σ (sigma), measures how dispersed the values are around the mean μ. It is the square root of the variance, and the variance is the average of the squared deviations from the mean.
- A percentile is the value below which a given percentage of the observations fall. For the housing median age, 25% of districts are below 18 (the 25th percentile, or first quartile), 50% are below 29 (the median), and 75% are below 37 (the 75th percentile, or third quartile).

```math
σ = √( (1/m) × Σᵢ (xᵢ − μ)² )
```

m is the number of values, xᵢ one value, μ their mean.

For a bell-shaped (normal, or Gaussian) distribution the 68-95-99.7 rule applies: about 68% of the values fall within 1σ of the mean, 95% within 2σ, and 99.7% within 3σ.

Figure: standard_deviation_bell.svg | The 68-95-99.7 rule for a bell-shaped distribution

Pages: 122-123, 189 (Take a Quick Look at the Data Structure)

### Choices
- The standard deviation is the value below which half the observations fall; the median is the average value; a percentile is the share of values that are missing.
- The standard deviation is the average of the squared deviations from the mean; the median is the most frequent value; a percentile is a value divided by the maximum.
- The standard deviation is the gap between the largest and smallest values; the median is the 25th percentile; a percentile is the share of values above the mean.
+ The standard deviation measures dispersion around the mean (the root of the variance); the median is the 50th percentile; a percentile is the value below which that share of observations fall.

## 105. What does a histogram show, and what do a right-skewed shape and a spike at the maximum value tell you about a feature?
Type: foundation

A histogram shows, for each range of values on the horizontal axis (a bin), the number of instances falling in it on the vertical axis. It is the quickest way to see a feature's distribution.

Three things the housing histograms reveal:

- Skewed right (also called a heavy or long right tail): the values extend much farther to the right of the median than to the left. This can make it harder for some algorithms to detect patterns, so such features are later transformed toward a more symmetrical, bell-shaped distribution.
- A spike at the maximum: the values were capped. The median house value was capped at 500,000 USD. Because that is the target, a model may learn that prices never go beyond the cap. If predictions above the cap matter, collect proper labels for those districts or remove them from both the training and test sets.
- Very different scales between features, which calls for feature scaling.

Pages: 123-125 (Take a Quick Look at the Data Structure)

### Choices
- It shows one feature plotted against another; a right skew means a positive correlation, and a spike at the maximum means the two features are collinear.
+ It shows how many instances fall in each value range; a right skew means a long tail of large values, and a spike at the maximum suggests the values were capped.
- It shows how many instances fall in each value range; a right skew means most values are large, and a spike at the maximum suggests many values are missing.
- It shows the percentiles of a feature; a right skew means the mean is below the median, and a spike at the maximum means the feature was standardized.

## 4. Why should you set aside the test set before exploring the data, and how can you keep the split stable across runs and dataset updates?

Why first: your brain is a powerful pattern detector, so it overfits too. Patterns you notice in the test set can steer your choice of model, and then the test-set estimate of the generalization error (the error on new data) is too optimistic. This is called data snooping bias.

Why stability matters: a plain random split picks a different test set on every run, so over time you and your models would see the whole dataset.

Options, from weakest to strongest:

1. Save the test set on the first run, or fix the random number generator's seed. Both break when you fetch an updated dataset.
2. Decide from each instance's unique, unchanging identifier: compute a hash of the identifier (a function that turns it into a fixed, evenly spread number) and put the instance in the test set if the hash is in the lowest 20% of the hash range. New data is then split 20/80 too, and no instance that was once in the training set ever moves to the test set.

With no identifier column, use the row index (only if new rows are always appended and none is deleted) or build an identifier from stable features such as latitude and longitude.

Pages: 126-127 (Create a Test Set)

### Choices
- To keep the test set large; fix the random seed, which keeps every old instance on its side of the split even after the dataset is updated.
- To avoid sampling bias; re-draw a fresh random 20% on every run, so that no single instance stays in the test set for long.
- To avoid data snooping bias; fit the preprocessing on the full dataset first, so that both sets are transformed in exactly the same way.
+ To avoid data snooping bias; assign each instance by a hash of its unique identifier, so the split survives reruns and dataset updates.

## 106. What is stratified sampling, and when is it better than a purely random train/test split?
Type: foundation

Stratified sampling divides the population into homogeneous subgroups called strata, then samples the right number of instances from each stratum, so that the sample keeps the population's proportions.

Survey example: if 51.6% of the population is female, a 1,000-person survey would include 516 women and 484 men. Purely random sampling would have over a 10% chance of producing a skewed sample with less than 49% or more than 54% women.

When to use it: purely random sampling is fine when the dataset is large relative to the number of attributes. If it is not, a random test set can misrepresent an important attribute, which is sampling bias.

For housing, median income matters a lot and is continuous, so first cut it into five income categories, then split so the test set has the same share of each category as the full dataset. Keep the strata few and each one large enough, or the estimate for a stratum becomes unreliable.

Figure: stratified_sampling.svg | Housing data: the stratified test set reproduces each income category's share almost exactly; a purely random one is off by several percent

Pages: 128-131 (Create a Test Set)

### Choices
- It samples instances by a hash of their identifier so the test set stays stable; it beats random sampling when the dataset is updated often.
- It samples the same number of instances from every subgroup so all subgroups are equal in the test set; it beats random sampling when classes are imbalanced.
+ It samples from each subgroup in proportion to its share of the population; it beats random sampling when the dataset is small enough for chance to skew the test set.
- It samples only from the largest subgroup so the test set is homogeneous; it beats random sampling when the dataset has many attributes.

## 107. What does the standard correlation coefficient (Pearson's r) measure, and how do you read its value?
Type: foundation

Pearson's r measures the strength and direction of the linear relationship between two numerical attributes. It always lies between −1 and 1.

- Close to 1: strong positive linear correlation. One tends to go up when the other goes up (median house value and median income, r ≈ 0.69).
- Close to −1: strong negative linear correlation. One tends to go down when the other goes up.
- Close to 0: no linear correlation.

```math
r = cov(x, y) / (σₓ × σᵧ)
```

cov(x, y) is the covariance, the average of the products (x − mean of x) × (y − mean of y), and σₓ, σᵧ are the standard deviations of x and y. Dividing by them removes the units, which is why r says how tightly the points hug a line and nothing about how steep that line is.

Figure: correlation_examples.svg | Top row: r tracks how tightly points follow a line. Bottom row: slope does not change r, and a clear nonlinear pattern can still give r ≈ 0

Pages: 137, 141 (Look for Correlations)

### Choices
- The slope of the best straight line through the two attributes, from −1 (steeply falling) to 1 (steeply rising), with 0 meaning a flat line.
- The share of one attribute's variance explained by a model using the other, from 0 (none) to 1 (all), with negative values for poor models.
- The strength of any relationship between two attributes, linear or not, from 0 (independent) to 1 (one fully determines the other).
+ The strength and direction of the linear relationship between two attributes, from −1 (perfect negative) to 1 (perfect positive), with 0 meaning no linear correlation.

## 6. What does corr() tell you when exploring a dataset, and what are the blind spots of the standard correlation coefficient?

The corr() method of a Pandas DataFrame computes Pearson's r, the standard correlation coefficient, between every pair of numerical attributes. Sort the target's column to see which features track it most. Near 1 means a strong positive linear correlation, near −1 a strong negative one, and near 0 no linear correlation.

Blind spots:
- It only measures linear correlation: r ≈ 0 can hide a strong nonlinear relationship (a U shape, for example), so r = 0 does not mean the attributes are independent.
- It says nothing about slope: your height in inches has r = 1 with your height in feet or in nanometers.

So also plot the most promising pairs, with Pandas' scatter_matrix() function or a single scatterplot. Plots reveal quirks that r hides, such as the price cap showing up as a horizontal line at 500,000 USD, and fainter lines around 450,000 and 350,000 that you may want to remove so the model does not learn to reproduce them.

Figure: correlation_examples.svg | Bottom row: the blind spots. Different slopes give the same r, and the U shape gives r ≈ 0

Pages: 137, 139-141 (Look for Correlations)

### Choices
+ It gives the linear correlation between every pair of numerical attributes; it misses nonlinear relationships and says nothing about the slope.
- It gives the linear correlation between every pair of numerical attributes; it exaggerates nonlinear relationships and grows with the slope.
- It gives each attribute's importance for predicting the target; it ignores categorical attributes and attributes with missing values.
- It gives the slope of the line relating every pair of numerical attributes; it misses relationships whose points are widely scattered around the line.

## 108. Why combine attributes into new ones such as bedrooms per room, and what should you watch out for?
Type: foundation

Some raw attributes mean little on their own. The total number of rooms in a district says nothing unless you know how many households share them. Ratios capture what matters:

- rooms per household = total rooms / households
- bedrooms ratio = total bedrooms / total rooms
- people per household = population / households

How to judge them: recompute the correlations with the target. The bedrooms ratio reaches about −0.26 with the median house value, a much stronger link than total rooms (0.14) or total bedrooms (0.05): districts with a lower bedroom-to-room ratio tend to be more expensive.

Watch out for collinearity: a new feature that is too linearly correlated with existing ones can cause problems for some models, such as linear regression. In particular, avoid simple weighted sums of existing features. A ratio is a nonlinear combination, so it adds information a linear model could not build for itself.

Pages: 143-144 (Experiment with Attribute Combinations)

### Choices
- Combined attributes shrink the dataset; watch out for ratios, which are nonlinear, and prefer weighted sums of existing features.
- Combined attributes remove the need for feature scaling; watch out for negative correlations with the target, which mean the new feature is harmful.
+ Combined attributes such as ratios can correlate with the target better than the raw counts; watch out for new features that are nearly linear combinations of existing ones.
- Combined attributes fill in missing values; watch out for features that correlate with the target, which leak the label into the inputs.

## 8. Describe Scikit-Learn's core object types and the conventions that make estimators easy to inspect.

- Estimators: any object that can estimate (learn) some parameters from a dataset. The learning is done by fit(X), or fit(X, y) for supervised learning, where y holds the labels. Anything else that guides the learning is a hyperparameter, set in the constructor (like the strategy of a SimpleImputer, the class that fills in missing values).
- Transformers: estimators that can also transform a dataset with transform(X), generally using what fit() learned. fit_transform() is equivalent to fit() then transform(), sometimes optimized to run faster.
- Predictors: estimators that can make predictions with predict(X) for new instances, and measure their quality with score().

Conventions for inspecting them: hyperparameters are public attributes (imputer.strategy), and learned parameters are public attributes ending with an underscore (imputer.statistics_, the medians it computed).

Gotcha: transformers output NumPy arrays even when fed Pandas DataFrames, so column names are lost, unless you ask for Pandas output with sklearn.set_config(transform_output="pandas").

Pages: 148-149 (Clean the Data)

### Choices
- Estimators only predict, transformers only learn, predictors only transform; hyperparameters end with an underscore and learned parameters do not.
+ Estimators learn from data with fit(), transformers also transform(), predictors also predict(); learned parameters are attributes ending with an underscore.
- Estimators learn from data with transform(), transformers apply fit(), predictors call score(); learned parameters are passed to the constructor.
- Estimators hold the data, transformers hold the labels, predictors hold the model; hyperparameters are learned by fit() and stored with an underscore.

## 109. Why must imputers, scalers and encoders be fitted on the training set only?
Type: foundation

Fitting a preprocessing step means learning statistics from data: an imputer learns medians, a scaler learns minimums and maximums or means and standard deviations, an encoder learns the list of categories. The rule: call fit() or fit_transform() on the training set only, then use the fitted object's transform() on the validation set, the test set and new data.

Why:

1. Honest evaluation. If the statistics are computed on data that includes the validation or test set, information about those sets leaks into training. The model is then evaluated on data it has indirectly seen, and the estimate of the generalization error is too optimistic. This is the same family of mistake as data snooping.
2. Consistency in production. New data must be transformed exactly as the training data was. A scaler refitted on a batch of new data would give the same raw value a different scaled value.

A side effect: values in new data can land outside the range seen in training (a min-max scaled value above 1, for example). Setting the scaler's clip hyperparameter to True prevents that.

Pages: 145, 154 (Clean the Data; Feature Scaling and Transformation)

### Choices
- Because fitting is slow, and fitting once on the smaller training set saves time; the validation and test sets are then refitted separately.
- Because the test set has no labels, so nothing can be learned from it; the validation set, which has labels, is fitted together with the training set.
+ Because statistics learned from validation or test data leak information and make the evaluation optimistic; other sets are only transformed with the training statistics.
- Because each set needs its own statistics to be scaled correctly; fitting on the training set only applies to the model, not to preprocessing.

## 7. What are your options for handling missing values, and why use Scikit-Learn's SimpleImputer rather than Pandas' fillna()?

Most algorithms cannot work with missing features. Three options:

1. Drop the affected instances (districts).
2. Drop the whole attribute.
3. Imputation: set the missing values to some value, such as zero, the mean or the median. It is the least destructive option.

Pandas' fillna() can do option 3, but SimpleImputer with the median strategy is better because it is an estimator: fit() learns each column's median on the training set and stores it, and transform() then applies those same medians to the validation set, the test set and new data in production. It also slots into a pipeline. Apply it to every numerical column, not just those with gaps today, since live data could be missing anything.

The median only exists for numbers, so numerical columns are handled separately from text ones. Other strategies: mean, most frequent value, or a constant (the last two also work on non-numerical data).

More powerful imputers: KNNImputer replaces a missing value with the mean of that feature over the k nearest neighbors, and IterativeImputer trains a regression model per feature to predict missing values from the other features, repeating to refine.

Pages: 145-147 (Clean the Data)

### Choices
- Drop the instances, drop the attribute, or one-hot encode it; SimpleImputer is preferred because it is faster than Pandas on large DataFrames.
- Drop the instances, drop the attribute, or impute; SimpleImputer is preferred because it recomputes the median on each new dataset it is given.
+ Drop the instances, drop the attribute, or impute; SimpleImputer is preferred because it stores the training medians and reuses them on any later data.
- Drop the instances, standardize the attribute, or impute; SimpleImputer is preferred because it predicts each missing value from the other features.

## 110. What is one-hot encoding, and why not simply number the categories 0, 1, 2, ...?
Type: foundation

A categorical attribute takes one of a limited set of values, such as the five ocean proximity categories. Most algorithms need numbers, and there are two ways to produce them.

- Ordinal encoding: replace each category with an integer (0, 1, 2, 3, 4).
- One-hot encoding: create one binary attribute per category. For each instance exactly one of them is 1 (hot) and the others are 0 (cold). The new attributes are sometimes called dummy attributes.

The problem with integers: algorithms assume that two nearby values are more similar than two distant ones. That is fine for ordered categories (bad, average, good, excellent), but ocean proximity has no such order: categories 0 (less than an hour from the ocean) and 4 (near the ocean) are more alike than 0 and 1 (inland). One-hot encoding makes every category equally far from every other.

Cost: one column per category. With thousands of categories, training may slow down and performance may suffer; alternatives are replacing the category with related numerical features or, in neural networks, a learned low-dimensional vector called an embedding.

Figure: one_hot_encoding.svg | Ordinal encoding gives one integer per category; one-hot encoding gives one binary column per category

Pages: 150-151, 153 (Handling Text and Categorical Attributes)

### Choices
+ One binary attribute per category, exactly one of them equal to 1; integers would make the model treat nearby numbers as similar categories, which is false for unordered ones.
- One integer per category, in alphabetical order; binary columns would make the model treat all categories as identical, which loses information.
- One binary attribute per category, exactly one of them equal to 1; integers would produce too many columns when there are thousands of categories.
- One learned low-dimensional vector per category; integers would be rescaled by standardization, which destroys the order of ordered categories.

## 111. What is a sparse matrix, and why does one-hot encoding produce one?
Type: foundation

A sparse matrix is an efficient representation for a matrix that contains mostly zeros: internally it stores only the nonzero values and their positions.

One-hot encoding creates exactly that kind of matrix. With thousands of categories, each row has a single 1 and zeros everywhere else. Stored densely (every cell written out), it would waste a great deal of memory; stored sparsely, it saves memory and speeds up computations. That is why the OneHotEncoder outputs a SciPy sparse matrix by default. You can mostly use it like a normal 2D array, convert it with toarray(), or ask the encoder for a dense array directly.

One consequence for scaling: subtracting the mean from a sparse matrix would turn its zeros into nonzero values and break the sparsity. To standardize sparse data, divide by the standard deviation only, without subtracting the mean.

Pages: 151-152, 155 (Handling Text and Categorical Attributes; Feature Scaling and Transformation)

### Choices
- A matrix with many missing values, stored with placeholders; one-hot encoding leaves the cells of unknown categories empty.
- A matrix with few rows and many columns, stored column by column; one-hot encoding adds a column for every instance.
- A matrix whose columns have very different scales, stored after standardization; one-hot encoding mixes 0/1 columns with large numerical ones.
+ A matrix that is mostly zeros, stored as just its nonzero values and their positions; one-hot encoding yields a single 1 per row.

## 9. How should you encode a categorical attribute like ocean_proximity, and why is OneHotEncoder safer than pd.get_dummies() in production?

For unordered categories, use one-hot encoding: one binary feature per category, exactly one of which is 1. Ordinal encoding (category to integer) only makes sense for ordered categories such as bad, average, good, excellent, because models assume nearby numbers are similar.

Scikit-Learn's OneHotEncoder and Pandas' get_dummies() function both produce one-hot columns. The difference is memory. OneHotEncoder is an estimator: it learns the list of categories in fit() and from then on always outputs one column per learned category, in the same order. A model in production must be fed exactly the features it was trained on, no more, no less.

get_dummies() only looks at the data it is given:
- A batch containing two of the five categories yields two columns, not five.
- A batch containing an unknown category yields a brand-new column.

OneHotEncoder raises an error on an unknown category by default, or, with handle_unknown set to "ignore", encodes it as all zeros.

Pages: 151-153 (Handling Text and Categorical Attributes)

### Choices
- With ordinal encoding; OneHotEncoder is safer because it sorts the categories by frequency, while get_dummies() sorts them alphabetically.
- With one-hot encoding; OneHotEncoder is safer because it re-learns the categories from each new batch, while get_dummies() keeps the columns it saw first.
- With one-hot encoding; OneHotEncoder is safer because it outputs dense arrays, while get_dummies() outputs sparse matrices that models reject.
+ With one-hot encoding; OneHotEncoder is safer because it remembers the training categories and always outputs the same columns, while get_dummies() builds columns from whatever data it sees.

## 10. Compare min-max scaling and standardization, and explain the rule for fitting scalers.

Most models perform badly when numerical features have very different scales (total rooms: about 6 to 39,320; median income: 0 to 15): without scaling they tend to ignore the small-valued feature. Two fixes:

```math
min-max:          x′ = (x − min) / (max − min)
standardization:  x′ = (x − μ) / σ
```

min and max are the feature's smallest and largest training values; μ is its mean and σ its standard deviation.

- Min-max scaling (often called normalization) maps values to the range 0 to 1. The range can be changed, for example to −1 to 1 for neural networks, which work best with zero-mean inputs.
- Standardization gives a mean of 0 and a standard deviation of 1. Values are not bounded to a range, but it is much less affected by outliers: a single erroneous income of 100 would crush every other min-max-scaled income into 0 to 0.15.

Figure: minmax_vs_standardization.svg | One outlier at 100: min-max scaling squeezes the normal values into a sliver, standardization much less so

The rule: fit the scaler on the training set only, then use its transform() on the validation set, the test set and new data.

Pages: 154-155 (Feature Scaling and Transformation)

### Choices
+ Min-max rescales to a fixed range using the min and max; standardization subtracts the mean and divides by the standard deviation, resists outliers better; fit both on training data only.
- Min-max subtracts the mean and divides by the standard deviation; standardization rescales to a fixed range, resists outliers better; fit both on training data only.
- Min-max rescales to a fixed range using the min and max; standardization divides by the mean, is more affected by outliers; fit both on all the available data.
- Min-max replaces each value by its percentile; standardization replaces each value by its logarithm, removes outliers; fit both separately on each dataset.

## 11. How can you transform heavy-tailed or multimodal features so models can make better use of them?

A heavy-tailed feature is one where values far from the mean are not exponentially rare. Scaling it directly would squash most values into a small range, so shrink the tail first:
- Long right tail: take the square root (or raise to a power between 0 and 1).
- Really long tail, like a power law (population): take the logarithm, which can bring it close to a bell shape.
- Or bucketize: chop the distribution into roughly equal-sized buckets and replace each value with its bucket index, for example its percentile. The result is nearly uniform and needs no further scaling.

Figure: log_transform.svg | Housing data: the population feature before and after taking its logarithm

A multimodal feature has two or more clear peaks, called modes (housing median age is one):
- Bucketize it and treat the bucket IDs as categories (one-hot encode them), so the model can learn different rules for different ranges.
- Or add, for each main mode, a feature measuring similarity to that mode with a Gaussian radial basis function, which equals 1 at the mode and decays as the value moves away.

Pages: 155-158 (Feature Scaling and Transformation)

### Choices
- Heavy tail: standardize it, since dividing by the standard deviation removes the tail. Multimodal: take its logarithm so the peaks merge into one.
- Heavy tail: one-hot encode its buckets or add similarity-to-mode features. Multimodal: take a square root or logarithm, or use percentiles.
+ Heavy tail: take a square root or logarithm, or bucketize into percentiles. Multimodal: one-hot encode its buckets or add similarity-to-mode features.
- Heavy tail: clip the values at the 75th percentile before training. Multimodal: drop the feature, since models cannot use several peaks.

## 112. What is a Gaussian radial basis function (RBF), and what does its hyperparameter γ control?
Type: foundation

A radial basis function is any function that depends only on the distance between the input value and a fixed point. The most common one is the Gaussian RBF, whose output decays exponentially as the input moves away from the fixed point. As a similarity between a housing age x and the fixed point 35:

```math
similarity(x) = exp( −γ × (x − 35)² )
```

x is the input value, 35 the fixed point, and γ (gamma) a hyperparameter you choose.

- At x = 35 the distance is 0, so the similarity is exp(0) = 1, its maximum.
- As x moves away in either direction the similarity falls toward 0.
- γ sets how quickly it falls: a larger γ gives a narrower peak, a smaller γ a wider one.

Used as a feature, it lets a model react to closeness to a particular value (a peak in the age distribution) instead of to the raw value. With several input features, the distance is the Euclidean distance, so the same idea measures geographic closeness to a point from latitude and longitude. It has no inverse: two inputs at the same distance on either side give the same output.

Figure: gaussian_rbf.svg | Gaussian RBF similarity to age 35 for two values of γ

Pages: 157-158, 160 (Feature Scaling and Transformation; Custom Transformers)

### Choices
- A function that grows with the distance to a fixed point, equal to 0 at the point; γ sets the value of the fixed point.
+ A function of the distance to a fixed point, equal to 1 at the point and decaying toward 0 away from it; γ sets how fast it decays.
- A function of the distance to a fixed point, equal to 1 at the point and decaying toward 0 away from it; γ sets how many fixed points are used.
- A function that rescales a feature to zero mean and unit standard deviation; γ sets the standard deviation of the output.

## 113. If you train a regression model on a transformed target, such as the logarithm of the price, what must happen at prediction time?
Type: foundation

Targets sometimes need transforming just like inputs: if the target has a heavy tail you may replace it with its logarithm, or you may scale it. But then the model predicts the transformed quantity, the log of the price and not the price.

So every prediction must be passed through the inverse of the transformation: the exponential for a logarithm, or for a scaler, multiply by the standard deviation and add back the mean. Most Scikit-Learn transformers provide an inverse_transform() method for this.

Doing the two steps by hand is error-prone: it is easy to forget the inverse or to apply a scaler that does not match. Scikit-Learn's TransformedTargetRegressor wraps a regression model and a target transformer together. You fit it on the original, untransformed labels; it transforms them, trains the model on the transformed labels, and at prediction time automatically applies the inverse transformation.

Not every transformation can be inverted: the Gaussian RBF cannot, since two values at the same distance from the fixed point give the same output.

Pages: 158-160 (Feature Scaling and Transformation; Custom Transformers)

### Choices
- The same transformation must be applied to the predictions, so that the log of the predicted value matches the transformed labels.
- The new inputs must be passed through the target's transformation, so that features and target are on the same scale.
- Nothing more: the model learned the relationship on the transformed scale, and the error measure compensates automatically.
+ The inverse transformation must be applied to the predictions, since the model outputs the transformed quantity, not the original one.

## 114. How do k-means clustering and RBF similarity combine to turn latitude and longitude into more useful features?
Type: foundation

Raw latitude and longitude are hard for a model to use: prices depend on being near certain places, not on the coordinates themselves. The cluster similarity idea has two steps.

1. Fit: run k-means on the training districts' coordinates. k-means is a clustering algorithm that locates a chosen number of clusters (a hyperparameter) and gives each a center. Here the centers end up in the most populated areas. It can weight samples, so weighting by median income would pull the centers toward wealthy districts. It is stochastic, meaning it relies on randomness, so results are reproducible only if you fix its random state.
2. Transform: for each district, compute the Gaussian RBF similarity between its location and every cluster center. With 10 clusters, each district gets 10 new features, each between 0 and 1: close to 1 when the district is near that center, close to 0 when far.

The result is a matrix with one row per district and one column per cluster. The centers are learned from the training set and reused unchanged on new data.

Pages: 161-164 (Custom Transformers)

### Choices
+ k-means finds cluster centers in the training locations; each district then gets one feature per center, its Gaussian RBF similarity to that center.
- k-means assigns each district to a cluster; the cluster number, an integer from 0 to 9, replaces latitude and longitude as a single feature.
- k-means finds the districts' nearest neighbors; each district then gets one feature, the mean target value of those neighbors.
- k-means standardizes latitude and longitude; each district then gets two features, its scaled distance north and its scaled distance west.

## 12. What are the two ways to write a custom transformer in Scikit-Learn, and what rules must a custom transformer class follow?

1. If nothing needs to be learned, wrap a function with FunctionTransformer: for example the logarithm, optionally with its inverse (the exponential) so the transformation can be undone. The function can also combine columns, such as dividing one by another.
2. If the transformer must learn something in fit() and use it in transform(), write a class.

Scikit-Learn uses duck typing: what matters is the methods an object has, not its type. A transformer class needs fit(), transform() and fit_transform(). The rules:

- fit() takes X and an optional y (even if unused, because pipelines pass both), stores what it learns in attributes ending with an underscore, and returns self.
- Inherit from TransformerMixin to get fit_transform() for free.
- Inherit from BaseEstimator, and give the constructor only explicit named hyperparameters, to get get_params() and set_params(), which automatic hyperparameter tuning needs.
- The constructor just stores each hyperparameter under its own name.

A custom transformer can use other estimators inside: the chapter's cluster similarity transformer fits k-means in fit() and returns RBF similarities to the cluster centers in transform().

Pages: 159-163 (Custom Transformers)

### Choices
- Wrap a function with Pipeline, or subclass StandardScaler; the class must compute its statistics in the constructor and return the transformed data from fit().
+ Wrap a function with FunctionTransformer when nothing is learned, or write a class; the class learns in fit(), which returns self, and applies it in transform().
- Wrap a function with FunctionTransformer when something is learned, or write a class when nothing is; the class must return the labels from fit().
- Wrap a function with ColumnTransformer, or write a class; the class learns in transform() and applies what it learned in predict().

## 13. How does a Scikit-Learn Pipeline work: what can its steps be, and what happens when you call fit() and predict()?

A Pipeline chains a sequence of steps, given as (name, estimator) pairs. Every step but the last must be a transformer; the last can be any estimator, such as a model. Names must be unique and must not contain double underscores, which are reserved for addressing a step's hyperparameters during tuning.

- fit() calls fit_transform() on each transformer in turn, passing each output to the next step, then calls fit() on the final estimator.
- predict() pushes new data through the already-fitted transformers using transform() only, then calls the final model's predict().

The pipeline exposes the same methods as its last step: if that is a transformer, the pipeline is itself a transformer.

Why it matters: preprocessing and model travel together. Each step learns its statistics only from the data passed to fit(), so when the whole pipeline is cross-validated, the preprocessing is refitted on each training portion and never sees the validation fold. The steps are also tuned and saved as one object.

Figure: pipeline_fit_predict.svg | fit() learns and transforms at each step; predict() only transforms with what was learned, then predicts

Pages: 166-167 (Transformation Pipelines)

### Choices
- A chain where every step is a predictor; fit() calls fit() on the last step only, and predict() calls fit_transform() on each step with the new data.
- A chain of transformers ending in any estimator; fit() calls fit() on each step using the raw data, and predict() averages the predictions of all the steps.
+ A chain of transformers ending in any estimator; fit() calls fit_transform() on each transformer then fit() on the last step, and predict() calls transform() then predict().
- A set of transformers applied side by side to different columns; fit() concatenates their outputs, and predict() drops the columns that were not listed.

## 14. What does ColumnTransformer do, and how do you tell it which columns each transformer should handle?

A ColumnTransformer applies different transformers to different columns of the same dataset and concatenates their outputs side by side. That is how numerical columns can be imputed and scaled while a categorical column is one-hot encoded, all in one object. Transformers must never change the number of rows, or the outputs could not be put back together.

You give it a list of triplets: a name, a transformer (which can itself be a pipeline), and the columns it applies to. Columns can be given as names, as indices, or with a selector that picks columns by data type, such as all numerical columns.

Details that matter:
- In place of a transformer you can write "drop" to discard those columns or "passthrough" to leave them untouched.
- Columns you do not list are dropped by default; the remainder setting can pass them through or send them to another transformer.
- Output feature names are prefixed with the transformer's name and a double underscore.
- When outputs mix sparse and dense matrices, the result is sparse only if the share of nonzero cells is below a threshold (0.3 by default).

Pages: 167-169, 171 (Transformation Pipelines)

### Choices
+ It applies a different transformer to each listed group of columns and concatenates the results; you pass (name, transformer, columns) triplets, and unlisted columns are dropped by default.
- It applies a sequence of transformers one after another to all columns; you pass (name, estimator) pairs, and the last step may be a predictor.
- It applies a different transformer to each listed group of columns and concatenates the results; you pass (name, transformer, columns) triplets, and unlisted columns pass through by default.
- It applies one transformer to each row and stacks the results vertically; you pass row indices, and rows that are not listed are imputed with the median.

## 115. What does the R² coefficient of determination measure, and what do the values 1, 0 and negative mean?
Type: foundation

R² is what a Scikit-Learn regressor's score() method returns. It represents the share of the variance in the target that the model can explain.

- 1 is the maximum: the model explains all the variance, so its predictions are perfect.
- 0: the model explains none of the variance. That is the score of a model that simply predicts the mean of the target every time.
- Negative: the model does even worse than always predicting the mean. There is no lower limit.

A standard way to write it:

```math
R² = 1 − Σᵢ (yᵢ − ŷᵢ)² / Σᵢ (yᵢ − ȳ)²
```

yᵢ is a true value, ŷᵢ the model's prediction for it, and ȳ the mean of the true values. The fraction compares the model's squared errors with those of the always-predict-the-mean baseline.

R² versus RMSE: R² is a unitless score where higher is better; RMSE is an error in the target's units (dollars) where lower is better. The chapter uses RMSE because it says how large a typical error is.

Pages: 172 (Train and Evaluate on the Training Set)

### Choices
- The typical size of a prediction error in the target's units; 1 means errors of one unit, 0 means no error, and negative values mean underestimates.
- The linear correlation between two attributes; 1 means perfect positive, 0 means no linear correlation, and negative values mean one falls as the other rises.
+ The share of the target's variance the model explains; 1 is perfect, 0 matches always predicting the mean, and negative is worse than that.
- The share of the target's variance the model explains; 1 is perfect, 0 matches random guessing, and negative values cannot occur.

## 116. What is k-fold cross-validation, and how does it work step by step?
Type: foundation

k-fold cross-validation evaluates a model using only the training set, so the test set stays untouched.

1. Split the training set into k nonoverlapping subsets called folds.
2. Train the model on k − 1 folds and evaluate it on the remaining one, the validation fold.
3. Repeat k times, each time with a different fold held out for validation.
4. You end up with k evaluation scores. Report their mean and their standard deviation.

Every instance is used for validation exactly once and for training k − 1 times.

What it gives you over a single validation set: the mean is an estimate of the model's performance, and the standard deviation says how precise that estimate is. A single split gives one number and no idea of its reliability.

The cost: the model is trained k times, which is not always feasible.

A Scikit-Learn detail: its cross-validation tools expect a utility function (greater is better), so for an error such as the RMSE they return its negative, and you flip the sign.

Figure: kfold_cross_validation.svg | 5-fold cross-validation: each fold is the validation fold exactly once

Pages: 173-175 (Better Evaluation Using Cross-Validation)

### Choices
- Split the training set into k folds, train one model on all of them, then evaluate it k times on the test set to get k scores.
- Draw k random samples of the training set with replacement, compute the metric on each, and read a confidence interval off the k values.
- Split the data into k strata by an important attribute, then sample the test set from each stratum in proportion to its size.
+ Split the training set into k folds, train on k − 1 and validate on the one left out, rotating k times to get k scores.

## 15. A decision tree scores an RMSE of 0 on its training set. What does that tell you, and how do you evaluate it properly with k-fold cross-validation?

A perfect training score almost certainly means the model has badly overfit: it has memorized the training set, noise included. A training error alone cannot tell you how the model does on unseen data, and you must not touch the test set to check.

Use k-fold cross-validation on the training set: split it into k folds, train k times, each time validating on a different fold after training on the other k − 1.

What the chapter finds with k = 10:
- Decision tree: training RMSE 0, but mean validation RMSE about 66,574 (standard deviation about 1,103).
- Linear regression: mean validation RMSE about 70,003 (standard deviation about 4,182).

So the tree that looked perfect is barely better than the linear model. The diagnosis rule: a low training error with a high validation error means overfitting.

The k scores also give a standard deviation, which tells you how precise the estimate is; a single validation set cannot. The price is k training runs.

Pages: 173-175 (Train and Evaluate on the Training Set; Better Evaluation Using Cross-Validation)

### Choices
- The tree is a perfect model; confirm it by measuring the same zero error on the test set, then compare the other models against that test score.
+ The tree has almost certainly overfit; cross-validation on the training set shows a high validation error, and the gap with the zero training error confirms it.
- The tree is underfitting; cross-validation on the training set shows a low validation error, so a more powerful model is needed.
- The tree has almost certainly overfit; the fix is to evaluate it on the test set, since cross-validation reuses the training data it memorized.

## 117. What is an ensemble, and why does a random forest do better than a single decision tree?
Type: foundation

An ensemble is a model composed of many other models whose predictions are combined.

A random forest trains many decision trees on random subsets of the features, then averages their predictions. Why averaging helps: if the underlying models are very diverse, their errors are not very correlated. One tree's overestimate is offset by another's underestimate, so averaging smooths out the errors, reduces overfitting and improves overall performance.

In the chapter: a single decision tree had a cross-validated RMSE of about 66,574; the random forest reached about 47,038. The forest still overfits, though: its RMSE on the training set is about 17,551, far below the validation figure.

The same idea works across model types: an ensemble often beats its best member, especially when the members make very different kinds of errors. For example, predict the mean of a random forest's and a k-nearest neighbors model's predictions.

Pages: 175-176, 180 (Better Evaluation Using Cross-Validation; Ensemble Methods)

### Choices
- A single large model trained on several datasets in turn; a random forest is one deep tree grown on all the features, which removes the noise in any one dataset.
- A group of identical models trained on identical data; a random forest repeats the same tree many times, so the average confirms each prediction.
- A group of models of which only the best is kept; a random forest trains many trees and selects the one with the lowest validation error.
+ A group of models whose predictions are combined; a random forest averages many diverse trees, whose weakly correlated errors partly cancel out.

## 118. How does grid search with cross-validation work, and how many times does it train the model?
Type: foundation

Grid search automates hyperparameter tuning. You list the hyperparameters to tune and the values to try for each; it evaluates every possible combination with cross-validation and keeps the combination with the best mean validation score.

Counting the work, with the chapter's example:
- One grid has 3 values for the number of clusters and 3 for the forest's maximum features: 3 × 3 = 9 combinations.
- A second grid has 2 × 3 = 6 combinations.
- Total: 9 + 6 = 15 combinations, each trained 3 times for 3-fold cross-validation: 15 × 3 = 45 training runs.

Then:
- By default the best combination is retrained on the whole training set, since more data will likely improve it.
- Because preprocessing sits in the same pipeline as the model, preprocessing hyperparameters are tuned together with model hyperparameters, which matters because they often interact.

In the chapter the tuned forest's mean validation RMSE fell from 47,038 (defaults) to 43,590.

Pages: 176-179 (Grid Search)

### Choices
+ It cross-validates every combination of the listed values; the number of training runs is the number of combinations times the number of folds.
- It cross-validates a fixed number of randomly sampled combinations; the number of training runs is that number times the number of folds.
- It cross-validates each hyperparameter separately, holding the others at their defaults; the number of runs is the sum of the list lengths.
- It evaluates every combination of the listed values once on the test set; the number of training runs equals the number of combinations.

## 17. When and why is RandomizedSearchCV preferable to GridSearchCV?

Grid search tries every combination you list. Randomized search evaluates a fixed number of combinations (its number of iterations), picking a random value for each hyperparameter at every iteration. For each hyperparameter you provide a list of values or a probability distribution to sample from. It is often preferable, especially when the search space is large:

- More distinct values per hyperparameter for the same budget: a 3 × 3 grid costs 9 runs but tries only 3 values of each hyperparameter, while 9 random iterations can try 9 values of each. Over 1,000 iterations, a continuous hyperparameter gets 1,000 different values.
- Unimportant hyperparameters cost nothing: adding one with 10 values makes a grid search 10 times longer; adding it to a randomized search makes no difference to the cost.
- You set the budget: 6 hyperparameters with 10 values each force a grid to train a million times, while randomized search runs for whatever number of iterations you choose.

Figure: grid_vs_random_search.svg | Same budget of 9 runs: the grid tries 3 distinct values per hyperparameter, random sampling tries 9

Halving searches go further: train many candidates with limited resources (by default, a small part of the training set), keep only the best, and give the survivors more resources in each round.

Pages: 179-180 (Randomized Search)

### Choices
- When the search space is small; it tries every combination exactly once, so it is guaranteed to find the best one in fewer runs than a grid.
- When the search space is large; it first tries all candidates on a small part of the training set and keeps only the best for later rounds.
+ When the search space is large; it runs a number of iterations you choose, tries many more distinct values of each hyperparameter, and unimportant ones cost nothing.
- When the search space is large; it runs a number of iterations you choose, and tunes each hyperparameter in turn while the others stay fixed.

## 119. How can a trained random forest tell you which features matter, and what can you do with that?
Type: foundation

After training, a random forest exposes a relative importance score for every input feature, indicating how much each one contributes to making accurate predictions. The scores are fractions that add up to 1. Pair them with the preprocessing step's output feature names and sort them.

In the chapter the log of the median income comes first (about 0.19), followed by the inland category, the bedrooms ratio, rooms per house and people per house, and several cluster similarity features. The other ocean proximity categories score close to 0.

What to do with this:
- Try dropping the least useful features. Scikit-Learn's SelectFromModel transformer automates it: when fitted, it trains a model (typically a random forest), reads its feature importances and keeps the most useful features; on transform it drops the others.
- Look at the specific errors the system makes and ask what would fix them: an extra feature, removing an uninformative one, cleaning outliers.
- Check that the model works well on each category of districts and not only on average, by evaluating it on subsets of the validation set.

Pages: 180-182 (Analyzing the Best Models and Their Errors)

### Choices
- It reports each feature's correlation coefficient with the target; features with a negative correlation can then be dropped.
- It reports the learned weight that multiplies each feature; features with the largest raw values can then be rescaled.
+ It reports a relative importance score per feature; the least useful features can then be dropped, for example with SelectFromModel.
- It reports the number of missing values per feature; the features with the most gaps can then be imputed.

## 120. What is a 95% confidence interval for the generalization error, and how does bootstrapping produce one?
Type: foundation

The RMSE measured on the test set is a point estimate: a single number computed from one finite sample. A different test set would have given a slightly different number. A 95% confidence interval is a range built so that, 95% of the time, the procedure captures the true generalization error. It tells you how precise the point estimate is.

Why you need it: if the new model's point estimate is only 0.1% better than the model in production, the interval shows whether that difference could be luck.

Bootstrapping builds the interval from the test results alone:

1. Compute the squared error of every test instance.
2. Draw a new sample of the same size from those squared errors at random, with replacement (so some repeat and some are left out), and compute its RMSE.
3. Repeat many times to get many RMSE values.
4. Read the interval off the spread of those values.

In the chapter the test RMSE is 41,445 and the interval runs from 39,521 to 43,702.

Pages: 182 (Evaluate Your System on the Test Set)

### Choices
- The range between the best and worst cross-validation fold scores; bootstrapping retrains the model on each fold to obtain them.
+ A range that says how precise the test-set estimate is; bootstrapping resamples the test errors with replacement many times and recomputes the metric.
- A range that contains 95% of the individual prediction errors; bootstrapping sorts the test errors and discards the largest 5%.
- The range of test scores across hyperparameter combinations; bootstrapping samples combinations at random and evaluates each one.

## 18. How should you evaluate your final model on the test set, and what must you resist doing afterwards?

Evaluate once, at the very end. Feed the test set's features to the final pipeline: it transforms them with the preprocessing fitted on the training set (nothing is refitted on test data) and predicts. Compare the predictions with the test labels to get the RMSE. In the chapter that is 41,445.

A single number may not be convincing, say if it is barely better than the model already in production, so also compute a 95% confidence interval for it, for example by bootstrapping the squared errors. Here it runs from 39,521 to 43,702.

What to expect: after heavy hyperparameter tuning, the test score is usually slightly worse than the cross-validation score, because the system ended up fine-tuned to the validation data.

What to resist: tweaking the hyperparameters to make the test number look better. Any gain obtained that way is fitted to the test set and is unlikely to generalize to new data, and the test set would stop being an honest estimate.

Pages: 182-183 (Evaluate Your System on the Test Set)

### Choices
- Evaluate after every round of tuning and keep the best round; resist using cross-validation afterwards, since the test score replaces it.
- Evaluate once at the end after refitting the preprocessing on the test set; resist reporting a confidence interval, since the point estimate is exact.
- Evaluate once at the end and expect a score better than in cross-validation; resist retraining on the full training set afterwards.
+ Evaluate once at the end, ideally with a confidence interval; resist tuning hyperparameters to improve the test score, since such gains would not generalize.

## 121. Your first model, a linear regression, has an RMSE of 68,973 on the training set itself, where most districts' values lie between 120,000 and 265,000. What does this tell you, and what are your options?
Type: scenario

Reasoning:

1. The error is measured on the training set, the data the model was fitted to. A model has every advantage there.
2. A typical error of about 69,000 is large next to values mostly between 120,000 and 265,000.
3. A model that cannot do well even on its own training data is underfitting: either the features do not carry enough information, or the model is not powerful enough to use them.

The three standard fixes for underfitting, and which apply:

- Reduce the constraints on the model. Not available: this linear regression is not regularized, so there is nothing to loosen.
- Feed it better features. Possible.
- Select a more powerful model. The chapter tries this first, with a decision tree that can capture nonlinear relationships.

What would not help: gathering more data, or evaluating on the test set. Also note that no validation is needed to spot underfitting, since the training error alone shows it; it is overfitting that hides behind a good training score.

Pages: 171-172 (Train and Evaluate on the Training Set)

### Choices
- The model is overfitting, since it was scored on its own training data; regularize it or gather more training data.
- The model is fine, since an RMSE is always large in dollar terms; move straight to evaluating it on the test set.
+ The model is underfitting, since it errs badly even on its own training data; try a more powerful model or better features.
- The model is underfitting, since it errs badly even on its own training data; add regularization or gather more training data.

## 122. A colleague standardizes the entire dataset with one fit_transform() call, then splits it into training and test sets and cross-validates on the training part. What is wrong, and how do you fix it?
Type: scenario

What is wrong: the scaler's mean and standard deviation were computed from all the rows, including those that later became the test set and those that serve as validation folds. Information about data the model is supposed to never have seen has leaked into the training features.

Consequences, step by step:

1. Every evaluation, cross-validation and test alike, is done on data that influenced the preprocessing, so the scores are optimistic. With plain scaling the effect is often small; with steps that learn more (imputation, feature selection, anything using the target) it can be large.
2. It does not match production, where new data arrives after fitting and can only be transformed with statistics learned earlier.

The fix:

1. Split first. The test set is put aside before any fitting.
2. Put the scaler and the model in one pipeline and cross-validate the pipeline. In each round the scaler is then fitted on the training folds only and merely applied to the validation fold.
3. At the end, the pipeline fitted on the full training set transforms the test set without refitting.

Pages: 126, 154, 166-167 (Create a Test Set; Feature Scaling and Transformation; Transformation Pipelines)

### Choices
+ The scaler learned its statistics from test and validation rows, which leaks information; split first and put the scaler in a pipeline so it is fitted on training data only.
- The scaler was applied before the split, which changes the row order; split first and fit a separate scaler on each of the two sets.
- The scaler should have been min-max scaling, which has a fixed range; rescale the whole dataset to 0–1 and then split it.
- The scaler learned its statistics from test and validation rows, which leaks information; keep it as is, but stratify the split to cancel the leak.

## 123. A model trained on features made with pd.get_dummies() crashes in production: today's batch has only INLAND and NEAR BAY districts, and one new value, "<2H OCEAN". Explain the failure and the fix.
Type: scenario

The failure: get_dummies() builds its columns from whatever categories appear in the data it is handed, and remembers nothing.

1. At training time it saw five categories and produced five columns.
2. Today's batch has two known categories, so those produce two columns, and the unknown value produces a third, brand-new column.
3. The model expects exactly the five training columns in the training order. It receives three, one of which it has never seen. A model must be fed exactly the same features in production as in training: no more, no less.

The fix: use an estimator that learns the categories once. OneHotEncoder records the categories during fit() on the training set, and its transform() always outputs one column per learned category, in the same order, whatever the batch contains.

For the unknown value, choose a policy:
- Default: raise an error, which makes the problem visible.
- Or set it to ignore unknown categories, in which case the new value is encoded as all zeros.

Either way, a new category appearing is a signal that the input data is changing and that retraining may be needed.

Pages: 152-153 (Handling Text and Categorical Attributes)

### Choices
- get_dummies() outputs a sparse matrix the model cannot read; convert the batch to a dense array before predicting.
- get_dummies() numbers categories as integers, so new values shift the numbering; sort the categories alphabetically before encoding.
- get_dummies() standardizes the dummy columns per batch, so the scale changes; fit a scaler on the training dummies and reuse it.
+ get_dummies() makes columns from whatever the batch contains, so the feature set changes; use a OneHotEncoder fitted on training data, with a policy for unknown categories.

## 124. A grid search over n_clusters in [5, 8, 10, 15] returns 15 as the best value. Are you done tuning that hyperparameter?
Type: scenario

No. The winner sits on the edge of the range you searched.

Reasoning:

1. A grid search can only return one of the values you listed. Best here means best of those four.
2. If the score kept improving as the value went 5, 8, 10, 15, nothing suggests the improvement stops exactly at 15. The true optimum may lie beyond it.
3. When the best value is in the interior of the range, with worse scores on both sides, you have evidence of a peak. On the boundary you have none.

What to do: search again with higher values (for example 15, 20, 30, 50) and see whether the score continues to improve. Repeat until the best value is no longer at an edge.

Two related points from the chapter:
- Hyperparameters interact: a larger number of clusters may call for a larger maximum-features setting in the forest, so search them together.
- A randomized search over a wide range (the chapter samples the number of clusters between 3 and 50) avoids having to guess the right handful of values up front.

Pages: 177-180 (Grid Search; Randomized Search)

### Choices
- Yes: the grid search evaluated every listed value with cross-validation, so 15 is the optimum for this hyperparameter.
+ No: the best value is at the edge of the searched range, so the score may keep improving; search again with higher values.
- No: the best value is the largest one, which signals overfitting; search again with values below 5.
- Yes: larger values would only add features and slow down training, so the largest listed value is the safe choice.

## 125. A random forest has an RMSE of about 17,551 on the training set and about 47,038 in 10-fold cross-validation. A single decision tree scored about 66,574 in cross-validation. How do you read these numbers, and what next?
Type: scenario

Read the two comparisons separately.

1. Forest versus tree, both in cross-validation: 47,038 against 66,574. Compared on unseen folds, the forest is much better. It is the more promising model.
2. Forest on training data versus forest in cross-validation: 17,551 against 47,038. The error on data it has seen is far lower than on data it has not. A large gap between training and validation error means overfitting: there is still quite a lot of it.

Both are true at once: a model can be the best available and still overfit.

Never compare the forest's training RMSE (17,551) with another model's validation RMSE; training scores flatter every model.

What next:
- To reduce the overfitting: simplify the model, constrain (regularize) it, or get a lot more training data.
- Before investing in that, try several other kinds of models quickly, without much tuning, and shortlist the two to five most promising.
- Then fine-tune the shortlist's hyperparameters with cross-validation.

Pages: 175-176 (Better Evaluation Using Cross-Validation)

### Choices
- The forest is underfitting, since its validation error is high; use a more powerful model and reduce any regularization.
- The forest's true error is about 17,551, since that was measured on the most data; the cross-validation figure is pessimistic.
- The forest is worse than the tree, since its training error is not zero; go back to the decision tree and tune it.
+ The forest beats the tree on unseen data but still overfits, given the gap to its training error; simplify or regularize it, or get more data.

## 126. To tame a heavy-tailed target you train a model on the logarithm of the house price. Its predictions come out around 12, and the RMSE against the true prices is about 200,000. Is the model useless?
Type: scenario

No. The numbers point to a missing step, not a bad model.

Reasoning:

1. The model was trained on log prices, so it predicts log prices. The natural logarithm of 160,000 is about 12, so outputs near 12 are exactly what a working model would produce.
2. The RMSE compared those log-scale predictions with prices in dollars. A prediction of 12 against a true value of 200,000 gives an error of nearly 200,000 for every district. The metric is measuring the mismatch of scales.

The fix: apply the inverse transformation to every prediction before using or scoring it. For a logarithm that is the exponential. Then compute the RMSE in dollars.

How to avoid the mistake altogether: wrap the model and the target transformation in a TransformedTargetRegressor. You fit it on the original prices; it trains the inner model on transformed targets and automatically inverse-transforms its predictions.

If the target had been standardized instead, the symptom would be predictions near 0, and the cure the scaler's inverse transformation.

Pages: 158-159 (Feature Scaling and Transformation)

### Choices
- Yes: an RMSE that large means the logarithm destroyed the information in the target; train on the raw prices instead.
- No: the inputs were left on their original scale; take the logarithm of every input feature so that they match the target.
- No: the RMSE is the wrong metric for a transformed target; report the R² of the log-scale predictions against the raw prices.
+ No: the model predicts log prices, so the predictions must be passed through the exponential before being compared with real prices.
