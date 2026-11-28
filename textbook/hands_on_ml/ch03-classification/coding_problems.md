# Chapter 3 — Classification

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problems 7 to 11 are the book's four
end-of-chapter exercises (the spam classifier is split into two parts), with
the author's solutions from the end of his chapter 3 notebook, condensed into
standalone scripts. Problems 1, 3 and 6 were flashcards (additional cards 3,
8 and 18) that asked for code; their explanations are kept in the Solution
text. Problems 2, 4 and 5 are ours, with our solutions: they implement by
hand the metrics and the multiclass strategy that the chapter gets from
library calls. No book exercise was left out. The small problems use only the
first 10,000 (or 5,000) MNIST images so they run in seconds, which is why
their numbers differ a little from the book's.

## 1. Stratified k-fold cross-validation by hand
Source: flashcard a3
Solution: ours

When you need more control than cross_val_score() offers, you write the
cross-validation loop yourself. The Starter loads the first 10,000 MNIST
images, builds the 5-detector target y_train_5 and an SGDClassifier. Using
StratifiedKFold with 3 splits, write the loop: for each fold, train a fresh
copy of the classifier on the training folds, predict the held-out fold, and
print that fold's accuracy together with the share of 5s in the held-out
fold. Then print what cross_val_score gives with cv=3 and accuracy scoring;
the three numbers must match yours.

### Starter
```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:10_000], mnist.target[:10_000]
y_train_5 = (y_train == "5")  # labels are strings
sgd_clf = SGDClassifier(random_state=42)
```

### Hints
1. Import clone from sklearn.base, and StratifiedKFold and cross_val_score
   from sklearn.model_selection.
2. Create a StratifiedKFold with 3 splits. No shuffling is needed because
   MNIST is already shuffled; otherwise you would pass shuffle=True.
3. Loop over the (train_index, test_index) pairs that its split method
   yields when given X_train and y_train_5. It yields arrays of row indices,
   not data, and it needs the labels to keep the class ratio in every fold.
4. Inside the loop, clone the classifier so each fold starts from an unfitted
   copy with the same hyperparameters and the original stays untouched.
5. Index X_train and y_train_5 with train_index to get the training folds,
   and with test_index to get the held-out fold.
6. Fit the clone on the training folds and predict the held-out fold.
7. Count the correct predictions, divide by the number of predictions, and
   print that accuracy along with the mean of the held-out labels (the share
   of 5s).
8. After the loop, print cross_val_score for the same classifier and data
   with cv=3 and scoring="accuracy".

### Solution
StratifiedKFold produces folds that each keep a representative ratio of every
class (about 8.6% of 5s in each fold here), and its split() method yields
index arrays rather than data. clone() creates a fresh, unfitted copy with the
same hyperparameters, so each fold trains from scratch and the original
estimator stays untouched. Each iteration trains on the other folds, predicts
the held-out fold, and prints that fold's accuracy.

For a classifier, cross_val_score with an integer cv uses exactly this
StratifiedKFold without shuffling, so the numbers are identical. Accuracies
above 93% look good but mean little here: only about 9% of the images are 5s,
so always answering "not 5" would already score about 91%.

```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:10_000], mnist.target[:10_000]
y_train_5 = (y_train == "5")  # labels are strings
sgd_clf = SGDClassifier(random_state=42)

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_score

skfolds = StratifiedKFold(n_splits=3)  # add shuffle=True if not shuffled yet
for train_index, test_index in skfolds.split(X_train, y_train_5):
    clone_clf = clone(sgd_clf)
    X_train_folds = X_train[train_index]
    y_train_folds = y_train_5[train_index]
    X_test_fold = X_train[test_index]
    y_test_fold = y_train_5[test_index]

    clone_clf.fit(X_train_folds, y_train_folds)
    y_pred = clone_clf.predict(X_test_fold)
    n_correct = sum(y_pred == y_test_fold)
    print(n_correct / len(y_pred), "| share of 5s:", y_test_fold.mean().round(4))

print(cross_val_score(sgd_clf, X_train, y_train_5, cv=3, scoring="accuracy"))
```

Expected output: fold accuracies 0.9637, 0.9613 and 0.9313, each with a share
of 5s of about 0.086, then the same three accuracies from cross_val_score.

## 2. Confusion matrix, precision, recall and F1 from scratch
Source: ours
Solution: ours

The Starter loads the first 10,000 MNIST images and gets clean
(out-of-sample) predictions y_train_pred for the 5-detector with
cross_val_predict. Both y_train_5 and y_train_pred are boolean arrays. Using
only NumPy, count the true negatives, false positives, false negatives and
true positives, arrange them as the 2×2 confusion matrix in Scikit-Learn's
layout, and compute precision, recall and the F1 score from those counts.
Print the matrix and the three metrics, then assert that all four agree with
confusion_matrix, precision_score, recall_score and f1_score.

### Starter
```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:10_000], mnist.target[:10_000]
y_train_5 = (y_train == "5")  # labels are strings
sgd_clf = SGDClassifier(random_state=42)

from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import cross_val_predict

y_train_pred = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3)
```

### Hints
1. A true negative is an instance that is actually negative and predicted
   negative. With boolean arrays, combine "not actual" and "not predicted"
   with the elementwise and operator, and sum the result.
2. Do the same for the other three cells: false positives (not actual, but
   predicted), false negatives (actual, not predicted), true positives
   (actual and predicted).
3. Build the matrix with rows for actual classes and columns for predicted
   classes, negative class first: the first row is TN then FP, the second row
   is FN then TP.
4. Precision is TP divided by everything predicted positive (TP + FP).
5. Recall is TP divided by everything actually positive (TP + FN).
6. F1 is the harmonic mean of the two: 2 × precision × recall divided by
   their sum.
7. Print the matrix and the metrics.
8. Check the matrix against confusion_matrix(y_train_5, y_train_pred) with
   np.array_equal, and each metric against its Scikit-Learn function with
   np.isclose. The true labels always come first in those calls.

### Solution
Each row of the confusion matrix is an actual class and each column a
predicted class, so the first row holds the non-5s (true negatives, then
false positives) and the second row the 5s (false negatives, then true
positives). Precision asks "when it claims a 5, how often is it right?" and
recall asks "what share of the 5s does it find?". The harmonic mean gives
much more weight to the lower of the two, so F1 is only high when both are.

On these 10,000 images the classifier is 95% accurate, yet its precision is
only 69%: nearly a third of its "5" claims are wrong. That is the gap
accuracy hides on a skewed dataset.

```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:10_000], mnist.target[:10_000]
y_train_5 = (y_train == "5")  # labels are strings
sgd_clf = SGDClassifier(random_state=42)

from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import cross_val_predict

y_train_pred = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3)

tn = np.sum(~y_train_5 & ~y_train_pred)
fp = np.sum(~y_train_5 & y_train_pred)
fn = np.sum(y_train_5 & ~y_train_pred)
tp = np.sum(y_train_5 & y_train_pred)
cm = np.array([[tn, fp], [fn, tp]])
print(cm)

precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
print(f"precision {precision:.4f}, recall {recall:.4f}, F1 {f1:.4f}")

assert np.array_equal(cm, confusion_matrix(y_train_5, y_train_pred))
assert np.isclose(precision, precision_score(y_train_5, y_train_pred))
assert np.isclose(recall, recall_score(y_train_5, y_train_pred))
assert np.isclose(f1, f1_score(y_train_5, y_train_pred))
print("matches Scikit-Learn")
```

Expected output: [[8819 318] [161 702]], precision 0.6882, recall 0.8134, F1
0.7456, matches Scikit-Learn.

## 3. Choose a decision threshold for 90% precision
Source: flashcard a8
Solution: ours

Walk through choosing a decision threshold that achieves 90% precision. With
the 5-detector from the Starter (SGDClassifier, first 10,000 MNIST images),
get out-of-sample decision scores for every training image with 3-fold
cross-validation, compute precision and recall for every possible threshold,
and find the lowest threshold that gives at least 90% precision. Print the
lengths of the three arrays returned by the curve function, the threshold,
and the precision and recall of the predictions made with that threshold.

### Starter
```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:10_000], mnist.target[:10_000]
y_train_5 = (y_train == "5")  # labels are strings
sgd_clf = SGDClassifier(random_state=42)
```

### Hints
1. Import precision_recall_curve, precision_score and recall_score from
   sklearn.metrics, and cross_val_predict from sklearn.model_selection.
2. Call cross_val_predict with cv=3 and method="decision_function", so it
   returns each instance's score instead of its predicted class.
3. Pass the true labels and the scores to precision_recall_curve. It returns
   three arrays: precisions, recalls and thresholds (in increasing order).
4. Print the three lengths: the first two have one more element than the
   thresholds.
5. Build the boolean array "precision is at least 0.90" and call argmax on
   it. argmax returns the first index of the maximum, so on a boolean array
   it gives the index of the first True.
6. Look up the threshold at that index.
7. Make predictions by hand, without calling predict: an instance is positive
   when its score is greater than or equal to the threshold.
8. Print precision_score and recall_score for those predictions.

### Solution
Get out-of-sample decision scores instead of predictions, compute precision
and recall for every threshold, and take the lowest threshold that reaches
90% precision. argmax() on a boolean array returns the first index of the
maximum, i.e., the first True. precision_recall_curve() appends a final
precision of 1 and recall of 0 (an infinite threshold), so precisions and
recalls have one more element than thresholds; drop it with [:-1] when
plotting them against thresholds.

Then check what it costs: raising the threshold from the default 0 pushed
precision from 69% to 90%, but recall fell from 81% to about 64% (on the full
training set in the book it falls to about 48%). If someone asks for 99%
precision, ask "at what recall?"

```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:10_000], mnist.target[:10_000]
y_train_5 = (y_train == "5")  # labels are strings
sgd_clf = SGDClassifier(random_state=42)

from sklearn.metrics import (precision_recall_curve, precision_score,
                             recall_score)
from sklearn.model_selection import cross_val_predict

y_scores = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3,
                             method="decision_function")
precisions, recalls, thresholds = precision_recall_curve(y_train_5, y_scores)
print(len(precisions), len(recalls), len(thresholds))

idx_for_90_precision = (precisions >= 0.90).argmax()  # index of first True
threshold_for_90_precision = thresholds[idx_for_90_precision]
print("threshold:", threshold_for_90_precision)

y_train_pred_90 = (y_scores >= threshold_for_90_precision)
print("precision:", precision_score(y_train_5, y_train_pred_90))
print("recall:", recall_score(y_train_5, y_train_pred_90))
```

Expected output: 10001 10001 10000, a threshold of about 80,999, precision ≈
0.901 and recall ≈ 0.643.

## 4. ROC curve and AUC from scratch
Source: ours
Solution: ours

The Starter computes out-of-sample decision scores y_scores for the
5-detector on the first 10,000 MNIST images. Using only NumPy, write
my_roc_curve(y_true, scores) that returns the false positive rate and true
positive rate at every possible threshold, starting from the point (0, 0).
Compute the area under your curve with the trapezoid rule and print it next
to roc_auc_score's value; they must agree. Also print the TPR at the first
point where the FPR reaches 1%, and plot your curve over Scikit-Learn's
roc_curve output with the diagonal of a random classifier.

### Starter
```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:10_000], mnist.target[:10_000]
y_train_5 = (y_train == "5")  # labels are strings
sgd_clf = SGDClassifier(random_state=42)

from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_predict

y_scores = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3,
                             method="decision_function")
```

### Hints
1. Lowering the threshold one instance at a time is the same as walking
   through the instances from the highest score to the lowest. So first get
   the order that sorts the scores in decreasing order (argsort of the
   negated scores) and reorder the true labels with it.
2. The cumulative sum of the sorted labels gives the number of true
   positives when the threshold sits just below each instance. The
   cumulative sum of the negated labels gives the false positives.
3. Divide the true positive counts by their last value (the total number of
   positives) to get the TPR, and the false positive counts by their last
   value (the total number of negatives) to get the FPR.
4. Prepend a 0 to both arrays so the curve starts at (0, 0), the threshold
   above every score. Return FPR and TPR.
5. The area under the curve is a sum of trapezoids: for each pair of
   consecutive points, the width (difference in FPR) times the average of the
   two TPR values.
6. Print your area and roc_auc_score(y_train_5, y_scores).
7. Find the first index where the FPR is at least 0.01 (argmax on the boolean
   array) and print the FPR and TPR there.
8. Plot TPR against FPR, then the arrays from roc_curve as a dashed line, and
   the diagonal from (0, 0) to (1, 1). Label the axes.

### Solution
The ROC curve plots the true positive rate (recall) against the false
positive rate (the share of negatives wrongly flagged as positive) for every
threshold. Sorting by decreasing score turns "every threshold" into a single
pass: each step down the sorted list admits one more instance as positive,
which is either one more true positive (the curve moves up) or one more false
positive (the curve moves right). The trapezoid sum is exact because the
curve is made of straight segments.

The AUC is 0.96, which looks excellent, while problem 2 showed 69% precision
for the same classifier. That is the chapter's warning: when the positive
class is rare, the FPR stays small even with many false positives, so prefer
the precision/recall curve in that case. Scikit-Learn's roc_curve drops
points that lie on a straight line, so it returns fewer points but the same
curve.

```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:10_000], mnist.target[:10_000]
y_train_5 = (y_train == "5")  # labels are strings
sgd_clf = SGDClassifier(random_state=42)

from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_predict

y_scores = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3,
                             method="decision_function")

def my_roc_curve(y_true, scores):
    order = np.argsort(-scores)          # highest score first
    y_sorted = y_true[order]
    tps = np.cumsum(y_sorted)            # true positives above each cut
    fps = np.cumsum(~y_sorted)           # false positives above each cut
    tpr = np.concatenate([[0.], tps / tps[-1]])
    fpr = np.concatenate([[0.], fps / fps[-1]])
    return fpr, tpr

fpr, tpr = my_roc_curve(y_train_5, y_scores)
auc = np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2)  # trapezoids
print("my AUC:     ", auc)
print("sklearn AUC:", roc_auc_score(y_train_5, y_scores))

# TPR (recall) at the first point where the FPR reaches 1%
idx = (fpr >= 0.01).argmax()
print(f"at FPR {fpr[idx]:.4f}, TPR is {tpr[idx]:.4f}")

import matplotlib.pyplot as plt
plt.plot(fpr, tpr, label="by hand")
sk_fpr, sk_tpr, _ = roc_curve(y_train_5, y_scores)
plt.plot(sk_fpr, sk_tpr, "--", label="roc_curve()")
plt.plot([0, 1], [0, 1], "k:", label="random classifier")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate (recall)")
plt.legend()
```

Expected output: my AUC and sklearn AUC both 0.96243952777..., then at FPR
0.0101, TPR is 0.6918, and a plot where the two curves overlap.

## 5. One-versus-the-rest multiclass classification by hand
Source: ours
Solution: ours

Build a 10-class digit classifier out of binary classifiers yourself. Load
MNIST, scale the pixels to 0-1, train on the first 5,000 images and validate
on the next 2,000. Train one SGDClassifier(random_state=42) per digit class
(that class versus the rest), stack their decision scores into a 2,000 × 10
array, and predict the class with the highest score. Print the shape of the
score array and your accuracy on the validation images. Then fit
OneVsRestClassifier(SGDClassifier(random_state=42)) on the same data and
print its number of estimators, its accuracy, and whether its predictions are
identical to yours.

### Starter
```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import OneVsRestClassifier

mnist = fetch_openml("mnist_784", as_frame=False)
X = mnist.data / 255.0  # scale pixels to 0-1 so SGD converges quickly
X_train, y_train = X[:5000], mnist.target[:5000]
X_val, y_val = X[5000:7000], mnist.target[5000:7000]
```

### Hints
1. Get the sorted array of distinct labels with np.unique. The labels are
   strings, '0' to '9'. Keep this array: it maps a column index back to a
   label.
2. Loop over the classes. For each one create a new SGDClassifier with
   random_state 42 and fit it on X_train with the boolean target "label
   equals this class". Collect the ten fitted detectors in a list.
3. Call decision_function on the validation images for each detector and
   stack the ten 1D results as columns (np.column_stack), giving one row per
   image and one column per class.
4. For each row take the argmax (the detector that is most confident) and
   use it to index the classes array, which turns column numbers into labels.
5. Print the score array's shape and the mean of "prediction equals true
   label".
6. Create a OneVsRestClassifier wrapping an SGDClassifier with the same
   random_state, and fit it on the multiclass labels directly.
7. Print the length of its estimators_ attribute, its accuracy on the
   validation images, and np.array_equal between its predictions and yours.

### Solution
One-versus-the-rest trains one binary classifier per class, N in total, and
predicts the class whose classifier outputs the highest decision score. That
is all OneVsRestClassifier does, which is why the predictions match exactly
(same seed, same binary targets). The classes array matters: the best column
index has to be mapped back to a label through the sorted list of classes,
exactly like a fitted classifier's classes_ attribute; index and label only
coincide by luck with digits.

The alternative, one-versus-one, would train one classifier per pair of
classes (45 here), each on only the images of its two classes, and predict
the class that wins the most duels. Scikit-Learn picks a strategy
automatically when you give a binary-only classifier a multiclass target:
OvR for SGDClassifier, OvO for SVC.

```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import OneVsRestClassifier

mnist = fetch_openml("mnist_784", as_frame=False)
X = mnist.data / 255.0  # scale pixels to 0-1 so SGD converges quickly
X_train, y_train = X[:5000], mnist.target[:5000]
X_val, y_val = X[5000:7000], mnist.target[5000:7000]

classes = np.unique(y_train)  # sorted: '0', '1', ..., '9'
detectors = []
for cls in classes:
    clf = SGDClassifier(random_state=42)
    clf.fit(X_train, y_train == cls)  # this class versus the rest
    detectors.append(clf)

# One column of decision scores per class, shape (2000, 10)
scores = np.column_stack([clf.decision_function(X_val) for clf in detectors])
y_pred = classes[scores.argmax(axis=1)]
print("scores shape:", scores.shape)
print("by-hand OvR accuracy:", (y_pred == y_val).mean())

ovr_clf = OneVsRestClassifier(SGDClassifier(random_state=42))
ovr_clf.fit(X_train, y_train)
print("number of estimators:", len(ovr_clf.estimators_))
print("OneVsRestClassifier accuracy:", (ovr_clf.predict(X_val) == y_val).mean())
print("same predictions:", np.array_equal(y_pred, ovr_clf.predict(X_val)))
```

Expected output: scores shape: (2000, 10), by-hand OvR accuracy: 0.876,
number of estimators: 10, OneVsRestClassifier accuracy: 0.876, same
predictions: True.

## 6. Train and evaluate a multilabel classifier
Source: flashcard a18
Solution: ours

Train a classifier that outputs two binary labels per digit image: whether
the digit is large (7, 8 or 9) and whether it is odd. Use the first 10,000
MNIST images and a KNeighborsClassifier. Print the shape of the multilabel
target, the prediction for the first training image (a 5), and then evaluate
with 3-fold cross-validated predictions: print the F1 score averaged over the
two labels with average="macro" and with average="weighted".

### Starter
```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsClassifier

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:10_000], mnist.target[:10_000]
some_digit = X_train[0]  # a 5
```

### Hints
1. The labels are strings. Build the "large" label by comparing them with the
   string "7" (single digits compare correctly as strings).
2. Build the "odd" label by converting the labels to small integers and
   testing the remainder of a division by 2.
3. Put the two boolean arrays side by side as the columns of one 2D target
   (np.c_ does this) and print its shape.
4. Create a KNeighborsClassifier, which supports multilabel targets natively
   (not all classifiers do), and fit it on the images and the 2D target.
5. Predict some_digit, wrapped in a list because predict expects a batch.
   You get one row with two booleans.
6. Get out-of-sample predictions for the whole training set with
   cross_val_predict and cv=3, passing the 2D target.
7. Print f1_score of the 2D target against those predictions with
   average="macro", then with average="weighted".

### Solution
Build a 2D target with one column per binary label, and use a classifier that
supports multilabel classification natively (not all do), such as
KNeighborsClassifier. The prediction for a 5 is [[False, True]]: not large,
odd.

The right metric depends on the project. A common approach computes a binary
metric for each label and averages it: average="macro" treats all labels as
equally important, while average="weighted" weights each label by its support
(the number of instances that have it), useful when, say, Alice appears in far
more photos than Bob. For a classifier without native multilabel support
(like SVC) you would train one model per label, or link them with a
ClassifierChain.

```python
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsClassifier

mnist = fetch_openml("mnist_784", as_frame=False)
X_train, y_train = mnist.data[:10_000], mnist.target[:10_000]
some_digit = X_train[0]  # a 5

y_train_large = (y_train >= "7")
y_train_odd = (y_train.astype("int8") % 2 == 1)
y_multilabel = np.c_[y_train_large, y_train_odd]
print(y_multilabel.shape)

knn_clf = KNeighborsClassifier()
knn_clf.fit(X_train, y_multilabel)
print(knn_clf.predict([some_digit]))  # [[False  True]]: not large, odd

y_train_knn_pred = cross_val_predict(knn_clf, X_train, y_multilabel, cv=3)
print("macro F1:", f1_score(y_multilabel, y_train_knn_pred, average="macro"))
print("weighted F1:", f1_score(y_multilabel, y_train_knn_pred,
                               average="weighted"))
```

Expected output: (10000, 2), [[False True]], macro F1 ≈ 0.9540, weighted F1 ≈
0.9572.

## 7. An MNIST classifier with over 97% accuracy
Source: book exercise 1
Solution: author

Try to build a classifier for the MNIST dataset that achieves over 97%
accuracy on the test set. Hint: the KNeighborsClassifier works quite well for
this task; you just need to find good hyperparameter values (try a grid
search on the weights and n_neighbors hyperparameters).

Concretely: print the test accuracy of a default KNeighborsClassifier trained
on the full training set as a baseline. Then grid-search weights in
["uniform", "distance"] and n_neighbors in [3, 4, 5, 6] with 5-fold
cross-validation on the first 10,000 training images only (to keep it fast),
print the best parameters and score, retrain the best model on the full
training set and print its test accuracy. It takes about a minute.

### Starter
```python
import numpy as np
from sklearn.datasets import fetch_openml

mnist = fetch_openml("mnist_784", as_frame=False)
X, y = mnist.data, mnist.target
X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]
```

### Hints
1. Import GridSearchCV and KNeighborsClassifier.
2. Fit a default KNeighborsClassifier on the full training set and print its
   score on the test set: that is the baseline to beat.
3. Write the parameter grid: one dictionary with the two weights options and
   the four n_neighbors values (8 combinations).
4. Create a GridSearchCV over a new KNeighborsClassifier with cv=5 and fit it
   on the first 10,000 training images and labels. The default scoring for a
   classifier is accuracy.
5. Print best_params_ and best_score_. The score is lower than the baseline
   only because each model saw 8,000 images instead of 60,000.
6. Take best_estimator_ and fit it again on the full training set.
7. Print the score on the test set (calling score on the grid search uses the
   refitted best estimator).

### Solution
This is the author's solution. A k-nearest neighbors classifier with default
hyperparameters already reaches 96.9% on the test set, very close to the
goal. The grid search, run on 10,000 images to save time, prefers 4 neighbors
with distance weighting (closer neighbors get a bigger vote). Its
cross-validation score of 94.4% is lower only because of the smaller training
set; retrained on all 60,000 images, the tuned model reaches 97.14%.

KNN has no real training step (fit just stores the images), so all the time
goes into predicting: every test image is compared with every training image.

```python
import numpy as np
from sklearn.datasets import fetch_openml

mnist = fetch_openml("mnist_784", as_frame=False)
X, y = mnist.data, mnist.target
X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]

from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

# Baseline: default hyperparameters
knn_clf = KNeighborsClassifier()
knn_clf.fit(X_train, y_train)
baseline_accuracy = knn_clf.score(X_test, y_test)
print("baseline accuracy:", baseline_accuracy)

# To speed up the search, train only on the first 10,000 images
param_grid = [{'weights': ["uniform", "distance"], 'n_neighbors': [3, 4, 5, 6]}]

knn_clf = KNeighborsClassifier()
grid_search = GridSearchCV(knn_clf, param_grid, cv=5)
grid_search.fit(X_train[:10_000], y_train[:10_000])
print("best params:", grid_search.best_params_)
print("best CV accuracy (10,000 images):", grid_search.best_score_)

# Train the best model again on the full training set
grid_search.best_estimator_.fit(X_train, y_train)
tuned_accuracy = grid_search.score(X_test, y_test)
print("tuned accuracy:", tuned_accuracy)
```

Expected output: baseline accuracy: 0.9688; best params: {'n_neighbors': 4,
'weights': 'distance'}; best CV accuracy (10,000 images): 0.9442; tuned
accuracy: 0.9714.

## 8. Data augmentation: shift the MNIST images
Source: book exercise 2
Solution: author

Write a function that can shift an MNIST image in any direction (left, right,
up, or down) by one pixel. You can use the shift() function from the
scipy.ndimage module: for example, shift(image, [2, 1], cval=0) shifts the
image two pixels down and one pixel to the right. Then, for each image in the
training set, create four shifted copies (one per direction) and add them to
the training set. Finally, train your best model on this expanded training
set and measure its accuracy on the test set. You should observe that your
model performs even better now! This technique of artificially growing the
training set is called data augmentation or training set expansion.

Concretely: the best model is the one from book exercise 1, a
KNeighborsClassifier with n_neighbors=4 and weights="distance", which scored
0.9714 on the test set. Print the shape of the augmented training set, the
new test accuracy, and the relative change in error rate compared with
0.9714. This one is heavy: 300,000 training images, about 1 to 3 minutes and
roughly 4 GB of memory. The target is a test accuracy above 97.5%.

### Starter
```python
import numpy as np
from sklearn.datasets import fetch_openml

mnist = fetch_openml("mnist_784", as_frame=False)
X, y = mnist.data, mnist.target
X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]
```

### Hints
1. Import shift from scipy.ndimage and KNeighborsClassifier.
2. Write shift_image(image, dx, dy): reshape the flat 784-pixel image to
   28 × 28, call shift with the offsets in [dy, dx] order (rows first) and
   cval=0 so the pixels that enter the frame are blank, then flatten it back.
3. Start two Python lists holding all the original training images and
   labels.
4. Loop over the four one-pixel offsets (left, right, down, up), and inside
   it over every training image and its label: append the shifted image and
   the unchanged label.
5. Convert both lists to NumPy arrays and print the shape of the images: five
   times the original size.
6. Shuffle the augmented set with one random permutation of its indices
   (default_rng(seed=42)), applied to both images and labels; otherwise all
   the shifted copies would be grouped together.
7. Create the KNeighborsClassifier with the best hyperparameters from book
   exercise 1 and fit it on the augmented set.
8. Print its score on the (unshifted) test set.
9. Compute the error rate change: (1 − new accuracy) / (1 − old accuracy) − 1
   and print it as a percentage.

### Solution
This is the author's solution. Each training image yields four extra examples
that are still obviously the same digit, which teaches the model to tolerate
small shifts. KNN compares raw pixels, so it is quite sensitive to them; with
the shifted copies in the training set, a slightly off-center test digit now
has a close neighbor.

Accuracy rises from 97.14% to 97.63%. Half a percentage point may not sound
impressive, but it means the error rate dropped by 17%. Only the training set
is augmented; the test set stays untouched.

```python
import numpy as np
from sklearn.datasets import fetch_openml

mnist = fetch_openml("mnist_784", as_frame=False)
X, y = mnist.data, mnist.target
X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]

from scipy.ndimage import shift
from sklearn.neighbors import KNeighborsClassifier

def shift_image(image, dx, dy):
    image = image.reshape((28, 28))
    shifted_image = shift(image, [dy, dx], cval=0, mode="constant")
    return shifted_image.reshape([-1])

X_train_augmented = [image for image in X_train]
y_train_augmented = [label for label in y_train]

for dx, dy in ((-1, 0), (1, 0), (0, 1), (0, -1)):
    for image, label in zip(X_train, y_train):
        X_train_augmented.append(shift_image(image, dx, dy))
        y_train_augmented.append(label)

X_train_augmented = np.array(X_train_augmented)
y_train_augmented = np.array(y_train_augmented)
print(X_train_augmented.shape)

# Shuffle, or else all shifted images will be grouped together
rng = np.random.default_rng(seed=42)
shuffle_idx = rng.permutation(len(X_train_augmented))
X_train_augmented = X_train_augmented[shuffle_idx]
y_train_augmented = y_train_augmented[shuffle_idx]

# Best hyperparameters found in book exercise 1
knn_clf = KNeighborsClassifier(n_neighbors=4, weights="distance")
knn_clf.fit(X_train_augmented, y_train_augmented)
augmented_accuracy = knn_clf.score(X_test, y_test)
print("augmented accuracy:", augmented_accuracy)

tuned_accuracy = 0.9714  # book exercise 1's result without augmentation
error_rate_change = (1 - augmented_accuracy) / (1 - tuned_accuracy) - 1
print(f"error_rate_change = {error_rate_change:.0%}")
```

Expected output: (300000, 784), augmented accuracy: 0.9763,
error_rate_change = -17%.

## 9. Tackle the Titanic dataset
Source: book exercise 3
Solution: author

Tackle the Titanic dataset. You can download the data from
https://homl.info/titanic.tgz and unzip this tarball like you did for the
housing data in Chapter 2. This will give you two CSV files, train.csv and
test.csv, which you can load using pandas.read_csv(). The goal is to train a
classifier that can predict the Survived column based on the other columns.

Concretely: the Starter downloads the data to datasets/titanic. The test set
has no labels (it is meant for Kaggle), so evaluate with cross-validation.
Print the training set's info() and the counts of the Survived column. Build
a preprocessing ColumnTransformer: for the numerical attributes Age, SibSp,
Parch and Fare, impute the median and standardize; for the categorical
attributes Pclass, Sex and Embarked, impute the most frequent value and
one-hot encode. Train a RandomForestClassifier (100 trees, random_state=42),
print its first ten predictions on the test set, then print the mean 10-fold
cross-validation accuracy of the forest and of an SVC(gamma="auto"). Finally
print the survival rate by 15-year age bucket and by number of relatives
aboard (SibSp + Parch), as leads for feature engineering.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC

def load_titanic_data():
    tarball_path = Path("datasets/titanic.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/titanic.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as titanic_tarball:
            titanic_tarball.extractall(path="datasets", filter="data")
    return [pd.read_csv(Path("datasets/titanic") / filename)
            for filename in ("train.csv", "test.csv")]

train_data, test_data = load_titanic_data()
```

### Hints
1. Set PassengerId as the index of both DataFrames; it identifies a
   passenger and is not a feature.
2. Call info() on the training set to see which columns have missing values
   (Age, Cabin and Embarked), and print the value counts of Survived.
3. Build the numerical pipeline: a SimpleImputer with the median strategy
   followed by a StandardScaler.
4. Build the categorical pipeline: an OrdinalEncoder first (it turns the
   category strings into numbers and leaves missing values as NaN), then a
   SimpleImputer with the most_frequent strategy, then a OneHotEncoder with
   sparse_output=False.
5. Combine them in a ColumnTransformer: the numerical pipeline on Age, SibSp,
   Parch and Fare, the categorical one on Pclass, Sex and Embarked. Name,
   Ticket and Cabin are left out, so they are dropped.
6. Fit-transform the training data to get X_train, take the Survived column
   as y_train, and print X_train's shape.
7. Fit a RandomForestClassifier with 100 trees and random_state 42.
8. Transform (do not fit) the test data with the same preprocessing, predict,
   and print the first ten predictions.
9. Estimate the forest's accuracy with cross_val_score and cv=10, and print
   the mean.
10. Do the same for an SVC with gamma="auto".
11. Add an AgeBucket column: integer-divide Age by 15 and multiply by 15.
    Group by it and print the mean of Survived.
12. Add a RelativesOnboard column, the sum of SibSp and Parch, and print the
    mean of Survived per value the same way.

### Solution
This is the author's solution. About 19% of the ages are missing and are
replaced with the median age; Cabin is 77% empty and is ignored, as are Name
and Ticket, which would take real work to turn into useful numbers. Only 38%
of the passengers survived, which is close enough to 40% that accuracy is a
reasonable metric.

The random forest scores about 81.4% in 10-fold cross-validation and the SVC
about 82.5%, so the SVC looks a bit better. To go further you could compare
more models and tune them, and engineer features: the last two tables show
that survival varies a lot by age group (58% under 15) and by the number of
relatives aboard (only 30% of people travelling alone survived), so an age
bucket or a "travelling alone" category may help, as might the first letter
of the cabin or the titles found in the names.

```python
from pathlib import Path
import tarfile
import urllib.request

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC

def load_titanic_data():
    tarball_path = Path("datasets/titanic.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/titanic.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as titanic_tarball:
            titanic_tarball.extractall(path="datasets", filter="data")
    return [pd.read_csv(Path("datasets/titanic") / filename)
            for filename in ("train.csv", "test.csv")]

train_data, test_data = load_titanic_data()
train_data = train_data.set_index("PassengerId")
test_data = test_data.set_index("PassengerId")

# Quick look: Age, Cabin and Embarked have missing values; 38% survived
train_data.info()
print(train_data["Survived"].value_counts())

num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
cat_pipeline = Pipeline([
        ("ordinal_encoder", OrdinalEncoder()),
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("cat_encoder", OneHotEncoder(sparse_output=False)),
    ])

num_attribs = ["Age", "SibSp", "Parch", "Fare"]
cat_attribs = ["Pclass", "Sex", "Embarked"]

preprocess_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs),
    ])

X_train = preprocess_pipeline.fit_transform(train_data)
y_train = train_data["Survived"]
print(X_train.shape)

forest_clf = RandomForestClassifier(n_estimators=100, random_state=42)
forest_clf.fit(X_train, y_train)

# Predictions for the unlabeled test set (what you would upload to Kaggle)
X_test = preprocess_pipeline.transform(test_data)
y_pred = forest_clf.predict(X_test)
print("first test predictions:", y_pred[:10])

forest_scores = cross_val_score(forest_clf, X_train, y_train, cv=10)
print("random forest:", forest_scores.mean())

svm_clf = SVC(gamma="auto")
svm_scores = cross_val_score(svm_clf, X_train, y_train, cv=10)
print("SVC:", svm_scores.mean())

# Ideas for feature engineering: survival rate by age bucket and by
# number of relatives aboard
train_data["AgeBucket"] = train_data["Age"] // 15 * 15
print(train_data[["AgeBucket", "Survived"]].groupby(["AgeBucket"]).mean())
train_data["RelativesOnboard"] = train_data["SibSp"] + train_data["Parch"]
print(train_data[["RelativesOnboard", "Survived"]].groupby(
    ["RelativesOnboard"]).mean())
```

Expected output: 891 rows with Age (714 non-null), Cabin (204) and Embarked
(889) incomplete; 549 died and 342 survived; X_train shape (891, 12); random
forest: 0.8138; SVC: 0.8249; then the two survival-rate tables (0.577 for the
0-14 age bucket, 0.304 for passengers with no relatives aboard).

## 10. Spam classifier: load and parse the emails
Source: book exercise 4 (part 1 of 2)
Solution: author

Build a spam classifier (a more challenging exercise). Download examples of
spam and ham from Apache SpamAssassin's public datasets, unzip the datasets
and familiarize yourself with the data format, and split the data into a
training set and a test set. (Part 2 writes the data preparation pipeline and
trains the classifier.)

Concretely: the Starter has the author's download function, which fetches
20030228_easy_ham.tar.bz2 and 20030228_spam.tar.bz2 into datasets/spam. Load
every email with Python's email module and print how many ham and spam emails
there are. Write get_email_structure(email), which returns the content type
of an email, or for a multipart email "multipart(...)" listing its parts'
structures, and print the three most common structures for ham and for spam.
Build X (an object array of all emails, ham first) and y (0 for ham, 1 for
spam) and split them 80/20 with random_state=42. Then write
html_to_plain_text(html) and email_to_text(email), which returns an email's
text whatever its format, and print the subject and the first 100 characters
of the text of the 8th HTML-only spam email in the training set.

### Starter
```python
from collections import Counter
import email
import email.parser
import email.policy
from html import unescape
from pathlib import Path
import re
import tarfile
import urllib.request

import numpy as np
from sklearn.model_selection import train_test_split

def fetch_spam_data():
    spam_root = "http://spamassassin.apache.org/old/publiccorpus/"
    ham_url = spam_root + "20030228_easy_ham.tar.bz2"
    spam_url = spam_root + "20030228_spam.tar.bz2"

    spam_path = Path() / "datasets" / "spam"
    spam_path.mkdir(parents=True, exist_ok=True)
    for dir_name, tar_name, url in (("easy_ham", "ham", ham_url),
                                    ("spam", "spam", spam_url)):
        if not (spam_path / dir_name).is_dir():
            path = (spam_path / tar_name).with_suffix(".tar.bz2")
            print("Downloading", path)
            urllib.request.urlretrieve(url, path)
            tar_bz2_file = tarfile.open(path)
            tar_bz2_file.extractall(path=spam_path, filter="data")
            tar_bz2_file.close()
    return [spam_path / dir_name for dir_name in ("easy_ham", "spam")]
```

### Hints
1. Call fetch_spam_data to get the two directories. List the files of each
   in sorted order, keeping only names longer than 20 characters (this skips
   the cmds index file). Print the two counts.
2. Write load_email(filepath): open the file in binary mode and parse it with
   email.parser.BytesParser using policy=email.policy.default. Load all ham
   and all spam emails into two lists.
3. Write get_email_structure recursively. If given a string, return it. Get
   the payload: if it is a list, the email is multipart, so return
   "multipart(" plus the comma-separated structures of the sub-emails plus
   ")"; otherwise return the email's content type.
4. Write structures_counter(emails): a Counter that counts the structure of
   each email. Print its three most common entries for ham and for spam.
5. Build X as a NumPy array with dtype=object from the concatenated lists,
   and y as an array of zeros then ones of matching lengths.
6. Split with train_test_split, test_size 0.2 and random_state 42, before
   studying the data any further.
7. Write html_to_plain_text with four regular-expression substitutions, in
   this order: drop the whole head section, replace every opening a tag with
   the word HYPERLINK, drop all remaining tags, and collapse runs of blank
   lines into one newline. Use the multiline, dot-matches-newline and
   ignore-case flags as needed. Finally unescape HTML entities with
   html.unescape.
8. Write email_to_text: walk over the email's parts, skipping any whose
   content type is neither text/plain nor text/html. Read the content with
   get_content, falling back to the raw payload as a string if that raises
   (encoding problems).
9. In that loop, return plain text as soon as you find it; if the part is
   HTML, remember it and keep looking.
10. After the loop, if only HTML was found, return it converted with
    html_to_plain_text.
11. Select the training spam emails whose structure is exactly text/html,
    take the one at index 7, and print its Subject header and the first 100
    characters of email_to_text for it.

### Solution
This is the author's solution, up to the train/test split and the functions
that turn any email into plain text. Python's email module handles headers,
encodings and multipart messages. Looking at the structures is the
"familiarize yourself with the data" step: ham is almost always plain text
(and sometimes PGP-signed), while a large share of spam is HTML, so the
structure itself carries information.

Converting HTML with regular expressions is quick and dirty (a real project
would use a library such as BeautifulSoup), but it avoids a dependency.
email_to_text prefers a plain-text part when there is one and only falls back
to converted HTML otherwise; it returns None for emails with no text part at
all, which part 2 treats as an empty string.

```python
from collections import Counter
import email
import email.parser
import email.policy
from html import unescape
from pathlib import Path
import re
import tarfile
import urllib.request

import numpy as np
from sklearn.model_selection import train_test_split

def fetch_spam_data():
    spam_root = "http://spamassassin.apache.org/old/publiccorpus/"
    ham_url = spam_root + "20030228_easy_ham.tar.bz2"
    spam_url = spam_root + "20030228_spam.tar.bz2"

    spam_path = Path() / "datasets" / "spam"
    spam_path.mkdir(parents=True, exist_ok=True)
    for dir_name, tar_name, url in (("easy_ham", "ham", ham_url),
                                    ("spam", "spam", spam_url)):
        if not (spam_path / dir_name).is_dir():
            path = (spam_path / tar_name).with_suffix(".tar.bz2")
            print("Downloading", path)
            urllib.request.urlretrieve(url, path)
            tar_bz2_file = tarfile.open(path)
            tar_bz2_file.extractall(path=spam_path, filter="data")
            tar_bz2_file.close()
    return [spam_path / dir_name for dir_name in ("easy_ham", "spam")]

ham_dir, spam_dir = fetch_spam_data()
ham_filenames = [f for f in sorted(ham_dir.iterdir()) if len(f.name) > 20]
spam_filenames = [f for f in sorted(spam_dir.iterdir()) if len(f.name) > 20]
print(len(ham_filenames), "ham,", len(spam_filenames), "spam")

def load_email(filepath):
    with open(filepath, "rb") as f:
        return email.parser.BytesParser(policy=email.policy.default).parse(f)

ham_emails = [load_email(filepath) for filepath in ham_filenames]
spam_emails = [load_email(filepath) for filepath in spam_filenames]

def get_email_structure(email):
    if isinstance(email, str):
        return email
    payload = email.get_payload()
    if isinstance(payload, list):
        multipart = ", ".join([get_email_structure(sub_email)
                               for sub_email in payload])
        return f"multipart({multipart})"
    else:
        return email.get_content_type()

def structures_counter(emails):
    structures = Counter()
    for email in emails:
        structure = get_email_structure(email)
        structures[structure] += 1
    return structures

print("ham:", structures_counter(ham_emails).most_common(3))
print("spam:", structures_counter(spam_emails).most_common(3))

X = np.array(ham_emails + spam_emails, dtype=object)
y = np.array([0] * len(ham_emails) + [1] * len(spam_emails))
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42)

def html_to_plain_text(html):
    text = re.sub(r'<head.*?>.*?</head>', '', html, flags=re.M | re.S | re.I)
    text = re.sub(r'<a\s.*?>', ' HYPERLINK ', text, flags=re.M | re.S | re.I)
    text = re.sub(r'<.*?>', '', text, flags=re.M | re.S)
    text = re.sub(r'(\s*\n)+', '\n', text, flags=re.M | re.S)
    return unescape(text)

def email_to_text(email):
    html = None
    for part in email.walk():
        ctype = part.get_content_type()
        if not ctype in ("text/plain", "text/html"):
            continue
        try:
            content = part.get_content()
        except: # in case of encoding issues
            content = str(part.get_payload())
        if ctype == "text/plain":
            return content
        else:
            html = content
    if html:
        return html_to_plain_text(html)

html_spam_emails = [email for email in X_train[y_train == 1]
                    if get_email_structure(email) == "text/html"]
sample_html_spam = html_spam_emails[7]
print(sample_html_spam["Subject"])
print(email_to_text(sample_html_spam)[:100], "...")
```

Expected output: 2500 ham, 500 spam; ham is mostly text/plain (2408), then 66
PGP-signed multiparts; spam is text/plain (218), text/html (183), then 45
multipart(text/plain, text/html); the subject "FW: Washington wire" and text
beginning with "OTC Newsletter Discover Tomorrow's Winners". The first run
downloads about 3 MB.

## 11. Spam classifier: word-count vectors and a classifier
Source: book exercise 4 (part 2 of 2)
Solution: author

Write a data preparation pipeline to convert each email into a feature
vector. Your preparation pipeline should transform an email into a (sparse)
vector that indicates the presence or absence of each possible word. For
example, if all emails only ever contain four words, "Hello", "how", "are",
"you", then the email "Hello you Hello Hello you" would be converted into a
vector [1, 0, 0, 1] (meaning ["Hello" is present, "how" is absent, "are" is
absent, "you" is present]), or [3, 0, 0, 2] if you prefer to count the number
of occurrences of each word. You may want to add hyperparameters to your
preparation pipeline to control whether to strip off email headers, convert
each email to lowercase, remove punctuation, replace all URLs with "URL",
replace all numbers with "NUMBER", or even perform stemming (i.e., trim off
word endings; there are Python libraries available to do this). Finally, try
out several classifiers and see if you can build a great spam classifier,
with both high recall and high precision.

Concretely: this continues part 1, and the Starter contains everything from
it (the loaded emails, the train/test split, email_to_text). Write two
transformers: EmailToWordCounterTransformer, which turns each email into a
Counter of its words, and WordCounterToVectorTransformer, which learns a
vocabulary of the 1,000 most common words and outputs a sparse count matrix
whose column 0 counts out-of-vocabulary words. Print the dense vectors and
vocabulary for the first 3 training emails with a vocabulary of 10. Then
chain both in a pipeline, print the 3-fold cross-validation accuracy of a
LogisticRegression(max_iter=1000, random_state=42) on the training set, and
its precision and recall on the test set. Optional: pip install nltk
urlextract enables stemming and URL replacement; without them the Starter
sets stemmer and url_extractor to None and those two steps are skipped.

### Starter
```python
from collections import Counter
import email
import email.parser
import email.policy
from html import unescape
from pathlib import Path
import re
import tarfile
import urllib.request

import numpy as np
from sklearn.model_selection import train_test_split

def fetch_spam_data():
    spam_root = "http://spamassassin.apache.org/old/publiccorpus/"
    ham_url = spam_root + "20030228_easy_ham.tar.bz2"
    spam_url = spam_root + "20030228_spam.tar.bz2"

    spam_path = Path() / "datasets" / "spam"
    spam_path.mkdir(parents=True, exist_ok=True)
    for dir_name, tar_name, url in (("easy_ham", "ham", ham_url),
                                    ("spam", "spam", spam_url)):
        if not (spam_path / dir_name).is_dir():
            path = (spam_path / tar_name).with_suffix(".tar.bz2")
            print("Downloading", path)
            urllib.request.urlretrieve(url, path)
            tar_bz2_file = tarfile.open(path)
            tar_bz2_file.extractall(path=spam_path, filter="data")
            tar_bz2_file.close()
    return [spam_path / dir_name for dir_name in ("easy_ham", "spam")]

ham_dir, spam_dir = fetch_spam_data()
ham_filenames = [f for f in sorted(ham_dir.iterdir()) if len(f.name) > 20]
spam_filenames = [f for f in sorted(spam_dir.iterdir()) if len(f.name) > 20]
print(len(ham_filenames), "ham,", len(spam_filenames), "spam")

def load_email(filepath):
    with open(filepath, "rb") as f:
        return email.parser.BytesParser(policy=email.policy.default).parse(f)

ham_emails = [load_email(filepath) for filepath in ham_filenames]
spam_emails = [load_email(filepath) for filepath in spam_filenames]

def get_email_structure(email):
    if isinstance(email, str):
        return email
    payload = email.get_payload()
    if isinstance(payload, list):
        multipart = ", ".join([get_email_structure(sub_email)
                               for sub_email in payload])
        return f"multipart({multipart})"
    else:
        return email.get_content_type()

def structures_counter(emails):
    structures = Counter()
    for email in emails:
        structure = get_email_structure(email)
        structures[structure] += 1
    return structures

print("ham:", structures_counter(ham_emails).most_common(3))
print("spam:", structures_counter(spam_emails).most_common(3))

X = np.array(ham_emails + spam_emails, dtype=object)
y = np.array([0] * len(ham_emails) + [1] * len(spam_emails))
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42)

def html_to_plain_text(html):
    text = re.sub(r'<head.*?>.*?</head>', '', html, flags=re.M | re.S | re.I)
    text = re.sub(r'<a\s.*?>', ' HYPERLINK ', text, flags=re.M | re.S | re.I)
    text = re.sub(r'<.*?>', '', text, flags=re.M | re.S)
    text = re.sub(r'(\s*\n)+', '\n', text, flags=re.M | re.S)
    return unescape(text)

def email_to_text(email):
    html = None
    for part in email.walk():
        ctype = part.get_content_type()
        if not ctype in ("text/plain", "text/html"):
            continue
        try:
            content = part.get_content()
        except: # in case of encoding issues
            content = str(part.get_payload())
        if ctype == "text/plain":
            return content
        else:
            html = content
    if html:
        return html_to_plain_text(html)

from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

try:
    import nltk
    stemmer = nltk.PorterStemmer()
except ImportError:
    stemmer = None  # no stemming without NLTK

try:
    import urlextract  # may need an Internet connection the first time
    url_extractor = urlextract.URLExtract()
except ImportError:
    url_extractor = None  # no URL replacement without urlextract
```

### Hints
1. EmailToWordCounterTransformer inherits BaseEstimator and
   TransformerMixin. Its constructor stores six boolean hyperparameters, all
   True by default: strip_headers, lower_case, remove_punctuation,
   replace_urls, replace_numbers and stemming.
2. Its fit learns nothing: it takes X and y=None and returns self.
3. In transform, loop over the emails. Get the text with email_to_text, or
   an empty string if it returns None. Lowercase it if lower_case is on.
4. If replace_urls is on and url_extractor is available, find the URLs in
   the text, deduplicate them, sort them longest first (so a short URL that
   is a prefix of a longer one does not break it), and replace each with the
   word URL surrounded by spaces.
5. If replace_numbers is on, replace every number (digits, optional decimal
   part, optional exponent) with the word NUMBER using a regular expression.
6. If remove_punctuation is on, replace every run of non-word characters
   with a single space.
7. Split the text on whitespace and count the words with a Counter.
8. If stemming is on and the stemmer is available, build a new Counter keyed
   by each word's stem, adding up the counts of words that share a stem.
9. Collect one Counter per email and return them as a NumPy array.
10. WordCounterToVectorTransformer takes vocabulary_size=1000. In fit, add up
    the counts of every word over all emails, capping each email's
    contribution at 10 per word so one repetitive email cannot dominate.
11. Keep the vocabulary_size most common words and store vocabulary_, a
    dictionary from word to index starting at 1. Index 0 is reserved for
    unknown words. Return self.
12. In transform, build three parallel lists: row number, column number
    (the word's vocabulary index, or 0 if unknown) and count, for every word
    of every email.
13. Return a csr_matrix built from those lists with shape (number of emails,
    vocabulary_size + 1). Duplicate (row, column) pairs are summed, which is
    how all unknown words accumulate in column 0.
14. Try it: transform the first three training emails into Counters, fit a
    vectorizer with a vocabulary of 10 on them, and print the dense array and
    the vocabulary.
15. Build a Pipeline of the two transformers with default settings and
    fit-transform the training emails.
16. Print the mean of cross_val_score with cv=3 for the logistic regression
    on the transformed training set.
17. Transform (do not fit) the test emails, fit a fresh logistic regression
    on the whole transformed training set, predict the test set, and print
    precision and recall as percentages.

### Solution
This is the author's solution, with one light edit: nltk and urlextract are
imported inside try/except so the script still runs without them (the
transformer already checks for None). The preparation is split in two
transformers so each has one job. The first has nothing to learn, so its
fit() does nothing; its hyperparameters switch the cleaning steps on and off
and could be tuned with a grid search like any others. The second learns the
vocabulary in fit() and uses it in transform(), so the test set is encoded
with the training set's vocabulary. The output is sparse because each email
uses only a small fraction of the 1,000 words.

In the small demonstration, the 112 in the second row's first column means
that email contains 112 words outside the 10-word vocabulary, the 11 next to
it means the first vocabulary word ("the") appears 11 times, and so on.

Logistic regression gets about 98.6% cross-validated accuracy, and about 99%
precision with 98% recall on the test set. That is on the "easy" ham; the
harder SpamAssassin sets would give less flattering numbers, and you would
then compare several models and fine-tune them with cross-validation.

```python
from collections import Counter
import email
import email.parser
import email.policy
from html import unescape
from pathlib import Path
import re
import tarfile
import urllib.request

import numpy as np
from sklearn.model_selection import train_test_split

def fetch_spam_data():
    spam_root = "http://spamassassin.apache.org/old/publiccorpus/"
    ham_url = spam_root + "20030228_easy_ham.tar.bz2"
    spam_url = spam_root + "20030228_spam.tar.bz2"

    spam_path = Path() / "datasets" / "spam"
    spam_path.mkdir(parents=True, exist_ok=True)
    for dir_name, tar_name, url in (("easy_ham", "ham", ham_url),
                                    ("spam", "spam", spam_url)):
        if not (spam_path / dir_name).is_dir():
            path = (spam_path / tar_name).with_suffix(".tar.bz2")
            print("Downloading", path)
            urllib.request.urlretrieve(url, path)
            tar_bz2_file = tarfile.open(path)
            tar_bz2_file.extractall(path=spam_path, filter="data")
            tar_bz2_file.close()
    return [spam_path / dir_name for dir_name in ("easy_ham", "spam")]

ham_dir, spam_dir = fetch_spam_data()
ham_filenames = [f for f in sorted(ham_dir.iterdir()) if len(f.name) > 20]
spam_filenames = [f for f in sorted(spam_dir.iterdir()) if len(f.name) > 20]
print(len(ham_filenames), "ham,", len(spam_filenames), "spam")

def load_email(filepath):
    with open(filepath, "rb") as f:
        return email.parser.BytesParser(policy=email.policy.default).parse(f)

ham_emails = [load_email(filepath) for filepath in ham_filenames]
spam_emails = [load_email(filepath) for filepath in spam_filenames]

def get_email_structure(email):
    if isinstance(email, str):
        return email
    payload = email.get_payload()
    if isinstance(payload, list):
        multipart = ", ".join([get_email_structure(sub_email)
                               for sub_email in payload])
        return f"multipart({multipart})"
    else:
        return email.get_content_type()

def structures_counter(emails):
    structures = Counter()
    for email in emails:
        structure = get_email_structure(email)
        structures[structure] += 1
    return structures

print("ham:", structures_counter(ham_emails).most_common(3))
print("spam:", structures_counter(spam_emails).most_common(3))

X = np.array(ham_emails + spam_emails, dtype=object)
y = np.array([0] * len(ham_emails) + [1] * len(spam_emails))
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42)

def html_to_plain_text(html):
    text = re.sub(r'<head.*?>.*?</head>', '', html, flags=re.M | re.S | re.I)
    text = re.sub(r'<a\s.*?>', ' HYPERLINK ', text, flags=re.M | re.S | re.I)
    text = re.sub(r'<.*?>', '', text, flags=re.M | re.S)
    text = re.sub(r'(\s*\n)+', '\n', text, flags=re.M | re.S)
    return unescape(text)

def email_to_text(email):
    html = None
    for part in email.walk():
        ctype = part.get_content_type()
        if not ctype in ("text/plain", "text/html"):
            continue
        try:
            content = part.get_content()
        except: # in case of encoding issues
            content = str(part.get_payload())
        if ctype == "text/plain":
            return content
        else:
            html = content
    if html:
        return html_to_plain_text(html)

from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

try:
    import nltk
    stemmer = nltk.PorterStemmer()
except ImportError:
    stemmer = None  # no stemming without NLTK

try:
    import urlextract  # may need an Internet connection the first time
    url_extractor = urlextract.URLExtract()
except ImportError:
    url_extractor = None  # no URL replacement without urlextract

class EmailToWordCounterTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, strip_headers=True, lower_case=True,
                 remove_punctuation=True, replace_urls=True,
                 replace_numbers=True, stemming=True):
        self.strip_headers = strip_headers
        self.lower_case = lower_case
        self.remove_punctuation = remove_punctuation
        self.replace_urls = replace_urls
        self.replace_numbers = replace_numbers
        self.stemming = stemming
    def fit(self, X, y=None):
        return self
    def transform(self, X, y=None):
        X_transformed = []
        for email in X:
            text = email_to_text(email) or ""
            if self.lower_case:
                text = text.lower()
            if self.replace_urls and url_extractor is not None:
                urls = list(set(url_extractor.find_urls(text)))
                urls.sort(key=lambda url: len(url), reverse=True)
                for url in urls:
                    text = text.replace(url, " URL ")
            if self.replace_numbers:
                text = re.sub(r'\d+(?:\.\d*)?(?:[eE][+-]?\d+)?', 'NUMBER', text)
            if self.remove_punctuation:
                text = re.sub(r'\W+', ' ', text, flags=re.M)
            word_counts = Counter(text.split())
            if self.stemming and stemmer is not None:
                stemmed_word_counts = Counter()
                for word, count in word_counts.items():
                    stemmed_word = stemmer.stem(word)
                    stemmed_word_counts[stemmed_word] += count
                word_counts = stemmed_word_counts
            X_transformed.append(word_counts)
        return np.array(X_transformed)

class WordCounterToVectorTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, vocabulary_size=1000):
        self.vocabulary_size = vocabulary_size
    def fit(self, X, y=None):
        total_count = Counter()
        for word_count in X:
            for word, count in word_count.items():
                total_count[word] += min(count, 10)
        most_common = total_count.most_common()[:self.vocabulary_size]
        self.vocabulary_ = {word: index + 1
                            for index, (word, count) in enumerate(most_common)}
        return self
    def transform(self, X, y=None):
        rows = []
        cols = []
        data = []
        for row, word_count in enumerate(X):
            for word, count in word_count.items():
                rows.append(row)
                cols.append(self.vocabulary_.get(word, 0))
                data.append(count)
        return csr_matrix((data, (rows, cols)),
                          shape=(len(X), self.vocabulary_size + 1))

# Try both transformers on a few emails
X_few = X_train[:3]
X_few_wordcounts = EmailToWordCounterTransformer().fit_transform(X_few)
vocab_transformer = WordCounterToVectorTransformer(vocabulary_size=10)
X_few_vectors = vocab_transformer.fit_transform(X_few_wordcounts)
print(X_few_vectors.toarray())
print(vocab_transformer.vocabulary_)

preprocess_pipeline = Pipeline([
    ("email_to_wordcount", EmailToWordCounterTransformer()),
    ("wordcount_to_vector", WordCounterToVectorTransformer()),
])
X_train_transformed = preprocess_pipeline.fit_transform(X_train)

log_clf = LogisticRegression(max_iter=1000, random_state=42)
score = cross_val_score(log_clf, X_train_transformed, y_train, cv=3)
print("CV accuracy:", score.mean())

X_test_transformed = preprocess_pipeline.transform(X_test)
log_clf = LogisticRegression(max_iter=1000, random_state=42)
log_clf.fit(X_train_transformed, y_train)
y_pred = log_clf.predict(X_test_transformed)
print(f"Precision: {precision_score(y_test, y_pred):.2%}")
print(f"Recall: {recall_score(y_test, y_pred):.2%}")
```

Expected output (without nltk and urlextract installed): first vector row [6
0 0 0 0 0 0 0 0 0 0], second row starting 112 11 9 8; vocabulary {'the': 1,
'of': 2, 'and': 3, 'to': 4, 'http': 5, 'NUMBER': 6, 'com': 7, 'all': 8,
'yahoo': 9, 'in': 10}; CV accuracy: 0.98625; Precision: 98.94%; Recall:
97.89%. With both packages installed the numbers change slightly (the author's
notebook shows 98.5% accuracy, 96.88% precision and 97.89% recall).
