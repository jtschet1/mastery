# Chapter 3 — Classification

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's exercises for this chapter are all
hands-on coding (listed in exercises.md), so all of this chapter's cards
are here. Three cards that asked for code (3, 8 and 18) moved to
coding_problems.md; the remaining cards keep their numbers.

Revision: card 1 (how to load MNIST with Scikit-Learn) was removed because
it tested library logistics rather than an algorithm, definition or
mathematical idea. New cards are numbered from 101 upward and are placed
where they are needed, so numbers are not in file order. Cards marked
`Type: foundation` (101-107) teach a concept the other cards rely on;
cards marked `Type: scenario` (109-114) are practice situations to
diagnose; 108 is an ordinary new card. Cards 12 and 15 lost their code
snippets, and card 20 now comes before card 19. Every `### Choices` block
(multiple-choice options) and every figure (figures/make_figures.py; the
curves use synthetic scores, not MNIST) was written by Claude, not the
author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 102. What is a binary classifier, what are its positive and negative classes, and what does its accuracy measure?
Type: foundation

A binary classifier sorts every instance into one of two classes. By convention the class you are trying to detect is the positive class and everything else is the negative class. The chapter's running example is a 5-detector for handwritten digit images: an image of a 5 is a positive, any other digit is a negative, so the target is simply true or false for each image.

Accuracy is the simplest way to score it: the ratio of correct predictions among all predictions.

```math
accuracy = number of correct predictions / total number of predictions
```

Accuracy counts a correct "yes" and a correct "no" the same and does not say which kind of mistake was made, which is why the rest of the chapter builds finer measures (confusion matrix, precision, recall).

Pages: 197-198 (Training a Binary Classifier; Measuring Accuracy Using Cross-Validation)

### Choices
- It picks one class out of several; the positive class is the one predicted most often, and accuracy is the share of positive predictions that turn out to be correct.
+ It separates two classes; the positive class is the one being detected, the negative class is everything else, and accuracy is the share of all predictions that are correct.
- It separates two classes; the positive class is the more frequent one, the negative class the rarer one, and accuracy is the share of actual positives that are detected.
- It outputs several yes/no tags per instance; each tag has a positive and a negative value, and accuracy is the share of instances whose tags are all correct.

## 103. What is a stochastic gradient descent (SGD) classifier, and how does it turn an image into a prediction?
Type: foundation

It is a linear classifier whose weights are learned by stochastic gradient descent: training looks at one training instance at a time and nudges the weights a little to reduce the error on that instance. Because it never needs the whole dataset at once, it handles very large training sets efficiently and suits online learning (learning from instances as they arrive).

The model itself is simple. It holds one weight per input feature (for digit images, one weight per pixel). To classify an image it computes a weighted sum of the pixel intensities, which gives a single number called the decision score. If the score is above a threshold (0 by default) it predicts the positive class, otherwise the negative class.

Two consequences come up again in this chapter: the score can be read directly and thresholded elsewhere, and the model can only draw straight (linear) boundaries, so classes that differ by a few pixels are easily confused.

Pages: 197, 206, 235 (Training a Binary Classifier; The Precision/Recall Trade-Off; Error Analysis)

### Choices
- A classifier that stores the training images and labels a new image by a vote among the closest stored images, measured by the distance between pixel intensities.
- A linear model that sums weighted pixel intensities into an estimated probability, with weights computed in one step from a closed-form equation over the whole training set.
+ A linear model trained one instance at a time; it sums weighted pixel intensities into a decision score and predicts positive when the score exceeds a threshold.
- An ensemble of many decision trees trained on random samples of the training set; the predicted class is the one that most of the trees vote for.

## 101. What is k-fold cross-validation, and how does it work?
Type: foundation

It is a way to estimate how well a model performs on data it has not seen, using only the training set, so the test set stays untouched.

1. Split the training set into k parts of equal size, called folds (the chapter uses k = 3).
2. Train a fresh copy of the model on k − 1 folds and evaluate it on the fold that was held out.
3. Repeat k times, holding out a different fold each time.
4. You get k scores; look at their mean (and their spread).

Figure: kfold.svg | Each round trains on four folds and evaluates on the fifth; every instance is held out exactly once

Every instance is used for evaluation exactly once, and always by a model that never trained on it. Folds should look alike: shuffle the data first, and for classification use stratified folds, which keep the same ratio of each class in every fold. The cost is training the model k times.

Pages: 195, 198, 200 (MNIST; Measuring Accuracy Using Cross-Validation)

### Choices
- Split the training set into k folds, train one model on all of them, then evaluate that model on each fold in turn and average the k scores.
- Draw k random samples of the training set with replacement, train one model per sample, and average the predictions of the k models into a single prediction.
+ Split the training set into k folds; train k times, each time on k − 1 folds and evaluating on the held-out one, which gives k scores to average.
- Set aside a fraction 1/k of the data once as a validation set, train on the rest, and repeat the evaluation k times with different random seeds.

## 2. Why can a 5-detector with over 95% cross-validated accuracy still be a poor classifier?

Because the dataset is skewed: some classes are much more frequent than others. Only about 10% of the digit images are 5s, so a dummy classifier that always answers "not 5" (the most frequent class) is right about 91% of the time without ever detecting a single 5. On skewed data, accuracy mostly reflects the class balance, not how well the model finds the rare class.

So 95% has to be compared with that 91% baseline, and the model should be judged with measures that focus on the positive class: the confusion matrix, precision and recall, and the precision/recall or ROC curves. Accuracy is fine when classes are roughly balanced, as with the ten digits in the multiclass task.

Pages: 198-199, 226 (Measuring Accuracy Using Cross-Validation; Multiclass Classification)

### Choices
- Because cross-validation trains on only part of the training set, the accuracy it reports is always optimistic compared with what the model would reach on the test set.
- Because accuracy counts each false positive twice, a model that makes many positive predictions gets a higher accuracy than a careful model does.
- Because 95% accuracy on 60,000 images still leaves 3,000 errors, which is too many for any classifier trained on clean, well-centered images.
+ Because only about 10% of the images are 5s, always answering "not 5" already scores about 91%; accuracy mostly reflects the class imbalance.

## 104. What are true positives, false positives, true negatives and false negatives?
Type: foundation

They are the four possible outcomes when a binary classifier's prediction is compared with the truth. The second word is what the model predicted; the first word says whether that prediction was right.

- True positive (TP): predicted positive, actually positive. A 5 detected as a 5.
- False positive (FP): predicted positive, actually negative. A non-5 flagged as a 5. Also called a type I error (a false alarm).
- True negative (TN): predicted negative, actually negative. A non-5 correctly rejected.
- False negative (FN): predicted negative, actually positive. A 5 that was missed. Also called a type II error.

Figure: confusion_matrix.svg | The four cells, with the counts of the chapter's 5-detector

Counting the four outcomes over a set of predictions and arranging them in a 2 × 2 table (rows are actual classes, columns are predicted classes) gives the confusion matrix. Every other metric in the chapter is a ratio of these four counts.

Pages: 201-204 (Confusion Matrices)

### Choices
- A false positive is a positive instance the model missed, and a false negative is a negative instance it flagged; the true ones are the correct predictions.
+ A false positive is a negative instance flagged as positive, a false negative is a positive instance that was missed, and the two "true" outcomes are correct predictions.
- A true positive is any instance the model flags as positive, a true negative is any instance it rejects, and the false ones are those it gave a low score.
- A false positive is a type II error and a false negative a type I error; true positives and true negatives lie off the main diagonal of the matrix.

## 4. How do you get a confusion matrix without touching the test set, and how do you read a binary one?

A confusion matrix counts how often instances of class A were classified as class B, for every pair A/B. It needs predictions to compare with the true labels, and those predictions must be clean (out-of-sample): made by a model that did not see the instance during training. The test set would give that, but it is reserved for the very end.

The fix is cross_val_predict(). It runs k-fold cross-validation like cross_val_score(), but instead of returning one score per fold it returns the prediction made for each instance while that instance was in the held-out fold. You get one clean prediction per training instance, which you pass to confusion_matrix() along with the true labels.

Each row is an actual class and each column a predicted class:
- First row, actual negatives (non-5s): true negatives, then false positives.
- Second row, actual positives (5s): false negatives, then true positives.

A perfect classifier has nonzero counts only on the main diagonal. The SGD 5-detector's matrix was [[53892, 687], [1891, 3530]].

Pages: 201-202 (Confusion Matrices)

### Choices
+ Use cross-validation to get an out-of-sample prediction for every training instance; rows are actual classes, columns predicted classes, and correct predictions sit on the main diagonal.
- Train on the full training set and predict that same set; rows are predicted classes, columns actual classes, and correct predictions sit on the main diagonal.
- Use cross-validation to get one accuracy score per fold; rows are folds, columns are classes, and correct predictions sit in the first column of the matrix.
- Use cross-validation to get an out-of-sample prediction for every training instance; rows are actual classes, columns predicted classes, and errors sit on the main diagonal.

## 5. Define precision and recall, and explain why you need both.

Both are ratios of confusion-matrix counts (TP = true positives, FP = false positives, FN = false negatives).

```math
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
```

Precision is the accuracy of the positive predictions: of everything the model flagged, what fraction really was positive? Recall is the fraction of actual positives that the model detected; it is also called sensitivity or the true positive rate (TPR). The two share a numerator and differ in the denominator: precision divides by the predicted positives (a column of the matrix), recall by the actual positives (a row).

Each is easy to max out alone. A model that makes a single, very confident positive prediction that happens to be right has 100% precision while missing nearly every positive; a model that flags everything has 100% recall. Reported together they can't be gamed that way. The SGD 5-detector's 95% accuracy hid 83.7% precision and 65.1% recall: when it claims a 5 it is right 83.7% of the time, and it finds only 65.1% of the 5s.

Pages: 202-203, 205 (Confusion Matrices; Precision and Recall)

### Choices
- Precision is the fraction of actual positives that are detected, and recall is the fraction of positive predictions that are correct; each one alone can be pushed to 100% trivially.
- Precision is the fraction of all predictions that are correct, and recall is the fraction of actual negatives correctly rejected; together they cover both classes.
+ Precision is the fraction of positive predictions that are correct, and recall is the fraction of actual positives that are detected; each one alone can be pushed to 100% trivially.
- Precision is TP / (TP + FN) and recall is TP / (TP + FP); you need both because they always move in the same direction when the model improves.

## 105. What is a harmonic mean, and how does it differ from the regular mean?
Type: foundation

The harmonic mean of a set of numbers is the reciprocal of the regular (arithmetic) mean of their reciprocals. For two numbers a and b:

```math
harmonic mean = 2 / (1/a + 1/b) = 2 × a × b / (a + b)
```

The regular mean treats all values equally; the harmonic mean gives much more weight to low values, so it stays close to the smaller number. Example with a = 1.0 and b = 0.1: the regular mean is 0.55, but the harmonic mean is 2 × 0.1 / 1.1 ≈ 0.18. It is only high when every value is high, and it equals the regular mean only when the values are equal.

Figure: harmonic_mean.svg | With precision fixed at 100%, the harmonic mean follows the low recall while the regular mean stays above 0.5

That is why it is used to combine precision and recall into the F1 score: a classifier cannot hide a terrible recall behind an excellent precision.

Pages: 205 (Precision and Recall)

### Choices
- It is the square root of the product of the values; it treats all values equally, so it always lands halfway between the smallest and the largest.
- It is the mean of the values after the smallest and largest are dropped; it ignores extreme values, so one very low number barely changes it.
+ It is the reciprocal of the mean of the reciprocals; it gives much more weight to low values, so it is only high when all the values are high.
- It is the reciprocal of the mean of the reciprocals; it gives much more weight to high values, so a single high value is enough to make it high.

## 6. What is the F1 score, why is it a harmonic mean, and when is it the wrong metric to optimize?

The F1 score combines precision and recall into one number, their harmonic mean:

```math
F1 = 2 / (1/precision + 1/recall)
   = 2 × precision × recall / (precision + recall)
   = TP / (TP + (FN + FP) / 2)
```

TP, FP and FN are the counts of true positives, false positives and false negatives. Because a harmonic mean gives much more weight to low values, F1 is only high when both precision and recall are high, which makes it a convenient single number for comparing two classifiers. The 5-detector (precision 83.7%, recall 65.1%) has F1 ≈ 0.73.

But F1 favors classifiers whose precision and recall are similar, and many tasks care much more about one of them:
- Precision first: a filter that selects videos safe for kids should reject many good videos (low recall) rather than let a few really bad ones through.
- Recall first: a shoplifter detector with 30% precision is fine if it has 99% recall, since guards can dismiss false alerts; medical screening also favors recall, because follow-up tests rule out false positives.

Pages: 205-206 (Precision and Recall)

### Choices
- It is the regular mean of precision and recall, so one can compensate for the other; it is the wrong target when the classes are balanced.
+ It is the harmonic mean of precision and recall, high only when both are high; it is the wrong target when one of them matters much more.
- It is the harmonic mean of the true positive rate and the false positive rate, high only when both are high; it is the wrong target on skewed datasets.
- It is the harmonic mean of precision and recall, high as soon as either one is high; it is the wrong target when both matter equally.

## 106. What are a classifier's decision function and decision threshold?
Type: foundation

Many classifiers do not jump straight to a class. They first compute a number for each instance, the decision score, using their decision function; a higher score means "looks more like the positive class". The decision threshold is the cut-off applied to that score: above it the instance is assigned to the positive class, otherwise to the negative class.

Figure: threshold_ranking.svg | Twelve digits ranked by score; moving the threshold changes which ones are predicted positive (the book's Figure 3-4)

For the SGD classifier, calling predict() is the same as computing the score and comparing it with a threshold of 0. Calling decision_function() returns the raw scores instead, so you can apply any threshold you like. Example from the chapter: an image of a 5 scores about 2,164; with threshold 0 it is detected, with threshold 3,000 it is missed.

The key point is that the model only ranks the instances; where to cut the ranking is a separate choice, and it is the knob that trades precision against recall.

Pages: 206-208 (The Precision/Recall Trade-Off)

### Choices
- The decision function is the cost that training minimizes, and the threshold is the cost value below which training stops because the model is considered good enough.
- The decision function returns an estimated probability for each class, and the threshold is the minimum accuracy the classifier must reach on the validation folds.
- The decision function returns a score per instance, and the threshold is learned from the data during training so that precision and recall come out equal.
+ The decision function returns a score per instance, and the threshold is the cut-off on that score above which the instance is predicted positive.

## 7. Explain the precision/recall trade-off in terms of decision scores and the decision threshold.

Picture the instances sorted by decision score, with the threshold as a cut: everything to the right is predicted positive. Raising the threshold moves some instances from "predicted positive" to "predicted negative". The false positives among them become true negatives, which usually raises precision; the true positives among them become false negatives, which lowers recall. Lowering the threshold does the opposite. Neither improves for free, so you pick the threshold that fits the task.

Figure: precision_recall_tradeoff.svg | Left: precision and recall as the threshold rises. Right: the same trade-off plotted as precision against recall (the PR curve)

Recall can only go down (or stay put) as the threshold rises, so its curve is smooth. Precision usually goes up but can dip: if raising the threshold drops a true positive while a false positive stays above it, precision can fall from 4/5 to 3/4. That is why the precision curve is bumpier.

To choose, plot both against the threshold, or plot precision against recall and pick a point just before precision starts to fall sharply.

Pages: 206-208, 211 (The Precision/Recall Trade-Off)

### Choices
- Raising the threshold makes the model flag more instances, so recall rises while precision usually falls; precision can only go down as the threshold rises.
- Raising the threshold retrains the model to be more careful, so precision and recall both rise until the model starts to overfit the training set.
+ Raising the threshold makes the model flag fewer instances, so precision usually rises while recall falls; recall can only go down as the threshold rises.
- Raising the threshold makes the model flag fewer instances, so recall usually rises while precision falls; precision can only go down as the threshold rises.

## 9. What do FixedThresholdClassifier and TunedThresholdClassifierCV do, and why use them rather than thresholding scores by hand?

Both (added in Scikit-Learn 1.5) wrap a binary classifier so that the decision threshold becomes part of the model: predict() applies it, and the wrapped model can be cross-validated or placed in a pipeline like any other classifier, with no custom thresholding code around it.

- FixedThresholdClassifier lets you set the threshold yourself. If the wrapped classifier estimates probabilities, the threshold is a probability between 0 and 1 (default 0.5); otherwise it is a decision score like those returned by decision_function() (default 0).
- TunedThresholdClassifierCV uses k-fold cross-validation to find the threshold that optimizes a metric. By default that metric is balanced accuracy, the average of each class's recall; you can select another metric instead.

Doing it by hand means finding, for example, the lowest threshold with at least 90% precision from the precision/recall curve and comparing scores with it yourself every time you predict.

Pages: 213-214 (The Precision/Recall Trade-Off)

### Choices
- The first calibrates the estimated probabilities and the second picks the best classifier by cross-validation; both replace the need for a decision threshold.
+ The first applies a threshold you choose and the second finds, by cross-validation, the threshold that optimizes a metric; both make the threshold part of the model.
- The first applies a threshold you choose and the second retrains the classifier's weights until precision reaches a target; both make the threshold part of the model.
- The first fixes the threshold at 0.5 for every classifier and the second finds the threshold with the highest precision; both require a predict_proba() method.

## 107. Define the true positive rate, the false positive rate and the true negative rate.
Type: foundation

All three are rates over the actual classes, built from the confusion-matrix counts (TP, FN, FP, TN).

```math
TPR = TP / (TP + FN)        true positive rate = recall = sensitivity
FPR = FP / (FP + TN)        false positive rate = fall-out
TNR = TN / (TN + FP)        true negative rate = specificity
FPR = 1 − TNR
```

- TPR: of the actual positives, the fraction detected. It is just another name for recall.
- FPR: of the actual negatives, the fraction wrongly flagged as positive.
- TNR: of the actual negatives, the fraction correctly classified as negative.

Example with the 5-detector (TN 53,892, FP 687, FN 1,891, TP 3,530): TPR = 3,530 / 5,421 ≈ 65%, FPR = 687 / 54,579 ≈ 1.3%, TNR ≈ 98.7%.

Do not confuse the FPR with 1 − precision. Both count false positives, but FPR divides them by the actual negatives, while precision looks at the predicted positives. With many negatives, the FPR can be tiny even when a large share of the positive predictions are wrong.

Pages: 203, 215 (Confusion Matrices; The ROC Curve)

### Choices
- TPR is the fraction of positive predictions that are correct, FPR is the fraction of positive predictions that are wrong, and TNR is the fraction of negative predictions that are correct.
+ TPR is the fraction of actual positives detected (recall), FPR is the fraction of actual negatives wrongly flagged, and TNR, or specificity, equals 1 − FPR.
- TPR is the fraction of actual positives detected (recall), FPR is the fraction of actual positives that are missed, and TNR, or specificity, equals 1 − TPR.
- TPR is the fraction of actual negatives wrongly flagged, FPR is the fraction of actual positives detected, and TNR, or sensitivity, equals 1 − precision.

## 10. What does a ROC curve plot, and how do you summarize it with a single number?

The receiver operating characteristic (ROC) curve plots the true positive rate (recall) against the false positive rate (the fraction of actual negatives wrongly flagged), with one point for every possible decision threshold. Since FPR = 1 − specificity, it is also described as sensitivity versus 1 − specificity.

Figure: roc_curve.svg | Each threshold gives one (FPR, TPR) point; the area under the curve is the AUC

Reading it: a very high threshold flags nothing (bottom left: no false positives, no detections); lowering the threshold moves up and to the right, because the higher the recall, the more false positives the classifier produces. A purely random classifier traces the diagonal. A good classifier stays as far from the diagonal as possible, toward the top-left corner (high recall at a low false positive rate).

The single-number summary is the area under the curve (AUC): 1 for a perfect classifier, 0.5 for a purely random one. The SGD 5-detector's ROC AUC was about 0.96.

Pages: 215-216 (The ROC Curve)

### Choices
- It plots precision against recall for every threshold; the summary is the area under the curve, which is 1 for a perfect classifier and equals the share of positives for a random one.
- It plots the true positive rate against the false positive rate for every threshold; the summary is the curve's highest point, which is 1 for a perfect classifier and 0.5 for a random one.
+ It plots the true positive rate against the false positive rate for every threshold; the summary is the area under the curve, which is 1 for a perfect classifier and 0.5 for a random one.
- It plots the true positive rate against the true negative rate for every training epoch; the summary is the area under the curve, which is 1 for a perfect classifier and 0 for a random one.

## 11. When should you prefer the precision/recall curve over the ROC curve, and why?

Rule of thumb: use the precision/recall (PR) curve when the positive class is rare or when you care more about false positives than false negatives; otherwise use the ROC curve.

The reason is the denominators. The false positive rate divides the false positives by the number of actual negatives, so when negatives vastly outnumber positives, even many false positives barely move it, and the ROC curve and its AUC look excellent. Precision divides by the number of positive predictions, so those same false positives show up clearly.

Figure: roc_vs_pr_rare_positives.svg | The same scoring model with 50% positives and with 1% positives: the ROC curve does not change, the PR curve collapses

For the 5-detector (only about 10% positives), the SGD model's ROC AUC of 0.96 looked great, while its PR curve showed plenty of room for improvement: it could get much closer to the top-right corner (high precision and high recall at once).

Pages: 218 (The ROC Curve)

### Choices
- When the classes are balanced: the ROC curve ignores true negatives, so with as many negatives as positives it understates how good the classifier is.
- When the positive class is rare or false negatives matter most: recall divides by the many negatives, so missed positives barely show on a ROC curve.
- When the positive class is common: precision divides by the actual positives, so with many positives the PR curve is more stable than the ROC curve.
+ When the positive class is rare or false positives matter most: the false positive rate divides by the many negatives, so a ROC curve can look excellent anyway.

## 12. How do you get scores for PR and ROC curves from a classifier with no decision_function(), such as RandomForestClassifier?

The curve functions need one score per instance: any number that ranks instances from "least likely positive" to "most likely positive". Scikit-Learn classifiers always offer one of two sources, sometimes both: decision_function(), which returns raw scores, or predict_proba(), which returns estimated class probabilities.

predict_proba() returns one column per class, and each row sums to 1. For a binary task the second column is the estimated probability of the positive class, and that column works as the score. To keep the scores out-of-sample, get them through cross-validation (cross_val_predict with the predict_proba method) rather than from a model that has seen the instances.

The thresholds are then probabilities: predicting positive when the estimated probability is at least 0.5 is one point on the curve. On the 5-detector task the random forest clearly beat the SGD classifier: its PR curve came much closer to the top-right corner, with an F1 score of about 0.93 and a ROC AUC of about 0.998 (about 99.0% precision and 87.3% recall).

Pages: 218-220, 222 (The ROC Curve)

### Choices
- Use its predicted classes: convert each true/false prediction to 1 or 0 and pass those as scores, which gives the curve one point per training instance.
+ Use its estimated class probabilities: the positive class's probability for each instance serves as the score, and the thresholds become probabilities between 0 and 1.
- Use its estimated class probabilities: the larger of the two class probabilities for each instance serves as the score, and the thresholds become values between 0.5 and 1.
- Use its feature importances: the weighted sum of each instance's features serves as the score, and the thresholds are on the same scale as the features.

## 13. Are the outputs of predict_proba() real probabilities, and what can you do if they aren't?

They are estimates and can be off. A model is well calibrated when, among the instances it gives a probability p of being positive, about a fraction p really are positive. The chapter's random forest was not: among the images it gave a 50-60% probability of being a 5, about 94% actually were 5s, so its estimates were much too low there. Other models err the other way and are overconfident.

Calibration fixes this: CalibratedClassifierCV wraps a classifier and uses cross-validation to learn a correction that brings the estimated probabilities much closer to the actual ones.

It matters whenever a decision relies on the probability value itself rather than on the ranking or the predicted class, as in medical diagnosis, financial risk assessment or fraud detection. A ROC or PR curve only needs the ranking, so a miscalibrated model can still have excellent curves.

Pages: 219 (The ROC Curve)

### Choices
- Yes: each row sums to 1, so the values are true probabilities by construction, and no correction is needed before using them in a risk calculation.
- No, they are always too high; lowering the decision threshold until precision equals recall turns them into actual probabilities.
+ No, they are estimates that can be too low or too high; a calibration step fitted with cross-validation brings them closer to the actual frequencies.
- No, they are decision scores on an arbitrary scale; passing them through the confusion matrix converts them into probabilities between 0 and 1.

## 14. Compare the one-versus-the-rest and one-versus-one strategies for multiclass classification with binary classifiers.

Both build a classifier for N classes out of binary classifiers.

- One-versus-the-rest (OvR, also one-versus-all): train one binary classifier per class (a 0-detector, a 1-detector, and so on), N in total. To predict, get every detector's decision score and pick the class whose detector scores highest.
- One-versus-one (OvO): train one binary classifier per pair of classes (0 versus 1, 0 versus 2, and so on), N × (N − 1) / 2 in total, which is 45 for the 10 digits. To predict, run the instance through all of them and pick the class that wins the most duels.

Figure: ovr_vs_ovo.svg | With 4 classes: 4 detectors for OvR, 6 duels for OvO

OvO trains many more classifiers, but each one only on the instances of its two classes. That suits algorithms that scale poorly with the size of the training set, such as support vector machines: training many classifiers on small sets is faster than training a few on large ones. For most binary classification algorithms, OvR is preferred. Some classifiers (logistic regression, random forests, naive Bayes) handle several classes natively and need neither.

Pages: 222-223 (Multiclass Classification)

### Choices
+ OvR trains N detectors and picks the highest score; OvO trains N × (N − 1) / 2 pairwise models, each on two classes' data, and picks the class winning most duels.
- OvR trains N × (N − 1) / 2 pairwise models and picks the highest score; OvO trains N detectors, each on the whole training set, and picks the class winning most duels.
- OvR trains N detectors and picks the highest score; OvO trains N × N models, each on the whole training set, and is preferred for most binary algorithms.
- OvR trains one model that outputs several yes/no labels per instance; OvO trains one model per label and feeds each model the previous models' predictions.

## 15. What happens when you fit a binary-only classifier such as a support vector machine or an SGD classifier on a 10-class target, and how do you inspect or override the strategy?

Scikit-Learn notices that the target has more than two classes and automatically applies one of the two multiclass strategies, depending on the algorithm. The support vector machine classifier (SVC) uses one-versus-one: 45 binary classifiers for the digits. The SGD classifier uses one-versus-the-rest: 10 binary classifiers.

To inspect what happened, call decision_function(): it now returns one score per class for each instance (10 numbers for a digit), and the prediction is the class with the highest score. For the SVC, a class's score is its number of won duels plus or minus a small tie-breaking tweak based on the classifiers' scores. The position of the best score has to be mapped back to a label through the model's classes_ list, which holds the classes sorted by value; position and label only coincide by luck, as they do with digits.

To override the choice, wrap the classifier in OneVsRestClassifier or OneVsOneClassifier. After training, the wrapper's list of estimators shows how many binary classifiers were trained (10 for one-versus-the-rest on the digits).

Pages: 223-226 (Multiclass Classification)

### Choices
- Training fails with an error until you wrap the model yourself; the wrapper then returns a single score per instance, and the class is read from its sign.
- Scikit-Learn silently keeps only the two most frequent classes; the scores are one per instance, and the strategy can be changed with the threshold.
- Scikit-Learn applies one-versus-the-rest for the support vector machine and one-versus-one for SGD; the scores are one per pair, and wrapper classes can force the other strategy.
+ Scikit-Learn applies one-versus-one for the support vector machine and one-versus-the-rest for SGD; the scores are one per class, and wrapper classes can force the other strategy.

## 16. How do you use a confusion matrix plot for multiclass error analysis, and what do its normalization options reveal?

Get clean (out-of-sample) predictions with cross-validation, then draw the confusion matrix as a colored grid: rows are actual classes, columns are predicted classes, and a good model puts most of the weight on the main diagonal.

Figure: cm_normalized.svg | Raw counts mix up "more errors" and "fewer instances"; dividing each row by its sum separates them

- Raw counts are misleading when classes have different sizes: a pale diagonal cell may mean more errors or simply fewer instances of that class.
- Normalizing by row (normalize="true") divides each cell by the number of instances of that actual class, so a row reads "where did the 5s go?". Example: only 82% of the 5s were classified correctly, and 10% were taken for 8s.
- To make errors stand out, give correct predictions zero weight. A row then shows the share of that class's errors going to each predicted class (36% of the errors on 7s were 9s, though only 3% of all 7s were).
- Normalizing by column (normalize="pred") reads the other way: of the instances predicted as a class, which actual classes did they come from?

Confusion matrices are usually not symmetrical: 10% of 5s were predicted as 8s, but only 2% of 8s as 5s. Here many digits were wrongly predicted as 8s, which suggests gathering more images that look like 8s but are not, engineering features such as the number of closed loops, or preprocessing images to make such patterns stand out.

Pages: 227-228, 230, 232 (Error Analysis)

### Choices
- Plot raw counts only, since normalizing hides class sizes; a pale diagonal cell always means the model makes more errors on that class than on the others.
- Normalize each row so cells show what fraction of each predicted class came from each actual class; the matrix is then symmetrical, so one half suffices.
+ Normalize each row so cells show what fraction of each actual class went to each predicted class; this separates frequent errors from classes that are simply small.
- Normalize each column so cells show what fraction of each actual class went to each predicted class; this makes the diagonal equal to each class's recall.

## 17. Why does the SGD classifier confuse 3s and 5s, and what are two ways to reduce that confusion?

The SGD classifier is a linear model: it assigns a weight per class to each pixel and scores an image by summing its weighted pixel intensities. 3s and 5s differ by only a few pixels, mainly the position of the small stroke that joins the top line to the bottom arc. Draw a 3 with that junction slightly shifted to the left and the weighted sum can tip toward the 5 class, and vice versa. In other words, the model is quite sensitive to image shifts and rotations, because the same stroke lands on different pixels and so meets different weights.

Two remedies:
- Preprocess the images so they are well centered and not too rotated. This is hard, because it requires estimating the correct rotation of each image.
- Data augmentation: add slightly shifted and rotated copies of the training images to the training set, which forces the model to become more tolerant to such variations. It is much simpler.

Pages: 233, 235 (Error Analysis)

### Choices
- It memorizes training images, so unseen handwriting styles confuse it; the remedies are stronger regularization or removing the badly written digits from the training set.
+ It only sums weighted pixel intensities, and 3s and 5s differ by a few pixels; the remedies are centering and straightening images, or training on shifted and rotated copies.
- It only sums weighted pixel intensities, and 3s and 5s differ by a few pixels; the remedies are raising the decision threshold, or switching from one-versus-the-rest to one-versus-one.
- It has too few 3s and 5s to learn from, since those classes are rare; the remedies are a precision/recall curve per class, or a lower decision threshold.

## 20. Distinguish binary, multiclass, multilabel, and multioutput classification, with an example of each.

The four differ in how many labels each instance gets and how many values each label can take.

- Binary: one label, two possible classes. Example: 5 versus not-5.
- Multiclass (multinomial): one label, more than two possible classes, exactly one of which is right. Example: which digit from 0 to 9.
- Multilabel: several yes/no labels per instance, any number of which can be "yes". Example: a face tagger that outputs [True, False, True] for "Alice yes, Bob no, Charlie yes"; or tagging a digit as large (7, 8 or 9) and as odd.
- Multioutput (multioutput-multiclass): several labels per instance, each of which can take more than two values. Example: a denoiser that takes a noisy digit image and outputs the clean image, one label per pixel with intensities from 0 to 255.

The line between classification and regression blurs in the last case: predicting pixel intensities is arguably closer to regression, and a multioutput system can even mix class labels and numeric labels for the same instance.

Pages: 197, 222, 236, 238-239 (Training a Binary Classifier; Multiclass Classification; Multilabel Classification; Multioutput Classification)

### Choices
- Binary: two classes. Multiclass: several yes/no labels per instance. Multilabel: one label with more than two classes. Multioutput: several models voting on one label.
- Binary: one yes/no label. Multiclass: two labels with two classes each. Multilabel: one label per class. Multioutput: one numeric value per instance instead of a class.
+ Binary: two classes. Multiclass: one label with more than two classes. Multilabel: several yes/no labels per instance. Multioutput: several labels, each with more than two values.
- Binary: two classes. Multiclass: one label with more than two classes. Multilabel: several labels, each with more than two values. Multioutput: several yes/no labels per instance.

## 108. How do you evaluate a multilabel classifier with a single score, and what is the difference between macro and weighted averaging?

A multilabel classifier outputs several yes/no labels per instance (for example "is the digit large?" and "is it odd?"). One simple way to score it: compute a binary metric such as the F1 score separately for each label, then average the per-label scores.

- Macro average: the plain mean of the per-label scores. Every label counts the same, however many instances carry it.
- Weighted average: each label's score is weighted by its support, the number of instances that actually have that label. Frequent labels count more.

Example: label A has F1 = 0.90 with support 900, label B has F1 = 0.50 with support 100. Macro average = (0.90 + 0.50) / 2 = 0.70. Weighted average = (0.90 × 900 + 0.50 × 100) / 1,000 = 0.86.

Macro averaging assumes all labels are equally important, so a poorly detected rare label drags the score down hard. If you have many more pictures of Alice than of Bob and want the score to reflect that, weight by support. Which one is right depends on the project.

Pages: 237 (Multilabel Classification)

### Choices
- Average a per-label metric such as F1; macro weights each label by its number of instances, while weighted gives every label the same importance.
- Count an instance as correct only if all its labels are right; macro averages this over instances, while weighted averages it over the labels.
+ Average a per-label metric such as F1; macro gives every label the same importance, while weighted weights each label by its number of instances.
- Average a per-label metric such as F1; macro uses the harmonic mean across labels, while weighted uses the regular mean across labels.

## 19. What problem does a classifier chain solve for multilabel classification, and what does its cv argument change?

With a classifier that cannot handle several labels natively (such as a support vector machine), the obvious strategy is to train one independent model per label. The weakness is that independent models cannot exploit dependencies between labels: a large digit (7, 8 or 9) is twice as likely to be odd as even, yet the model for "odd" never learns what the model for "large" predicted.

A classifier chain (Scikit-Learn's ClassifierChain) puts the models in a sequence: each model receives the input features plus the predictions of all the models before it in the chain, so later models can use earlier labels as extra clues.

During training there is a choice of what to feed the later models. By default they are given the true labels of the earlier positions. With the cv argument set, the chain instead uses cross-validation to get clean (out-of-sample) predictions from each trained model and trains the later models on those, which better matches what they will actually receive at prediction time. The order of the models in the chain can affect performance.

Pages: 237-238 (Multilabel Classification)

### Choices
- It lets a binary classifier handle more than two classes by training one model per pair of classes; cv sets how many duels each class must win.
- It lets models for different labels share information by averaging their predictions; cv sets how many times the whole chain is retrained on shuffled label orders.
- It lets each label's model see the earlier models' predictions; with cv set, later models are trained on the true labels rather than on predictions.
+ It lets each label's model see the earlier models' predictions; with cv set, later models are trained on out-of-sample predictions rather than on the true labels.

## 109. You build a fraud detector. Only 0.5% of transactions are fraudulent, and your model reaches 99.2% cross-validated accuracy. Is that good, and what do you do next?
Type: scenario

It tells you almost nothing, and what it does tell you is bad.

1. Find the baseline. With 0.5% positives, a dummy classifier that always predicts "not fraud" is right 99.5% of the time. Your model's 99.2% is below a model that never detects any fraud.
2. Understand why accuracy fails here. The dataset is heavily skewed, so accuracy is dominated by the 99.5% of easy negatives. It cannot tell a model that finds most frauds from one that finds none.
3. Look at the positive class directly. Get out-of-sample predictions with cross-validation and build the confusion matrix. Then compute precision (of the transactions flagged, how many are fraud?) and recall (of the frauds, how many are flagged?).
4. Compare models with the precision/recall curve rather than the ROC curve, because the positive class is rare, and choose the decision threshold from that curve according to which error costs more.

The habit to keep: on skewed data, always compare accuracy with the "always predict the majority class" baseline before believing it.

Pages: 198-199, 218 (Measuring Accuracy Using Cross-Validation; The ROC Curve)

### Choices
- Yes: 99.2% means fewer than 1 error per 100 transactions, so the next step is to confirm the figure on the test set and tune the threshold there.
- No: with rare positives accuracy is unreliable, so switch to the ROC curve and its area, which is the measure best suited to very rare positive classes.
+ No: always predicting "not fraud" already scores 99.5%, so inspect the confusion matrix, precision and recall, and compare models with the precision/recall curve.
- No: the accuracy is inflated by cross-validation, so retrain on the full training set and measure accuracy on those same transactions instead.

## 110. A colleague says: "Our detector must reach 99% precision. I will just raise the decision threshold until it does." What is right and what is missing?
Type: scenario

What is right: precision can be pushed to almost any value by raising the threshold. With a high enough cut-off the model only flags the instances it is most sure about, and nearly all of those are true positives.

What is missing: the price is recall. Every true positive that falls below the raised threshold becomes a false negative. In the chapter, moving the 5-detector to 90% precision (threshold about 3,370 instead of 0) cut recall from 65% to 48%: more than half of the 5s were now missed. At 99% precision it would be far lower. A high-precision classifier with very low recall is rarely useful, so the right reply to "let's reach 99% precision" is "at what recall?".

What to do:
1. Get out-of-sample scores for the training set with cross-validation.
2. Compute precision and recall for every threshold and plot them.
3. Find the lowest threshold that gives the required precision (lowest, because it keeps the most recall), and read off the recall there.
4. If that recall is unacceptable, no threshold will fix it: you need a better model, one whose precision/recall curve sits closer to the top-right corner.

Pages: 211, 213-214 (The Precision/Recall Trade-Off)

### Choices
- Raising the threshold raises precision and recall together, so the only thing missing is a check that accuracy does not fall while the threshold goes up.
+ Raising the threshold can reach the precision target but lowers recall, so find the lowest threshold that meets it and check whether the remaining recall is acceptable.
- Raising the threshold lowers precision, so the colleague should lower it instead, and pick the highest threshold at which precision still reaches 99%.
- Raising the threshold can reach the precision target but raises the false positive rate, so pick the highest threshold available to keep the ROC curve near the diagonal.

## 111. A tumor-screening classifier's confusion matrix on 10,000 scans is: 9,000 true negatives, 600 false positives, 100 false negatives, 300 true positives. Work out its accuracy, precision, recall and false positive rate. What do they tell you?
Type: scenario

Start with the totals: 400 scans are actual positives (300 + 100) and 9,600 are actual negatives (9,000 + 600). The model flagged 900 scans (300 + 600).

```math
accuracy  = (9,000 + 300) / 10,000 = 93%
precision = 300 / (300 + 600)      = 33%
recall    = 300 / (300 + 100)      = 75%
FPR       = 600 / (600 + 9,000)    = 6.25%
```

What they say:
1. Accuracy looks fine but is worthless here: always predicting "no tumor" would score 96%, because only 4% of scans are positive.
2. Precision 33%: two out of three alarms are false. Recall 75%: one tumor in four is missed.
3. The false positive rate is only 6.25% even though false positives outnumber true positives two to one. It divides by the 9,600 negatives, which is why a ROC curve would flatter this model while precision exposes it.

For screening, the missed tumors are the costly error and false alarms can be ruled out by follow-up tests, so the natural move is to lower the decision threshold: recall rises, precision falls further. If the resulting precision is unworkable, the model itself has to improve.

Pages: 202-203, 206, 215, 218 (Confusion Matrices; Precision and Recall; The ROC Curve)

### Choices
- Accuracy 93%, precision 75%, recall 33%, false positive rate 6.25%: most alarms are real but most tumors are missed, so the threshold should be raised.
- Accuracy 93%, precision 33%, recall 75%, false positive rate 67%: the model flags two thirds of healthy scans, so the threshold should be raised.
- Accuracy 97%, precision 33%, recall 75%, false positive rate 6.25%: accuracy beats the 96% baseline, so the model is ready and the threshold can stay.
+ Accuracy 93%, precision 33%, recall 75%, false positive rate 6.25%: accuracy is below the 96% always-negative baseline, and a quarter of tumors are missed.

## 112. A colleague trains a classifier on the whole training set, predicts that same training set, and reports 99% precision and 98% recall from the resulting confusion matrix. What is wrong, and how should it be done?
Type: scenario

The predictions are not out-of-sample. Each instance was predicted by a model that had already seen it, label included, during training. A flexible model can partly memorize its training data, so these numbers measure how well it reproduces what it was shown, not how well it will do on new data. They are optimistic, sometimes wildly.

The tempting fix, predicting the test set instead, is also wrong at this stage. The test set should be used only once, at the very end; if you use it to compare models or choose thresholds, you start fitting your decisions to it and lose your only unbiased estimate.

The right way uses only the training set:
1. Run k-fold cross-validation in its prediction form: split the training set into k folds, and predict each fold with a model trained on the other folds.
2. Every training instance now has a clean prediction from a model that never saw it.
3. Build the confusion matrix, precision and recall from those predictions.

Expect the numbers to drop. That drop is the part of the original score that was memorization.

Pages: 201 (Confusion Matrices)

### Choices
- Nothing is wrong with the predictions; the issue is that precision and recall should be replaced by accuracy, which is the only metric that is valid on training data.
+ The model is being scored on instances it trained on, so the figures are optimistic; use cross-validation so each instance is predicted by a model that never saw it.
- The model is being scored on instances it trained on, so the figures are optimistic; score it on the test set instead, and tune the threshold there until they stabilize.
- The confusion matrix is only defined for multiclass tasks; for a binary task the colleague should report the area under the ROC curve on the training set.

## 113. You must classify 10 digit classes with a support vector machine on a large training set, and training is slow. A colleague suggests forcing one-versus-the-rest: "10 models instead of 45 must be faster." What is wrong with that reasoning?
Type: scenario

It counts models but ignores how much data each model trains on, and for this algorithm that is what matters.

1. One-versus-the-rest trains 10 binary classifiers, but each one is trained on the whole training set (one class against all the others).
2. One-versus-one trains 10 × 9 / 2 = 45 classifiers, but each one sees only the instances of its two classes, roughly a fifth of the data when the classes are balanced.
3. Support vector machines scale poorly with the size of the training set: training time grows much faster than the number of instances. So 45 small trainings are cheaper than 10 big ones.

That is why Scikit-Learn picks one-versus-one automatically for its support vector classifier, and one-versus-the-rest for most other binary algorithms, where training time grows more gently with the data and fewer models wins.

If training is still too slow, the levers are elsewhere: train on a subset (the chapter uses only the first 2,000 images for this model) or use an algorithm that scales better, such as an SGD classifier.

Pages: 223-224 (Multiclass Classification)

### Choices
- One-versus-the-rest needs N × (N − 1) / 2 models, not N, so with 10 classes it would actually train 45 models and one-versus-one only 10.
- One-versus-the-rest cannot be used with support vector machines at all, because they output duel counts rather than decision scores that can be compared across models.
+ Each one-versus-the-rest model trains on the whole set, and this algorithm scales poorly with training set size, so 45 models on two classes each train faster.
- Each one-versus-one model trains on the whole set while one-versus-the-rest models train on one class each, so the colleague is right and the default is simply slower.

## 114. Your classifier's precision/recall curve is fixed. You must pick a threshold for two uses: (a) selecting videos that are safe for children, (b) flagging shoplifters on camera for guards to check. Which way do you move the threshold in each case, and why?
Type: scenario

The model is the same in both cases; only the cost of each kind of error changes, and the threshold is how you express that cost.

(a) Safe videos: the positive class is "safe". A false positive is an unsafe video shown to a child, which is the error to avoid at almost any price. A false negative is a good video that gets rejected, which is cheap. So favor precision: raise the threshold until nearly everything that passes is safe, and accept that many good videos are rejected (low recall).

(b) Shoplifters: the positive class is "shoplifter". A false negative is a thief who walks out; a false positive is an alert that a guard looks at and dismisses. So favor recall: lower the threshold. The chapter's example is that 30% precision is fine as long as recall is 99%.

In both cases, read the consequence off the curve before committing: at the chosen threshold, what is the other metric? If precision at 99% recall is so low that guards drown in alerts, or recall at the required precision is near zero, the threshold cannot help and the model must improve.

This is also why the F1 score would be the wrong thing to optimize here: it favors thresholds where precision and recall are similar.

Pages: 206-207 (Precision and Recall; The Precision/Recall Trade-Off)

### Choices
- (a) Lower the threshold to favor recall, since rejecting good videos is the costly error; (b) raise it to favor precision, since false alerts waste the guards' time.
+ (a) Raise the threshold to favor precision, since letting a bad video through is the costly error; (b) lower it to favor recall, since missing a shoplifter is.
- (a) and (b): pick the threshold with the highest F1 score in both cases, since it gives the best balance between the two kinds of error for any task.
- (a) Raise the threshold to favor recall, since letting a bad video through is the costly error; (b) lower it to favor precision, since missing a shoplifter is.
