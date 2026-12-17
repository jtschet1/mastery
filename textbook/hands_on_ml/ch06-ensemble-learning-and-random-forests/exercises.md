# Chapter 6 — Ensemble Learning and Random Forests

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. Answers below
are the author's, from the exercise solutions at the end of
`handson-mlp-main/06_ensemble_learning_and_random_forests.ipynb`, converted
to plain text for the flashcard app.

Revision notes: every card now ends with a `### Choices` block (four options for
the multiple-choice mode), and some answers include a `Figure:` line. The choices
and the figures (made by figures/make_figures.py) were written by Claude, not the
author; the answer text itself is still the author's, unchanged. No card was
removed from this file: all seven questions are technical.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; see the book for the full text. Each one is a problem in
coding_problems.md, with the author's solution from the same notebook.

- 8. Voting ensemble on MNIST: split 50k/10k/10k, train a random forest,
  extra-trees, and SVM, combine them with hard or soft voting, and compare
  on the test set.
- 9. Stacking: train a blender on the classifiers' validation-set
  predictions, evaluate the ensemble on the test set, then compare with
  StackingClassifier.

## 1. If you have trained five different models on the exact same training data, and they all achieve 95% precision, is there any chance that you can combine these models to get better results? If so, how? If not, why?

If you have trained five different models and they all achieve 95% precision, you can try combining them into a voting ensemble, which will often give you even better results. It works better if the models are very different (e.g., an SVM classifier, a Decision Tree classifier, a Logistic Regression classifier, and so on). It is even better if they are trained on different training instances (that's the whole point of bagging and pasting ensembles), but if not this will still be effective as long as the models are very different.

Pages: 331-332, 334-335 (Voting Classifiers; Bagging and Pasting)

### Choices
- No: models trained on the exact same data make exactly the same errors, so a vote among them can never do better than the best single model.
- No: voting only helps weak learners that barely beat random guessing, and models at 95% precision are already strong learners with nothing left to gain.
+ Yes: combine them into a voting ensemble, which often does even better, especially if the models are very different, and better still if trained on different instances.
- Yes, provided all five use the same algorithm and hyperparameters, since a voting ensemble needs predictors whose errors are as strongly correlated as possible.

## 2. What is the difference between hard and soft voting classifiers?

A hard voting classifier just counts the votes of each classifier in the ensemble and picks the class that gets the most votes. A soft voting classifier computes the average estimated class probability for each class and picks the class with the highest probability. This gives high-confidence votes more weight and often performs better, but it works only if every classifier is able to estimate class probabilities (e.g., for the SVM classifiers in Scikit-Learn you must set probability=True).

Figure: hard_vs_soft_voting.svg | One instance, three classifiers: hard voting counts 2 votes to 1 for class 1, while soft voting averages the probabilities and lets the one very confident classifier win

Pages: 331, 335 (Voting Classifiers)

### Choices
- Hard voting averages the classifiers' estimated class probabilities and picks the highest; soft voting counts one vote per classifier and picks the most frequent class.
- Hard voting weighs each classifier's vote by its accuracy on the weighted training set; soft voting gives every classifier the same weight whatever its accuracy.
- Hard voting picks the class with the most votes; soft voting trains a blender model on the classifiers' predictions and lets that model make the final prediction.
+ Hard voting picks the class with the most votes; soft voting averages the estimated class probabilities and picks the highest, so confident votes weigh more, but all classifiers must estimate probabilities.

## 3. Is it possible to speed up training of a bagging ensemble by distributing it across multiple servers? What about pasting ensembles, boosting ensembles, random forests, or stacking ensembles?

It is quite possible to speed up training of a bagging ensemble by distributing it across multiple servers, since each predictor in the ensemble is independent of the others. The same goes for pasting ensembles and Random Forests, for the same reason. However, each predictor in a boosting ensemble is built based on the previous predictor, so training is necessarily sequential, and you will not gain anything by distributing training across multiple servers. Regarding stacking ensembles, all the predictors in a given layer are independent of each other, so they can be trained in parallel on multiple servers. However, the predictors in one layer can only be trained after the predictors in the previous layer have all been trained.

Pages: 337, 341, 347, 355-356 (Bagging and Pasting; Random Forests; AdaBoost; Stacking)

### Choices
+ Yes for bagging, pasting and random forests, whose predictors are independent; no for boosting, which is sequential; stacking parallelizes within a layer, but the layers must be trained in order.
- Yes for all five: every ensemble method trains its predictors independently of one another, so each predictor can always be sent to a different server.
- Yes for boosting and stacking, whose predictors each work on different data; no for bagging, pasting and random forests, whose predictors must share one sampled training set.
- Yes for bagging and random forests only; pasting, boosting and stacking all need each predictor to know which instances the previous predictors already used.

## 4. What is the benefit of out-of-bag evaluation?

With out-of-bag evaluation, each predictor in a bagging ensemble is evaluated using instances that it was not trained on (they were held out). This makes it possible to have a fairly unbiased evaluation of the ensemble without the need for an additional validation set. Thus, you have more instances available for training, and your ensemble can perform slightly better.

Pages: 339-340 (Out-of-Bag Evaluation)

### Choices
- Each predictor is trained mostly on the instances its predecessor got wrong, so the ensemble concentrates on the hard cases and reaches a lower bias.
+ Each predictor is evaluated on instances it was not trained on, giving a fairly unbiased evaluation of the ensemble without a separate validation set, so more instances remain for training.
- The training set is split into k folds and the ensemble is trained k times, each time evaluated on a different fold, which gives k separate evaluation scores.
- The instances that were never sampled, which are mostly outliers, are removed from the training set, so the ensemble trains on cleaner data and overfits less.

## 5. What makes extra-trees ensembles more random than regular random forests? How can this extra randomness help? Are extra-trees classifiers slower or faster than regular random forests?

When you are growing a tree in a Random Forest, only a random subset of the features is considered for splitting at each node. This is true as well for Extra-Trees, but they go one step further: rather than searching for the best possible thresholds, like regular Decision Trees do, they use random thresholds for each feature. This extra randomness acts like a form of regularization: if a Random Forest overfits the training data, Extra-Trees might perform better. Moreover, since Extra-Trees don't search for the best possible thresholds, they are much faster to train than Random Forests. However, they are neither faster nor slower than Random Forests when making predictions.

Pages: 342 (Extra-Trees)

### Choices
- They consider a random subset of features at each node, whereas random forests consider all features; this lowers bias, and they are slower to train.
- They train each tree on a random sample of the instances drawn without replacement; this lowers variance, and they are slower when making predictions.
+ They also use random thresholds for each feature instead of searching for the best ones; this acts as regularization, and they train much faster but predict at the same speed.
- They also use random thresholds for each feature instead of searching for the best ones; this helps when a random forest underfits, and they predict much faster.

## 6. If your AdaBoost ensemble underfits the training data, which hyperparameters should you tweak, and how?

If your AdaBoost ensemble underfits the training data, you can try increasing the number of estimators or reducing the regularization hyperparameters of the base estimator. You may also try slightly increasing the learning rate.

Pages: 346, 348-349 (AdaBoost)

### Choices
- Reduce the number of estimators or regularize the base estimator more strongly; you may also try slightly decreasing the learning rate.
- Keep the number of estimators fixed and sharply lower the learning rate, so that each predictor's contribution shrinks and the ensemble generalizes better.
- Set n_iter_no_change to a small value so training stops early, and lower subsample so each predictor is trained on fewer instances.
+ Increase the number of estimators or reduce the regularization of the base estimator; you may also try slightly increasing the learning rate.

## 7. If your gradient boosting ensemble overfits the training set, should you increase or decrease the learning rate?

If your Gradient Boosting ensemble overfits the training set, you should try decreasing the learning rate. You could also use early stopping to find the right number of predictors (you probably have too many).

Pages: 351-353 (Gradient Boosting)

Figure: gbrt_trees_and_learning_rate.svg | Gradient boosting on a noisy parabola: with learning rate 1.0 the validation error bottoms out after a few trees and then rises while the training error goes to zero; with 0.05 it needs more trees but ends lower

### Choices
- Increase it, so that each tree contributes more, fewer trees are needed, and the ensemble has less capacity to fit the noise.
+ Decrease it; you could also use early stopping to find the right number of predictors, since you probably have too many.
- Decrease it, and also add more trees and raise n_iter_no_change, so that training runs longer and averages the noise out.
- Leave it: as in AdaBoost it only scales the weights of misclassified instances, so the fix is a deeper base estimator.
