# Chapter 1 — The Machine Learning Landscape

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). The questions are the book's and the answers below are
the author's. Question 2 ("Can you name four types of applications where
it shines?") was removed because it is not a technical card; the other
cards keep their numbers, so there is a gap. The figures and the
"### Choices" multiple-choice options on each card were written by Claude,
not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 1. How would you define machine learning?

Machine Learning is about building systems that can learn from data. Learning means getting better at some task, given some performance measure.

Pages: 28-29 (What Is Machine Learning?)

### Choices
+ Building systems that learn from data: they get better at some task, as measured by some performance measure, as they gain experience.
- Building systems that store large amounts of data, so that any fact they have been given can be retrieved quickly and accurately on request.
- Writing programs whose rules are hand-coded by experts, then tested and refined until the measured performance on the task is good enough.
- Training an agent that picks actions in an environment and adjusts its policy so that it collects the most reward over time.

## 3. What is a labeled training set?

A labeled training set is a training set that contains the desired solution (a.k.a. a label) for each instance.

Pages: 40-41 (Supervised learning)

### Choices
- A training set in which every instance has been checked by hand, so that outliers and errors are removed before training starts.
+ A training set in which each instance comes with its desired solution, called a label, such as spam or ham for an email.
- A training set whose instances were grouped into clusters of similar instances by an algorithm, each instance carrying its cluster number.
- A part of the data that is held out from training and used only to compare candidate models with each other.

## 4. What are the two most common supervised tasks?

The two most common supervised tasks are regression and classification.

Figure: classification_vs_regression.svg | Classification predicts a class; regression predicts a number

Pages: 41-42 (Supervised learning)

### Choices
- Clustering, which groups similar instances together, and dimensionality reduction, which simplifies the data without losing too much information.
- Batch learning, which trains on all the data at once, and online learning, which trains incrementally on mini-batches.
+ Regression, which predicts a numeric target value, and classification, which predicts which class an instance belongs to.
- Anomaly detection, which flags unusual instances, and novelty detection, which flags instances unlike anything in a clean training set.

## 5. Can you name four common unsupervised tasks?

Common unsupervised tasks include clustering, visualization, dimensionality reduction, and association rule learning.

Figure: clustering_and_anomaly_detection.svg | Two unsupervised tasks: no labels are given in either case

Pages: 44-45, 48-49 (Unsupervised learning)

### Choices
- Classification, regression, ranking, and forecasting, all of which learn from instances that come with their desired solutions.
- Regression, clustering, reinforcement learning, and transfer learning, which all work without a performance measure.
- Feature selection, feature extraction, regularization, and hyperparameter tuning, which all prepare a model for training.
+ Clustering, visualization, dimensionality reduction, and association rule learning, all of which work on unlabeled data.

## 6. What type of algorithm would you use to allow a robot to walk in various unknown terrains?

Reinforcement Learning is likely to perform best if we want a robot to learn to walk in various unknown terrains, since this is typically the type of problem that Reinforcement Learning tackles. It might be possible to express the problem as a supervised or semi-supervised learning problem, but it would be less natural.

Figure: reinforcement_learning_loop.svg | The reinforcement learning loop: observe, act, get a reward, improve the policy

Pages: 52-54 (Reinforcement learning)

### Choices
+ Reinforcement learning: the robot is an agent that tries actions, receives rewards or penalties, and learns the policy that earns the most reward over time.
- Supervised classification: the robot is trained on a labeled set of terrain pictures and learns to output the name of the terrain it is standing on.
- Clustering: the robot groups the terrains it encounters into clusters of similar terrains and stores one fixed walking pattern for each cluster.
- Association rule learning: the robot digs through its sensor logs to discover which terrain attributes tend to occur together.

## 7. What type of algorithm would you use to segment your customers into multiple groups?

If you don't know how to define the groups, then you can use a clustering algorithm (unsupervised learning) to segment your customers into clusters of similar customers. However, if you know what groups you would like to have, then you can feed many examples of each group to a classification algorithm (supervised learning), and it will classify all your customers into these groups.

Pages: 38, 41, 44 (Examples of Applications; Supervised learning; Unsupervised learning)

### Choices
- Regression if you know the groups in advance (predict each customer's group number as a value), otherwise dimensionality reduction to merge the customers.
+ Clustering if you don't know how to define the groups; a classification algorithm if you know the groups and have examples of each.
- Anomaly detection if you don't know the groups, since customers that look unusual form the segments; reinforcement learning if you do.
- Classification if you don't know how to define the groups; clustering if you know the groups and have labeled examples of each.

## 8. Would you frame the problem of spam detection as a supervised learning problem or an unsupervised learning problem?

Spam detection is a typical supervised learning problem: the algorithm is fed many emails along with their labels (spam or not spam).

Pages: 40-41 (Supervised learning)

### Choices
- Unsupervised: the filter is fed unlabeled emails and groups them into clusters, and the cluster with the most unusual words is spam.
- Reinforcement: the filter is an agent that sends emails to folders and is rewarded or penalized by the environment for each choice.
+ Supervised: the algorithm is fed many emails along with their labels (spam or not spam) and learns to classify new ones.
- Self-supervised: the filter masks words in unlabeled emails, learns to predict them, and the masked words serve as the spam labels.

## 9. What is an online learning system?

An online learning system can learn incrementally, as opposed to a batch learning system. This makes it capable of adapting rapidly to both changing data and autonomous systems, and of training on very large quantities of data.

Pages: 56-58 (Online learning)

### Choices
- A system that is trained from scratch on the full dataset each time new data arrives, and then replaces the model in production.
- A system that makes predictions for users over a network connection, whether or not it keeps learning after it is launched.
+ A system that learns incrementally from instances or mini-batches, so it can adapt quickly to changing data and train on huge datasets.
- A system that memorizes the training examples and compares each new instance to them using a similarity measure.

## 10. What is out-of-core learning?

Out-of-core algorithms can handle vast quantities of data that cannot fit in a computer's main memory. An out-of-core learning algorithm chops the data into mini-batches and uses online learning techniques to learn from these mini-batches.

Pages: 56-58 (Online learning)

### Choices
+ Training on data too large for a computer's main memory by loading it in mini-batches and learning incrementally with online learning techniques.
- Training a model across many devices, such as smartphones, without the raw data ever leaving each device, to protect privacy.
- Training on all the available data at once, offline, and then launching the model so it runs without learning anymore.
- Reusing a model pretrained on one large dataset as the starting point for a different task that has much less data.

## 11. What type of algorithm relies on a similarity measure to make predictions?

An instance-based learning system learns the training data by heart; then, when given a new instance, it uses a similarity measure to find the most similar learned instances and uses them to make predictions.

Figure: model_vs_instance_based.svg | Instance-based (average of the 3 nearest neighbors) versus model-based (a fitted line) predictions for the same new instance

Pages: 61-62 (Instance-based learning)

### Choices
- A model-based learning system: it tunes parameters to minimize a cost function on the training set, then predicts with the fitted prediction function.
+ An instance-based learning system: it learns the training data by heart and predicts from the most similar learned instances.
- A reinforcement learning system: it compares the reward of each possible action and performs the one that looks most similar to past successes.
- A regularized learning system: it measures how similar the model's parameters are to zero and penalizes the ones that are far away.

## 12. What is the difference between a model parameter and a model hyperparameter?

A model has one or more model parameters that determine what it will predict given a new instance (e.g., the slope of a linear model). A learning algorithm tries to find optimal values for these parameters such that the model generalizes well to new instances. A hyperparameter is a parameter of the learning algorithm itself, not of the model (e.g., the amount of regularization to apply).

Pages: 66-68, 87 (Model-based learning and a typical machine learning workflow; Overfitting the Training Data)

### Choices
- A model parameter is set by the practitioner before training; a hyperparameter is found by the learning algorithm while it fits the data.
- A model parameter belongs to instance-based models; a hyperparameter belongs to model-based models such as linear regression.
- A model parameter measures how bad the predictions are on the training data; a hyperparameter measures how bad they are on new instances.
+ A model parameter is learned from the data and determines predictions; a hyperparameter is a setting of the learning algorithm itself, fixed before training.

## 13. What do model-based algorithms search for? What is the most common strategy they use to succeed? How do they make predictions?

Model-based learning algorithms search for an optimal value for the model parameters such that the model will generalize well to new instances. We usually train such systems by minimizing a cost function that measures how bad the system is at making predictions on the training data, plus a penalty for model complexity if the model is regularized. To make predictions, we feed the new instance's features into the model's prediction function, using the parameter values found by the learning algorithm.

Figure: cost_function_residuals.svg | Training searches for the parameter values that make the cost (the total error on the training examples) as small as possible

Pages: 68-72, 84-85 (Model-based learning and a typical machine learning workflow; Overfitting the Training Data)

### Choices
+ Parameter values that generalize well; they usually minimize a cost function on the training data (plus any regularization penalty); they predict with the fitted prediction function.
- The most similar training instances; they usually store the whole training set by heart; they predict by averaging the targets of the nearest neighbors.
- The best hyperparameter values; they usually minimize the error measured on the test set; they predict by using the model that scored best on that set.
- Parameter values that generalize well; they usually maximize a cost function on the validation data; they predict by looking up the closest training example.

## 14. Can you name four of the main challenges in machine learning?

Some of the main challenges in Machine Learning are the lack of data, poor data quality, nonrepresentative data, uninformative features, excessively simple models that underfit the training data, and excessively complex models that overfit the data.

Pages: 73-74, 88-89 (Main Challenges of Machine Learning; Stepping Back)

### Choices
- Too much training data, too many relevant features, models that are too fast to train, and test sets that are too large.
- Supervised, unsupervised, semi-supervised, and reinforcement learning, which are the four ways of guiding a system during training.
+ Too little data, poor-quality or nonrepresentative data, uninformative features, and models too simple (underfitting) or too complex (overfitting).
- Choosing a learning rate, choosing a batch size, choosing a similarity measure, and choosing how often to retrain the model.

## 15. If your model performs great on the training data but generalizes poorly to new instances, what is happening? Can you name three possible solutions?

If a model performs great on the training data but generalizes poorly to new instances, the model is likely overfitting the training data (or we got extremely lucky on the training data). Possible solutions to overfitting are getting more data, simplifying the model (selecting a simpler algorithm, reducing the number of parameters or features used, or regularizing the model), or reducing the noise in the training data.

Figure: underfit_good_overfit.svg | An overfit model has a tiny training error but a larger error on new instances

Pages: 82-84 (Overfitting the Training Data)

### Choices
- The model is underfitting; fix it with a more powerful model, better features, or fewer constraints such as less regularization.
+ The model is overfitting; fix it by getting more data, simplifying or regularizing the model, or reducing noise in the training data.
- The model is overfitting; fix it by adding more parameters, training for longer, or reducing the regularization hyperparameter.
- The training data does not match production data; fix it by holding out a train-dev set and making the training data look like production data.

## 16. What is a test set, and why would you want to use it?

A test set is used to estimate the generalization error that a model will make on new instances, before the model is launched in production.

Pages: 89-90 (Testing and Validating)

### Choices
- A held-out set used to compare candidate models and pick the best hyperparameter values before the final model is trained.
- A part of the training set that the model is not trained on, used to tell overfitting apart from data mismatch.
+ A held-out set used to estimate the generalization error, the error on new instances, before the model is launched in production.
- A set of the hardest training instances, used to check that the model has learned every example it was trained on.

## 17. What is the purpose of a validation set?

A validation set is used to compare models. It makes it possible to select the best model and tune the hyperparameters.

Figure: holdout_validation.svg | Holdout validation: candidates are compared on the validation set, never on the test set

Pages: 90-91 (Hyperparameter Tuning and Model Selection)

### Choices
+ To compare candidate models: it lets you select the best model and tune hyperparameters without using the test set.
- To estimate the final model's generalization error once, just before it is launched into production.
- To give the learning algorithm extra instances to train on when the training set is too small.
- To detect a mismatch between the training data and the data the model will see in production.

## 18. What is the train-dev set, when do you need it, and how do you use it?

The train-dev set is used when there is a risk of mismatch between the training data and the data used in the validation and test datasets (which should always be as close as possible to the data used once the model is in production). The train-dev set is a part of the training set that's held out (the model is not trained on it). The model is trained on the rest of the training set, and evaluated on both the train-dev set and the validation set. If the model performs well on the training set but not on the train-dev set, then the model is likely overfitting the training set. If it performs well on both the training set and the train-dev set, but not on the validation set, then there is probably a significant data mismatch between the training data and the validation + test data, and you should try to improve the training data to make it look more like the validation + test data.

Figure: train_dev_set.svg | Where the train-dev set comes from and how to read the results

Pages: 93-94 (Data Mismatch)

### Choices
- A part of the test set used for tuning hyperparameters; you need it when the validation set is too small, and the best model on it wins.
- A part of the production data added to the training set; poor results on it mean the model is underfitting and needs more parameters.
+ A held-out part of the training data, needed when training data may differ from validation data; poor results on it mean overfitting, good results there but poor on validation mean data mismatch.
- A held-out part of the training data, needed when training data may differ from validation data; poor results on it mean data mismatch, good results there but poor on validation mean overfitting.

## 19. What can go wrong if you tune hyperparameters using the test set?

If you tune hyperparameters using the test set, you risk overfitting the test set, and the generalization error you measure will be optimistic (you may launch a model that performs worse than you expect).

Pages: 90 (Hyperparameter Tuning and Model Selection)

### Choices
- You risk underfitting the test set, so the generalization error you measure will be pessimistic and you may discard a good model.
+ You risk overfitting the test set, so the generalization error you measure will be optimistic and the model may do worse in production.
- You risk shrinking the training set, so the final model will be trained on less data than the candidates it was compared against.
- You risk data mismatch, because the test set stops being representative of production data once hyperparameters are tuned on it.
