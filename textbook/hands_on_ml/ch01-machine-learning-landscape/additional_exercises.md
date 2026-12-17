# Chapter 1 — The Machine Learning Landscape

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md.

Card 1 is the original supplementary card. Cards numbered from 101 upward
were added later, and file order is study order. Cards marked
`Type: foundation` teach a concept that other cards (here or in
exercises.md) rely on without explaining it. Cards marked `Type: scenario`
describe a situation from practice to diagnose or decide on. The figures
and the "### Choices" multiple-choice options are also Claude's.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. What is the difference between supervised and unsupervised learning, and what are features, labels and targets?
Type: foundation

The difference is whether the training data comes with the answers.

- Supervised learning: every training instance includes the desired solution, called a label. A spam filter is trained on emails that are each marked spam or ham.
- Unsupervised learning: the training data is unlabeled, and the system tries to find structure without a teacher, for example groups of similar blog visitors.

Vocabulary: a feature (also called an attribute or predictor) is an input describing an instance, such as a car's mileage, age and brand. The label or target is the output you want predicted, such as the car's price. Target is the more common word in regression, label in classification, but they are generally treated as synonyms.

Pages: 40-41, 44 (Supervised learning; Unsupervised learning)

### Choices
- Supervised learning trains on all the data at once before launch; unsupervised learning keeps learning from new instances after the model is in production.
+ Supervised learning trains on instances that include the desired output (the label or target); unsupervised learning trains on unlabeled data and must find structure itself.
- Supervised learning has a human check each prediction during training; unsupervised learning generates its own labels by masking part of each input.
- Supervised learning trains on unlabeled features only; unsupervised learning trains on instances that include the desired output (the label or target).

## 102. Define classification and regression. How can a regression model end up doing classification?
Type: foundation

Both are supervised tasks; they differ in what is predicted.

- Classification predicts which class an instance belongs to, out of a fixed set. The spam filter outputs spam or ham.
- Regression predicts a numeric target value, such as the price of a car, from features such as mileage, age and brand.

The line between the model families is blurry. Logistic regression, despite its name, is commonly used for classification: it outputs a number that is the probability of belonging to a class (say, a 20% chance of being spam), and you turn that probability into a class decision.

A quick test: if the answer is a category, it is classification; if the answer is a quantity where being off by a little is better than being off by a lot, it is regression.

Figure: classification_vs_regression.svg | Classification predicts a class; regression predicts a number

Pages: 41-42 (Supervised learning)

### Choices
- Classification groups unlabeled instances into clusters; regression predicts a class from labeled examples; a regression model classifies once its clusters are named.
- Classification predicts a numeric value; regression predicts a class; a regression model classifies whenever its target values happen to be whole numbers.
+ Classification predicts a class; regression predicts a numeric value; a model such as logistic regression classifies by outputting the probability of belonging to a class.
- Classification predicts a class; regression predicts a numeric value; a regression model classifies by being trained on unlabeled data instead of labeled data.

## 103. What is clustering, and what makes it unsupervised?
Type: foundation

Clustering is the task of detecting groups of similar instances in a dataset. It is unsupervised because you never tell the algorithm which group any instance belongs to, or even what the groups are: it finds them from the features alone.

Example: run clustering on data about your blog's visitors (age group, region, interests, session length). It might find that 40% are teenagers who love comic books and read after school, and 20% are adults who enjoy sci-fi and visit on weekends. A hierarchical clustering algorithm can go on to split each group into smaller subgroups.

Contrast with classification: there the groups (classes) are defined in advance and each training instance is labeled with its class.

Figure: clustering_and_anomaly_detection.svg | Left: clusters found from the features alone. Right: anomaly detection, another unsupervised task

Pages: 44-45 (Unsupervised learning)

### Choices
- Clustering assigns each instance to one of several classes defined in advance; it is unsupervised because the classes are chosen without consulting a domain expert.
- Clustering merges several correlated features into one; it is unsupervised because the merged feature is not checked against the original ones.
- Clustering flags the instances that look different from the normal ones; it is unsupervised because the unusual instances are removed without review.
+ Clustering detects groups of similar instances; it is unsupervised because the algorithm is never told which group an instance belongs to.

## 104. What is dimensionality reduction, and how does feature extraction achieve it?
Type: foundation

Dimensionality reduction simplifies the data, meaning it reduces the number of features (dimensions), without losing too much information.

One way is feature extraction: merge several correlated features into one. A car's mileage is strongly correlated with its age, so the two can be merged into a single feature representing the car's wear and tear.

Why bother: the algorithm you feed the reduced data to runs much faster, the data takes less disk and memory space, and sometimes the model even performs better.

A close relative is visualization: algorithms that squeeze complex unlabeled data down to 2D or 3D so it can be plotted, while trying to preserve its structure (for instance, keeping separate clusters from overlapping).

Pages: 45-46 (Unsupervised learning)

### Choices
+ It reduces the number of features without losing too much information; feature extraction does it by merging several correlated features into one.
- It reduces the number of training instances without losing too much information; feature extraction does it by keeping one instance per cluster.
- It reduces the number of features by keeping the most useful existing ones unchanged; feature extraction does it by dropping the features least correlated with the target.
- It reduces the number of model parameters to limit overfitting; feature extraction does it by forcing the least useful parameters to stay small.

## 105. What is anomaly detection, and how does novelty detection differ from it?
Type: foundation

Anomaly detection learns what normal instances look like, then flags instances that look unusual: suspicious credit card transactions, manufacturing defects, or outliers to remove from a dataset. It is trained on mostly normal instances, so a few anomalies in the training set are tolerated.

Novelty detection aims to detect new instances that look different from all instances in the training set. That requires a very clean training set, with no instance of the kind you want flagged.

The book's example: thousands of dog pictures, 1% of them Chihuahuas. A novelty detector should not flag a new Chihuahua picture, because Chihuahuas were in the training set. An anomaly detector may well flag it, because Chihuahuas are so rare and so different from the other dogs.

Pages: 47-48 (Unsupervised learning)

### Choices
- Anomaly detection needs a perfectly clean training set and flags only things never seen before; novelty detection tolerates rare oddities in training and may flag them later.
+ Anomaly detection flags instances that look unusual, even kinds present but rare in training; novelty detection flags only instances unlike everything in a clean training set.
- Anomaly detection groups similar instances together; novelty detection discovers relations between attributes, such as products that are often bought together.
- Anomaly detection is supervised and needs each anomaly labeled; novelty detection is the unsupervised version, which needs no labels at all.

## 106. What is semi-supervised learning, and how do such algorithms typically work?
Type: foundation

Semi-supervised learning works with data that is partially labeled: usually plenty of unlabeled instances and a few labeled ones, because labeling is time-consuming and costly.

Most semi-supervised algorithms combine an unsupervised step with a supervised one. A typical recipe:

1. Cluster all the instances, labeled or not, into groups of similar instances.
2. Give every unlabeled instance the most common label in its cluster.
3. Now the whole dataset is labeled, so train any supervised algorithm on it.

Example: a photo service clusters faces so that it knows the same person appears in photos 1, 5 and 11 (the unsupervised part). You then supply one name per person, and it can name everyone in every photo.

Pages: 49-50 (Semi-supervised learning)

### Choices
- It works with fully unlabeled data and creates every label itself, for example by masking part of each input and training a model to restore it.
- It works with fully labeled data but lets the model see only half of the labels, keeping the other half aside to measure the generalization error.
+ It works with partially labeled data, typically by clustering all instances and spreading each cluster's most common label to its unlabeled members before supervised training.
- It works with an agent that receives a reward for some of its actions only, and must guess the reward for the rest.

## 1. What is self-supervised learning, and how is a self-supervised model usually put to work on the task you actually care about?

Self-supervised learning generates labels from unlabeled data itself, so any supervised algorithm can train on it. For example, mask a small patch of each image and train a model to restore it: the masked image is the input, the original is the label. Large language models are pretrained similarly, by predicting hidden words in huge text corpora.

The pretrained model is rarely the end goal. To fill in blanks well it must learn what the data looks like (restoring a cat's masked face means knowing cats from dogs), so you adapt it to the task you care about, say classifying pet species, and fine-tune it: continue training it on a labeled dataset for that task, which can be much smaller. Reusing knowledge from one task on another is called transfer learning.

It's best treated as its own category: the data is unlabeled, yet training uses generated labels and targets supervised-style tasks such as classification, not clustering.

Pages: 50-52 (Self-supervised learning)

### Choices
- It trains on a few labeled instances plus many unlabeled ones, spreading labels through clusters; the result is used directly as the final model.
- It lets an agent label its own actions with rewards; the learned policy is then applied with learning switched off.
+ It generates labels from the unlabeled data itself, such as a masked part to restore; the pretrained model is then fine-tuned on a smaller labeled dataset for the real task.
- It generates labels from the unlabeled data itself, such as a masked part to restore; the pretrained model is then used to cluster the data for the real task.

## 107. In reinforcement learning, what are the agent, the reward and the policy?
Type: foundation

Reinforcement learning has no labeled examples. Instead:

- The agent is the learning system. It observes the environment, then selects and performs actions.
- The reward is the feedback it gets in return. Penalties are just negative rewards.
- The policy is the agent's strategy: it defines which action to choose in a given situation. Learning means finding the policy that collects the most reward over time.

Examples: robots learning to walk, or AlphaGo, which learned its winning policy by analyzing millions of games and then playing against itself. During its matches against the champion, learning was switched off: it only applied the policy it had learned.

Figure: reinforcement_learning_loop.svg | The reinforcement learning loop

Pages: 52, 54 (Reinforcement learning)

### Choices
- The agent is the environment being observed; the reward is the label attached to each training instance; the policy is the cost function being minimized.
- The agent is the learning system that acts; the reward is feedback on its actions; the policy is the list of rewards it has collected so far.
- The agent is the human who labels examples; the reward is the model's accuracy on the test set; the policy is the choice of hyperparameters.
+ The agent is the learning system that acts; the reward is feedback on its actions; the policy is its strategy for choosing an action in each situation.

## 108. What is batch learning, and what is data drift?
Type: foundation

In batch learning the system must be trained on all the available data at once. That takes a lot of time and computing resources, so it is done offline: train first, then launch the model, which runs without learning anymore (offline learning). To teach it about new data you train a new version from scratch on the full dataset, old data plus new, and swap it in.

Data drift (or model rot) is the slow decay of a model's performance because the world keeps evolving while the model stays the same. The cure is to retrain regularly on up-to-date data. How often depends on the use case: a cat-versus-dog classifier decays slowly, a financial market predictor decays fast.

Limits of batch learning: full retraining can take hours and cost a lot, so it suits daily or weekly updates, not data that changes rapidly or datasets too big to retrain on.

Pages: 54-56 (Batch learning)

### Choices
+ Batch learning trains on all the available data at once, offline; data drift is a model's slow decay as the world changes while the model does not.
- Batch learning trains incrementally on small groups of instances called mini-batches; data drift is the forgetting of old data caused by a high learning rate.
- Batch learning trains on all the available data at once, offline; data drift is the gap between training data and production data that a train-dev set reveals.
- Batch learning trains one model per batch of data and averages them; data drift is the random variation between those models' predictions.

## 109. In online learning, what does the learning rate control, and what goes wrong at each extreme?
Type: foundation

In online learning the system is trained incrementally, on instances fed one at a time or in small groups called mini-batches. The learning rate controls how fast the system adapts to new data.

- High learning rate: it adapts rapidly, but it also quickly forgets the old data. This is called catastrophic forgetting. A spam filter like this would flag only the latest kinds of spam it was shown.
- Low learning rate: the system has more inertia. It learns more slowly, but it is less sensitive to noise in the new data and to runs of nonrepresentative data points (outliers).

A related risk: if bad data is fed to a live online system (a broken sensor, someone gaming a search engine), performance declines, faster with a high learning rate. So monitor the system, be ready to switch learning off and revert to an earlier state, and watch the input data for anomalies.

Pages: 60-61 (Online learning)

### Choices
- It controls how many instances go in each mini-batch; too high and the data no longer fits in memory, too low and each learning step becomes too noisy.
- It controls how fast the system adapts to new data; too high and it has too much inertia and ignores new patterns, too low and it forgets old data.
+ It controls how fast the system adapts to new data; too high and it quickly forgets old data, too low and it learns slowly but resists noise.
- It controls how strongly the model is constrained; too high and the model becomes almost flat and underfits, too low and it overfits the training data.

## 110. How does k-nearest neighbors regression make a prediction, and why is it called instance-based?
Type: foundation

k-nearest neighbors regression has no training phase beyond storing the training set. To predict for a new instance:

1. Measure how similar the new instance is to every stored instance (for example, the distance between feature values).
2. Take the k most similar ones, the nearest neighbors.
3. Predict the average of their target values.

The book's example, with k = 3: Puerto Rico's GDP per capita is 33,442 USD. The three countries closest in GDP have life satisfactions of 6.1, 5.4 and 5.7, so the prediction is their mean, 5.73.

It is instance-based learning because the system generalizes by comparing new cases to memorized examples with a similarity measure, not by fitting parameters. That works well on small, changing datasets but scales poorly: you must ship the whole training set to production, every prediction needs a search for similar instances, and it struggles with high-dimensional data such as images.

Figure: model_vs_instance_based.svg | The 3 nearest neighbors (circled) give 5.73; a fitted linear model gives 6.02 for the same country

Pages: 61-62, 71 (Instance-based learning; Model-based learning and a typical machine learning workflow)

### Choices
- It fits a line through the k training instances with the largest targets and reads the prediction off that line; the line's parameters are the stored instances.
+ It finds the k training instances most similar to the new one and averages their targets; it is instance-based because it memorizes examples and compares against them.
- It groups the training set into k clusters and predicts the number of the nearest cluster; it is instance-based because each cluster is an instance.
- It trains k separate models on random subsets of the data and averages their predictions; it is instance-based because each model sees different instances.

## 111. What happens when you train a model-based system such as linear regression? Define model parameters, cost function and inference.
Type: foundation

Model-based learning builds a model of the examples and uses it to predict. For life satisfaction against GDP per capita, the book selects a linear model:

```math
life_satisfaction = θ₀ + θ₁ × GDP_per_capita
```

θ₀ (the height of the line) and θ₁ (its slope) are the model parameters: different values give different lines. Training means running an algorithm that finds the parameter values that best fit the training data.

Best is defined by a performance measure. A cost function (or loss function) measures how bad the model is, for linear regression the distance between the line's predictions and the training examples, and training minimizes it. A utility function (or fitness function) measures how good a model is, and would be maximized instead.

Here training finds θ₀ = 3.75 and θ₁ = 6.78 × 10⁻⁵. Inference is using the trained model on a new case: for a GDP of 33,442 USD, 3.75 + 33,442 × 6.78 × 10⁻⁵ ≈ 6.02.

Figure: cost_function_residuals.svg | The cost function adds up the errors between the line and the training examples; training picks the line with the lowest cost

Pages: 66, 68, 70-72 (Model-based learning and a typical machine learning workflow)

### Choices
- Training stores the examples; the parameters are the stored examples; the cost function measures similarity between examples; inference averages the nearest neighbors.
- Training finds the parameter values that maximize the cost function; the cost function measures how good the model is; inference is choosing the type of model.
- Training finds the hyperparameter values that minimize the cost on the test set; the cost function measures model complexity; inference is retraining on new data.
+ Training finds the parameter values that minimize a cost function; the cost function measures how bad the model's predictions are; inference is predicting for new cases.

## 112. What is underfitting, and how do you fix it?
Type: foundation

Underfitting is the opposite of overfitting: the model is too simple to learn the underlying structure of the data. Its predictions are inaccurate even on the training examples, so the telltale sign is a high error on the training set itself, not just on new data. A straight line fitted to data that curves is the classic case.

The main fixes:

1. Select a more powerful model, with more parameters.
2. Feed better features to the learning algorithm (feature engineering).
3. Reduce the constraints on the model, for example by lowering the regularization hyperparameter.

Note what is not on the list: gathering more training data. A model that cannot represent the pattern will not learn it from more examples of the same pattern.

Figure: underfit_good_overfit.svg | Underfitting: high error even on the training data. Overfitting: tiny training error, larger error on new instances

Pages: 87 (Underfitting the Training Data)

### Choices
+ The model is too simple to learn the data's structure, so it is inaccurate even on the training set; use a more powerful model, better features, or fewer constraints.
- The model is too complex for the amount of data, so it is accurate only on the training set; get more data, simplify the model, or reduce noise.
- The model is too simple to learn the data's structure, so it is inaccurate even on the training set; gather more training data or increase the regularization.
- The model was trained on data that differs from production data, so it is inaccurate on the validation set; make the training data resemble production data.

## 113. What is regularization, and how does it reduce overfitting?
Type: foundation

Regularization means constraining a model to make it simpler and reduce the risk of overfitting.

Take the linear model with parameters θ₀ (height) and θ₁ (slope). It has two degrees of freedom: the learning algorithm can adjust both to fit the training data. Force θ₁ = 0 and only one remains: the best the algorithm can do is a flat line near the mean. Allow θ₁ to change but force it to stay small, and the model has somewhere between one and two degrees of freedom: simpler than the free model, more flexible than the flat one.

The regularized model fits the training data a little worse, but it is less able to chase noise, so it can generalize better to new instances.

How much to regularize is set by a hyperparameter, chosen before training and constant during it. Too large a value gives an almost flat model that will not overfit but will not find a good solution either (underfitting).

Figure: regularization.svg | Trained on the same few instances, the regularized line has a smaller slope and lands closer to the instances it never saw

Pages: 84-85, 87 (Overfitting the Training Data)

### Choices
- Adding more parameters to a model so it can fit the training data more closely, which lowers the training error and therefore the error on new instances.
- Removing outliers and fixing errors in the training data so that the model has less noise to learn, which improves its fit to the training set.
+ Constraining a model, such as keeping a parameter small, so it is simpler: it fits the training data slightly worse but is less able to fit noise.
- Holding out part of the training set to compare candidate models, so that the hyperparameters are not tuned to the test set.

## 114. What is the difference between sampling noise and sampling bias?
Type: foundation

Both make a training set nonrepresentative of the cases you want to generalize to, but for different reasons.

- Sampling noise: the sample is too small, so it is unrepresentative purely by chance. A bigger sample fixes it.
- Sampling bias: the sampling method is flawed, so some kinds of cases are systematically over- or under-represented. A bigger sample does not fix it.

The famous example is the 1936 Literary Digest poll: 2.4 million answers, and it still predicted the wrong US president. Its address lists (telephone directories, club memberships) favored wealthier people, and fewer than 25% of those polled answered. That second flaw is a special type of sampling bias called nonresponse bias: the people who respond differ from those who do not.

For ML: a model trained on nonrepresentative data predicts poorly for the cases the data left out.

Pages: 78, 80 (Nonrepresentative Training Data; Examples of Sampling Bias)

### Choices
- Sampling noise comes from errors and outliers in the measurements; sampling bias comes from a sample that is too small, and a bigger sample fixes both.
+ Sampling noise comes from a sample too small to be representative by chance; sampling bias comes from a flawed sampling method, and persists even in huge samples.
- Sampling noise comes from a flawed sampling method and persists in huge samples; sampling bias comes from a sample too small to be representative by chance.
- Sampling noise comes from irrelevant features in the data; sampling bias comes from a model that is too simple to fit the data.

## 115. What is feature engineering, and how do feature selection and feature extraction differ?
Type: foundation

A system can only learn if the training data contains enough relevant features and not too many irrelevant ones (garbage in, garbage out). Feature engineering is the process of coming up with a good set of features to train on. It involves:

- Feature selection: choosing the most useful features among the existing ones, and dropping the rest.
- Feature extraction: combining existing features to produce a more useful one, such as merging a car's mileage and age into a single wear-and-tear feature. Dimensionality reduction algorithms can do this.
- Creating new features by gathering new data.

The distinction to hold on to: selection keeps a subset of the original features unchanged; extraction builds new features out of them.

Pages: 81-82 (Irrelevant Features)

### Choices
- Feature selection combines existing features into a more useful one; feature extraction keeps the most useful existing features and drops the others.
- Feature selection chooses the model's hyperparameters; feature extraction reads the learned parameters out of the trained model.
- Feature selection removes outlier instances from the training set; feature extraction fills in the features that some instances are missing.
+ Feature selection keeps the most useful existing features and drops the others; feature extraction combines existing features into a more useful one.

## 116. Walk through holdout validation. Why does the size of the validation set matter, and what does cross-validation change?
Type: foundation

Holdout validation chooses between candidate models without touching the test set:

1. Hold out part of the training set as the validation set (also called the development set or dev set).
2. Train each candidate, with its own model type and hyperparameter values, on the reduced training set.
3. Select the candidate that performs best on the validation set.
4. Retrain it on the full training set, validation set included. This is the final model.
5. Evaluate it once on the test set to estimate the generalization error.

Size trade-off: a validation set that is too small gives imprecise evaluations, so you may pick a worse model by mistake. Too large, and the candidates are trained on much less data than the final model will be, like selecting the fastest sprinter to run a marathon.

Repeated cross-validation uses many small validation sets: each model is evaluated once per validation set after training on the rest, and the scores are averaged. The estimate is much more accurate, but training time is multiplied by the number of validation sets.

Figure: holdout_validation.svg | The four steps of holdout validation

Pages: 91-93 (Hyperparameter Tuning and Model Selection)

### Choices
- Train candidates on the full training set and pick the one with the lowest test error; a small test set makes this cheap; cross-validation removes the need for a test set.
- Train candidates on a reduced training set, pick the best on the validation set and launch it as is; a large validation set is always safer; cross-validation halves training time.
+ Train candidates on a reduced training set, pick the best on the validation set, retrain it on everything; too small a set is imprecise, too large starves training; cross-validation averages many small sets.
- Train candidates on the validation set and pick the best on the reduced training set; the validation set must equal the test set in size; cross-validation merges the two.

## 117. What does the No Free Lunch theorem say, and what does it mean in practice?
Type: foundation

A model is a simplified representation of the data, and choosing a type of model means making assumptions. A linear model assumes the data is fundamentally linear and that the distance between the instances and the line is just noise.

The No Free Lunch theorem (David Wolpert, 1996) says that if you make absolutely no assumption about the data, there is no reason to prefer one model over any other. No model is guaranteed in advance to work better: for some datasets the best model is linear, for others it is a neural network.

In practice: the only way to know for sure which model is best would be to evaluate them all, which is impossible. So you make reasonable assumptions about the data and evaluate only a few reasonable models: linear models with various levels of regularization for a simple task, various neural networks for a complex one.

Pages: 96 (No Free Lunch Theorem)

### Choices
- Different algorithms perform almost identically once they are given enough data, so effort is better spent collecting data than choosing between models.
+ With no assumptions about the data, no model is preferable in advance to any other, so you make reasonable assumptions and evaluate a few plausible models.
- A model evaluated many times on the test set looks better than it is, so the test set should be used only once, at the very end.
- With no assumptions about the data, the simplest model is always preferable, so you start with a linear model and add complexity only when it underfits.

## 118. You try 100 values of a regularization hyperparameter and keep the one with the lowest test-set error, 5%. In production the model makes 15% errors. What happened, and what should you have done?
Type: scenario

What happened: you measured the generalization error on the test set 100 times and kept the value that happened to do best on that particular set. The hyperparameter was adapted to the test set, so the 5% is no longer an honest estimate of the error on new data. It is optimistic, and production reveals the real figure.

Why it is not a model bug: nothing changed between test and production except that the production data played no part in the selection.

What to do instead, step by step:

1. Hold out part of the training set as a validation set.
2. Train the 100 candidates on the reduced training set and pick the best on the validation set.
3. Retrain that one on the full training set.
4. Evaluate it once on the test set. Because the test set was not used for any choice, this number can be trusted.

Pages: 90-91 (Hyperparameter Tuning and Model Selection)

### Choices
- The model underfit the training data; you should have chosen a smaller regularization value and a more powerful model before measuring the test error.
- The production data drifted after launch; you should have retrained the model on fresh data every day to keep the error at 5%.
+ The hyperparameter was fitted to the test set, making 5% optimistic; you should have selected it on a separate validation set and used the test set once.
- The test set was too large and starved the training set; you should have moved most test instances into training and tuned on the remainder.

## 119. A flower classifier is trained on a million web pictures and will run on phone photos. Errors: training set 2%, train-dev set 3%, dev set (phone photos) 14%. What is wrong, and what do you do? What if train-dev had been 13%?
Type: scenario

Setup reminder: the train-dev set is a slice of the web pictures held out from training. The dev (validation) and test sets are made only of real phone photos, because they must represent production.

Reading the numbers:

1. Training 2% to train-dev 3%: the model does nearly as well on web pictures it never saw. So it is not overfitting the training set.
2. Train-dev 3% to dev 14%: the only thing that changed is the kind of picture. The gap comes from data mismatch between web pictures and phone photos.

What to do: make the training data look more like production data, for example by preprocessing the web images to resemble photos taken with the app, then retrain.

If train-dev had been 13% instead: the big jump would be between training and unseen data of the same kind, which means overfitting. Then you would simplify or regularize the model, get more training data, or clean the training data.

Figure: train_dev_set.svg | How to read results on the training, train-dev and dev sets

Pages: 93-94 (Data Mismatch)

### Choices
- Overfitting: the model fails on unseen data, so regularize it or get more web pictures; with train-dev at 13% the cause would be data mismatch.
+ Data mismatch: the model handles unseen web pictures but not phone photos, so make the training images resemble phone photos; with train-dev at 13% it would be overfitting.
- Underfitting: 14% is too high, so use a more powerful model with more parameters; with train-dev at 13% the model would be adequately fitted.
- Sampling noise: the dev set is too small to trust, so move the phone photos into the training set; with train-dev at 13% the dev set would be reliable.

## 120. An online spam filter is updated on every email users flag, with a high learning rate. After a week-long wave of one new scam, it catches that scam well but lets through older kinds of spam it used to block. What is going on, and what are your options?
Type: scenario

Diagnosis: catastrophic forgetting. In online learning the learning rate sets how fast the system adapts to new data. With a high rate, each update moves the model a long way toward the latest examples, and a long run of similar examples (one scam, all week) overwrites what it had learned about older spam.

Why it is not overfitting in the usual sense: the model is doing well on the data it is currently being shown. The problem is the sequence of the data combined with the size of each step.

Options:

1. Lower the learning rate. The system gains inertia: it adapts more slowly but is less swayed by a run of nonrepresentative data.
2. Monitor performance on older kinds of spam, and be ready to switch learning off and revert to a previously working state when it drops.
3. Monitor the incoming data and react to abnormal runs, for example with an anomaly detection algorithm.

Pages: 60-61 (Online learning)

### Choices
- Data drift: the world changed while the model stayed fixed; retrain the filter from scratch on the full dataset once a month.
- Sampling bias: users flag only some emails; collect a larger number of flagged emails so that the sample becomes representative.
- Underfitting: the model is too simple to hold both old and new spam; raise the learning rate so it fits the new scam faster.
+ Catastrophic forgetting: the high learning rate makes recent data overwrite older knowledge; lower the learning rate and monitor, ready to revert.

## 121. A linear model predicts house prices with a 30% error on the training set and 31% on the validation set. A colleague proposes collecting ten times more data. Is that the right move?
Type: scenario

No. Start from the two numbers:

1. The training error is high. The model cannot even fit the examples it was trained on.
2. The validation error is almost the same as the training error. There is no gap, so the model is not overfitting.

High error on both, with no gap, is the signature of underfitting: the model is too simple to learn the underlying structure of the data. More data is a cure for overfitting. A model that cannot represent the pattern will keep making the same errors however many examples it sees.

What does help:

1. A more powerful model with more parameters (for example a polynomial model instead of a linear one).
2. Better features (feature engineering).
3. Fewer constraints: if the model is regularized, reduce the regularization hyperparameter.

Then re-check both errors. If the training error drops but the validation error does not follow, you have gone too far and are now overfitting.

Figure: underfit_good_overfit.svg | Left panel: an underfit model has a high error on training data and new data alike

Pages: 87, 89-90 (Underfitting the Training Data; Testing and Validating)

### Choices
- Yes: equal training and validation errors mean the model is overfitting, and gathering more training data is the standard remedy for overfitting.
- No: the model is overfitting, so the fix is to regularize it more strongly or to remove features until the training error rises.
- Yes: a high training error means sampling noise, and a sample ten times larger would make the training set representative.
+ No: high error on both sets with no gap means underfitting, so use a more powerful model, better features, or less regularization.

## 122. To train a funk music classifier, a teammate collects two million videos by searching "funk music" on a video site and argues that a sample that large must be representative. What is the flaw?
Type: scenario

The flaw is confusing sampling noise with sampling bias.

1. Size fixes sampling noise only. A small sample can be unrepresentative by chance, and collecting more instances shrinks that problem.
2. This sample is unrepresentative because of how it was collected. A search engine does not return a random draw of all funk videos: its results lean toward popular artists, and toward regional styles depending on where you search from. That is sampling bias, a flawed sampling method.
3. Bias does not shrink with size. The Literary Digest poll had 2.4 million answers and still called the 1936 election wrong, because its mailing lists favored wealthier people and most people did not reply (nonresponse bias).

Consequence: the model will generalize poorly to the kinds of funk videos the search under-represented, because to generalize well the training data must be representative of the cases you want to predict.

What to do: change the sampling method, not the sample size. Draw from several sources, and check how the sample's make-up compares with the population you care about.

Pages: 77-78, 80-81 (Nonrepresentative Training Data; Examples of Sampling Bias)

### Choices
+ Size only reduces sampling noise; a search engine's results are a biased sampling method, and that bias stays however many videos are collected.
- Two million videos is still too few; sampling noise shrinks only when the sample contains nearly every video on the site.
- A sample that large causes overfitting, because the model memorizes individual videos; a smaller sample would generalize better.
- The videos are unlabeled, so the classifier can only cluster them; the sample's size matters less than the missing labels.

## 123. You compare 20 candidate models on a validation set of 50 instances and pick the winner, whose accuracy is two points above the runner-up. Should you trust the choice? What about fixing it by holding out half of the training data instead?
Type: scenario

Do not trust it. On 50 instances, one extra correct answer moves accuracy by two points, so the winner's lead is a single instance. With 20 candidates, one of them is likely to come out ahead by luck. A validation set that is too small gives imprecise evaluations, and you may select a suboptimal model by mistake.

Holding out half the training data overcorrects. The evaluations become precise, but each candidate is now trained on half the data, while the final model will be retrained on all of it. The ranking on a much smaller training set may not hold for the full one: the book's image is selecting the fastest sprinter to run a marathon.

The way out is repeated cross-validation: use many small validation sets, evaluate each model once per validation set after training it on the rest, and average the scores. Each training run still uses most of the data, and the averaged score is much more accurate. The cost: training time is multiplied by the number of validation sets.

Pages: 91-93 (Hyperparameter Tuning and Model Selection)

### Choices
- Yes, any held-out set gives an unbiased ranking; holding out half is better still, because candidates trained on less data overfit less.
- No, the winner should be picked on the test set instead; holding out half is unnecessary once the test set is used for selection.
+ No, 50 instances make the ranking imprecise; holding out half starves the training of each candidate; cross-validation over many small validation sets is the fix.
- No, 50 instances make the ranking imprecise; holding out half is the right fix, since the final model is trained on the same reduced set.
