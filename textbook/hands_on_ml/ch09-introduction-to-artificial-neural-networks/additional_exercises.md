# Chapter 9 — Introduction to Artificial Neural Networks

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md. Card 6 asked for code, so it moved to coding_problems.md (the
numbering keeps its gap).

Revision: no card was removed here (all of them were already technical).
New cards are numbered from 101 upward. Cards marked "Type: foundation"
(101 to 112) teach the ideas the other cards build on, several of them from
chapter 4 (gradient descent, logistic regression, softmax, cross-entropy,
early stopping), and each sits before the first card that needs it, so file
order is study order. Cards marked "Type: scenario" (113 to 118) are
situations from practice to diagnose. Every card now ends with a "Choices"
block for multiple-choice mode, and some have figures (drawn by
figures/make_figures.py) and formula blocks. All of that is Claude's, like
the rest of this file.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. What is a threshold logic unit (TLU), and what does it compute?
Type: foundation

A threshold logic unit is the artificial neuron that perceptrons are made of. Its inputs and output are numbers, and each input connection has a weight. It works in two steps:

1. Linear part: it computes a weighted sum of its inputs plus a bias term.
2. Threshold: it applies a step function to that sum.

```math
z = w₁x₁ + w₂x₂ + ⋯ + wₙxₙ + b = wᵀx + b
output = step(z),  with heaviside(z) = 0 if z < 0, 1 if z ≥ 0
```

Here x is the input vector, w the weight vector, and b the bias; the weights and the bias are the parameters that training adjusts. The usual step function is the Heaviside function shown above (the sign function, which outputs −1, 0 or +1, is sometimes used instead).

Figure: tlu.svg | A threshold logic unit: weighted sum plus bias, then a step function

A single TLU is therefore a linear binary classifier: it outputs the positive class when the weighted sum exceeds the threshold, the negative class otherwise. It is almost logistic regression, with a step function in place of the logistic (sigmoid) function. It differs from the original 1943 artificial neuron, which had only on/off inputs and no weights.

Pages: 486-488 (The Perceptron)

### Choices
- An artificial neuron with binary on/off inputs and no weights, which activates its output when at least a certain number of its input connections are active.
+ An artificial neuron that computes a weighted sum of its numeric inputs plus a bias, then applies a step function, so it outputs one class or the other.
- An artificial neuron that computes a weighted sum of its inputs plus a bias, then applies the logistic function, so it outputs a probability between 0 and 1.
- An artificial neuron that computes a weighted sum of its inputs plus a bias, then outputs max(0, z), so its output is never negative and has no upper limit.

## 102. What does it mean for a dataset to be linearly separable, and why is XOR the classic counterexample?
Type: foundation

Two classes are linearly separable when a single straight boundary puts every instance of one class on one side and every instance of the other class on the other side. With two features the boundary is a line; with more features it is a plane or hyperplane, the set of points where wᵀx + b = 0.

This matters because any model whose decision boundary is linear (a TLU, a perceptron, logistic regression) can only be perfect on linearly separable data.

Figure: linear_separability.svg | AND can be split by one line; XOR cannot

AND is separable: only (1, 1) is positive, and the line A + B = 1.5 cuts it off. XOR (exclusive OR) outputs 1 when exactly one input is 1, so the positives (0, 1) and (1, 0) sit on one diagonal and the negatives (0, 0) and (1, 1) on the other. Any line that puts both positives on one side also catches at least one negative. That is why a perceptron cannot solve XOR, which Minsky and Papert pointed out in 1969, while a network with a hidden layer can.

Pages: 492-493 (The Perceptron)

### Choices
- Two classes are linearly separable if each one forms a single compact cluster; XOR fails because each of its classes has only two points, which is too few to form a cluster.
- A dataset is linearly separable if the target is a linear function of the inputs, as in linear regression; XOR fails because its outputs are binary rather than continuous.
- Two classes are linearly separable if one line classifies most instances correctly; XOR qualifies, but a perceptron needs a very small learning rate to find that line.
+ Two classes are linearly separable if one straight line (a hyperplane in general) has each class entirely on its own side; XOR's classes sit on opposite diagonals, so no line works.

## 1. What is the perceptron learning rule, and what is Scikit-Learn's Perceptron class equivalent to?

A perceptron is a single layer of threshold logic units (TLUs): each one computes z = wᵀx + b and outputs step(z). It's trained one instance at a time, and each output neuron that made a wrong prediction gets its weights adjusted:

```math
wᵢ,ⱼ ← wᵢ,ⱼ + η (yⱼ − ŷⱼ) xᵢ
```

Here wᵢ,ⱼ connects input i to neuron j, xᵢ is the instance's ith input value, yⱼ and ŷⱼ are neuron j's target and predicted outputs, and η is the learning rate. A correct prediction (yⱼ − ŷⱼ = 0) leaves the weights unchanged. If the neuron output 0 but should have output 1, each weight grows in proportion to its input, so the same instance gives a larger sum next time; if it output 1 instead of 0, the weights shrink. This is an error-driven twist on Hebb's rule (the connection between two neurons strengthens when they fire together). If the classes are linearly separable, training is guaranteed to converge (the perceptron convergence theorem).

This is essentially stochastic gradient descent (gradient descent on one instance at a time): Scikit-Learn's Perceptron is equivalent to SGDClassifier(loss="perceptron", learning_rate="constant", eta0=1, penalty=None), so there's no regularization by default.

Pages: 486-487, 490-493 (The Perceptron)

### Choices
- All weights move by η times the cross-entropy gradient computed over the whole training set; Scikit-Learn's Perceptron equals LogisticRegression with no regularization and a step-function output.
- Each weight grows whenever its input and its output neuron are active together, whatever the target; Scikit-Learn's Perceptron equals an SGDClassifier with the hinge loss and an ℓ2 penalty.
+ Each wrong output neuron's weights move by η(y − ŷ)x, one instance at a time; Scikit-Learn's Perceptron equals an SGDClassifier with the perceptron loss, a constant learning rate of 1 and no penalty.
- Each wrong output neuron's weights move by η(ŷ − y)x, one instance at a time; Scikit-Learn's Perceptron equals an MLPClassifier with no hidden layers and a sigmoid output.

## 103. What is a multilayer perceptron (MLP)? Name its parts.
Type: foundation

A multilayer perceptron is a neural network made of layers stacked one after another:

- An input layer, which just passes the input features on (one unit per feature).
- One or more hidden layers of artificial neurons. They are called hidden because their outputs are neither inputs nor final outputs.
- An output layer, whose neurons produce the predictions.

Figure: mlp_architecture.svg | An MLP with two inputs, one hidden layer of four neurons, and three output neurons

Each layer is fully connected (also called dense): every neuron receives every output of the previous layer, each through its own weight, plus its own bias. The signal flows in one direction only, from inputs to outputs, which makes the MLP a feedforward neural network. Layers near the inputs are called lower layers, those near the outputs upper layers. A network with a deep stack of hidden layers is called a deep neural network (how many layers counts as deep is fuzzy).

Stacking is what removes the perceptron's limits: an MLP can solve XOR, which no single layer of TLUs can.

Pages: 488, 493-494, 497 (The Perceptron; The Multilayer Perceptron and Backpropagation)

### Choices
- A single layer of threshold logic units, each connected to every input feature, whose outputs are directly the network's final predictions.
- A stack of layers in which each layer's outputs are also fed back into earlier layers, so that the signal loops through the network several times.
- An input layer and an output layer joined by hidden layers in which each neuron connects to only a small local patch of the previous layer.
+ An input layer, one or more hidden layers and an output layer, each fully connected to the next, with the signal flowing only from the inputs to the outputs.

## 104. How does a fully connected layer compute its outputs for a whole batch of instances at once?
Type: foundation

One matrix equation handles every neuron and every instance together:

```math
Ŷ = φ(XW + b)
```

- X is the input matrix: one row per instance, one column per input feature.
- W is the weight matrix: one row per input feature, one column per neuron. Column j holds neuron j's weights.
- b is the bias vector: one bias per neuron.
- φ is the activation function, applied to each item separately (a step function for TLUs, ReLU or others in modern networks).
- Ŷ is the output matrix: one row per instance, one column per neuron.

XW gives every neuron's weighted sum for every instance. Adding b uses broadcasting: the vector is added to every row, so each neuron's bias reaches each instance. Example: 32 instances with 100 features entering a layer of 50 neurons means X is 32 × 100, W is 100 × 50, b has 50 entries, and Ŷ is 32 × 50. That output is then the input matrix of the next layer.

Some libraries, PyTorch included, store W transposed (one row per neuron).

Pages: 489-490, 499 (The Perceptron; The Multilayer Perceptron and Backpropagation)

### Choices
- Ŷ = φ(X) W + b: apply the activation function to the inputs first, then multiply by the weights (one column per neuron) and add each neuron's bias to every row.
+ Ŷ = φ(XW + b): multiply the inputs (one row per instance) by the weights (one column per neuron), add each neuron's bias to every row, then apply the activation itemwise.
- Ŷ = φ(XW + b), where W has one row per instance and one column per input feature, and the bias vector b holds one bias term for each instance in the batch.
- Ŷ = XW + φ(b): multiply the inputs by the weights, then add the activated biases, which gives a matrix with one row per neuron and one column per instance.

## 2. Why does an MLP need nonlinear activation functions in its hidden layers?

Stacking linear layers without anything nonlinear in between just gives another linear layer:

```math
(XW₁ + b₁)W₂ + b₂ = X(W₁W₂) + (b₁W₂ + b₂)
```

The right-hand side is a single layer with weights W₁W₂ and bias b₁W₂ + b₂. The same happens with plain functions: if f(x) = 2x + 3 and g(x) = 5x − 1, then f(g(x)) = 10x + 1, still a straight line. So however deep it is, such a network can only learn linear functions and linear decision boundaries; it can't even solve XOR.

Putting a nonlinear activation function (a function applied to each neuron's weighted sum, such as ReLU(z) = max(0, z)) after each hidden layer prevents this collapse, so each layer can build on the previous one. With nonlinear activations, a large enough network can in theory approximate any continuous function.

Pages: 493, 502 (The Multilayer Perceptron and Backpropagation)

### Choices
+ Without them, a stack of linear layers collapses into one linear layer, so the network can only learn linear functions; nonlinear activations let each layer build on the last.
- Without them, every neuron in a layer computes the same output and receives the same gradient, so the layer behaves like a single neuron however many it has.
- Without them, the outputs are not bounded between 0 and 1, so they cannot be read as probabilities and the cross-entropy loss cannot be computed.
- Without them, the gradients are zero everywhere, since a linear function gives gradient descent no slope to follow, so the weights can never be updated.

## 105. What is gradient descent, and what does the learning rate control?
Type: foundation

Gradient descent is a general way to minimize a cost function by adjusting parameters step by step. The gradient is the vector of the cost's partial derivatives with respect to each parameter; it points in the direction in which the cost rises fastest. So at each step you compute the gradient at the current parameter values and move the opposite way:

```math
θ ← θ − η ∇J(θ)
```

θ is the vector of parameters (for a neural net, all weights and biases), J the cost function, ∇J(θ) its gradient, and η the learning rate, a hyperparameter that scales the step. You start from random values and repeat until the cost stops falling; the steps shrink naturally as the slope flattens near a minimum.

Figure: gradient_descent_learning_rate.svg | Six gradient descent steps on the same cost curve with three learning rates

If η is too small, convergence takes very many steps. If it is too large, each step jumps across the valley and can land higher than before, so the cost grows and training diverges. On irregular cost surfaces gradient descent can also end in a local minimum or crawl across a plateau. It converges much better when the features have similar scales.

Pages: 256-258, 261 (Gradient Descent; Batch Gradient Descent)

### Choices
- It solves for the parameters where the gradient is zero in one closed-form computation; the learning rate is the regularization strength applied to that solution.
- It repeatedly steps in the direction of the gradient to move across the cost surface; the learning rate scales the step, so too large is slow and too small diverges.
- It repeatedly tries random changes to the parameters and keeps those that lower the cost; the learning rate is the fraction of parameters changed at each step.
+ It repeatedly computes the cost's gradient and steps in the opposite direction; the learning rate scales the step, so too small is slow and too large can diverge.

## 106. What are a mini-batch, a training iteration and an epoch?
Type: foundation

These are the units in which neural network training is counted:

- A mini-batch is a small random subset of the training set (for example 32 instances) on which one gradient is computed. If each instance has 100 features, the mini-batch is a matrix with 32 rows and 100 columns.
- An iteration (or training step) is the processing of one mini-batch: forward pass, gradient computation, one gradient descent step.
- An epoch is one full pass through the training set. With 60,000 instances and mini-batches of 32, one epoch is 1,875 iterations. Training runs for many epochs.

Mini-batch gradient descent sits between two extremes: batch gradient descent uses the whole training set for every step (precise but slow on large datasets), and stochastic gradient descent uses a single instance per step (fast but erratic). Mini-batches give a reasonable gradient estimate cheaply, and their matrix operations run efficiently on GPUs.

Pages: 268, 499 (Mini-Batch Gradient Descent; The Multilayer Perceptron and Backpropagation)

### Choices
+ A mini-batch is a small random subset of instances used for one gradient step, an iteration processes one mini-batch, and an epoch is one full pass over the training set.
- A mini-batch is one full pass over the training set, an iteration is one epoch of such passes, and an epoch is a single gradient step on a small subset.
- A mini-batch is a single training instance used for one gradient step, an iteration processes one instance, and an epoch ends whenever the learning rate is reduced.
- A mini-batch is the part of the training set held out for validation, an iteration is one evaluation on it, and an epoch ends when the validation error stops improving.

## 107. What is the chain rule, and how does one backpropagation step use it to get the gradient of every parameter?
Type: foundation

The chain rule says how to differentiate a composition: if L depends on a, and a depends on w, then dL/dw = (dL/da) × (da/dw). You multiply the local derivatives along the path from w to L.

A network is a long composition (layer after layer, then the loss), so a backpropagation step does this:

1. Forward pass: compute each layer's output for the mini-batch and keep all intermediate results.
2. Measure the error with a loss function.
3. Backward pass: starting from the loss, apply the chain rule to get the gradient for the output layer's parameters, then pass the error gradient down to the layer below and repeat, back to the first layer. Each layer reuses what the layer above computed, so one backward pass gives all the gradients.
4. Gradient descent step: nudge every weight and bias against its gradient.

Figure: backprop_steps.svg | One backpropagation step on one mini-batch

Tiny example with one ReLU neuron: x = 2, w = 1, b = 0.5, target y = 1.5, loss L = (a − y)².

```math
forward:   z = wx + b = 2.5,   a = ReLU(z) = 2.5,   L = (2.5 − 1.5)² = 1
backward:  dL/da = 2(a − y) = 2,   da/dz = 1 (since z > 0),   dz/dw = x = 2,   dz/db = 1
           dL/dw = 2 × 1 × 2 = 4,   dL/db = 2 × 1 × 1 = 2
step (η = 0.1):  w ← 1 − 0.1 × 4 = 0.6,   b ← 0.5 − 0.1 × 2 = 0.3
```

The new prediction is 0.6 × 2 + 0.3 = 1.5, right on target.

Pages: 499-501 (The Multilayer Perceptron and Backpropagation)

### Choices
- The derivative of a sum is the sum of the derivatives; backpropagation nudges each weight slightly, reruns the forward pass, and measures how much the loss changed.
- The derivative of a composition is the product of each step's derivative; backpropagation multiplies them forward from the inputs to the loss, with one full pass per parameter.
+ The derivative of a composition is the product of each step's derivative; after a forward pass, backpropagation multiplies these backward from the loss, layer by layer, reusing earlier results.
- The derivative of a product is zero unless both factors are active; backpropagation strengthens every connection whose input neuron and output neuron fire at the same time.

## 3. Why must an MLP's hidden-layer weights be initialized randomly rather than all to zero?

If all the weights and biases in a layer start out equal (for example, all zero), every neuron in that layer computes the same output and receives exactly the same gradient during backpropagation (the backward pass that computes each parameter's gradient), so every update keeps them identical. However many neurons the layer has, it behaves like a single neuron.

Random initialization breaks this symmetry, letting each neuron learn a different feature. The biases can start at zero as long as the weights are random. This only matters once there are hidden layers: a plain linear or logistic regression model trains fine from all-zero weights.

Pages: 500, 550 (The Multilayer Perceptron and Backpropagation; Linear Regression Using Tensors and Autograd)

### Choices
- With zero weights, a stack of layers collapses into a single linear transformation, so the network can only learn linear decision boundaries, however deep it is.
- With zero weights, every gradient is exactly zero, so no parameter of any model, plain logistic regression included, can ever be updated by gradient descent.
+ With equal weights, all neurons in a layer compute the same output and receive the same gradient, so they stay identical forever; random weights break this symmetry.
- With equal weights, the layer outputs grow too large and saturate the activation functions, whereas random weights keep each layer's outputs centered around zero.

## 4. Why does tanh often train faster than the sigmoid, and why did ReLU become the default hidden-layer activation despite its flaws?

The sigmoid σ(z) = 1 / (1 + exp(−z)) outputs values between 0 and 1. tanh(z) = 2σ(2z) − 1 has the same S-shape but ranges from −1 to 1, so each layer's outputs tend to be roughly centered around 0 at the start of training, which often speeds up convergence.

Figure: activation_functions.svg | Sigmoid, tanh and ReLU (left) and their derivatives (right)

ReLU(z) = max(0, z), the rectified linear unit, has flaws: it isn't differentiable at z = 0 (the abrupt change of slope can make gradient descent bounce around), and its gradient is 0 for negative inputs. But it's very fast to compute and works very well in practice, and since its output has no maximum value, it avoids some of the gradient problems of S-shaped functions, which flatten out when their inputs get large in magnitude (a flat curve means a derivative near zero, so almost no gradient flows back). It's the default for most architectures, Transformers being a notable exception.

Pages: 501-502 (The Multilayer Perceptron and Backpropagation)

### Choices
- The sigmoid has a nonzero derivative everywhere, unlike the step function, which is why tanh trains faster; ReLU became the default because it is smooth at z = 0.
+ tanh outputs range from −1 to 1, so layer outputs start out roughly centered on 0, which speeds convergence; ReLU is fast to compute, works well, and has no maximum output.
- tanh outputs range from 0 to 1, so they can be read as probabilities, which speeds convergence; ReLU never outputs zero, so its neurons always pass a gradient back.
- tanh is much cheaper to compute than the sigmoid; ReLU keeps every output between 0 and 1, which stops the activations from growing as the network gets deeper.

## 108. What is logistic regression, and how does it turn a weighted sum into a probability?
Type: foundation

Logistic regression is a linear model for binary classification. Like a TLU it computes a weighted sum of the input features plus a bias, but instead of a step function it applies the logistic function, also called the sigmoid:

```math
p̂ = σ(wᵀx + b),   σ(t) = 1 / (1 + exp(−t))
```

σ is an S-shaped curve that maps any number to a value between 0 and 1: σ(0) = 0.5, large positive t gives nearly 1, large negative t nearly 0. So p̂ can be read as the estimated probability that the instance belongs to the positive class, and 1 − p̂ as the probability of the negative class. The model predicts the positive class when p̂ ≥ 0.5, which is exactly when the weighted sum is ≥ 0, so its decision boundary is linear, like a TLU's.

It is trained by gradient descent on the log loss (cross-entropy), which penalizes confident wrong probabilities. Because the sigmoid is smooth, there is always a gradient to follow, and training settles on a reasonable solution even when the classes are not linearly separable.

Pages: 293-294, 487 (Estimating Probabilities; The Perceptron)

### Choices
- A linear model that passes its weighted sum through a step function and outputs the predicted class directly, without estimating any probability.
- A linear model that computes one score per class and normalizes the exponentials of the scores so that the estimated class probabilities sum to 1.
- A linear model that outputs its weighted sum directly as the predicted value, and is trained by minimizing the mean squared error.
+ A linear model that passes its weighted sum through the sigmoid to output a probability between 0 and 1, predicting the positive class when it reaches 50%.

## 109. What does the softmax function do, and when is it the right output activation?
Type: foundation

Softmax turns a vector of class scores (called logits), one per class, into a probability distribution over the classes: it takes the exponential of each score, then divides by the sum of all the exponentials.

```math
p̂ₖ = exp(sₖ) / (exp(s₁) + exp(s₂) + ⋯ + exp(s_K))
```

sₖ is the score of class k, K the number of classes, p̂ₖ the estimated probability of class k. The exponential makes every value positive, and the division makes them sum to 1. Example: scores (2, 1, 0) give exponentials (7.39, 2.72, 1.00), sum 11.11, so the probabilities are (0.665, 0.245, 0.090). The largest score always gets the largest probability, and raising one class's score lowers every other class's probability.

That coupling is the point: softmax suits multiclass classification, where each instance belongs to exactly one class. It is applied to the whole output layer, one neuron per class. When labels are not exclusive (multilabel), use an independent sigmoid on each output instead.

Pages: 301-302, 511 (Softmax Regression; Classification MLPs)

### Choices
+ It exponentiates each class score and divides by the sum of the exponentials, giving probabilities that sum to 1; it suits tasks where each instance has exactly one class.
- It squashes each class score independently with 1 / (1 + exp(−z)), giving values that need not sum to 1; it suits tasks where an instance can have several labels.
- It divides each class score by the sum of all the scores, giving values that sum to 1; it suits regression tasks whose targets are proportions.
- It keeps the largest class score and sets all the others to zero, giving a one-hot vector; it suits tasks where each instance has exactly one class.

## 110. What is the cross-entropy loss, and why is it used to train classifiers?
Type: foundation

Cross-entropy measures how well predicted class probabilities match the true classes. For one instance it is minus the logarithm of the probability the model gave to the true class; the loss over a batch is the average.

```math
J = −(1/m) Σᵢ Σₖ yₖ⁽ⁱ⁾ log(p̂ₖ⁽ⁱ⁾)
```

m is the number of instances, k runs over the classes, yₖ⁽ⁱ⁾ is the target probability that instance i belongs to class k (1 for the true class and 0 for the others, with ordinary labels), and p̂ₖ⁽ⁱ⁾ is the predicted probability. With 0/1 targets only the true class's term survives.

Examples: giving the true class probability 0.9 costs −log(0.9) ≈ 0.105; giving it 0.5 costs 0.693; giving it 0.01 costs 4.6. The loss is 0 only for a confident correct prediction and grows without limit for a confident wrong one, so minimizing it pushes the model to put high probability on the right class. With two classes it is the same thing as the log loss of logistic regression. It is the standard loss for binary, multilabel and multiclass networks.

Pages: 302-303, 511 (Softmax Regression; Classification MLPs)

### Choices
- The average squared difference between the predicted probabilities and the 0/1 targets, so that large probability errors are penalized quadratically.
- The fraction of instances whose highest predicted probability is not on the true class, so that it directly counts the wrong predictions.
+ The average of minus the log of the probability given to the true class: near 0 when confidently right, and very large when confidently wrong.
- The average of minus the log of the highest probability the model output, whichever class it is on, so that confident models get a low loss.

## 111. How do the output layers for binary, multilabel and multiclass classification differ?
Type: foundation

The three tasks differ in how many answers an instance has, and the output layer follows:

- Binary classification (one yes/no question, such as spam or ham): one output neuron with the sigmoid activation. Its output is the estimated probability of the positive class; the negative class gets one minus that.
- Multilabel binary classification (several independent yes/no questions, such as spam or ham and urgent or not): one output neuron per label, each with its own sigmoid. The probabilities are independent and need not add up to 1, so any combination of labels can come out.
- Multiclass classification (exactly one class out of three or more, such as the digits 0 to 9): one output neuron per class, with the softmax activation over the whole layer, so the probabilities are all between 0 and 1 and add up to 1.

In all three cases the loss is the cross-entropy, since the network predicts probabilities. The hidden layers are the same as for regression (typically 1 to 5 layers with ReLU).

Pages: 510-513 (Classification MLPs)

### Choices
- Binary: one softmax neuron. Multilabel: one neuron per label with a softmax over them, so they sum to 1. Multiclass: one sigmoid neuron per class. All use cross-entropy.
+ Binary: one sigmoid neuron. Multilabel: one sigmoid neuron per label, not summing to 1. Multiclass: one neuron per class with softmax, summing to 1. All use cross-entropy.
- Binary: one sigmoid neuron. Multilabel: one neuron per label with a softmax over them. Multiclass: a single neuron with no activation that outputs the class index. All use the MSE.
- Binary: two sigmoid neurons. Multilabel: a single neuron that outputs the number of active labels. Multiclass: one neuron per class with ReLU. All use the Huber loss.

## 5. How do you choose the output layer and the loss function for a regression MLP?

- Output neurons: one per value to predict, e.g., two for an object's center coordinates, or four to add its bounding box's width and height.
- Output activation: usually none, so the model can output any value. Use ReLU or softplus(z) = log(1 + exp(z)), a smooth variant of ReLU, to guarantee positive outputs. Use sigmoid or tanh to keep predictions within a range, after scaling the targets to 0–1 or −1–1, respectively.
- Loss: usually the mean squared error (MSE). If the training set has many outliers, prefer the Huber loss: quadratic for errors below a threshold δ (typically 1), linear above it. The linear part makes it less sensitive to outliers than the MSE, and the quadratic part makes it converge faster and more precisely than the mean absolute error (MAE).

Figure: huber_loss.svg | The Huber loss follows the squared error for small errors and grows linearly for large ones

Why outliers hurt the MSE: squaring means an error of 10 costs 100 times more than an error of 1, so a few extreme instances dominate the gradient.

Pages: 504, 509-510 (Regression MLPs)

### Choices
- One output neuron per value with a softmax over them so that predictions stay bounded, and the cross-entropy loss, or the Huber loss when the classes are imbalanced.
- A single output neuron however many values are predicted, a sigmoid output activation, and the mean absolute error, since it converges faster and more precisely than the MSE.
- One output neuron per value, usually no output activation, and the Huber loss by default, because it is quadratic for large errors and linear for small ones.
+ One output neuron per value, usually no output activation (ReLU or softplus for positive outputs, sigmoid or tanh for bounded ones), and the MSE, or Huber with many outliers.

## 112. What is early stopping, and why does it reduce overfitting?
Type: foundation

Overfitting means the model fits the training set's quirks and noise, so it does well on training data but worse on new data. Neural nets have many parameters, so they are prone to it.

Early stopping is a regularization technique (a constraint on training that reduces overfitting) for models trained iteratively. You set aside a validation set that the model never trains on, evaluate on it after each epoch, and stop when the validation score stops improving, keeping the parameters from the best epoch.

Figure: early_stopping.svg | Training loss keeps falling, but validation loss turns back up: stop at its minimum

Why it works: the training loss keeps falling as long as you train, but past some point the improvement comes from memorizing the training set, and the validation error starts rising. Stopping at the validation minimum keeps the model from that phase. Because mini-batch curves are noisy, you wait a few epochs before giving up. In Scikit-Learn's MLPRegressor and MLPClassifier, early_stopping=True holds out 10% of the training data and stops after 10 epochs without improvement (n_iter_no_change).

Pages: 290-292, 505-506 (Early Stopping; Regression MLPs)

### Choices
- It adds a penalty on the size of the weights to the loss, so the model is pushed toward small weights throughout training and cannot fit the noise.
+ It evaluates on a held-out validation set every epoch and stops once that score no longer improves, before the model starts memorizing the training set's noise.
- It halts training as soon as the training loss stops decreasing, since at that point the model has extracted everything the training set contains.
- It lowers the target class's probability slightly and spreads the rest over the other classes, so the model is not pushed toward extreme outputs.

## 7. How does MLPClassifier differ from MLPRegressor, and why scale Fashion MNIST pixels with a MinMaxScaler rather than a StandardScaler?

MLPClassifier has the same API and hyperparameters as MLPRegressor (Scikit-Learn's two multilayer perceptron classes), but for multiclass tasks its output layer uses softmax, it minimizes the cross-entropy rather than the mean squared error, score() returns the accuracy rather than R² (the share of the targets' variance that the model explains), and predict_proba() returns the estimated class probabilities.

The MinMaxScaler maps the pixel intensities from 0–255 to 0–1, a range that suits MLPClassifier's defaults, such as its learning rate and weight initialization scale. A StandardScaler (which shifts each feature to mean 0 and divides it by its standard deviation) would rescale every pixel to unit variance, including pixels that barely vary across images (like those near the edges, which are almost always white). That would inflate them and give them more importance than they deserve. MinMaxScaler often works better for images, but it's worth checking on your data.

Pages: 513, 516-518 (Classification MLPs)

### Choices
- MLPClassifier uses a sigmoid output, MSE loss and R² as its score; MinMaxScaler is needed because StandardScaler cannot handle integer pixel values from 0 to 255.
- MLPClassifier uses a softmax output, cross-entropy loss and accuracy as its score; MinMaxScaler centers every pixel on zero, which StandardScaler cannot do for image data.
+ MLPClassifier uses a softmax output, cross-entropy loss and accuracy as its score; MinMaxScaler avoids inflating nearly constant pixels, which StandardScaler would scale up to unit variance.
- MLPClassifier adds the early stopping and ℓ2 regularization that MLPRegressor lacks; MinMaxScaler gives every pixel unit variance, so that edge pixels count as much as central ones.

## 8. Why should you be wary of a neural net's estimated class probabilities, and how can label smoothing help?

Neural nets tend to be overconfident, especially if they're trained a bit too long. A classifier that's about 90% accurate can still assign close to 100% probability to its wrong predictions, so don't take predict_proba() outputs at face value. (In the book's Fashion MNIST example, the model is under 99.9% confident on only 16 of the 10,000 test images.)

Label smoothing changes the targets. Normally each target is a one-hot vector: 1 for the true class, 0 for all the others. Label smoothing replaces it with a softer one: the target class gets slightly less than 1 (e.g., 0.9), and the remainder is spread evenly across the other classes (0.1/9 each, with 10 classes).

Figure: label_smoothing.svg | A one-hot target and its smoothed version, for 10 classes

With one-hot targets, the cross-entropy keeps rewarding the model for pushing the true class's probability ever closer to 1. With smoothed targets the best achievable output is the smoothed vector itself, so the model is no longer rewarded for extreme probabilities, which reduces overconfidence.

Pages: 518-519 (Classification MLPs)

### Choices
- Neural nets tend to be underconfident, giving near-uniform probabilities; label smoothing sharpens the targets so that the true class's predicted probability is pushed up to 1.
- Neural nets output scores that do not sum to 1; label smoothing rescales the predicted probabilities after training so that they form a proper distribution.
- Neural nets tend to be overconfident; label smoothing holds out part of the training set and stops training once the validation score no longer improves.
+ Neural nets tend to be overconfident, even when wrong; label smoothing lowers the target class's probability slightly and spreads the remainder evenly over the other classes.

## 9. Why are deep networks usually more parameter-efficient than shallow ones, and how does that make transfer learning possible?

In theory one hidden layer can model very complex functions if it has enough neurons, but deep networks can model them with exponentially fewer neurons because each layer reuses and combines the features of the layer below. In a face classifier, the lowest layers might detect lines and arcs, the next ones shapes such as squares and circles, the next ones eyes and noses, and the top layer uses these to classify faces. This hierarchy helps deep nets converge faster and generalize better. For instance, on MNIST two hidden layers reach above 98% accuracy where one layer with the same total number of neurons reaches above 97%, in about the same training time.

Since the lower layers learn generic low-level features, a network for a related task (say, recognizing hairstyles) can start with its lower layers initialized to a trained face network's weights, and only has to learn the higher-level structure. That's transfer learning: training is much faster and needs far less data.

Pages: 520-521 (Number of Hidden Layers)

### Choices
+ Each layer reuses and combines the features of the layer below, so deep nets need exponentially fewer neurons; those generic lower layers can be copied into a network for a related task.
- Deep nets have fewer connections per layer, so they have fewer parameters in total; transfer learning copies the output layer of a trained network into a new one.
- A single hidden layer cannot model complex functions even in theory; transfer learning retrains every layer from random weights, using the new task's larger dataset.
- Each layer reuses the features of the layer below, so deep nets need fewer neurons; transfer learning copies the top layers, which hold the most general features, and retrains the lower ones.

## 10. How should you size an MLP's hidden layers? Explain the "stretch pants" approach and why bottleneck layers are risky.

The input and output sizes are dictated by the task. For hidden layers, the old pyramid shape (fewer neurons in each successive layer) has largely been abandoned: giving all hidden layers the same size usually works as well or better, and leaves just one hyperparameter to tune (a slightly larger first layer sometimes helps).

Stretch pants approach: rather than hunting for the exact right size, build a model with somewhat more layers and neurons than you need, and rely on early stopping and other regularization to keep it from overfitting. This avoids bottlenecks: a layer that's too narrow can't preserve all the useful information from the inputs, and the layers above can never recover what it lost. For example, PCA (principal component analysis, which projects the data onto the few directions that hold most of its variance) needs 187 dimensions to keep 95% of Fashion MNIST's variance, so a first hidden layer of 200 neurons is safely wide enough. Adding layers generally pays off more than adding neurons per layer.

Bottlenecks are not always bad: a narrow layer can filter out noise, or force the network to learn compact representations.

Pages: 521-523 (Number of Neurons per Hidden Layer)

### Choices
- Shrink each successive hidden layer to form a pyramid, which remains the recommended practice; a layer that is too wide loses information that later layers cannot recover.
- Start with the smallest possible network and never grow it, since extra neurons always overfit; a bottleneck layer is risky because it holds too many parameters.
+ Give all hidden layers the same size, make the model somewhat larger than needed and rely on early stopping and regularization; a too-narrow layer loses information that later layers cannot recover.
- Give all hidden layers the same size and prefer adding neurons per layer to adding layers; a bottleneck layer is risky because it slows down every training iteration.

## 11. Walk through finding a good learning rate by exponentially increasing it during a short training run.

1. Start training with a tiny learning rate, such as 10⁻⁵.
2. After each iteration, multiply the learning rate by a constant factor so it reaches a huge value, such as 10, after a few hundred iterations. To go from 10⁻⁵ to 10 in 500 iterations, the factor is (10 / 10⁻⁵) to the power 1/500, about 1.028.
3. Plot the loss against the learning rate, with a log scale for the learning rate. The loss drops at first, then shoots back up once the learning rate gets too large.
4. Pick a learning rate roughly 10 times lower than the turning point where the loss starts climbing.
5. Reinitialize the model and train it normally with that learning rate.

Figure: lr_finder.svg | Loss against learning rate during the short run: choose about 10 times below the turning point

Why not the turning point itself: there the steps are already about to overshoot, and the model reached that loss only thanks to the smaller rates before it. As a rule of thumb, the optimal learning rate is about half the maximum learning rate, above which training diverges.

Pages: 523 (Learning Rate)

### Choices
- Grow the learning rate exponentially over a few hundred iterations, plot the loss against it, pick the rate at which the loss starts climbing, then carry on training from that point.
+ Grow the learning rate exponentially over a few hundred iterations, plot the loss against it, pick a rate about 10 times below where the loss starts climbing, then retrain from scratch.
- Train a separate model to convergence for each candidate learning rate on a grid, then keep the largest learning rate whose final validation loss is the lowest.
- Start with a large learning rate and halve it each time the validation loss stops improving, then keep the last learning rate reached and retrain from scratch.

## 12. What are the trade-offs between large and small batch sizes, and what's a sensible strategy for choosing one?

The batch size is the number of instances in each mini-batch, that is, per gradient step.

Large batches let hardware accelerators like GPUs process many instances in parallel, so training sees more instances per second; hence the common advice to use the largest batch size that fits in GPU memory. But large batches can make training unstable, especially early on and with smaller models, and the resulting model may generalize worse.

The research is mixed: some found that small batches (2 to 32) produced better models in less time, while others trained with very large batches (up to 8,192) without a generalization gap, using tricks such as learning rate warmup (starting with a small learning rate and ramping it up).

A sensible strategy: try a large batch size with warmup, and switch to a smaller one if training is unstable or the final performance is disappointing. The best learning rate depends on the batch size, so re-tune it whenever you change the batch size.

Pages: 524-525 (Batch Size; Other Hyperparameters)

### Choices
- Small batches use the GPU most efficiently but generalize worse; always use the smallest batch that trains stably, and keep the same learning rate when you change it.
- Large batches always generalize better because their gradients are less noisy; use the largest batch that fits in memory, with the learning rate tuned for small batches.
- Batch size changes only the training speed, never the final model; pick the largest batch that fits in GPU memory, since the best learning rate does not depend on it.
+ Large batches use the GPU efficiently but can destabilize training and generalize worse; try a large batch with learning rate warmup, and fall back to a smaller one if results disappoint.

## 113. You train a perceptron on a two-feature dataset whose positive class sits in the top-left and bottom-right corners, with the negatives in the other two corners. After thousands of epochs the weights keep changing and about half the training instances are still misclassified. What is going on, and what do you do?
Type: scenario

This is the XOR pattern, and it is not linearly separable: no straight line can have both positive corners on one side and both negative corners on the other.

Step by step:

1. Each output neuron of a perceptron is a threshold logic unit, so its decision boundary is a straight line (wᵀx + b = 0).
2. The perceptron convergence theorem only promises convergence when the classes are linearly separable. Here they are not, so some instance is always misclassified, the learning rule always has something to correct, and the weights never settle.
3. Tuning will not help: a lower learning rate, more epochs or regularization all still give a straight line. The same is true of any linear classifier, logistic regression included.

The fix is a model that can bend the boundary: stack layers into a multilayer perceptron with a nonlinear activation in the hidden layer. Two hidden neurons are enough for XOR: each draws one line, and the output neuron combines them. Alternatively, add a feature by hand, such as the product of the two inputs, that makes the classes separable.

Pages: 492-493 (The Perceptron; The Multilayer Perceptron and Backpropagation)

### Choices
- The learning rate is too high, so the weights overshoot the solution; lowering it far enough guarantees convergence, by the perceptron convergence theorem.
- The perceptron has no regularization, so it is overfitting the training set; adding an ℓ2 penalty will let it settle on the separating line.
+ The classes are not linearly separable, so a single layer of threshold units can never fit them and never converges; add a hidden layer with a nonlinear activation.
- The weights started at zero, so the neurons stayed identical to each other; initializing them randomly will let the single layer learn this pattern.

## 114. A colleague builds an MLP with five hidden layers of 100 neurons and no activation functions, "to keep it simple", for a regression task with clearly curved relationships. Its validation error matches plain linear regression almost exactly. Why, and what is the fix?
Type: scenario

Without activation functions, each layer computes only XW + b, a linear transformation, and a chain of linear transformations is itself one linear transformation.

Step by step:

1. Two layers give (XW₁ + b₁)W₂ + b₂ = X(W₁W₂) + (b₁W₂ + b₂): one layer with weights W₁W₂.
2. Repeating the argument, all six layers (five hidden plus the output) collapse into a single layer Ŷ = XW + b.
3. So the network has tens of thousands of parameters but can only represent what linear regression represents. Trained with the MSE, it ends up at essentially the same solution, hence the matching error. More layers or more neurons would change nothing.

The fix is a nonlinear activation function after every hidden layer; ReLU is the usual default. Then each layer can bend what the previous one produced, and a large enough network can approximate any continuous function. Keep the output layer without an activation, since this is regression.

Pages: 502, 510 (The Multilayer Perceptron and Backpropagation; Regression MLPs)

### Choices
- The network is too deep, so its gradients vanish before reaching the lower layers; removing layers until one hidden layer is left will let it learn the curves.
- Every neuron in a layer learned the same weights because of symmetry; initializing the weights randomly would let the purely linear layers model the curves.
- The model is overfitting because of its many parameters; early stopping and ℓ2 regularization would bring its validation error below the linear model's.
+ Without nonlinear activations, the stacked layers collapse into one linear transformation, so the model is linear regression in disguise; add ReLU after each hidden layer.

## 115. To make runs reproducible, a teammate initializes every weight and bias of an MLP to the same constant. The loss barely improves, and inspecting the first hidden layer shows that all 300 neurons have exactly the same weights after 50 epochs. Explain, and fix it.
Type: scenario

The constant initialization left the neurons perfectly symmetric, and backpropagation cannot break a symmetry it did not start with.

Step by step:

1. Forward pass: all neurons in a layer have the same weights and the same inputs, so they compute the same output.
2. Backward pass: they feed the next layer through identical weights, so each receives exactly the same error gradient.
3. Update: identical weights minus identical gradients stay identical. This repeats at every step, which is why the 300 weight vectors still match after 50 epochs.
4. So the layer behaves like one neuron repeated 300 times, and the model has the capacity of a network with one neuron per layer.

Fix: initialize the hidden layers' weights randomly, so each neuron starts different and can learn a different feature (the biases may start at zero). For reproducibility, fix the random seed (random_state in Scikit-Learn) instead of removing the randomness.

Pages: 500 (The Multilayer Perceptron and Backpropagation)

### Choices
- A constant initialization makes the stack of layers equivalent to a single linear layer; adding a nonlinear activation function between the layers restores its capacity.
+ Identical initial weights make every neuron in a layer compute the same output and receive the same gradient, so they never differ; initialize the weights randomly, with a fixed seed.
- Identical weights after 50 epochs show that the learning rate is too low for the neurons to drift apart; multiplying the learning rate by 10 will separate them.
- Identical weights are what a well-regularized layer converges to; the slow progress means the model needs many more epochs, with early stopping switched off.

## 116. You must tag each email as spam or not and, independently, as urgent or not. A colleague builds a network with two output neurons and a softmax over them, trained with cross-entropy. What goes wrong, and what should the output layer be?
Type: scenario

Softmax makes the two outputs compete: they are forced to add up to 1. But the two tags are independent questions, so this is multilabel binary classification, not multiclass classification.

Step by step:

1. With softmax, if the spam output is 0.9 the urgent output must be 0.1. The network cannot say "spam and urgent" (both high) or "neither" (both low).
2. A nonurgent ham email has no valid target distribution at all: its targets are (0, 0), which do not sum to 1.
3. So the model is being trained to answer "which one of these two?", a question nobody asked.

The right output layer has one neuron per label, each with its own sigmoid activation. The first outputs the probability that the email is spam, the second the probability that it is urgent, and they need not add up to 1, so all four combinations are possible. The loss is still the cross-entropy, applied to each output as a binary problem. Softmax is for the case where each instance belongs to exactly one class out of several.

Pages: 511, 513 (Classification MLPs)

### Choices
- Softmax outputs cannot be combined with the cross-entropy loss; keep the softmax over the two output neurons, but train with the mean squared error instead.
- Softmax needs at least three classes to work; replace the layer with a single sigmoid neuron that outputs the probability that an email is both spam and urgent.
+ Softmax forces the two outputs to sum to 1, so an email cannot be both spam and urgent, or neither; use one sigmoid output per label instead.
- The outputs sum to 1 because the two labels are imbalanced; keep the softmax layer, and give the rarer label a higher weight in the loss.

## 117. Your Fashion MNIST classifier is 90% accurate on the test set. To catch its mistakes, a colleague proposes sending to human review every prediction whose predicted probability is below 99.9%. Only 16 of the 10,000 test images get flagged. Why does the plan fail, and what can you do?
Type: scenario

The plan assumes the predicted probabilities are trustworthy measures of confidence, and they are not: neural nets tend to be overconfident, especially when trained a bit too long.

Step by step:

1. 90% accuracy on 10,000 images means about 1,000 errors.
2. Only 16 images fall below 99.9% confidence, so at least 984 errors were made with more than 99.9% predicted probability. The filter misses nearly all of them.
3. Why this happens: with one-hot targets, cross-entropy keeps rewarding the network for pushing probabilities toward 0 and 1 on the training set, and the habit carries over to images it gets wrong.

What to do:

- Don't take the probabilities at face value; measure how often predictions at a given confidence are actually right on held-out data before choosing any threshold.
- Avoid overtraining: use early stopping.
- Train with label smoothing: reduce the target class's probability (say to 0.9) and spread the rest evenly over the other classes, so the model stops being rewarded for extreme outputs.

Pages: 518-519 (Classification MLPs)

### Choices
- Softmax probabilities are exact frequencies, so 99.9% confidence means one error per thousand; the other errors must come from mislabeled test images, which review cannot catch.
- The model is underfitting, which makes its probabilities too extreme; adding hidden layers and training for longer will spread the probabilities out and make the threshold work.
- The probabilities are unreliable because softmax makes them sum to 1; switching the output layer to independent sigmoid neurons will make the confidences trustworthy.
+ Neural nets are overconfident, so most wrong predictions also get near-100% probability and escape the filter; check the confidences on held-out data, avoid overtraining, try label smoothing.

## 118. Your regression MLP predicts house prices. It has no output activation and is trained with the MSE. It sometimes predicts negative prices, and a handful of mansions with huge prices seem to drag the fit for ordinary houses. What two changes would you consider?
Type: scenario

Two separate problems, two separate fixes.

Negative predictions:

1. With no output activation the output neuron computes a plain weighted sum, so nothing stops it from going below zero.
2. To guarantee positive outputs, put ReLU on the output neuron, or softplus(z) = log(1 + exp(z)), a smooth variant of ReLU that is close to 0 for negative z and close to z for positive z.

Outliers dominating:

1. The MSE squares each error, so an error 10 times larger costs 100 times more. A few mansions with large errors produce most of the gradient, and the model shifts toward them at the expense of typical houses.
2. Use the Huber loss: quadratic when the error is below a threshold δ (typically 1), linear above. Large errors then count in proportion to their size, not its square, while small errors keep the smooth quadratic behaviour that converges faster and more precisely than the mean absolute error.

Note that Scikit-Learn's MLPRegressor supports neither change (no output activation, MSE only), so this needs a more flexible library such as PyTorch. Predicting the logarithm of the price is another common remedy when targets span orders of magnitude.

Pages: 509-510 (Regression MLPs)

### Choices
+ Put softplus or ReLU on the output neuron so predictions are positive, and switch to the Huber loss, which is linear for large errors, so outliers count for less.
- Put a softmax on the output neuron so predictions are positive and bounded, and switch to the cross-entropy loss, which does not depend on the size of the errors.
- Put a sigmoid on the output neuron, leaving the targets unscaled, so predictions are positive, and keep the MSE, the loss that is least sensitive to outliers.
- Replace ReLU with tanh in the hidden layers so that outputs stay positive, and raise the learning rate so that the model fits the outliers faster.
