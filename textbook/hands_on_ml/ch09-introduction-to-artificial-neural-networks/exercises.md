# Chapter 9 — Introduction to Artificial Neural Networks

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. Answers below
are the author's, from the exercise solutions at the end of
`handson-mlp-main/09_artificial_neural_networks.ipynb`, converted to plain
text for the flashcard app.

Text in [brackets] is added, not the author's: it describes a figure the
flashcard can't show.

Added by Claude, not the author: the "Choices" block under each card (the
multiple-choice options) and the figures (drawn by figures/make_figures.py).
No card was removed from this file: every book question here is technical.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; the full text, hints and solutions are in coding_problems.md.

- 1. Explore the TensorFlow Playground: what the layers learn, tanh vs.
  ReLU, local minima, too-small vs. big-enough networks, and vanishing
  gradients on the spiral dataset. No code: the author's solution is just to
  go explore, so it is not in coding_problems.md.
- 10. Train a deep MLP on the CoverType dataset
  (sklearn.datasets.fetch_covtype()) and aim for over 93% test accuracy,
  tuning by hand and/or with RandomizedSearchCV.

## 2. Draw an ANN using the original artificial neurons (like the ones in Figure 9-3) that computes A ⊕ B (where ⊕ represents the XOR operation). Hint: A ⊕ B = (A ∧ ¬ B) ∨ (¬ A ∧ B).

Here is a neural network based on the original artificial neurons that computes A ⊕ B (where ⊕ represents the exclusive OR), using the fact that A ⊕ B = (A ∧ ¬ B) ∨ (¬ A ∧ B):

[The author's diagram, in words: two hidden neurons feed one output neuron. One hidden neuron computes A ∧ ¬ B (two connections from A, plus an inhibitory connection from B); the other computes ¬ A ∧ B (the same with A and B swapped). The output neuron ORs them: it has two connections from each hidden neuron, so either one alone activates it. As in Figure 9-3, a neuron fires when at least two of its input connections are active, unless an inhibitory connection is active.]

Figure: xor_network.svg | XOR from the original artificial neurons: two hidden neurons, then an OR

There are other solutions—for example, using the fact that A ⊕ B = (A ∨ B) ∧ ¬(A ∧ B), or the fact that A ⊕ B = (A ∨ B) ∧ (¬ A ∨ ¬ B), and so on.

Pages: 485-486 (Logical Computations with Neurons)

### Choices
- A single neuron receives two connections from A and two from B, so it fires when either input is active, which gives XOR directly without any hidden neurons.
+ Two hidden neurons compute A ∧ ¬B and ¬A ∧ B, each with two excitatory connections from one input and an inhibitory one from the other; an output neuron ORs them.
- Two hidden neurons compute A ∧ B and A ∨ B, and an output neuron ANDs them together, using two excitatory connections coming from each of the two hidden neurons.
- One hidden neuron computes A ∧ B with one connection from each input, and the output neuron fires when that hidden neuron is active or when A alone is active.

## 3. Why is it generally preferable to use a logistic regression classifier rather than a classic perceptron (i.e., a single layer of threshold logic units trained using the perceptron training algorithm)? How can you tweak a perceptron to make it equivalent to a logistic regression classifier?

A classical Perceptron will converge only if the dataset is linearly separable, and it won't be able to estimate class probabilities. In contrast, a Logistic Regression classifier will generally converge to a reasonably good solution even if the dataset is not linearly separable, and it will output class probabilities. If you change the Perceptron's activation function to the sigmoid activation function (or the softmax activation function if there are multiple neurons), and if you train it using Gradient Descent (or some other optimization algorithm minimizing the cost function, typically cross entropy), then it becomes equivalent to a Logistic Regression classifier.

Pages: 487, 492-493 (The Perceptron)

### Choices
- A perceptron cannot learn linear decision boundaries while logistic regression can; adding one hidden layer of threshold logic units to the perceptron makes the two models equivalent.
- A perceptron always overfits because it has no bias term; adding a bias term and ℓ2 regularization, while keeping the step function, turns it into a logistic regression classifier.
- A perceptron outputs poorly calibrated probabilities, unlike logistic regression; replacing its step function with ReLU and keeping the perceptron learning rule makes the two models equivalent.
+ A perceptron converges only on linearly separable data and gives no probabilities; replace the step function with a sigmoid (or softmax) and train by gradient descent on the cross-entropy.

## 4. Why was the sigmoid activation function a key ingredient in training the first MLPs?

The sigmoid activation function was a key ingredient in training the first MLPs because its derivative is always nonzero, so Gradient Descent can always roll down the slope. When the activation function is a step function, Gradient Descent cannot move, as there is no slope at all.

Pages: 501 (The Multilayer Perceptron and Backpropagation)

### Choices
+ Its derivative is nonzero everywhere, so gradient descent always has a slope to follow, whereas the step function is flat everywhere and gives no gradient at all.
- Its outputs are centered around zero, which keeps each layer's outputs balanced at the start of training and so speeds up convergence compared with the step function.
- It has no maximum output value and is very cheap to compute, which avoids the saturation that made gradient descent stall when the step function was used.
- It turns the outputs into probabilities that sum to 1 across the output neurons, which is what the cross-entropy loss needed in the first multilayer perceptrons.

## 5. Name three popular activation functions. Can you draw them?

Popular activation functions include the step function, the sigmoid function, the hyperbolic tangent (tanh) function, and the Rectified Linear Unit (ReLU) function (see Figure 9-8). See Chapter 11 for other examples, such as ELU and variants of the ReLU function.

[What Figure 9-8 shows: the step function is flat at 0, then jumps to 1 at z = 0; the sigmoid σ(z) = 1 / (1 + exp(–z)) is a smooth S-curve from 0 to 1; tanh(z) = 2σ(2z) – 1 has the same S-shape but goes from –1 to 1; ReLU(z) = max(0, z) is 0 for negative z and a straight line of slope 1 for positive z.]

Figure: activation_functions.svg | The popular activation functions (left) and their slopes (right)

Pages: 501-503 (The Multilayer Perceptron and Backpropagation)

### Choices
- Sigmoid is an S-curve from −1 to 1, tanh is an S-curve from 0 to 1, and ReLU is a straight line of slope 1 for all inputs.
- Sigmoid jumps from 0 to 1 at z = 0, tanh is a bell curve peaking at z = 0, and ReLU is flat at 0 for positive inputs.
+ Sigmoid is an S-curve from 0 to 1, tanh is an S-curve from −1 to 1, and ReLU is flat at 0 for negative inputs, then a line of slope 1.
- Softmax is an S-curve from 0 to 1, the step function is an S-curve from −1 to 1, and ReLU is the smooth curve log(1 + exp(z)).

## 6. Suppose you have an MLP composed of one input layer with 10 passthrough neurons, followed by one hidden layer with 50 artificial neurons, and finally one output layer with 3 artificial neurons. All artificial neurons use the ReLU activation function. a. What is the shape of the input matrix X? b. What are the shapes of the hidden layer’s weight matrix Wh and bias vector bh? c. What are the shapes of the output layer’s weight matrix Wo and bias vector bo? d. What is the shape of the network’s output matrix Y? e. Write the equation that computes the network’s output matrix Y as a function of X, Wh, bh, Wo, and bo.

Considering the MLP described in the question, composed of one input layer with 10 passthrough neurons, followed by one hidden layer with 50 artificial neurons, and finally one output layer with 3 artificial neurons, where all artificial neurons use the ReLU activation function:
- The shape of the input matrix X is m × 10, where m represents the training batch size.
- The shape of the hidden layer's weight matrix Wₕ is 10 × 50, and the length of its bias vector bₕ is 50.
- The shape of the output layer's weight matrix Wₒ is 50 × 3, and the length of its bias vector bₒ is 3.
- The shape of the network's output matrix Y is m × 3.
- Y = ReLU(ReLU(X Wₕ + bₕ) Wₒ + bₒ). Recall that the ReLU function just sets every negative number in the matrix to zero. Also note that when you are adding a bias vector to a matrix, it is added to every single row in the matrix, which is called broadcasting.

Pages: 490, 499 (The Perceptron; The Multilayer Perceptron and Backpropagation)

### Choices
- X is m × 10; Wₕ is 10 × 50 with 10 biases; Wₒ is 50 × 3 with 50 biases; Y is m × 3; Y = ReLU(X Wₕ + bₕ) Wₒ + bₒ, with no activation on the output.
- X is m × 10; Wₕ is 10 × 50 with 50 biases; Wₒ is 50 × 3 with 3 biases; Y is m × 3; Y = ReLU(X Wₕ + bₕ) + ReLU(X Wₒ + bₒ).
+ X is m × 10; Wₕ is 10 × 50 with 50 biases; Wₒ is 50 × 3 with 3 biases; Y is m × 3; Y = ReLU(ReLU(X Wₕ + bₕ) Wₒ + bₒ).
- X is m × 10; Wₕ is 50 × 50 with 50 biases; Wₒ is 3 × 3 with 3 biases; Y is m × 50; Y = ReLU(X Wₕ Wₒ + bₕ + bₒ).

## 7. How many neurons do you need in the output layer if you want to classify email into spam or ham? What activation function should you use in the output layer? If instead you want to tackle MNIST, how many neurons do you need in the output layer, and which activation function should you use? What about for getting your network to predict housing prices, as in Chapter 2?

To classify email into spam or ham, you just need one neuron in the output layer of a neural network—for example, indicating the probability that the email is spam. You would typically use the sigmoid activation function in the output layer when estimating a probability. If instead you want to tackle MNIST, you need 10 neurons in the output layer, and you must replace the sigmoid function with the softmax activation function, which can handle multiple classes, outputting one probability per class. If you want your neural network to predict housing prices like in Chapter 2, then you need one output neuron, using no activation function at all in the output layer. Note: when the values to predict can vary by many orders of magnitude, you may want to predict the logarithm of the target value rather than the target value directly. Simply computing the exponential of the neural network's output will give you the estimated value (since exp(log v) = v).

Pages: 504, 509-511 (Regression MLPs; Classification MLPs)

### Choices
- Spam or ham: one output neuron with softmax. MNIST: ten output neurons, each with its own sigmoid. Housing prices: one output neuron with the sigmoid function.
+ Spam or ham: one output neuron with the sigmoid function. MNIST: ten output neurons with softmax. Housing prices: one output neuron with no activation function at all.
- Spam or ham: one output neuron with the sigmoid function. MNIST: one output neuron with no activation, predicting the digit's value. Housing prices: ten output neurons with softmax.
- Spam or ham: two output neurons with no activation function. MNIST: ten output neurons with tanh. Housing prices: one output neuron per input feature, with ReLU.

## 8. What is backpropagation and how does it work? What is the difference between backpropagation and reverse-mode autodiff?

Backpropagation is a technique used to train artificial neural networks. It first computes the gradients of the cost function with regard to every model parameter (all the weights and biases), then it performs a Gradient Descent step using these gradients. This backpropagation step is typically performed thousands or millions of times, using many training batches, until the model parameters converge to values that (hopefully) minimize the cost function. To compute the gradients, backpropagation uses reverse-mode autodiff (although it wasn't called that when backpropagation was invented, and it has been reinvented several times). Reverse-mode autodiff performs a forward pass through a computation graph, computing every node's value for the current training batch, and then it performs a reverse pass, computing all the gradients at once (see Appendix A for more details). So what's the difference? Well, backpropagation refers to the whole process of training an artificial neural network using multiple backpropagation steps, each of which computes gradients and uses them to perform a Gradient Descent step. In contrast, reverse-mode autodiff is just a technique to compute gradients efficiently, and it happens to be used by backpropagation.

Pages: 497-501 (The Multilayer Perceptron and Backpropagation)

### Choices
- Backpropagation is only the reverse pass that computes the gradients, while reverse-mode autodiff is the whole training procedure, including the gradient descent steps that update the weights.
- They are the same computation under two names, except that backpropagation estimates the gradients numerically by nudging each weight, while reverse-mode autodiff applies the chain rule exactly.
- Backpropagation sends the inputs forward through the layers to get predictions, while reverse-mode autodiff sends the weights backward from the output layer to undo the prediction errors.
+ Backpropagation is the whole training procedure, repeating two things: compute all gradients with reverse-mode autodiff, then take a gradient descent step. Reverse-mode autodiff is just the gradient computation.

## 9. Can you list all the hyperparameters you can tweak in a basic MLP? If the MLP overfits the training data, how could you tweak these hyperparameters to try to solve the problem?

Here is a list of all the hyperparameters you can tweak in a basic MLP: the number of hidden layers, the number of neurons in each hidden layer, and the activation function used in each hidden layer and in the output layer. In general, the ReLU activation function (or one of its variants; see Chapter 11) is a good default for the hidden layers. For the output layer, in general you will want the sigmoid activation function for binary classification, the softmax activation function for multiclass classification, or no activation function for regression. If the MLP overfits the training data, you can try reducing the number of hidden layers and reducing the number of neurons per hidden layer.

Pages: 519, 521-522, 525 (Hyperparameter Tuning Guidelines; Number of Hidden Layers; Number of Neurons per Hidden Layer; Other Hyperparameters)

### Choices
- You can change the number of hidden layers, the neurons per hidden layer and the activation functions; against overfitting, add hidden layers so the model learns more general features.
+ You can change the number of hidden layers, the neurons per hidden layer and the activation functions; against overfitting, reduce the number of hidden layers and of neurons per layer.
- You can change the connection weights, the bias terms and the activation functions; against overfitting, reset the weights to smaller random values and train for more epochs.
- You can change the number of input neurons, output neurons and hidden layers; against overfitting, reduce the number of input neurons so the model sees fewer features.
