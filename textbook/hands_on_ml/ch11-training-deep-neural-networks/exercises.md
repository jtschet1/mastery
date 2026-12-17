# Chapter 11 — Training Deep Neural Networks

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. Answers below
are the author's, from the exercise solutions at the end of
`handson-mlp-main/11_training_deep_neural_networks.ipynb`, converted to
plain text for the flashcard app.

Revision notes: no book question was removed from this chapter (all seven
are technical). The "### Choices" block under each card (the multiple-choice
options) and the "Figure:" lines were written by Claude, not the author; the
figures are drawn by figures/make_figures.py. The answers themselves are
still the author's, unchanged. Foundation and scenario cards, numbered from
101, are in additional_exercises.md.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; coding_problems.md has the full text, split into five
parts, with hints and the author's solutions from the same notebook.

- 8. Deep learning on CIFAR10: a 20-layer, 100-neuron DNN with He init and
  Swish (nn.SiLU), trained with NAdam and early stopping; then compare
  batch-norm, SELU, alpha dropout with MC dropout, and 1cycle scheduling.

## 1. What is the problem that Glorot initialization and He initialization aim to fix?

Glorot initialization and He initialization were designed to make the output standard deviation as close as possible to the input standard deviation, at least at the beginning of training. This reduces the vanishing/exploding gradients problem.

Pages: 608-609 (Glorot Initialization and He Initialization)

### Choices
+ Keeping each layer's output variance close to its input variance, at least at the start of training, so that signals and gradients neither die out nor blow up.
- Keeping all the neurons in a layer from starting out identical, so that backpropagation can make each of them learn a different feature.
- Keeping each layer's inputs zero-centered and normalized throughout training, by standardizing them over every mini-batch and then rescaling and shifting them.
- Keeping the connection weights small throughout training, by drawing them from a narrow distribution so that the model is less prone to overfitting.

## 2. Is it OK to initialize all the weights to the same value as long as that value is selected randomly using He initialization?

No, all weights should be sampled independently; they should not all have the same initial value. One important goal of sampling weights randomly is to break symmetry: if all the weights have the same initial value, even if that value is not zero, then symmetry is not broken (i.e., all neurons in a given layer are equivalent), and backpropagation will be unable to break it. Concretely, this means that all the neurons in any given layer will always have the same weights. It's like having just one neuron per layer, and much slower. It is virtually impossible for such a configuration to converge to a good solution.

Pages: 500, 608-609 (The Multilayer Perceptron and Backpropagation; Glorot Initialization and He Initialization)

### Choices
- Yes: He initialization only fixes the scale of the weights, so a single value drawn from that distribution keeps the signal's variance stable through every layer.
+ No: weights must be sampled independently. Identical weights leave all the neurons in a layer equivalent, backpropagation cannot break that symmetry, and the layer acts like a single neuron.
- No: identical weights make each layer's output variance far greater than its input variance, so the activations saturate in the top layers and the gradients vanish.
- Yes, as long as the value is not zero: only all-zero weights block learning, because they multiply every gradient flowing backward through the layer by zero.

## 3. Is it OK to initialize the bias terms to 0?

It is perfectly fine to initialize the bias terms to zero. Some people like to initialize them just like weights, and that's OK too; it does not make much difference.

Pages: 610 (Glorot Initialization and He Initialization)

### Choices
- No: zero biases leave every neuron in a layer equivalent, so backpropagation cannot break the symmetry and the layer acts like a single neuron.
- No: with ReLU, zero biases make about half the neurons output zero for every instance, so they start out dead and gradient descent cannot revive them.
+ Yes, it is perfectly fine. Some people initialize the biases just like the weights instead, and that is OK too; it makes little difference.
- Yes, but only when a batch-norm layer follows, since its offset then replaces the bias; otherwise biases need He initialization like the weights.

## 4. In which cases would you want to use each of the activation functions we discussed in this chapter?

ReLU is usually a good default for the hidden layers, as it is fast and yields good results. Its ability to output precisely zero can also be useful in some cases (e.g., see Chapter 18). Moreover, it can sometimes benefit from optimized implementations as well as from hardware acceleration. The leaky ReLU variants of ReLU can improve the model's quality without hindering its speed too much compared to ReLU. For large neural nets and more complex problems, GLU, Swish and Mish can give you a slightly higher quality model, but they have a computational cost. The hyperbolic tangent (tanh) can be useful in the output layer if you need to output a number in a fixed range (by default between –1 and 1), but nowadays it is not used much in hidden layers, except in recurrent nets. The sigmoid activation function is also useful in the output layer when you need to estimate a probability (e.g., for binary classification), but it is rarely used in hidden layers (there are exceptions—for example, for the coding layer of variational autoencoders; see Chapter 18). The softplus activation function is useful in the output layer when you need to ensure that the output will always be positive. The softmax activation function is useful in the output layer to estimate probabilities for mutually exclusive classes, but it is rarely (if ever) used in hidden layers.

Figure: relu_variants.svg | ReLU and its leaky and exponential variants: they differ only for negative inputs

Figure: smooth_activations.svg | The smooth ReLU-like functions: GELU, Swish and Mish dip slightly below zero

Pages: 509-511, 613, 620 (Regression MLPs; Classification MLPs; Leaky ReLU; GELU, Swish, SwiGLU, Mish, and RELU2)

### Choices
- Sigmoid or tanh as the hidden-layer default, since they are bounded; ReLU in the output layer when outputs must be positive; softmax in the hidden layers of classifiers.
- SELU as the default for every architecture, since it self-normalizes; ReLU mainly in recurrent nets; sigmoid in the output layer for mutually exclusive classes; softmax for binary outputs.
+ ReLU as the hidden-layer default; leaky ReLU, GLU, Swish or Mish for more quality at some cost; sigmoid, tanh, softplus and softmax mainly in output layers (a probability, a fixed range, positive values, exclusive classes).
- Swish or Mish as the hidden-layer default, since they are the cheapest to compute; ReLU only for very deep nets; tanh in the output layer for probabilities; softplus for a fixed range.

## 5. What may happen if you set the momentum hyperparameter too close to 1 (e.g., 0.99999) when using an SGD optimizer?

If you set the momentum hyperparameter too close to 1 (e.g., 0.99999) when using an SGD optimizer, then the algorithm will likely pick up a lot of speed, hopefully moving roughly toward the global minimum, but its momentum will carry it right past the minimum. Then it will slow down and come back, accelerate again, overshoot again, and so on. It may oscillate this way many times before converging, so overall it will take much longer to converge than with a smaller momentum value.

Figure: momentum_vs_gd.svg | Momentum builds up speed along the valley but overshoots the minimum and has to come back; the closer β is to 1, the less friction there is to damp this

Pages: 643-644 (Momentum)

### Choices
+ The optimizer picks up a lot of speed and shoots right past the minimum, comes back, overshoots again, and oscillates like this many times, so it converges much more slowly.
- The steps shrink toward zero, because almost all of each update comes from old gradients rather than the current one, so training stalls far from the minimum.
- The accumulated squared gradients keep growing, so every parameter's effective learning rate decays toward zero and training stops before reaching the optimum.
- The friction becomes so high that the momentum vector is wiped out at every step, so the optimizer behaves just like regular gradient descent.

## 6. Name three ways you can produce a sparse model.

One way to produce a sparse model (i.e., with most weights equal to zero) is to train the model normally, then zero out tiny weights (you can use torch.nn.utils.prune for that). For more sparsity, you can apply ℓ₁ regularization during training, which pushes the optimizer toward sparsity.

Pages: 654, 681 (AdamW; Practical Guidelines)

### Choices
- Apply ℓ2 regularization or weight decay during training, which shrinks every weight a little at each step until most of them are exactly zero.
- Train with a high dropout rate, so that the connections dropped during training remain at zero in the final model used for predictions.
- Apply max-norm regularization with a small r, which caps the norm of each neuron's weight vector and so forces most individual weights to zero.
+ Train the model normally and then zero out the tiny weights (pruning), and for more sparsity apply ℓ1 regularization during training, which pushes the optimizer toward zero weights.

## 7. Does dropout slow down training? Does it slow down inference (i.e., making predictions on new instances)? What about MC dropout?

Yes, dropout does slow down training, in general roughly by a factor of two. However, it has no impact on inference speed since it is only turned on during training. MC Dropout is exactly like dropout during training, but it is still active during inference, so each inference is slowed down slightly. More importantly, when using MC Dropout you generally want to run inference 10 times or more to get better predictions. This means that making predictions is slowed down by a factor of 10 or more.

Figure: dropout_network.svg | Dropout is active only during training; MC dropout keeps it active at inference too

Pages: 674-675, 678 (Dropout; Monte Carlo Dropout)

### Choices
- Dropout speeds up training, since fewer neurons are computed at each step, but slows inference, since outputs must be rescaled; MC dropout removes that inference cost.
+ Dropout slows training, roughly by a factor of two, but not inference, since it is off after training. MC dropout stays on and averages 10 or more predictions, so inference is 10 or more times slower.
- Dropout slows both training and inference by roughly a factor of two, since neurons are dropped in both; MC dropout only adds a negligible averaging step on top.
- Dropout affects neither training speed nor inference speed, only accuracy; MC dropout slows training by a factor of 10 or more, since each batch goes through the network many times.
