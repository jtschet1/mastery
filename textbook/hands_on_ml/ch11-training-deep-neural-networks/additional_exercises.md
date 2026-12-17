# Chapter 11 — Training Deep Neural Networks

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md. The cards that asked for code (2 and 7) moved to
coding_problems.md, so the numbering here has gaps.

Revision notes: no card was removed from this file as non-technical (none
was about business or process), but cards 6, 10 and 11 lost their code
listings and now explain the idea in words, since code belongs in
coding_problems.md. New cards are numbered from 101 and placed where they
are needed in study order, so the numbers are not in order: cards marked
"Type: foundation" teach a concept that other cards rely on, and cards
marked "Type: scenario" (at the end) describe a situation to diagnose.
Every card now ends with a "### Choices" block for multiple-choice mode,
and some have figures (drawn by figures/make_figures.py) and formula
blocks; all of these were written by Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. What are the vanishing gradients and exploding gradients problems, and why did sigmoid activations with the old weight initialization cause them?
Type: foundation

Backpropagation computes the gradient of the cost with respect to every parameter by passing the error gradient backward, from the output layer down to the input layer. Each layer multiplies that gradient by its own local slope on the way.

- Vanishing gradients: the gradient gets smaller and smaller on the way down, so the lower layers' weights barely change and training never converges to a good solution.
- Exploding gradients: the gradient gets bigger and bigger, the weight updates become huge and training diverges. This shows up mostly in recurrent networks.

More generally, gradients in deep nets are unstable: different layers learn at very different speeds.

Glorot and Bengio (2010) found the cause in the usual setup of the time: sigmoid activations with weights drawn from a normal distribution with standard deviation 1. With that combination each layer's outputs have a much larger variance than its inputs, so going up the network the activations grow until the sigmoid saturates: its output sits near 0 or 1, where the curve is flat and the derivative is almost 0. Backpropagation then has almost no gradient to pass down.

Figure: sigmoid_saturation.svg | The sigmoid is flat for large positive or negative inputs, so its derivative (the factor backpropagation multiplies by) is close to zero there

Pages: 606-608 (The Vanishing/Exploding Gradients Problems)

### Choices
+ Gradients shrink (or grow) as backpropagation moves down the layers, so lower layers barely learn (or training diverges); sigmoids with standard-deviation-1 weights saturate, where their derivative is nearly zero.
- Neurons output zero for every training instance, so their gradient is zero and they stop learning; sigmoids cause this because their output can never be negative.
- The loss surface is an elongated bowl, so gradient descent zigzags across the steep direction; sigmoids cause this because their outputs are not centered on zero.
- Gradients shrink (or grow) as the forward pass moves up the layers, so upper layers barely learn; sigmoids with small random weights stay in their linear region, where the derivative is too large.

## 1. State the Glorot, He, and LeCun weight-initialization rules, and say which activation functions each one is meant for.

Each rule draws every weight independently from a zero-mean distribution whose variance σ² depends on the layer's fan-in (its number of inputs) and fan-out (its number of outputs). The goal is to keep the variance of the activations (going forward) and of the gradients (going backward) roughly the same from layer to layer, so the signal neither dies out nor explodes.

```math
Glorot (Xavier):  σ² = 1 / fan_avg,   with fan_avg = (fan_in + fan_out) / 2
He (Kaiming):     σ² = 2 / fan_in
LeCun:            σ² = 1 / fan_in
uniform version:  sample between −r and +r, with r = √(3σ²)
```

- Glorot: for no activation, tanh, sigmoid, or softmax. Using the average of fan-in and fan-out is a compromise between preserving the forward variance and the backward variance.
- He: for ReLU and its variants (leaky ReLU, ELU, GELU, Swish, Mish, SwiGLU, ReLU²). The variance is twice LeCun's; a common intuition (not spelled out in the book) is that ReLU zeroes about half of its inputs, so the weights must be larger to keep the variance.
- LeCun: Glorot with fan_in in place of fan_avg (identical when fan_in = fan_out). For SELU, preferably with a normal distribution.

Pages: 608-610 (Glorot Initialization and He Initialization)

### Choices
- Glorot: variance 2 / fan_in, for ReLU and its variants. He: variance 1 / fan_avg, for tanh, sigmoid and softmax. LeCun: variance 1 / fan_out, for SELU.
+ Glorot: variance 1 / fan_avg, for tanh, sigmoid, softmax or no activation. He: variance 2 / fan_in, for ReLU and its variants. LeCun: variance 1 / fan_in, for SELU.
- Glorot: variance 1 / fan_avg, for ReLU and its variants. He: variance 2 / fan_in, for SELU. LeCun: variance 1 / fan_in, for tanh, sigmoid and softmax.
- Glorot: variance fan_avg, for tanh, sigmoid and softmax. He: variance 2 × fan_in, for ReLU and its variants. LeCun: variance fan_in, for SELU.

## 102. What is the dying ReLU problem, and how do leaky ReLU and its variants (RReLU, PReLU) avoid it?
Type: foundation

ReLU(z) = max(0, z) does not saturate for positive inputs and is very fast, which is why it replaced the sigmoid. Its weakness: a neuron dies when its weights are pushed to a point where its weighted sum z is negative for every instance in the training set. It then outputs 0 for everything, and since ReLU's slope is 0 for negative z, its gradient is 0 too, so gradient descent no longer changes it. A large learning rate makes this more likely; sometimes half the neurons end up dead.

```math
LeakyReLU_α(z) = max(αz, z)
```

Here α is the slope for z below 0 (the leak). Because the slope is never 0, the neuron always receives some gradient: it can go into a long coma but can wake up again. A large leak (α = 0.2) seemed to work better than a small one (α = 0.01).

- RReLU (randomized): α is picked at random in a range during training and fixed to an average at test time; it also acts as a regularizer.
- PReLU (parametric): α is learned by backpropagation. Strong on large image datasets, but it can overfit small ones.

Figure: relu_variants.svg | ReLU is flat at zero for negative inputs, so a neuron stuck there gets no gradient; the leaky and exponential variants keep a nonzero slope

Pages: 612-614 (Better Activation Functions; Leaky ReLU)

### Choices
- A ReLU neuron dies when its output grows so large that it saturates and its gradient vanishes; leaky ReLU caps the output for large positive inputs, which keeps the gradient alive.
- A ReLU neuron dies when its weights are initialized to the same value as its neighbors'; leaky ReLU breaks the symmetry by giving each neuron its own random slope.
+ A ReLU neuron dies when its weighted sum is negative for every training instance: it outputs 0 and gets zero gradient. Leaky ReLU keeps a small slope α for negative inputs, so some gradient always flows.
- A ReLU neuron dies when dropout switches it off during training and it is never switched back on; leaky ReLU lets a fraction α of its output through even when it is dropped.

## 103. How are ELU and SELU defined, what do they improve over ReLU, and under what conditions does a SELU network self-normalize?
Type: foundation

The exponential linear unit (ELU) is a smooth variant of ReLU:

```math
ELU_α(z) = α(exp(z) − 1)   if z < 0
ELU_α(z) = z               if z ≥ 0
```

For large negative z it approaches −α (α is usually 1). Compared with ReLU:

- It takes negative values, so a unit's average output is closer to 0, which helps against vanishing gradients.
- Its gradient is nonzero for negative z, so neurons do not die.
- With α = 1 it is smooth everywhere, including at z = 0, so gradient descent bounces around less.

Its cost is the exponential: it is slower to compute than ReLU.

SELU (scaled ELU) is about 1.05 times ELU with α ≈ 1.67. In a plain stack of dense layers where every hidden layer uses SELU, the network self-normalizes: each layer's output tends to keep mean 0 and standard deviation 1 during training, which solves the unstable gradients problem. The conditions: standardized input features, LeCun normal initialization, a plain MLP (no skip connections or recurrent layers), and no ℓ1 or ℓ2 regularization, batch norm, layer norm, max-norm or regular dropout. These constraints are why SELU never gained much traction.

Figure: relu_variants.svg | ELU and SELU bend smoothly toward a negative constant instead of staying at zero

Pages: 614-617 (ELU and SELU)

### Choices
- ELU is z times the sigmoid of z, a smooth nonmonotonic curve; SELU scales it up, and a SELU network self-normalizes in any architecture as long as batch norm follows every layer.
- ELU is max(αz, z), a ReLU with a constant negative slope; SELU learns α by backpropagation, and a SELU network self-normalizes when the weights use He initialization.
- ELU equals z for z ≥ 0 and α(exp(z) − 1) below, so it is bounded above and saturates for large inputs; SELU self-normalizes any network whose inputs are scaled between 0 and 1.
+ ELU equals z for z ≥ 0 and α(exp(z) − 1) below: smooth, negative-valued, never a zero gradient. SELU is a scaled ELU that self-normalizes plain MLPs with standardized inputs and LeCun normal initialization.

## 104. Define GELU, Swish (SiLU) and Mish. What do these activation functions have in common, and how does the book suggest choosing a hidden-layer activation?
Type: foundation

All three are smooth, ReLU-like curves: close to 0 for very negative z, close to z for very positive z, with a small dip below zero in between. That dip makes them nonmonotonic (they go down, then up) and nonconvex, and they are curved at every point, which may be why gradient descent fits complex patterns more easily with them.

```math
GELU(z)    = z Φ(z)           ≈ z σ(1.702 z)
Swish_β(z) = z σ(βz)          (β = 1 gives SiLU)
Mish(z)    = z tanh(softplus(z)),   softplus(z) = log(1 + exp(z))
```

Φ is the standard Gaussian cumulative distribution function (the probability that a standard normal value is below z) and σ is the sigmoid. So GELU is approximately Swish with β = 1.702; β can be tuned or learned. Mish follows Swish for negative z and GELU for positive z. SwiGLU, common in transformers, multiplies a Swish output itemwise by a second linear output, which acts as a gate.

Choosing: ReLU remains a good, fast default; Swish is probably a better default for complex tasks; Mish and SwiGLU may be slightly better for more compute; leaky ReLU if latency matters most.

Figure: smooth_activations.svg | GELU, Swish and Mish track ReLU but are smooth and dip slightly below zero; ReLU² is ReLU squared

Pages: 617-620 (GELU, Swish, SwiGLU, Mish, and RELU2)

### Choices
+ GELU is z Φ(z), Swish is z σ(βz), Mish is z tanh(softplus(z)): smooth, nonmonotonic, nonconvex ReLU-like curves. ReLU is the fast default; Swish is a better default for complex tasks.
- GELU is z Φ(z), Swish is z σ(βz), Mish is z tanh(softplus(z)): smooth, monotonic, convex ReLU-like curves. Swish is the fast default; ReLU is a better default for complex tasks.
- GELU is max(αz, z), Swish is α(exp(z) − 1) below zero, Mish is max(0, z)²: piecewise ReLU variants with a kink at zero. ReLU is the default; Mish suits low-latency models.
- GELU is Φ(z), Swish is σ(βz), Mish is tanh(softplus(z)): smooth S-shaped curves bounded between 0 and 1. Swish is the default for hidden layers; GELU suits output layers.

## 105. What is an exponential moving average, and where does this chapter rely on one?
Type: foundation

An exponential moving average (also called a running average or exponentially decaying average) tracks a quantity that arrives one noisy value at a time, without storing the history. Each new value v is blended into the running estimate v̂:

```math
v̂ ← (1 − w) × v̂ + w × v
```

w, between 0 and 1, is the weight of the new value. Unrolling the update shows that a value seen k steps ago carries weight w(1 − w)ᵏ: old values fade out exponentially, so the estimate follows recent values. A small w gives a smooth, slow-moving average; a large w gives a jumpy one that forgets fast.

This chapter uses it in three places:

- Batch norm keeps running estimates of each input's mean and variance for use at inference. PyTorch calls w the momentum there (default 0.1), which is the opposite of the usual convention, where momentum means the weight of the old estimate.
- RMSProp keeps a decaying average of squared gradients, with the old estimate weighted by the decay rate α (typically 0.9).
- Adam keeps two: one of the gradients (old weight β₁ = 0.9) and one of the squared gradients (old weight β₂ = 0.999). Because both start at 0, they are biased toward 0 at first, hence Adam's bias correction.

Pages: 623, 627, 648-650 (Batch Normalization; Implementing batch norm with PyTorch; RMSProp; Adam)

### Choices
- An average over a fixed window of the most recent k values, each weighted equally; batch norm uses it at training time to normalize each mini-batch.
- A running sum of every value seen so far, with no decay, so it can only grow; RMSProp and Adam use it to accumulate squared gradients.
+ A running estimate updated by blending in each new value with a fixed weight, so older values fade out exponentially; batch norm's inference statistics, RMSProp and Adam all use it.
- An average of all values seen so far, each weighted equally, updated incrementally; momentum optimization uses it so that every past gradient counts as much as the latest one.

## 3. Walk through what a batch-normalization layer computes during training, and what changes at inference time.

Batch normalization (BN) is an operation added just before or after a hidden layer's activation function. During training it standardizes each input feature using statistics of the current mini-batch B, then rescales and shifts the result:

```math
1.  μ_B  = (1 / m_B) ∑ᵢ xᵢ
2.  σ_B² = (1 / m_B) ∑ᵢ (xᵢ − μ_B)²
3.  x̂ᵢ   = (xᵢ − μ_B) / √(σ_B² + ε)
4.  zᵢ   = γ ⊗ x̂ᵢ + β
```

Everything is per input feature: m_B is the number of instances in the mini-batch, xᵢ is the layer's input vector for instance i, μ_B and σ_B² are the vectors of batch means and variances, ε is a tiny smoothing term (typically 10⁻⁵) that avoids division by zero, ⊗ is element-wise multiplication, and zᵢ is the output. The scale γ and the offset β are learned by backpropagation, so the network can pick the best scale and mean for each input instead of being forced to mean 0 and variance 1.

At inference there may be a single instance, or a batch that is small or not independent, so batch statistics would be missing or unreliable. Instead, during training BN also keeps exponential moving averages of the batch means and variances, and in evaluation mode it uses these running μ and σ² in place of μ_B and σ_B². So each BN layer holds four vectors: γ and β (learned by gradient descent), μ and σ² (estimated by moving averages, used only after training).

Pages: 621-623 (Batch Normalization)

### Choices
- In training it standardizes each instance over its own features, then applies a learned scale and offset; at inference it does exactly the same, so no running statistics are needed.
- In training it standardizes each input over the mini-batch, then applies a learned scale and offset; at inference it recomputes the mean and variance from whatever batch it is given.
- In training it standardizes each input using running averages of past batches, then applies a learned scale and offset; at inference it switches to the statistics of the current batch.
+ In training it standardizes each input over the mini-batch, then applies a learned scale and offset; at inference it uses running averages of the means and variances collected during training.

## 106. What benefits and costs does batch normalization bring, and how can a batch-norm layer be fused into the previous layer after training?

Benefits reported by its authors: the vanishing gradients problem is strongly reduced (even saturating activations such as tanh and sigmoid become usable), the network is much less sensitive to weight initialization, much larger learning rates can be used, and BN acts as a regularizer. Used as the first layer, it also replaces standardizing the inputs.

Costs: each epoch is slower (though far fewer epochs are needed, so wall time is usually shorter), and predictions are slower because of the extra computation in every layer.

The prediction cost can be removed. After training, BN is just a fixed linear rescaling, so it can be folded into the linear layer before it. If that layer computes XW + b, then BN outputs γ ⊗ (XW + b − μ) / σ + β (ignoring ε). Define:

```math
W′ = γ ⊗ W / σ
b′ = γ ⊗ (b − μ) / σ + β
```

Then the pair computes exactly XW′ + b′, so replacing W and b with W′ and b′ lets you delete the BN layer. Here μ and σ are the running mean and standard deviation, and γ and β are BN's learned scale and offset. This only works at inference, when the statistics are fixed.

Pages: 624-625 (Batch Normalization)

### Choices
- BN removes the need for activation functions and makes each epoch faster, but it needs large batches; it is fused by averaging its γ and β into the next layer's bias.
+ BN reduces vanishing gradients, allows larger learning rates and regularizes, but slows each epoch and each prediction; after training it is fused by rescaling the previous layer's weights and biases with γ, β, μ and σ.
- BN reduces overfitting by randomly zeroing inputs and speeds up predictions, but slows convergence; it is fused by multiplying the previous layer's weights by the keep probability.
- BN reduces vanishing gradients and regularizes, but slows each epoch and each prediction; it cannot be removed, because its batch statistics must be recomputed for every new input.

## 4. What PyTorch details matter when you add nn.BatchNorm1d or nn.BatchNorm2d layers to a model?

- Shapes: the constructor takes the number of features. BatchNorm1d expects inputs of shape [batch, features]. BatchNorm2d expects images, [batch, channels, height, width], and computes its statistics over the batch and both spatial dimensions, so every pixel of a channel is normalized with the same mean and variance and there is one γ and one β per channel.
- Parameters versus buffers: γ and β are the layer's weight and bias parameters, updated by the optimizer. The running mean and variance are buffers (running_mean, running_var): saved with the model and updated during training, but not by gradient descent.
- Modes: BN behaves differently in training and evaluation, so call model.train() before training and model.eval() before evaluating or predicting. Forgetting to switch is one of the most common bugs.
- Bias: when BN comes right after a linear or convolutional layer (before the activation), create that layer with bias=False, since BN's β already provides one offset per input.
- Momentum: the weight given to the new batch statistic in the running average (default 0.1), the reverse of the usual meaning. Values such as 0.01 or 0.001 work better for small batches such as 32 or 64.

Pages: 625-628 (Implementing batch norm with PyTorch; Batch norm 1D, 2D, and 3D)

### Choices
- BatchNorm2d keeps one γ and β per pixel; the running statistics are trained by the optimizer; the layer behaves identically in train and eval modes; momentum should be close to 1 for small batches.
- BatchNorm2d keeps one γ and β per image in the batch; γ and β are buffers, not parameters; the previous layer needs bias=True; model.eval() is only needed when dropout is also used.
+ BatchNorm2d keeps one γ and β per channel; the running statistics are buffers, not optimizer parameters; switch between model.train() and model.eval(); the preceding layer can drop its bias; lower the momentum for small batches.
- BatchNorm2d normalizes each image over its own channels and pixels; it has no buffers; it needs no mode switching; the preceding layer keeps its bias; momentum is the weight of the old running average.

## 5. How does layer normalization differ from batch normalization, and how do you tell nn.LayerNorm which dimensions to normalize over?

Both standardize values and then apply a learned scale and offset; they differ in which values are averaged together. Batch norm (BN) normalizes each feature using the mean and variance computed across the instances in the batch. Layer norm (LN) normalizes each instance using the mean and variance computed across that instance's own features.

Figure: batchnorm_vs_layernorm.svg | Batch norm pools one feature across the batch (a column); layer norm pools one instance across its features (a row)

Consequences: LN computes its statistics on the fly for each instance, so it behaves identically in training and inference, needs no running averages, works with any batch size (even 1), and an instance's output never depends on the other instances in its batch. BN's statistics for an instance are biased by the rest of the batch, which hurts with small batches, and BN struggles in recurrent nets. That is why LN started in recurrent nets, is standard in transformers, and is increasingly used in convolutional nets.

nn.LayerNorm takes the sizes of the trailing dimensions to normalize over. For images batched as [32, 3, 100, 200]:

- nn.LayerNorm([100, 200]) normalizes each channel of each image separately.
- nn.LayerNorm([3, 100, 200]) normalizes each image over all its channels at once, which is what most vision architectures that use LN do.

Pages: 629-630 (Layer Normalization)

### Choices
- LN normalizes each feature across the instances in the batch, so it needs running averages for inference; nn.LayerNorm takes the number of features, like nn.BatchNorm1d.
+ LN normalizes each instance across its own features rather than each feature across the batch, so it behaves the same in training and inference; nn.LayerNorm takes the sizes of the trailing dimensions to normalize over.
- LN normalizes each instance across its own features, so it needs large batches to estimate reliable statistics; nn.LayerNorm takes the batch size and the number of channels.
- LN normalizes the weights of each layer rather than its inputs, so it has no learned scale or offset; nn.LayerNorm takes the sizes of the leading dimensions to normalize over.

## 6. How do you add gradient clipping to a PyTorch training loop, and how do clip_grad_norm_ and clip_grad_value_ differ?

Gradient clipping limits the size of the gradients so that one huge gradient cannot wreck the weights. It mitigates exploding gradients and is used mostly in recurrent nets, where batch norm is hard to use.

In the training loop, clip right after the gradients are computed and before the optimizer uses them: call loss.backward(), then the clipping function on model.parameters(), then optimizer.step().

- torch.nn.utils.clip_grad_norm_ (clipping by norm): if the ℓ2 norm of the gradient vector exceeds max_norm (typically 1.0), the whole vector is scaled down so its norm equals max_norm. The direction is preserved.
- torch.nn.utils.clip_grad_value_ (clipping by value): each component is independently clamped to the range −clip_value to +clip_value. Components are cut by different amounts, so the direction can change.

Example: the gradient [0.9, 100.0] points almost entirely along the second axis. Clipped by value at 1.0 it becomes [0.9, 1.0], which points near the diagonal. Clipped by norm at 1.0 it becomes about [0.009, 1.0]: same direction, but the first component almost disappears. Both work well in practice; which is better depends on the dataset.

Figure: clip_norm_vs_value.svg | Clipping by norm shrinks the arrow along its own direction; clipping by value cuts each component separately, so the arrow turns

Pages: 630-631 (Gradient Clipping)

### Choices
- Clip after optimizer.step(). clip_grad_norm_ clamps each component to ±max_norm, which can change the direction; clip_grad_value_ rescales the whole vector, which preserves the direction.
- Clip before loss.backward(). clip_grad_norm_ rescales each weight vector so that its norm stays below max_norm; clip_grad_value_ zeroes any gradient component larger than clip_value.
+ Clip between loss.backward() and optimizer.step(). clip_grad_norm_ rescales the whole gradient when its norm exceeds max_norm, keeping its direction; clip_grad_value_ clamps each component separately, which can change the direction.
- Clip between loss.backward() and optimizer.step(). clip_grad_norm_ divides every gradient by its batch standard deviation; clip_grad_value_ replaces each component by its sign times clip_value.

## 107. What is transfer learning, which layers of a pretrained network do you reuse, and why freeze them at first?
Type: foundation

Transfer learning means reusing the layers of a network already trained on a similar task instead of training a large network from scratch. It speeds up training and needs much less labeled data. It works best when the inputs have similar low-level features (a model trained on phone photos will not help with satellite images).

Which layers: the lower layers learn general, low-level features, so they are the most reusable. The output layer is replaced, because it is specific to the old task and usually has the wrong number of outputs. The upper hidden layers are less likely to be useful, since high-level features differ between tasks. The more similar the tasks, the more layers you keep, starting from the bottom.

Why freeze: the new output layer starts with random weights, so it makes large errors at first, and the large error gradients would wreck the reused weights. So:

1. Freeze the reused layers (make their parameters non-trainable) and train only the new layer for a few epochs.
2. Unfreeze the top one or two reused layers, or all of them, and continue with a lower learning rate so their fine-tuned weights are adjusted gently. The more data you have, the more layers you can unfreeze.

It works best with deep convolutional nets and transformers; small dense networks learn few, very specific patterns that rarely transfer.

Figure: transfer_learning.svg | The lower layers of model A are copied into model B; the output layer is new, and the copied layers start frozen

Pages: 631-637 (Reusing Pretrained Layers; Transfer Learning with PyTorch)

### Choices
- Reusing a pretrained network's upper layers and output layer, which hold the task-specific knowledge, while retraining the lower layers; freezing keeps the new lower layers from overfitting.
- Training a network on unlabeled data first, then adding an output layer and fine-tuning on the labeled data; freezing prevents the unlabeled data from being forgotten.
- Reusing a pretrained network's lower layers with a new output layer; they are frozen permanently, because unfreezing pretrained weights always destroys them, whatever the learning rate.
+ Reusing a pretrained network's lower layers with a new output layer; the reused layers start frozen so that the large early error gradients from the randomly initialized new layer do not wreck them.

## 108. With little labeled data and no pretrained model for a similar task, what do unsupervised pretraining, pretraining on an auxiliary task, and self-supervised learning each offer?
Type: foundation

All three build useful lower layers from data that is cheap to obtain, then fine-tune on the few labeled examples.

- Unsupervised pretraining: gather plenty of unlabeled data and train an unsupervised model on it, such as an autoencoder. Reuse its lower layers, add an output layer for your task, and fine-tune with the labeled examples. In the early days this was done greedily, one layer at a time (train a layer, freeze it, add the next); now the unsupervised model is trained in one shot.
- Pretraining on an auxiliary task: train a first network on a related task for which labels are easy to get, then reuse its lower layers. Example: to recognize faces with only a few pictures per person, first train a network to tell whether two pictures show the same person, using a large public dataset; its feature detectors for faces transfer to your classifier.
- Self-supervised learning: the special case where the labels are generated automatically from the data itself, after which ordinary supervised training is used. Example: mask random words in a large text corpus and train the model to predict them. This is basically how large language models are pretrained.

Pages: 637-641 (Unsupervised Pretraining; Pretraining on an Auxiliary Task)

### Choices
+ Unsupervised pretraining learns layers from unlabeled data (for example with an autoencoder); an auxiliary task supplies easy labels on a related problem; self-supervised learning generates the labels from the data itself.
- Unsupervised pretraining clusters the labeled data to create more classes; an auxiliary task adds a second output head during fine-tuning; self-supervised learning lets the model label its own test set.
- Unsupervised pretraining generates labels from the data itself; self-supervised learning trains an autoencoder on unlabeled data; an auxiliary task reuses a network pretrained on the same task.
- Unsupervised pretraining trains one layer at a time on the labeled data; an auxiliary task replaces the loss function with an easier one; self-supervised learning removes the need for any fine-tuning.

## 8. Write the momentum optimization update, explain why it speeds up training, and say what Nesterov accelerated gradient changes.

Plain gradient descent takes a step proportional to the current gradient only: θ ← θ − η∇J(θ), where θ is the weights, η the learning rate and ∇J(θ) the gradient of the cost. On a gentle slope it crawls. Momentum optimization keeps a momentum vector m and treats the gradient as an acceleration instead of a speed:

```math
1.  m ← βm − η∇J(θ)
2.  θ ← θ + m
```

β is the momentum coefficient (typically 0.9). It acts as friction: 0 means high friction (plain gradient descent), 1 means none. With a constant gradient the steps grow until they reach a terminal size:

```math
terminal step size = η × ‖∇J(θ)‖ / (1 − β)
```

With β = 0.9 that is 10 times the plain gradient descent step. So momentum escapes plateaus much faster and rolls quickly down long, narrow valleys (the elongated bowl you get when inputs have very different scales), and it can roll past local optima. The price is some overshooting and oscillation around the minimum, which the friction damps.

Figure: momentum_vs_gd.svg | On an elongated bowl, gradient descent drops into the valley and then crawls; momentum keeps accelerating along it, overshoots, and comes back

Nesterov accelerated gradient (NAG) changes one thing: it measures the gradient slightly ahead, at θ + βm, instead of at θ. Since the momentum generally points toward the optimum, that gradient is a little more accurate, and when the momentum carries the weights across a valley, the look-ahead gradient pushes back toward the bottom, which damps oscillations. NAG is almost always faster than plain momentum.

Pages: 642-646 (Momentum; Nesterov Accelerated Gradient)

### Choices
- m ← βm − η∇J(θ), then θ ← θ + m. It is faster because it divides each step by the root of past squared gradients; Nesterov's variant adds bias correction to m.
- m ← βm + (1 − β)∇J(θ) ⊗ ∇J(θ), then θ ← θ − η∇J(θ) ⊘ √m. It is faster because steep directions are scaled down; Nesterov's variant measures the gradient at θ + βm.
+ m ← βm − η∇J(θ), then θ ← θ + m. Past gradients accumulate, so steps grow up to 1 / (1 − β) times larger; Nesterov's variant measures the gradient ahead, at θ + βm.
- m ← βm − η∇J(θ), then θ ← θ + m. Past gradients accumulate, so steps grow up to 1 / β times larger; Nesterov's variant measures the gradient behind, at θ − βm.

## 109. How does AdaGrad work, what is an adaptive learning rate, and why is AdaGrad a poor choice for deep neural networks?
Type: foundation

On an elongated bowl, gradient descent first rushes down the steepest slope, which does not point at the optimum, then crawls along the valley. AdaGrad corrects the direction early by scaling down the gradient along the steep dimensions:

```math
1.  s ← s + ∇J(θ) ⊗ ∇J(θ)
2.  θ ← θ − η ∇J(θ) ⊘ √(s + ε)
```

s accumulates the square of every gradient seen so far, one entry per parameter (⊗ is element-wise multiplication). Step 2 is gradient descent, except that each parameter's gradient is divided (⊘ is element-wise division) by the square root of its own accumulated total; ε is a tiny smoothing term (about 10⁻¹⁰) that avoids division by zero. A parameter whose slope has been steep has a large s, so its steps are shrunk a lot; a parameter with gentle slopes keeps larger steps.

That is an adaptive learning rate: each parameter gets its own effective learning rate, which decays faster along steep dimensions. The updates point more directly at the optimum, and η needs much less tuning.

Figure: adagrad_vs_gd.svg | AdaGrad shrinks the steps along the steep direction, so its path bends toward the optimum sooner; it also slows down as s keeps growing

The flaw: s only ever grows, so the learning rate keeps shrinking and often reaches almost zero before the optimum is reached. AdaGrad works for simple quadratic problems such as linear regression but tends to stop too early on neural networks.

Pages: 646-648 (AdaGrad)

### Choices
- It keeps an exponentially decaying average of squared gradients and divides each step by its square root; it is a poor choice because the average forgets old gradients too quickly.
- It adds a fraction of the previous step to the current one, so steps grow along consistent directions; it is a poor choice because it overshoots and oscillates around the optimum.
- It accumulates all past gradients (not squared) per parameter and multiplies each step by that sum; it is a poor choice because the steps grow until training diverges.
+ It accumulates all past squared gradients per parameter and divides each step by the square root of that sum; it is a poor choice because the sum only grows, so training often stops too early.

## 110. How does RMSProp fix AdaGrad's flaw?
Type: foundation

AdaGrad divides each step by the square root of the sum of all squared gradients since the start of training, so its steps shrink forever and it can stall before reaching the optimum. RMSProp keeps the same idea but accumulates only the recent squared gradients, by replacing the running sum with an exponentially decaying average:

```math
1.  s ← αs + (1 − α) ∇J(θ) ⊗ ∇J(θ)
2.  θ ← θ − η ∇J(θ) ⊘ √(s + ε)
```

α is the decay rate, typically 0.9: at every step the old total is multiplied by 0.9 and the new squared gradient is blended in with weight 0.1. Old gradients therefore fade away, so s reflects how steep each direction has been lately rather than over the whole run. If the gradients become small, s shrinks again and the effective learning rate recovers, instead of being stuck near zero. Step 2 is unchanged from AdaGrad: each parameter's gradient is divided by the square root of its own s.

Except on very simple problems, RMSProp almost always does much better than AdaGrad, and it was the preferred optimizer of many researchers until Adam, which combines it with momentum.

Pages: 648-649 (RMSProp)

### Choices
- It adds a momentum vector to AdaGrad, so that steps keep their speed even when the accumulated squared gradients have made the learning rate tiny.
+ It replaces AdaGrad's ever-growing sum of squared gradients with an exponentially decaying average, so only recent gradients count and the learning rate no longer shrinks to zero.
- It replaces AdaGrad's sum of squared gradients with their maximum over time, so a single large gradient no longer keeps shrinking the learning rate.
- It resets AdaGrad's sum of squared gradients to zero at the start of every epoch, so that the learning rate is restored on a regular schedule.

## 9. Walk through the Adam update rule, what its bias-correction steps are for, and its usual hyperparameter values.

Adam (adaptive moment estimation) combines momentum and RMSProp. It tracks an exponentially decaying average of past gradients (m, the first moment, as in momentum) and one of past squared gradients (s, the uncentered second moment, as in RMSProp). With g = ∇J(θ) and iteration number t = 1, 2, …:

```math
1.  m ← β₁m − (1 − β₁)g
2.  s ← β₂s + (1 − β₂)g ⊗ g
3.  m̂ ← m / (1 − β₁ᵗ)
4.  ŝ ← s / (1 − β₂ᵗ)
5.  θ ← θ + η m̂ ⊘ (√ŝ + ε)
```

- Steps 1 and 5 are momentum: the update follows the smoothed gradient m̂ rather than the raw gradient. β₁ plays the role of momentum's β.
- Steps 2 and 5 are RMSProp: dividing by √ŝ gives each parameter its own effective learning rate, smaller where gradients have been large. β₂ plays the role of RMSProp's decay rate.
- Steps 3 and 4 are the bias correction. m and s start at 0, so early in training they are biased toward 0; dividing by 1 − βᵗ (a small number when t is small) boosts them. As t grows, βᵗ goes to 0 and the correction fades away.

Usual values, which are torch.optim.Adam's defaults: β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸, η = 0.001. Being adaptive, Adam needs less tuning of η than plain gradient descent.

Pages: 649-651 (Adam)

### Choices
- Adam keeps a decaying average of gradients only; bias correction shrinks the weights slightly at every step to regularize; usual values are β₁ = 0.999, β₂ = 0.9, η = 0.1.
- Adam keeps a running sum of all squared gradients and a momentum vector; bias correction removes the effect of the bias terms on the gradient; usual values are β₁ = 0.9, β₂ = 0.999.
- Adam keeps decaying averages of gradients and of squared gradients; bias correction shrinks both late in training, when they have grown too large; usual values are β₁ = 0.5, β₂ = 0.5.
+ Adam keeps decaying averages of gradients and of squared gradients; bias correction boosts both early on, since they start at zero; usual values are β₁ = 0.9, β₂ = 0.999, η = 0.001.

## 111. What are ℓ1 and ℓ2 regularization for a neural network, and how do their effects on the weights differ?
Type: foundation

Both add a penalty on the size of the connection weights to the loss, so the optimizer has to trade fitting the training data against keeping weights small. That constrains the model and reduces overfitting.

```math
ℓ2:  loss = main loss + λ ∑ w²
ℓ1:  loss = main loss + λ ∑ |w|
```

The sums run over the weights being regularized and λ is the regularization factor (10⁻⁴ in the book's example).

- ℓ2 penalizes the squared weights. Its gradient is proportional to each weight, so large weights are pushed down hard and small ones gently: weights end up small but rarely exactly zero.
- ℓ1 penalizes the absolute values. Its gradient has the same size for every nonzero weight, so even tiny weights keep being pushed, all the way to exactly zero. The result is a sparse model, with many weights equal to 0. Use it when you want sparsity.

In PyTorch, ℓ2 with SGD is obtained through the optimizer's weight_decay argument, since the two are mathematically equivalent there. There is no helper for ℓ1: you compute the sum of absolute weights yourself and add it to the loss. Either penalty can be restricted to chosen parameters, usually leaving out biases and normalization parameters.

Pages: 654, 668-670 (AdamW; ℓ1 and ℓ2 Regularization)

### Choices
- ℓ1 adds the sum of squared weights to the loss and gives small, nonzero weights; ℓ2 adds the sum of absolute weights and drives many weights to exactly zero, giving a sparse model.
+ ℓ2 adds the sum of squared weights to the loss and gives small, mostly nonzero weights; ℓ1 adds the sum of absolute weights and drives many weights to exactly zero, giving a sparse model.
- ℓ2 rescales each neuron's weight vector after every step so that its norm stays below a threshold r; ℓ1 clamps each individual weight to the range −r to +r.
- ℓ2 adds the sum of squared gradients to the loss, which smooths training; ℓ1 adds the sum of absolute gradients, which makes the gradients sparse rather than the weights.

## 10. Why use AdamW rather than Adam with ℓ2 regularization, and how do you keep weight decay off bias and normalization parameters?

Weight decay shrinks every weight a little at each training step, for example by multiplying it by 0.99. ℓ2 regularization instead adds a penalty on the squared weights to the loss. Both aim to keep weights small, and with SGD (with or without momentum) they are mathematically equivalent, so setting SGD's weight_decay argument gives ℓ2 regularization.

With Adam and its variants they are not equivalent. The ℓ2 penalty enters through the gradient, and Adam rescales every gradient by its per-parameter adaptive factor, so the shrinking effect is distorted: weights with large past gradients are regularized less. In practice Adam with ℓ2 often generalizes worse than SGD. AdamW decouples the two: the Adam update uses only the main loss's gradient, and the weight decay is applied directly to the weights. So with Adam, switch to torch.optim.AdamW and tune weight_decay.

By default the decay applies to every parameter, including biases and batch-norm or layer-norm parameters. Penalizing those adds little regularization and can hurt training. The fix is parameter groups: instead of one list of parameters, give the optimizer several groups, each with its own hyperparameters. Put the connection weights in one group with weight decay, and the biases and normalization parameters in another group with weight decay 0. Parameter groups also allow different learning rates for different parts of a model, which is common in transfer learning.

Pages: 652-653, 668-669 (AdamW; ℓ1 and ℓ2 Regularization)

### Choices
- With Adam, ℓ2 and weight decay are equivalent, but AdamW is faster; biases are excluded automatically, because weight decay only ever applies to parameters named weight.
- With Adam, ℓ2 regularization makes the model sparse, which AdamW avoids by using squared weights; to exclude biases, set their learning rate to zero in a separate parameter group.
+ With Adam, ℓ2 regularization is not equivalent to weight decay and tends to generalize worse; AdamW applies the decay directly to the weights. Use parameter groups to give biases and normalization parameters zero decay.
- With SGD, ℓ2 regularization is not equivalent to weight decay, so AdamW was designed to replace SGD; use gradient clipping to keep the decay from affecting biases and normalization parameters.

## 112. What goes wrong when the learning rate is too high or too low, and what is a learning schedule?
Type: foundation

The learning rate η sets the size of each gradient descent step, and a constant value is always a compromise:

- Far too high: training diverges; the loss blows up.
- Too low: training does converge, but painfully slowly, and it may get stuck in a local optimum.
- Fairly high, but not enough to diverge: fast progress at first, then the optimizer keeps dancing around the optimum without settling, so the final model is suboptimal.
- A really good constant value gives an excellent model, but training is generally a bit slower than it could be.

Figure: learning_rate_curves.svg | Training loss for different learning rates: the best curve starts with a high rate and then reduces it

A learning schedule changes η during training to get the best of both: start with a fairly high rate for fast progress, then reduce it toward the end (or whenever progress stalls) so the optimizer can settle and fine-tune the parameters. Schedules can also raise the rate gradually at the start (warmup) or bump it back up in the middle to escape a plateau. PyTorch implements them as scheduler objects that adjust the optimizer's learning rate, usually once per epoch.

Pages: 655-656 (Learning Rate Scheduling)

### Choices
- Too high: training is slow and gets stuck in local optima. Too low: training diverges. A learning schedule picks one constant rate automatically before training starts.
- Too high: the model overfits. Too low: the model underfits. A learning schedule gives each parameter its own learning rate based on its past squared gradients.
+ Too high: training diverges, or bounces around the optimum without settling. Too low: training is very slow. A learning schedule changes the rate during training, typically starting high and reducing it.
- Too high: gradients vanish in the lower layers. Too low: gradients explode. A learning schedule changes the batch size during training, typically starting small and increasing it.

## 11. How do you wire a learning-rate scheduler into a PyTorch training loop, and what's different about ReduceLROnPlateau?

A scheduler is an object from torch.optim.lr_scheduler that wraps the optimizer and changes its learning rate over time. You create it after the optimizer, then call its step() method once per epoch, after that epoch's batches have been processed. The optimizer still does the weight updates; the scheduler only adjusts the rate it uses.

Exponential scheduling (ExponentialLR) is the simplest example: each step multiplies the learning rate by a constant factor gamma, slightly below 1.

```math
η after n epochs = η₀ × gammaⁿ
```

η₀ is the initial learning rate. With gamma = 0.9 the rate is about 35% of its initial value after 10 epochs and about 12% after 20.

ReduceLROnPlateau implements performance scheduling (also called adaptive scheduling). It reacts to a metric instead of following the epoch count: you measure a validation metric at the end of each epoch and pass it to step(). When the metric has failed to improve for more than patience epochs in a row (default 10), the learning rate is multiplied by factor (default 0.1). Set mode to "max" if the metric should be maximized, such as accuracy; the default "min" suits a loss. The advantage is that you do not have to decide in advance when to lower the rate.

Pages: 657-658, 661-662 (Exponential Scheduling; Performance Scheduling)

### Choices
- Call scheduler.step() instead of optimizer.step() after each batch. ReduceLROnPlateau differs because it raises the learning rate whenever the training loss stops decreasing.
- Call scheduler.step() once before training starts. ReduceLROnPlateau differs because it stops training once the validation metric has not improved for patience epochs.
- Call scheduler.step() once per epoch. ReduceLROnPlateau differs because it follows a cosine curve between a maximum and a minimum rate over a fixed number of epochs.
+ Call scheduler.step() once per epoch. ReduceLROnPlateau differs because step() takes a validation metric, and the rate is multiplied by factor only when that metric stops improving for patience epochs.

## 12. Compare cosine annealing, cosine annealing with warm restarts, learning-rate warmup, and 1cycle scheduling: what does each do, and when is it useful?

- Cosine annealing: the rate follows half a cosine wave from η_max at epoch 0 down to η_min at epoch T_max.

```math
η_t = η_min + ½ (η_max − η_min) (1 + cos(π t / T_max))
```

Here t is the epoch number. Compared with exponential decay, the rate stays fairly high for most of training and only approaches the minimum near the end; it generally performs better. The catch: you must choose T_max and η_min in advance.

- Warm restarts: the cosine cycle is repeated, typically doubling its length each round. Each jump back up lets gradient descent escape local optima and plateaus. Useful when training gets stuck.
- Warmup: the rate starts near zero and rises over the first few epochs to its maximum (for example 10%, 40%, 70%, then 100%). Starting at full rate can make gradient descent bounce around randomly in a spiky region of the loss landscape; warmup lets it walk down to flatter ground first. Useful for sensitive models such as recurrent nets, or very large batches.
- 1cycle: the rate rises linearly from η₀ to η₁ (about 10 times higher) during the first half of training, falls back to η₀ during the second half, then drops by several orders of magnitude in the last few epochs. Momentum moves the opposite way (for example 0.95 down to 0.85 and back). It can speed up training considerably and is a good default.

Figure: lr_schedules.svg | The four schedules: cosine versus exponential decay, warm restarts, linear warmup, and 1cycle with its mirrored momentum

Pages: 659-661, 662-663, 664-666 (Cosine Annealing; Warming Up the Learning Rate; Cosine Annealing with Warm Restarts; 1cycle Scheduling)

### Choices
+ Cosine annealing lowers the rate along a cosine curve; warm restarts repeat that curve to escape plateaus; warmup raises the rate gradually at the start for stability; 1cycle raises it, then lowers it, with momentum doing the reverse.
- Cosine annealing raises the rate along a cosine curve; warm restarts reset the weights to escape plateaus; warmup lowers the rate gradually at the start; 1cycle keeps the rate constant while cycling the momentum.
- Cosine annealing multiplies the rate by a constant factor each epoch; warm restarts reload the best checkpoint; warmup starts at the maximum rate for stability; 1cycle lowers the rate once, at the halfway point.
- Cosine annealing lowers the rate when a validation metric stalls; warm restarts repeat the warmup phase every epoch; warmup trains only the top layers at first; 1cycle trains for a single epoch at a very high rate.

## 13. How does dropout work during training versus inference, and why does it reduce overfitting?

Dropout is a regularization technique. At every training step, each neuron (input neurons included, output neurons excluded) is dropped with probability p: it outputs 0 for that step, and may be active again at the next. The dropout rate p is typically 10% to 50%. After training, nothing is dropped.

Figure: dropout_network.svg | A different random set of neurons is silenced at every training step; the full network is used after training

Why it helps:

- Neurons cannot co-adapt with particular neighbors or lean on a few inputs, since any of them may vanish. Each must be useful on its own and spread its attention over all its inputs, which makes the network less sensitive to small input changes.
- Each step trains a different thinned network. With N droppable neurons there are 2ᴺ possible networks, all sharing weights, and the final network behaves like an averaging ensemble of them.

The scaling detail: with p = 75%, only 25% of neurons are active during training, so after training each neuron would receive about four times more input than it was trained on. To compensate, the kept values are divided by the keep probability 1 − p during training. PyTorch's nn.Dropout does this in training mode and does nothing in evaluation mode, so switching modes matters.

Because dropout is only active in training, the training loss is measured on a handicapped network. Compare the validation loss with a training loss evaluated without dropout, or overfitting can go unnoticed.

Pages: 670-674 (Dropout)

### Choices
- During training each weight is shrunk by a factor 1 − p at every step, and at inference the weights are restored; it reduces overfitting by keeping all the weights small.
- During training and inference each neuron is dropped with probability p, and predictions are averaged over many passes; it reduces overfitting by measuring the model's uncertainty.
+ During training each neuron is dropped with probability p and the kept values are divided by 1 − p; at inference nothing is dropped. Neurons cannot co-adapt, and the result resembles an ensemble of thinned networks.
- During training each neuron is dropped with probability p and the kept values are multiplied by 1 − p; at inference the least useful neurons are removed permanently, giving a smaller network.

## 113. What is Monte Carlo (MC) dropout, and what does it give you beyond regular dropout?
Type: foundation

MC dropout takes a model trained with ordinary dropout and keeps the dropout layers active at prediction time too. Each forward pass then uses a different random thinned network, so predictions are random (hence Monte Carlo). Instead of predicting once, you predict many times for the same input (say 100) and average the results.

What you gain, without retraining or changing the model:

- Better predictions: the average over many thinned networks is usually more accurate than the single full-network prediction.
- More reliable probabilities: the model is less likely to be confidently wrong.
- An uncertainty estimate: the standard deviation of each class probability across the passes shows how much the model wavers. A 99% probability with a standard deviation of 0.02 really means something like "over 95%". In a risk-sensitive system you can act only on predictions with a high probability and a low standard deviation.

Two details. Average the probabilities, not the logits: averaging logits first and then applying softmax is faster but gives overconfident results. And the number of passes is a hyperparameter: more passes give better estimates but slower predictions, with little gain beyond some point.

In PyTorch you switch the model to evaluation mode, then switch only the dropout layers back to training mode.

Pages: 674-678 (Monte Carlo Dropout)

### Choices
- Training several copies of the network with different dropout masks and averaging their weights into one model, which gives faster inference and better-calibrated probabilities.
- Keeping dropout active at inference and averaging the logits of many passes before applying softmax once, which gives calibrated probabilities at no extra cost over one pass.
- A dropout variant for SELU networks that preserves the mean and standard deviation of its inputs, so that the network keeps self-normalizing while being regularized.
+ Keeping dropout active at inference and averaging the predicted probabilities over many passes, which gives better predictions and an uncertainty estimate without retraining the model.

## 114. What is max-norm regularization, and how is it applied during training?

Max-norm regularization puts a cap on the size of each neuron's incoming weight vector w:

```math
‖w‖₂ ≤ r
```

‖w‖₂ is the ℓ2 norm of the neuron's incoming weights (the square root of the sum of their squares) and r is the max-norm hyperparameter. Reducing r means more regularization and less overfitting. It can also help against unstable gradients when you are not using batch norm or layer norm, since weights cannot grow without bound.

Unlike ℓ1 and ℓ2 regularization, it adds no penalty term to the loss. It is a hard constraint enforced directly: after each training step, compute the norm of every neuron's weight vector, and if it exceeds r, rescale that vector so its norm is exactly r:

```math
w ← w × r / ‖w‖₂    (only when ‖w‖₂ > r)
```

Vectors already within the limit are left alone, and the direction of a rescaled vector is unchanged. For a linear layer the cap applies to each row of the weight matrix (one row per neuron); biases are left out. For convolutional layers it is applied to each kernel.

Do not confuse it with gradient clipping by norm, which rescales the gradients before the step, not the weights after it.

Pages: 678-679 (Max-Norm Regularization)

### Choices
- It adds the largest absolute weight of each layer to the loss as a penalty, so the optimizer keeps the biggest weights small; r is the weight of that penalty.
+ It constrains each neuron's incoming weight vector to an ℓ2 norm of at most r, by rescaling the vector after each training step whenever its norm exceeds r.
- It constrains the gradient vector to an ℓ2 norm of at most r, by rescaling it between the backward pass and the optimizer step whenever its norm exceeds r.
- It adds the sum of squared weights to the loss, scaled by r, so that every weight shrinks in proportion to its size at each training step.

## 115. You train a 20-layer MLP with sigmoid activations, weights drawn from a normal distribution with standard deviation 1. The loss barely moves; gradient norms are about 1e-8 in layer 2 and about 1e-1 in layer 19. What is happening, and what do you change?
Type: scenario

Diagnosis: vanishing gradients. The gradient is healthy near the output and shrinks by many orders of magnitude on the way down, so the lower layers get almost no update, and the layers above them are fed features that never improve.

Why here: with standard-deviation-1 weights, each layer's output variance is much larger than its input variance, so the weighted sums grow from layer to layer until the sigmoids saturate near 0 or 1. There the sigmoid's derivative is close to 0 (it is at most 0.25 anywhere), and backpropagation multiplies by that derivative at every layer. Twenty near-zero factors leave nothing.

What to change, most important first:

1. Activation: switch to ReLU, or Swish for a deep net. They do not saturate for positive inputs.
2. Initialization: use He initialization (variance 2 / fan_in) for ReLU-like activations, so the variance is preserved from layer to layer at the start.
3. Normalization: add batch norm or layer norm, since good initialization only protects the start of training.

Then check the per-layer gradient norms again: they should be within a few orders of magnitude of each other. Gradient clipping would not help; it addresses exploding gradients, not vanishing ones.

Pages: 606-610, 612, 621 (The Vanishing/Exploding Gradients Problems; Glorot Initialization and He Initialization; Better Activation Functions; Batch Normalization)

### Choices
- Exploding gradients: the gradient grows toward the output layer. Clip the gradient norm to 1.0 and lower the learning rate until the top layers' gradients match the bottom ones.
- Dying neurons: the sigmoids in the lower layers output exactly zero for every instance. Switch to leaky sigmoids and lower the learning rate so that they can recover.
+ Vanishing gradients: the sigmoids saturate, so the gradient shrinks at every layer on the way down. Switch to ReLU or Swish with He initialization, and add batch norm or layer norm.
- Overfitting: the top layers have memorized the training set, so the lower layers no longer need to change. Add dropout to the top layers and weight decay to the rest.

## 116. A ReLU network trained with plain SGD at a high learning rate plateaus early. You find that 45% of hidden neurons output exactly 0 for every training instance. What is the problem and what are your options?
Type: scenario

Diagnosis: dying ReLUs. A neuron that outputs 0 for every training instance has a negative weighted sum everywhere. ReLU's slope is 0 for negative inputs, so that neuron's gradient is 0 for every instance and gradient descent can no longer move its weights. Nearly half the network's capacity is switched off, which explains the early plateau.

Why it happened: a large learning rate makes big weight updates, and one of them can push a neuron's weights or bias so far that its weighted sum becomes negative for all inputs. The book notes that this is especially likely with a large learning rate.

Options:

1. Lower the learning rate (or add warmup), so that updates are less violent.
2. Replace ReLU with a variant that has a nonzero slope for negative inputs: leaky ReLU (a slope of 0.2 worked better than 0.01), PReLU, or ELU. Such neurons can go quiet for a while but still receive gradient and can recover.
3. Or use a smooth alternative such as Swish or GELU, which is also nonzero for negative inputs.
4. Use He initialization, adjusted for the negative slope if you use a leaky variant.

A quick check after the change: count again the neurons that are zero on the whole training set. Avoid ReLU² here; the book notes it is more sensitive to dying units.

Pages: 612-615, 620 (Better Activation Functions; Leaky ReLU; ELU and SELU; GELU, Swish, SwiGLU, Mish, and RELU2)

### Choices
- Saturation: those neurons' outputs are stuck at ReLU's upper limit, where the slope is zero. Switch to sigmoid activations, which have a nonzero slope everywhere.
- Symmetry: those neurons were initialized with identical weights, so they stayed identical. Reinitialize them with random values drawn using Glorot initialization.
- Sparsity: this is the expected effect of ReLU and means the model is well regularized. Keep the architecture and train for more epochs to get past the plateau.
+ Dying ReLUs: those neurons have a negative weighted sum for every instance, so they get zero gradient. Lower the learning rate and switch to leaky ReLU, ELU or a smooth variant such as Swish.

## 117. A model with batch-norm layers gets 94% validation accuracy when you evaluate with batches of 256, but in production, where it sees one request at a time (or small batches from a single user), predictions for the same input change with whatever else is in the batch. What is wrong?
Type: scenario

Diagnosis: the model is being run in training mode. In training mode a batch-norm layer standardizes each input with the mean and variance of the current batch. So an instance's output depends on the other instances in its batch. With a large, well-mixed validation batch those statistics happen to be close to the true ones, which is why the 94% looked fine. In production the batches are tiny or all from one user, so they are not representative: the batch statistics are noisy or biased, and with a single instance the variance cannot be estimated at all.

The fix: call model.eval() before evaluating or serving (and model.train() again before any further training). In evaluation mode, BN uses the running mean and variance that it accumulated by exponential moving average during training, so each prediction is deterministic and independent of the rest of the batch. The same switch also turns dropout off. Forgetting it is one of the most common mistakes.

Step by step, how to confirm: predict the same input alone and inside two different batches; in evaluation mode the three outputs must be identical.

Longer term: if you must train with very small batches, lower BN's momentum (0.01 or 0.001) so the running statistics are smoother, or use layer norm, which normalizes each instance over its own features and behaves identically in training and inference.

Pages: 623, 626-627, 629 (Batch Normalization; Implementing batch norm with PyTorch; Layer Normalization)

### Choices
+ The model is still in training mode, so batch norm uses each batch's own statistics; call model.eval() so that it uses the running averages collected during training.
- The model was fused for inference, so batch norm's scale and offset were lost; retrain with the batch-norm layers placed after the activations instead of before them.
- The running averages were computed with momentum 0.1, which is too low for batches of 256; raise the momentum toward 1 so the statistics follow each production batch.
- The model is in evaluation mode, so batch norm ignores the batch; call model.train() in production so that it can adapt its statistics to each user's requests.

## 118. Your network uses dropout with p = 0.5. During training you log a training loss of 0.42 and a validation loss of 0.40, and a colleague concludes the model is not overfitting and could even use less regularization. What is wrong with that reading?
Type: scenario

The two numbers were not measured on the same model. The training loss logged during training is computed with dropout active: half the neurons are silenced at every step, so the network is handicapped and its loss is inflated. The validation loss is computed in evaluation mode, with all neurons active. Comparing them makes the training loss look worse than it is, and the gap between training and validation performance, which is how overfitting shows up, is hidden or even reversed.

So a model can be overfitting the training set and still show similar training and validation losses, or a validation loss below the training loss, as here.

What to do:

1. Switch the model to evaluation mode and compute the loss on the training set (or a sample of it) without dropout.
2. Compare that number with the validation loss. Suppose it comes out at 0.15 against 0.40: that is a large gap, so the model is overfitting, and the right move is more regularization (a higher dropout rate, weight decay, more data), not less.
3. If instead it comes out near 0.40, the model is not overfitting; if both are too high it is underfitting, and lowering the dropout rate is reasonable.

The same caution applies to anything that is active only in training mode.

Pages: 673-674 (Dropout)

### Choices
- Validation loss below training loss proves the validation set leaked into the training set; rebuild the split before drawing any conclusion about regularization.
- With p = 0.5 the kept activations are doubled during training, which halves the training loss; multiply the logged training loss by two before comparing it with the validation loss.
+ The training loss was measured with dropout active and the validation loss without it, so they are not comparable; recompute the training loss in evaluation mode before judging overfitting.
- Dropout is active for both measurements, so the comparison is fair; the colleague is right that similar losses mean no overfitting and the dropout rate can be lowered.

## 119. You train with torch.optim.Adam and add an ℓ2 penalty to the loss. It converges quickly, but test accuracy is two points below a slower SGD-with-momentum run of the same model. What do you try, and why?
Type: scenario

Two separate things could be going on, and the book flags both.

First, the regularization is not doing what you think. With SGD, an ℓ2 penalty is mathematically the same as weight decay: every weight shrinks in proportion to its size at each step. With Adam it is not: the penalty's gradient is added to the loss gradient, and Adam then divides the whole thing by the root of each parameter's averaged squared gradient. Parameters with a history of large gradients get their shrinkage scaled down. Adam with ℓ2 often generalizes worse than SGD.

- Try: switch to torch.optim.AdamW, remove the manual ℓ2 term, and tune weight_decay. AdamW applies the decay directly to the weights, outside the adaptive scaling. Use parameter groups to keep the decay off biases and normalization parameters.

Second, adaptive optimizers themselves (RMSProp, Adam, AdaMax, NAdam, AdamW) can lead to solutions that generalize poorly on some datasets, however fast they converge.

- Try: if AdamW still trails, use Nesterov accelerated gradient (SGD with momentum 0.9 and the Nesterov option), usually with a learning schedule such as performance scheduling or 1cycle to recover speed.

Judge both on the validation set with the same budget, and re-tune the learning rate for each optimizer: Adam's usual 0.001 is far from a good SGD rate.

Pages: 652-653, 668 (AdamW; ℓ1 and ℓ2 Regularization)

### Choices
- Adam's bias correction makes the early steps too small; remove it by setting β₁ and β₂ to 0, which turns Adam into plain gradient descent with an ℓ2 penalty.
+ With Adam, an ℓ2 penalty is not equivalent to weight decay and tends to generalize worse; switch to AdamW and tune weight_decay, and if it still trails, try Nesterov accelerated gradient.
- With Adam, an ℓ2 penalty makes the weights sparse, which costs accuracy; switch to an ℓ1 penalty, which shrinks weights smoothly without zeroing them, and keep Adam.
- Adam accumulates all past squared gradients, so it stopped too early; switch to AdaGrad, whose decaying average lets the learning rate recover late in training.

## 120. With a constant learning rate of 0.05, the training loss falls quickly to about 0.30 in five epochs and then keeps bouncing between 0.28 and 0.33 for the next 40 epochs. A run at 0.005 is still at 0.45 after 45 epochs and falling slowly. What do you do?
Type: scenario

Reading the curves: 0.05 is fairly high but not high enough to diverge. That gives rapid progress at first, but near the optimum the steps are too large to settle, so the optimizer dances around it and the loss bounces without improving. 0.005 avoids the bouncing but is painfully slow. Neither constant value is right, and nothing in between will be both fast and precise.

The fix is a learning schedule: keep the high rate while it is making progress, then reduce it so the optimizer can settle into the minimum.

Options, from the book:

1. Performance scheduling (ReduceLROnPlateau): watch the validation loss and multiply the rate by a factor such as 0.1 when it has not improved for a few epochs. Here it would trigger shortly after epoch 5, and the loss should drop below 0.28 as the bouncing stops. Nothing needs to be decided in advance, which is why the author tends to prefer it.
2. Cosine annealing or exponential decay from 0.05 down to a small value over the planned number of epochs. You must commit to the length of training up front.
3. 1cycle, which can also speed up training considerably.

If, after the rate has been reduced, the loss sits on a plateau that looks like a poor local optimum, cosine annealing with warm restarts periodically raises the rate again to escape it.

Pages: 655-656, 661-662, 664, 667 (Learning Rate Scheduling; Performance Scheduling; Cosine Annealing with Warm Restarts; 1cycle Scheduling)

### Choices
- Keep 0.05 and add gradient clipping by norm, since the bouncing shows that the gradients are exploding once the loss gets close to its minimum.
- Keep 0.005 and raise the momentum coefficient to 0.999, since removing nearly all the friction lets the optimizer reach the minimum without any bouncing.
- Keep 0.05 and add learning-rate warmup over the first three epochs, since the bouncing after epoch 5 is caused by the unstable start of training.
+ Start at 0.05 and reduce the rate during training, for example with performance scheduling, since a high rate makes fast early progress but cannot settle near the optimum.
