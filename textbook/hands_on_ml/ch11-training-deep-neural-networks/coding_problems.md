# Chapter 11 — Training Deep Neural Networks

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problems 8 to 12 are the book's only coding
exercise, exercise 8 (deep learning on CIFAR10), split into five parts; their
solutions are the author's, from the end of
handson-mlp-main/11_training_deep_neural_networks.ipynb, condensed into
standalone scripts and scaled down to run in a minute or two each (the images
are converted to tensors once, the accuracy is computed by hand instead of
with TorchMetrics, the best model is kept in memory instead of in a checkpoint
file, and training lasts 10 to 15 epochs instead of up to 100). The MC dropout
code in problem 11 is ours, since the author's notebook stops short of it.
Problems 1 and 3 used to be flashcards in additional_exercises.md (cards 2
and 7); problems 2 and 4 to 7 are ours, implementing the chapter's main
techniques from scratch. All of those solutions are ours. No book exercise
was left out. Problems 8 to 12 need torchvision, which is not in the repo's
.venv, and download CIFAR10 (about 170 MB) to a local datasets folder.

## 1. He initialization for every Linear layer of a model
Source: flashcard a2
Solution: ours

The starter builds a deep stack of 20 Linear(100, 100) layers, each followed
by ReLU, with PyTorch's default initialization, plus a batch of 1,000 random
standard-normal inputs. Print the standard deviation of the model's outputs
for that batch: the signal has almost died out. Then write a function that
applies He (Kaiming) uniform initialization to the weights of a Linear layer
and zeros to its biases, apply it to every Linear layer of the model in one
call, and print: the standard deviation of the first layer's weights next to
the He value √(2 / fan_in), the largest absolute weight next to the uniform
bound √(6 / fan_in), whether all its biases are zero, and the standard
deviation of the model's outputs again.

### Starter
```python
import torch
import torch.nn as nn

def build_model():
    layers = []
    for _ in range(20):
        layers += [nn.Linear(100, 100), nn.ReLU()]
    return nn.Sequential(*layers)

torch.manual_seed(42)
X = torch.randn(1000, 100)
model = build_model()
```

### Hints
1. Inside a torch.no_grad() block, run the model on X and print the standard
   deviation of the output with std().
2. Define a function use_he_init(module) that handles a single module.
3. Inside it, test whether the module is an nn.Linear with isinstance, so
   the ReLU layers and the Sequential container itself are left alone.
4. If it is, call nn.init.kaiming_uniform_ on module.weight. The trailing
   underscore means it modifies the tensor in place.
5. Still inside the test, call nn.init.zeros_ on module.bias.
6. Pass the function to model.apply(), which calls it on every submodule
   recursively.
7. Take the first layer's weight, model[0].weight, and print its std() next
   to the He value, the square root of 2 / 100.
8. Print its largest absolute value next to the square root of 6 / 100: a
   uniform
   distribution over −r to +r has variance r² / 3, so r = √(3σ²).
9. Print whether every element of model[0].bias equals 0.
10. Run the model on X again under no_grad and print the output's standard
    deviation.

### Solution
nn.Linear initializes its weights with Kaiming uniform scaled down by a
factor of √6 (and its biases randomly), which isn't the right scale for any
common activation function: here it shrinks the signal at every layer, and
after 20 layers almost nothing is left. The torch.nn.init module provides
in-place initializers (hence the trailing underscore) such as
kaiming_uniform_, kaiming_normal_, and zeros_. To initialize a whole model,
write a function that handles one module and pass it to model.apply(), which
calls it on every submodule recursively.

He initialization uses a variance of 2 / fan_in; sampled uniformly, that
means weights between −r and +r with r = √(6 / fan_in). With it, the output
keeps a healthy scale even after 20 layers. For leaky ReLU with slope α, also
pass a=α and the nonlinearity, e.g. nn.init.kaiming_uniform_(w, a=0.2,
nonlinearity="leaky_relu"), which divides the variance by 1 + α².

```python
import torch
import torch.nn as nn

def build_model():
    layers = []
    for _ in range(20):
        layers += [nn.Linear(100, 100), nn.ReLU()]
    return nn.Sequential(*layers)

torch.manual_seed(42)
X = torch.randn(1000, 100)
model = build_model()

with torch.no_grad():
    print(f"Default init, output std: {model(X).std().item():.6f}")

def use_he_init(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_uniform_(module.weight)
        nn.init.zeros_(module.bias)

model.apply(use_he_init)

weight, bias = model[0].weight, model[0].bias
print(f"Weight std: {weight.std().item():.4f} (He: {(2 / 100) ** 0.5:.4f})")
print(f"Largest |weight|: {weight.abs().max().item():.4f} "
      f"(bound: {(6 / 100) ** 0.5:.4f})")
print("Biases all zero:", bool((bias == 0).all()))
with torch.no_grad():
    print(f"He init, output std: {model(X).std().item():.6f}")
```

Expected output: an output std of about 0.039 with the default
initialization, against about 0.48 with He initialization; weight std 0.1413
(He: 0.1414); largest |weight| 0.2449 (bound: 0.2449); biases all zero: True.

## 2. Batch normalization from scratch
Source: ours
Solution: ours

Implement a batch-norm layer for inputs of shape [batch, features] as a
custom module, MyBatchNorm1d(num_features, eps=1e-5, momentum=0.1), and check
it against nn.BatchNorm1d. In training mode it standardizes each feature with
the statistics of the current batch, then scales by γ and shifts by β (learned
parameters, starting at 1 and 0); it also maintains running averages of the
batch means and variances, which it uses instead of the batch statistics in
evaluation mode. Feed the starter's three batches to your layer and to
nn.BatchNorm1d(5), both in training mode, and print whether the outputs for
the last batch match and whether the running means and variances match. Then
switch both to evaluation mode and print whether their outputs match for the
single new instance X_new. Also print the names of your layer's parameters
and of its buffers.

### Starter
```python
import torch
import torch.nn as nn

torch.manual_seed(42)
batches = [torch.randn(64, 5) * 3 + 10 for _ in range(3)]
X_new = torch.randn(1, 5) * 3 + 10  # a single instance, for inference
```

### Hints
1. Define MyBatchNorm1d as an nn.Module subclass; in the constructor call
   super().__init__() and store eps and momentum.
2. Create γ as an nn.Parameter of num_features ones and β as an nn.Parameter
   of num_features zeros. Name them weight and bias, as PyTorch does.
3. The running statistics are not trained by gradient descent, so they are
   not parameters: register them with register_buffer, the running mean as
   zeros and the running variance as ones. Buffers still follow the module
   to the GPU and get saved in its state dict.
4. In forward(X), branch on self.training, the flag that model.train() and
   model.eval() flip.
5. Training branch: compute the mean of X along dimension 0 (one value per
   feature) and its variance along dimension 0. For normalizing, use the
   biased variance (dividing by the batch size m): pass unbiased=False.
6. Still in the training branch, update the running statistics inside a
   torch.no_grad() block, since they must not be part of the graph: new
   running value = old + momentum × (batch value − old). That is an
   exponential moving average in which momentum is the weight of the new
   batch.
7. One PyTorch detail: for the running variance update, PyTorch uses the
   unbiased batch variance (dividing by m − 1), which is what var() computes
   by default.
8. Evaluation branch: use the running mean and running variance as the mean
   and variance.
9. In both cases, standardize: subtract the mean and divide by the square
   root of (variance + eps). Then return weight times that, plus bias.
10. Create your layer and nn.BatchNorm1d(5), call train() on both, and pass
    each batch through both, keeping the last outputs.
11. Compare the last outputs with torch.allclose (allow atol=1e-5), then the
    running_mean and running_var attributes of the two layers.
12. Call eval() on both layers and compare their outputs for X_new.
13. Print the names from named_parameters() and from named_buffers().

### Solution
During training, the layer computes, per feature, the batch mean μ_B and
variance σ_B², standardizes x̂ = (x − μ_B) / √(σ_B² + ε), and outputs
z = γ ⊗ x̂ + β. Autograd handles the backward pass, including the gradient
that flows through the batch statistics. At inference there may be a single
instance, so the layer uses the running averages instead; that is why
model.train() and model.eval() matter, and why the two modes are separate
branches of forward().

Two details are needed to match nn.BatchNorm1d exactly. The momentum is the
weight of the new batch statistic (default 0.1), the reverse of the usual
convention. And PyTorch normalizes with the biased batch variance but updates
the running variance with the unbiased one. γ and β are registered as
parameters, so the optimizer trains them; the running statistics are
buffers, updated by the forward pass only.

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
batches = [torch.randn(64, 5) * 3 + 10 for _ in range(3)]
X_new = torch.randn(1, 5) * 3 + 10  # a single instance, for inference

class MyBatchNorm1d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.weight = nn.Parameter(torch.ones(num_features))  # γ
        self.bias = nn.Parameter(torch.zeros(num_features))  # β
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, X):
        if self.training:
            mean = X.mean(dim=0)
            var = X.var(dim=0, unbiased=False)
            with torch.no_grad():
                self.running_mean += self.momentum * (mean - self.running_mean)
                self.running_var += self.momentum * (X.var(dim=0)
                                                     - self.running_var)
        else:
            mean, var = self.running_mean, self.running_var
        X_hat = (X - mean) / torch.sqrt(var + self.eps)
        return self.weight * X_hat + self.bias

my_bn = MyBatchNorm1d(5)
torch_bn = nn.BatchNorm1d(5)

my_bn.train()
torch_bn.train()
for X_batch in batches:
    Z_mine, Z_torch = my_bn(X_batch), torch_bn(X_batch)
print("Training outputs match:", torch.allclose(Z_mine, Z_torch, atol=1e-5))
print("Running means match:",
      torch.allclose(my_bn.running_mean, torch_bn.running_mean))
print("Running variances match:",
      torch.allclose(my_bn.running_var, torch_bn.running_var))
print("Running mean:", my_bn.running_mean)

my_bn.eval()
torch_bn.eval()
print("Inference outputs match:",
      torch.allclose(my_bn(X_new), torch_bn(X_new), atol=1e-5))
print("Parameters:", [name for name, _ in my_bn.named_parameters()])
print("Buffers:", [name for name, _ in my_bn.named_buffers()])
```

Expected output: True on all four comparisons (training outputs, running
means, running variances, inference outputs); running mean about (2.68, 2.79,
2.74, 2.69, 2.70), which is 27.1% of the true mean of 10 after three updates
with momentum 0.1; parameters weight and bias; buffers running_mean and
running_var.

## 3. Reusing pretrained layers for a new task
Source: flashcard a7
Solution: ours

The starter trains model_A to classify eight of scikit-learn's ten digits
(all but 3 and 5). Reuse its layers to build model_B, a binary classifier
that tells 3s from 5s, for which there are only 40 training images:

- Copy every layer of model_A except its output layer, add a new output
  layer with a single logit, and freeze the reused layers.
- Train only the new head for 100 epochs with a learning rate of 0.3, using
  the starter's train() function and a loss suited to one logit. Print the
  number of trainable parameters and the accuracy on task B's test set.
- Unfreeze the reused layers, fine-tune the whole model for 100 more epochs
  with a lower learning rate of 0.03, and print the same two numbers again.
- Print whether model_A's first-layer weights are still what they were
  before you built model_B.

### Starter
```python
import copy
import torch
import torch.nn as nn
from sklearn.datasets import load_digits

digits = load_digits()
X = torch.FloatTensor(digits.data / 16.0)
y = torch.tensor(digits.target)
torch.manual_seed(42)
shuffled = torch.randperm(len(X))
X, y = X[shuffled], y[shuffled]

# Task A: classify the eight digits other than 3 and 5
is_B = (y == 3) | (y == 5)
class_ids = {digit: i for i, digit in enumerate([0, 1, 2, 4, 6, 7, 8, 9])}
X_A = X[~is_B]
y_A = torch.tensor([class_ids[digit] for digit in y[~is_B].tolist()])

# Task B: tell 3s from 5s (target 1 means "5"), with only 40 training images
X_B, y_B = X[is_B], (y[is_B] == 5).float().reshape(-1, 1)
X_B_train, y_B_train = X_B[:40], y_B[:40]
X_B_test, y_B_test = X_B[40:], y_B[40:]

def train(model, criterion, X, y, n_epochs, lr):
    """Full-batch gradient descent on the parameters that require grad."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=lr)
    model.train()
    for epoch in range(n_epochs):
        loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

def accuracy_B(model):
    model.eval()
    with torch.no_grad():
        y_pred = (model(X_B_test) > 0).float()  # logit > 0 means P(5) > 50%
    return (y_pred == y_B_test).float().mean().item()

def n_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

model_A = nn.Sequential(
    nn.Linear(64, 100), nn.ReLU(),
    nn.Linear(100, 100), nn.ReLU(),
    nn.Linear(100, 8))
train(model_A, nn.CrossEntropyLoss(), X_A, y_A, n_epochs=300, lr=0.3)
weights_A_before = model_A[0].weight.detach().clone()
```

### Hints
1. Slice off model_A's output layer with model_A[:-1] and make a deep copy
   of the result with copy.deepcopy, so model_B gets its own layers instead
   of sharing model_A's.
2. Create the new head: a Linear layer taking the 100 features of the last
   hidden layer and producing 1 logit.
3. Build model_B as an nn.Sequential of the reused layers (unpacked with a
   star) followed by the new head.
4. Freeze the reused layers: loop over model_B[:-1], and for every parameter
   of every layer set requires_grad to False, so gradient descent won't
   change them.
5. Create the criterion: nn.BCEWithLogitsLoss, since the head outputs a
   single logit and the targets are 0.0 or 1.0.
6. Call train() on model_B with task B's training data, 100 epochs, and a
   learning rate of 0.3. Only the head is updated.
7. Print n_trainable(model_B) and accuracy_B(model_B).
8. Unfreeze: loop over all of model_B's parameters and set requires_grad
   back to True.
9. Call train() again for 100 epochs with the lower learning rate, 0.03, so
   fine-tuning adjusts the pretrained weights gently.
10. Print the trainable parameter count and the accuracy again.
11. Compare model_A[0].weight with weights_A_before using torch.equal and
    print the result: it should be True thanks to the deep copy.

### Solution
Deep-copy every layer except model_A's output layer, add a new head, and
freeze the reused layers at first. Without the deep copy, model_B would
share its layers with model_A, so training B would modify A too. Freezing
protects the pretrained weights from the large error gradients that the
randomly initialized head produces early on. Train with a loss suited to the
new task (here nn.BCEWithLogitsLoss, since the head outputs one logit) for a
few epochs, then unfreeze the reused layers, lower the learning rate, and
keep training to fine-tune them. The more similar the tasks, the more layers
you can reuse; lower layers transfer best.

A caveat about this toy setup: the digits dataset is so easy that the same
network trained from scratch on the 40 images reaches about the same
accuracy (roughly 0.99), so the point here is the mechanics. Transfer
learning pays off with deeper networks, especially convolutional ones, whose
lower layers learn general feature detectors.

```python
import copy
import torch
import torch.nn as nn
from sklearn.datasets import load_digits

digits = load_digits()
X = torch.FloatTensor(digits.data / 16.0)
y = torch.tensor(digits.target)
torch.manual_seed(42)
shuffled = torch.randperm(len(X))
X, y = X[shuffled], y[shuffled]

# Task A: classify the eight digits other than 3 and 5
is_B = (y == 3) | (y == 5)
class_ids = {digit: i for i, digit in enumerate([0, 1, 2, 4, 6, 7, 8, 9])}
X_A = X[~is_B]
y_A = torch.tensor([class_ids[digit] for digit in y[~is_B].tolist()])

# Task B: tell 3s from 5s (target 1 means "5"), with only 40 training images
X_B, y_B = X[is_B], (y[is_B] == 5).float().reshape(-1, 1)
X_B_train, y_B_train = X_B[:40], y_B[:40]
X_B_test, y_B_test = X_B[40:], y_B[40:]

def train(model, criterion, X, y, n_epochs, lr):
    """Full-batch gradient descent on the parameters that require grad."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=lr)
    model.train()
    for epoch in range(n_epochs):
        loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

def accuracy_B(model):
    model.eval()
    with torch.no_grad():
        y_pred = (model(X_B_test) > 0).float()  # logit > 0 means P(5) > 50%
    return (y_pred == y_B_test).float().mean().item()

def n_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

model_A = nn.Sequential(
    nn.Linear(64, 100), nn.ReLU(),
    nn.Linear(100, 100), nn.ReLU(),
    nn.Linear(100, 8))
train(model_A, nn.CrossEntropyLoss(), X_A, y_A, n_epochs=300, lr=0.3)
weights_A_before = model_A[0].weight.detach().clone()

reused_layers = copy.deepcopy(model_A[:-1])  # all layers but the old head
new_head = nn.Linear(100, 1)  # 100 features in, 1 logit out
model_B = nn.Sequential(*reused_layers, new_head)
for layer in model_B[:-1]:
    for param in layer.parameters():
        param.requires_grad = False  # gradient descent won't change them

criterion = nn.BCEWithLogitsLoss()
train(model_B, criterion, X_B_train, y_B_train, n_epochs=100, lr=0.3)
print(f"Head only:  {n_trainable(model_B):6d} trainable parameters, "
      f"accuracy {accuracy_B(model_B):.4f}")

for param in model_B.parameters():
    param.requires_grad = True
train(model_B, criterion, X_B_train, y_B_train, n_epochs=100, lr=0.03)
print(f"Fine-tuned: {n_trainable(model_B):6d} trainable parameters, "
      f"accuracy {accuracy_B(model_B):.4f}")

print("model_A unchanged:", torch.equal(model_A[0].weight, weights_A_before))
```

Expected output: 101 trainable parameters and an accuracy of 0.9169 with only
the head trained; 16701 trainable parameters and an accuracy of 0.9815 after
fine-tuning; model_A unchanged: True.

## 4. Momentum and Nesterov accelerated gradient from scratch
Source: ours
Solution: ours

Minimize the elongated bowl J(θ) = ½(θ₁² + 20θ₂²) starting from θ = (10, 1),
using NumPy and the starter's gradient function. Implement three optimizers,
each running 100 steps with η = 0.01 (and β = 0.9 where it applies), and
print the final cost J(θ) for each:

- plain gradient descent;
- momentum optimization, with the book's update: m ← βm − η∇J(θ), then
  θ ← θ + m;
- Nesterov accelerated gradient, which measures the gradient at θ + βm
  instead of at θ.

Finally, check your momentum implementation against PyTorch: run
torch.optim.SGD with momentum=0.9 on the same problem and print whether it
ends at the same θ.

### Starter
```python
import numpy as np
import torch

def J(theta):
    return 0.5 * (theta[0] ** 2 + 20 * theta[1] ** 2)

def gradient(theta):
    return np.array([theta[0], 20 * theta[1]])

theta_start = np.array([10.0, 1.0])
eta, beta, n_steps = 0.01, 0.9, 100
```

### Hints
1. Gradient descent: copy theta_start, then repeat n_steps times: θ becomes
   θ minus η times the gradient at θ. Print J(θ).
2. Momentum: copy theta_start again and create a momentum vector m of two
   zeros.
3. At each step, first update m: multiply it by β (the friction) and
   subtract η times the gradient at θ. The gradient acts as an acceleration,
   not as a speed.
4. Then add m to θ. Print J(θ) after the loop.
5. Nesterov: the loop is identical except for where the gradient is
   measured: at the look-ahead point θ + βm rather than at θ.
6. Print J(θ) for Nesterov.
7. For the PyTorch check, create a float64 tensor from theta_start with
   requires_grad=True, and an SGD optimizer over [that tensor] with lr=η and
   momentum=β.
8. Repeat n_steps times: compute the cost with the same formula using
   tensor operations, call backward(), step the optimizer, and zero the
   gradients.
9. Compare the detached tensor, converted to NumPy, with your momentum
   result using np.allclose, and print the outcome.

### Solution
Plain gradient descent takes steps proportional to the gradient, so it
crawls along the shallow θ₁ direction. Momentum accumulates past gradients:
with a constant gradient the steps grow up to 1 / (1 − β) times larger (10
times for β = 0.9), so it rolls down the long valley much faster. Nesterov
measures the gradient slightly ahead, at θ + βm; since the momentum
generally points toward the optimum, that gradient is a bit more accurate
and it damps the oscillations, so NAG ends up closer still.

PyTorch writes momentum differently (it accumulates b ← βb + ∇J and then
applies θ ← θ − ηb), but with a constant learning rate that is exactly the
book's update with m = −ηb, so the two trajectories coincide. Its
nesterov=True variant is a reformulation that tracks the look-ahead point,
so its iterates are not directly comparable to the ones computed here.

```python
import numpy as np
import torch

def J(theta):
    return 0.5 * (theta[0] ** 2 + 20 * theta[1] ** 2)

def gradient(theta):
    return np.array([theta[0], 20 * theta[1]])

theta_start = np.array([10.0, 1.0])
eta, beta, n_steps = 0.01, 0.9, 100

# Plain gradient descent
theta = theta_start.copy()
for step in range(n_steps):
    theta = theta - eta * gradient(theta)
print(f"Gradient descent: J = {J(theta):.6f}")

# Momentum optimization
theta = theta_start.copy()
m = np.zeros(2)
for step in range(n_steps):
    m = beta * m - eta * gradient(theta)
    theta = theta + m
theta_momentum = theta
print(f"Momentum:         J = {J(theta):.6f}")

# Nesterov accelerated gradient
theta = theta_start.copy()
m = np.zeros(2)
for step in range(n_steps):
    m = beta * m - eta * gradient(theta + beta * m)
    theta = theta + m
print(f"Nesterov:         J = {J(theta):.6f}")

# Check the momentum version against PyTorch
theta_torch = torch.tensor(theta_start, requires_grad=True)
optimizer = torch.optim.SGD([theta_torch], lr=eta, momentum=beta)
for step in range(n_steps):
    cost = 0.5 * (theta_torch[0] ** 2 + 20 * theta_torch[1] ** 2)
    cost.backward()
    optimizer.step()
    optimizer.zero_grad()
print("Momentum matches torch.optim.SGD:",
      np.allclose(theta_torch.detach().numpy(), theta_momentum))
```

Expected output: J = 6.698984 for gradient descent, 0.000428 for momentum,
and 0.000009 for Nesterov; the momentum result matches torch.optim.SGD: True.

## 5. Adam from scratch
Source: ours
Solution: ours

Implement the Adam update rule by hand, in raw PyTorch, and check it against
torch.optim.Adam. The starter defines a small linear regression problem and
its loss. Starting from w = 0 and b = 0, run 200 steps of Adam written out
yourself (use autograd for the gradients, but no optimizer), with η = 0.05,
β₁ = 0.9, β₂ = 0.999, and ε = 10⁻⁸. Then solve the same problem with
torch.optim.Adam and the same hyperparameters. Print both solutions, the
final loss, and whether the two agree.

### Starter
```python
import torch

torch.manual_seed(42)
X = torch.randn(200, 3)
y = X @ torch.tensor([[2.0], [-1.0], [0.5]]) + 3.0 + 0.1 * torch.randn(200, 1)

def loss_fn(w, b):
    return ((X @ w + b - y) ** 2).mean()

n_steps = 200
eta, beta1, beta2, eps = 0.05, 0.9, 0.999, 1e-8
```

### Hints
1. Create w as a 3 × 1 tensor of zeros and b as a 1-element tensor of zeros,
   both with requires_grad=True, and put them in a list of parameters.
2. For each parameter, create a first-moment tensor m and a second-moment
   tensor s, both zeros with the parameter's shape (torch.zeros_like). Keep
   them in two lists.
3. Loop over t from 1 to n_steps inclusive: the bias correction needs the
   step number, starting at 1.
4. Compute the loss and call backward() to get the gradients.
5. Open a torch.no_grad() block and loop over the parameters with their
   index, calling each one's gradient g.
6. Update the first moment, a decaying average of past gradients (as in
   momentum): m ← β₁m − (1 − β₁)g.
7. Update the second moment, a decaying average of past squared gradients
   (as in RMSProp): s ← β₂s + (1 − β₂)g².
8. Correct the bias toward zero that comes from starting m and s at 0:
   m̂ = m / (1 − β₁ᵗ) and ŝ = s / (1 − β₂ᵗ).
9. Update the parameter in place: θ ← θ + η m̂ / (√ŝ + ε). The division is
   elementwise, which gives each parameter its own effective learning rate.
10. Zero the parameter's gradient before the next step.
11. For the reference, create fresh zero-initialized w2 and b2, an optimizer
    torch.optim.Adam over them with lr=eta, betas=(beta1, beta2), and
    eps=eps, and run the standard loop for n_steps: loss, backward(), step,
    zero_grad.
12. Print both solutions and the final loss, and compare the two with
    torch.allclose (allow atol=1e-4).

### Solution
Adam (adaptive moment estimation) combines momentum and RMSProp: it tracks a
decaying average of past gradients (the first moment) and of past squared
gradients (the uncentered second moment). Dividing by √ŝ gives each
parameter its own effective learning rate, smaller where gradients are
large. Since m and s start at 0, they are biased toward 0 early on; the
bias-correction steps scale them up to compensate, an effect that fades as t
grows.

The code follows the book's sign convention, in which m accumulates the
negative gradient and is then added to θ. PyTorch accumulates the positive
gradient and subtracts, which is the same thing. The true parameters are
w = (2, −1, 0.5) and b = 3, so both runs should land close to them.

```python
import torch

torch.manual_seed(42)
X = torch.randn(200, 3)
y = X @ torch.tensor([[2.0], [-1.0], [0.5]]) + 3.0 + 0.1 * torch.randn(200, 1)

def loss_fn(w, b):
    return ((X @ w + b - y) ** 2).mean()

n_steps = 200
eta, beta1, beta2, eps = 0.05, 0.9, 0.999, 1e-8

# Adam by hand
w = torch.zeros(3, 1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
params = [w, b]
m = [torch.zeros_like(p) for p in params]
s = [torch.zeros_like(p) for p in params]
for t in range(1, n_steps + 1):
    loss = loss_fn(w, b)
    loss.backward()
    with torch.no_grad():
        for i, p in enumerate(params):
            g = p.grad
            m[i] = beta1 * m[i] - (1 - beta1) * g
            s[i] = beta2 * s[i] + (1 - beta2) * g * g
            m_hat = m[i] / (1 - beta1 ** t)
            s_hat = s[i] / (1 - beta2 ** t)
            p += eta * m_hat / (torch.sqrt(s_hat) + eps)
            p.grad.zero_()

# The same thing with torch.optim.Adam
w2 = torch.zeros(3, 1, requires_grad=True)
b2 = torch.zeros(1, requires_grad=True)
optimizer = torch.optim.Adam([w2, b2], lr=eta, betas=(beta1, beta2), eps=eps)
for t in range(n_steps):
    loss2 = loss_fn(w2, b2)
    loss2.backward()
    optimizer.step()
    optimizer.zero_grad()

print("Adam by hand:     w =", w.detach().flatten(), "b =", b.detach())
print("torch.optim.Adam: w =", w2.detach().flatten(), "b =", b2.detach())
print(f"Final loss: {loss_fn(w, b).item():.4f}")
print("Match:", torch.allclose(w, w2, atol=1e-4)
      and torch.allclose(b, b2, atol=1e-4))
```

Expected output: both give w = (2.0075, −0.9966, 0.5045) and b = 2.9980;
final loss 0.0094; Match: True.

## 6. Exponential and cosine learning rate schedules by hand
Source: ours
Solution: ours

Compute two learning rate schedules from their formulas, then reproduce them
with PyTorch's schedulers. Use an initial learning rate of 0.05 over 10
epochs.

- Exponential scheduling: the rate is multiplied by γ = 0.9 at every epoch.
- Cosine annealing: η_t = η_min + ½(η_max − η_min)(1 + cos(πt / T_max)),
  with η_max = 0.05, η_min = 0.001, and T_max = 10.

For each schedule, build the list of learning rates for epochs 0 to 10 by
hand. Then write a function that creates an SGD optimizer on a dummy
parameter, attaches a scheduler, steps it once per epoch as a training loop
would, and records the learning rate at each epoch. Print both hand-computed
lists (rounded to 4 decimals) and whether each matches its PyTorch scheduler
(ExponentialLR and CosineAnnealingLR).

### Starter
```python
import math
import torch

n_epochs = 10
eta0 = 0.05      # initial (and maximum) learning rate
gamma = 0.9      # exponential decay factor per epoch
eta_min = 0.001  # final learning rate for cosine annealing
```

### Hints
1. Exponential by hand: a list comprehension over t from 0 to n_epochs
   inclusive, giving eta0 times gamma to the power t.
2. Cosine by hand: another comprehension over the same range, applying the
   formula with math.cos and math.pi, with eta0 as η_max and n_epochs as
   T_max.
3. Define a function record(make_scheduler), where make_scheduler is a
   function that takes an optimizer and returns a scheduler.
4. Inside it, create a dummy parameter (an nn.Parameter of one zero) and an
   SGD optimizer over [that parameter] with lr=eta0. Call make_scheduler on
   the optimizer.
5. Start a list with the initial learning rate, read from the scheduler with
   get_last_lr(), which returns one rate per parameter group: take element
   0.
6. Loop over the epochs: call optimizer.step() (standing in for an epoch of
   training, since the scheduler must be stepped after the optimizer), then
   scheduler.step(), then append the new learning rate.
7. Return the list.
8. Call record() with a lambda that builds
   torch.optim.lr_scheduler.ExponentialLR with gamma=gamma, and again with a
   lambda that builds CosineAnnealingLR with T_max=n_epochs and
   eta_min=eta_min.
9. Print the two hand-computed lists, rounding each rate to 4 decimals.
10. Compare each hand-computed list with the recorded one, pairwise with
    math.isclose, and print whether all pairs match.

### Solution
A scheduler wraps the optimizer and rewrites the learning rate of its
parameter groups each time you call step(), once per epoch, after that
epoch's optimizer steps. ExponentialLR multiplies the rate by gamma at each
step: with gamma = 0.9, it is down to about 35% of its initial value after
10 epochs. Cosine annealing falls from η_max at epoch 0 to η_min at epoch
T_max, staying fairly high for most of training and then dropping quickly;
it generally beats exponential decay, but you must pick T_max and η_min up
front.

```python
import math
import torch

n_epochs = 10
eta0 = 0.05      # initial (and maximum) learning rate
gamma = 0.9      # exponential decay factor per epoch
eta_min = 0.001  # final learning rate for cosine annealing

exp_by_hand = [eta0 * gamma ** t for t in range(n_epochs + 1)]
cos_by_hand = [eta_min + 0.5 * (eta0 - eta_min)
               * (1 + math.cos(math.pi * t / n_epochs))
               for t in range(n_epochs + 1)]

def record(make_scheduler):
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=eta0)
    scheduler = make_scheduler(optimizer)
    lrs = [scheduler.get_last_lr()[0]]
    for epoch in range(n_epochs):
        optimizer.step()  # stands for one epoch of training
        scheduler.step()
        lrs.append(scheduler.get_last_lr()[0])
    return lrs

exp_torch = record(lambda opt: torch.optim.lr_scheduler.ExponentialLR(
    opt, gamma=gamma))
cos_torch = record(lambda opt: torch.optim.lr_scheduler.CosineAnnealingLR(
    opt, T_max=n_epochs, eta_min=eta_min))

print("Exponential:", [round(lr, 4) for lr in exp_by_hand])
print("Cosine:     ", [round(lr, 4) for lr in cos_by_hand])
print("Exponential matches ExponentialLR:",
      all(math.isclose(a, b, rel_tol=1e-6)
          for a, b in zip(exp_by_hand, exp_torch)))
print("Cosine matches CosineAnnealingLR:",
      all(math.isclose(a, b, rel_tol=1e-6)
          for a, b in zip(cos_by_hand, cos_torch)))
```

Expected output: exponential 0.05, 0.045, 0.0405, 0.0365, 0.0328, 0.0295,
0.0266, 0.0239, 0.0215, 0.0194, 0.0174; cosine 0.05, 0.0488, 0.0453, 0.0399,
0.0331, 0.0255, 0.0179, 0.0111, 0.0057, 0.0022, 0.001; both comparisons print
True.

## 7. Dropout from scratch
Source: ours
Solution: ours

Implement dropout as a custom module, MyDropout(p). In training mode, each
input is dropped (set to 0) independently with probability p, and the inputs
that are kept are divided by the keep probability 1 − p; in evaluation mode
the input passes through unchanged. Test it with p = 0.2 on a 1000 × 100
tensor of ones (seed 42): in training mode print the fraction of outputs
that are zero, the value of the kept outputs, and the mean output; in
evaluation mode print whether the output equals the input. Then print the
same three training-mode statistics for nn.Dropout(p=0.2) to compare.

### Starter
```python
import torch
import torch.nn as nn
```

### Hints
1. Define MyDropout as an nn.Module subclass whose constructor calls
   super().__init__() and stores p. The layer has no parameters.
2. In forward(X), first handle evaluation mode: if self.training is False,
   return X as is.
3. Otherwise draw one uniform random number per input with
   torch.rand_like(X), and build the keep mask: 1.0 where the number is at
   least p, 0.0 elsewhere. Each input is then kept with probability 1 − p.
4. Return X times the mask, divided by 1 − p, so the expected value of each
   output equals its input.
5. Seed PyTorch with 42, create X with torch.ones(1000, 100) and the layer
   with p=0.2.
6. Call train() on the layer and apply it to X.
7. Print the fraction of zeros (the mean of the boolean output == 0,
   converted to float), the maximum output (the value of the kept inputs),
   and the mean output.
8. Call eval() on the layer, apply it to X again, and print whether the
   result equals X, using torch.equal.
9. Create nn.Dropout(p=0.2), which is in training mode by default, apply it
   to X, and print the same three statistics.

### Solution
At every training step, each input of the layer is dropped with probability
p, so neurons can't co-adapt with their neighbors or lean on a few inputs.
Nothing is dropped after training, so each neuron would suddenly receive
about 1 / (1 − p) times more input than during training. To compensate, the
kept inputs are divided by the keep probability during training (this is
sometimes called inverted dropout): with p = 0.2, the surviving ones become
1.25 and the mean stays close to 1. nn.Dropout does exactly this in training
mode and passes inputs through unchanged in evaluation mode, which is why
model.train() and model.eval() matter. The two layers drop different
elements, since they consume random numbers differently, but their
statistics agree.

```python
import torch
import torch.nn as nn

class MyDropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, X):
        if not self.training:
            return X
        keep_mask = (torch.rand_like(X) >= self.p).float()
        return X * keep_mask / (1 - self.p)

torch.manual_seed(42)
X = torch.ones(1000, 100)
dropout = MyDropout(p=0.2)

dropout.train()
Z = dropout(X)
print(f"Fraction dropped: {(Z == 0).float().mean().item():.4f}")
print(f"Value of the kept inputs: {Z.max().item():.4f}")
print(f"Mean output: {Z.mean().item():.4f}")

dropout.eval()
print("Unchanged in eval mode:", torch.equal(dropout(X), X))

reference = nn.Dropout(p=0.2)
Z_ref = reference(X)
print(f"nn.Dropout: fraction dropped {(Z_ref == 0).float().mean().item():.4f}, "
      f"kept value {Z_ref.max().item():.4f}, mean {Z_ref.mean().item():.4f}")
```

Expected output: fraction dropped 0.1990, kept inputs worth 1.2500, mean
output 1.0013; unchanged in eval mode: True; nn.Dropout drops a fraction of
0.2013, with kept value 1.2500 and mean 0.9984.

## 8. CIFAR10 deep network: He initialization, Swish, NAdam, and early stopping
Source: book exercise 8 (part 1 of 5)
Solution: author

Needs: pip install torchvision

Practice training a deep neural network on the CIFAR10 image dataset. This
first part covers steps a to c of the book's exercise:

- a. Load CIFAR10 just like you loaded the FashionMNIST dataset in Chapter
  10, but using torchvision.datasets.CIFAR10 instead of FashionMNIST. The
  dataset is composed of 60,000 32 × 32–pixel color images (50,000 for
  training, 10,000 for testing) with 10 classes.
- b. Build a DNN with 20 hidden layers of 100 neurons each (that's too many,
  but it's the point of this exercise). Use He initialization and the Swish
  activation function (using nn.SiLU). Since this is a classification task,
  you will need an output layer with one neuron per class.
- c. Using NAdam optimization and early stopping, train the network on the
  CIFAR10 dataset. Remember to search for the right learning rate each time
  you change the model's architecture or hyperparameters.

Scaled-down target: hold out 5,000 training images for validation (seed 42),
use batches of 128, and train for at most 15 epochs with a patience of 5
(the author allows 100 epochs with a patience of 10). To keep epochs down to
a few seconds, convert each image set to one float tensor up front instead
of transforming images one by one at every access. Write an evaluate()
function returning the accuracy, and a train_with_early_stopping() function
that prints the training loss and validation accuracy of each epoch, keeps
a copy of the best model seen so far, stops once the validation accuracy has
not improved for patience epochs in a row, and restores the best model at
the end. Print the best validation accuracy and the test accuracy: expect
roughly 40–45%. The first run downloads about 170 MB.

### Starter
```python
import copy
import time
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"
```

### Hints
1. Write a helper to_tensor_dataset(dataset). A TorchVision CIFAR10 object
   keeps all its images in its data attribute, a uint8 NumPy array of shape
   [N, 32, 32, 3], and its labels in the targets list.
2. In the helper, turn data into a tensor, move the channel dimension first
   with permute(0, 3, 1, 2), convert to float and divide by 255. This is
   what the ToImage and ToDtype(torch.float32, scale=True) transforms would
   produce, done once for the whole set. Return a TensorDataset of these
   inputs and the targets as a tensor.
3. Load torchvision.datasets.CIFAR10 with root="datasets", train=True, and
   download=True, and pass it through the helper; do the same with
   train=False for the test set.
4. Seed PyTorch with 42 and split the training set into 45,000 and 5,000
   images with torch.utils.data.random_split.
5. Create the three DataLoaders with batch_size=128, shuffling the training
   one.
6. Write use_he_init(module): if the module is an nn.Linear, apply
   nn.init.kaiming_uniform_ to its weight and nn.init.zeros_ to its bias.
7. Write build_deep_model(n_hidden, n_neurons, n_inputs, n_outputs). Start
   the list of layers with nn.Flatten() (the images are [3, 32, 32]), a
   Linear from n_inputs to n_neurons, and nn.SiLU().
8. Add n_hidden − 1 more pairs of Linear(n_neurons, n_neurons) and
   nn.SiLU(), then the output layer, Linear(n_neurons, n_outputs), with no
   activation since the loss expects logits.
9. Wrap the list in nn.Sequential, call model.apply(use_he_init), and
   return the model.
10. Write evaluate(model, data_loader): in eval mode and under
    torch.no_grad(), loop over the batches, move them to the device, take
    the argmax of the logits along dimension 1, and count the correct
    predictions; return correct / total.
11. Start train_with_early_stopping(model, optimizer, loss_fn, train_loader,
    valid_loader, n_epochs, patience=10, scheduler=None) by creating a
    history dictionary with two empty lists (training losses and validation
    metrics), a best metric of 0.0, a best state of None, and a patience
    counter of 0.
12. For each epoch: reset the running loss, call model.train(), and note the
    time.
13. Run the usual loop over the training batches: move to the device,
    forward pass, loss, add loss.item() to the running loss, backward(),
    optimizer step, zero the gradients. If a scheduler was given, step it
    after each batch (that is for the last part of this exercise).
14. After the batches, compute the validation accuracy with evaluate().
15. If it beats the best so far: store a deep copy of model.state_dict() as
    the best state (a deep copy, because the state dict's tensors keep
    changing as training goes on), update the best metric, and reset the
    patience counter to 0.
16. Otherwise add 1 to the patience counter.
17. Append the epoch's mean training loss and its validation accuracy to the
    history, and print them, marking the best epochs and showing how long
    the epoch took.
18. If the patience counter has reached patience, print a message and break
    out of the loop.
19. After the loop, restore the best weights with
    model.load_state_dict(best_state), and return the history.
20. Seed PyTorch with 42 and build the model with n_hidden=20,
    n_neurons=100, n_inputs=3 * 32 * 32, and n_outputs=10; move it to the
    device.
21. Create a torch.optim.NAdam optimizer with lr=2e-3 and an
    nn.CrossEntropyLoss criterion.
22. Train for up to 15 epochs with patience=5, then print the maximum of
    the history's validation accuracies and the result of evaluate() on the
    test loader.

### Solution
Since we want to use early stopping, we need a validation set, so 5,000
images of the original training set are held out. He initialization is
applied to every Linear layer with model.apply(), as in the chapter. The
training function implements early stopping: after each epoch it measures
the validation accuracy, saves the model's weights whenever that improves,
gives up after patience epochs without improvement, and finally rolls the
model back to the best weights. The author uses a NAdam optimizer with a
learning rate of 2e-3, picked after trying a few values.

Differences from the author's notebook, all to make this a quick standalone
script: the author loads the dataset with a transform and lets the
DataLoader convert every image at every access (about 13 seconds per epoch),
whereas here each set is converted to one tensor up front; the accuracy is
counted by hand rather than with a TorchMetrics metric; the best weights
are kept in memory with copy.deepcopy() rather than saved to a checkpoint
file with torch.save(); and training is capped at 15 epochs. In his full
run, early stopping ends training after about 25 epochs with a best
validation accuracy of about 38%; he reports that this model gets less than
43% on the validation set.

```python
import copy
import time
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# Step a: load CIFAR10, converting the images to float tensors once
def to_tensor_dataset(dataset):
    X = torch.tensor(dataset.data).permute(0, 3, 1, 2).float() / 255
    y = torch.tensor(dataset.targets)
    return TensorDataset(X, y)

train_and_valid_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=True, download=True))
test_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=False, download=True))

torch.manual_seed(42)
train_set, valid_set = torch.utils.data.random_split(
    train_and_valid_set, [45_000, 5_000])

batch_size = 128
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=batch_size)
test_loader = DataLoader(test_set, batch_size=batch_size)

# Step b: a deep MLP with He initialization and the Swish activation
def use_he_init(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_uniform_(module.weight)
        nn.init.zeros_(module.bias)

def build_deep_model(n_hidden, n_neurons, n_inputs, n_outputs):
    layers = [nn.Flatten(), nn.Linear(n_inputs, n_neurons), nn.SiLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(n_neurons, n_neurons), nn.SiLU()]

    layers += [nn.Linear(n_neurons, n_outputs)]
    model = torch.nn.Sequential(*layers)
    model.apply(use_he_init)
    return model

# Step c: evaluation, and training with early stopping
def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += len(y_batch)
    return n_correct / n_total

def train_with_early_stopping(model, optimizer, loss_fn, train_loader,
                              valid_loader, n_epochs, patience=10,
                              scheduler=None):
    history = {"train_losses": [], "valid_metrics": []}
    best_metric = 0.0
    best_state = None
    patience_counter = 0
    for epoch in range(n_epochs):
        total_loss = 0.0
        model.train()
        t0 = time.time()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()  # per-batch schedulers, such as OneCycleLR

        valid_metric = evaluate(model, valid_loader)
        if valid_metric > best_metric:
            best_state = copy.deepcopy(model.state_dict())
            best_metric = valid_metric
            best = " (best)"
            patience_counter = 0
        else:
            patience_counter += 1
            best = ""

        t1 = time.time()
        history["train_losses"].append(total_loss / len(train_loader))
        history["valid_metrics"].append(valid_metric)
        print(f"Epoch {epoch + 1}/{n_epochs}, "
              f"train loss: {history['train_losses'][-1]:.4f}, "
              f"valid accuracy: {valid_metric:.4f}{best}"
              f" in {t1 - t0:.1f}s")
        if patience_counter >= patience:
            print("Early stopping!")
            break

    model.load_state_dict(best_state)
    return history

torch.manual_seed(42)
model = build_deep_model(
    n_hidden=20, n_neurons=100, n_inputs=3 * 32 * 32, n_outputs=10
).to(device)

optimizer = torch.optim.NAdam(model.parameters(), lr=2e-3)
criterion = nn.CrossEntropyLoss()
n_epochs = 15  # the author uses 100
history = train_with_early_stopping(model, optimizer, criterion,
                                    train_loader, valid_loader, n_epochs,
                                    patience=5)
print(f"Best validation accuracy: {max(history['valid_metrics']):.4f}")
print(f"Test accuracy: {evaluate(model, test_loader):.4f}")
```

Expected output: the validation accuracy climbs unevenly from about 0.21
after the first epoch to a best of about 0.44 (at epoch 13 in our run), for a
test accuracy of about 0.45. A few seconds per epoch on a GPU. Results vary a
little from run to run on a GPU.

## 9. CIFAR10 deep network: adding batch-norm
Source: book exercise 8 (part 2 of 5)
Solution: author

Needs: pip install torchvision

This part covers step d of the book's exercise, and assumes part 1: the
starter contains its data loading, model builder, and training function.

- d. Now try adding batch-norm and compare the learning curves: is it
  converging faster than before? Does it produce a better model? How does it
  affect training speed?

Write a second model builder that adds a batch-norm layer between each
hidden Linear layer and its activation. Train both the plain model and the
batch-norm model with the same settings (seed 42, NAdam with a learning rate
of 2e-3, at most 10 epochs, patience 5). For each, print the validation
accuracy after 3 epochs, the best validation accuracy, the test accuracy,
and the average time per epoch, and plot both validation curves on one
figure.

### Starter
```python
import copy
import time
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# Step a: load CIFAR10, converting the images to float tensors once
def to_tensor_dataset(dataset):
    X = torch.tensor(dataset.data).permute(0, 3, 1, 2).float() / 255
    y = torch.tensor(dataset.targets)
    return TensorDataset(X, y)

train_and_valid_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=True, download=True))
test_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=False, download=True))

torch.manual_seed(42)
train_set, valid_set = torch.utils.data.random_split(
    train_and_valid_set, [45_000, 5_000])

batch_size = 128
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=batch_size)
test_loader = DataLoader(test_set, batch_size=batch_size)

# Step b: a deep MLP with He initialization and the Swish activation
def use_he_init(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_uniform_(module.weight)
        nn.init.zeros_(module.bias)

def build_deep_model(n_hidden, n_neurons, n_inputs, n_outputs):
    layers = [nn.Flatten(), nn.Linear(n_inputs, n_neurons), nn.SiLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(n_neurons, n_neurons), nn.SiLU()]

    layers += [nn.Linear(n_neurons, n_outputs)]
    model = torch.nn.Sequential(*layers)
    model.apply(use_he_init)
    return model

# Step c: evaluation, and training with early stopping
def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += len(y_batch)
    return n_correct / n_total

def train_with_early_stopping(model, optimizer, loss_fn, train_loader,
                              valid_loader, n_epochs, patience=10,
                              scheduler=None):
    history = {"train_losses": [], "valid_metrics": []}
    best_metric = 0.0
    best_state = None
    patience_counter = 0
    for epoch in range(n_epochs):
        total_loss = 0.0
        model.train()
        t0 = time.time()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()  # per-batch schedulers, such as OneCycleLR

        valid_metric = evaluate(model, valid_loader)
        if valid_metric > best_metric:
            best_state = copy.deepcopy(model.state_dict())
            best_metric = valid_metric
            best = " (best)"
            patience_counter = 0
        else:
            patience_counter += 1
            best = ""

        t1 = time.time()
        history["train_losses"].append(total_loss / len(train_loader))
        history["valid_metrics"].append(valid_metric)
        print(f"Epoch {epoch + 1}/{n_epochs}, "
              f"train loss: {history['train_losses'][-1]:.4f}, "
              f"valid accuracy: {valid_metric:.4f}{best}"
              f" in {t1 - t0:.1f}s")
        if patience_counter >= patience:
            print("Early stopping!")
            break

    model.load_state_dict(best_state)
    return history
```

### Hints
1. Write build_deep_model_with_batch_norm with the same arguments as
   build_deep_model. The first block of layers is nn.Flatten(), a Linear
   from n_inputs to n_neurons, nn.BatchNorm1d(n_neurons), and nn.SiLU().
2. Add n_hidden − 1 more blocks of Linear(n_neurons, n_neurons),
   nn.BatchNorm1d(n_neurons), and nn.SiLU(): batch-norm goes after each
   Linear layer and before the activation.
3. Finish with the output Linear layer, wrap everything in nn.Sequential,
   apply use_he_init (it only touches the Linear layers), and return the
   model.
4. Create the criterion, and loop over the two (name, builder) pairs so
   both models are trained by exactly the same code.
5. In the loop, seed PyTorch with 42, build the model with 20 hidden layers
   of 100 neurons, and move it to the device.
6. Create a fresh NAdam optimizer with lr=2e-3 for that model.
7. Note the time, call train_with_early_stopping for up to 10 epochs with
   patience=5, and divide the elapsed time by the number of epochs actually
   run (the length of the history's list of validation metrics).
8. Store the history, the seconds per epoch, and the test accuracy from
   evaluate() in a dictionary under the model's name.
9. After both runs, loop over the dictionary and print, for each model, the
   third validation accuracy, the best one, the test accuracy, and the
   seconds per epoch.
10. In the same loop, plot each model's validation accuracies against the
    epoch numbers with plt.plot, giving the model's name as the label.
11. Label the axes and add a legend and a grid.

### Solution
Batch-norm is inserted after every hidden Linear layer and before its
activation. The model then converges much faster per epoch: its training
loss drops far more quickly and its validation accuracy is ahead from the
first epochs. Each epoch is slower, because of the extra layers. In the
author's full run, the batch-norm model reaches its best validation accuracy
(about 40%) after only 6 epochs, compared to 38% after 15 epochs without
batch-norm, but it then overfits quickly: its training accuracy keeps
climbing while the validation accuracy stalls, so early stopping ends
training soon after.

The author keeps the bias terms of the Linear layers; since each one is
followed by batch-norm, they could be dropped with bias=False.

```python
import copy
import time
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# Step a: load CIFAR10, converting the images to float tensors once
def to_tensor_dataset(dataset):
    X = torch.tensor(dataset.data).permute(0, 3, 1, 2).float() / 255
    y = torch.tensor(dataset.targets)
    return TensorDataset(X, y)

train_and_valid_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=True, download=True))
test_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=False, download=True))

torch.manual_seed(42)
train_set, valid_set = torch.utils.data.random_split(
    train_and_valid_set, [45_000, 5_000])

batch_size = 128
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=batch_size)
test_loader = DataLoader(test_set, batch_size=batch_size)

# Step b: a deep MLP with He initialization and the Swish activation
def use_he_init(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_uniform_(module.weight)
        nn.init.zeros_(module.bias)

def build_deep_model(n_hidden, n_neurons, n_inputs, n_outputs):
    layers = [nn.Flatten(), nn.Linear(n_inputs, n_neurons), nn.SiLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(n_neurons, n_neurons), nn.SiLU()]

    layers += [nn.Linear(n_neurons, n_outputs)]
    model = torch.nn.Sequential(*layers)
    model.apply(use_he_init)
    return model

# Step c: evaluation, and training with early stopping
def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += len(y_batch)
    return n_correct / n_total

def train_with_early_stopping(model, optimizer, loss_fn, train_loader,
                              valid_loader, n_epochs, patience=10,
                              scheduler=None):
    history = {"train_losses": [], "valid_metrics": []}
    best_metric = 0.0
    best_state = None
    patience_counter = 0
    for epoch in range(n_epochs):
        total_loss = 0.0
        model.train()
        t0 = time.time()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()  # per-batch schedulers, such as OneCycleLR

        valid_metric = evaluate(model, valid_loader)
        if valid_metric > best_metric:
            best_state = copy.deepcopy(model.state_dict())
            best_metric = valid_metric
            best = " (best)"
            patience_counter = 0
        else:
            patience_counter += 1
            best = ""

        t1 = time.time()
        history["train_losses"].append(total_loss / len(train_loader))
        history["valid_metrics"].append(valid_metric)
        print(f"Epoch {epoch + 1}/{n_epochs}, "
              f"train loss: {history['train_losses'][-1]:.4f}, "
              f"valid accuracy: {valid_metric:.4f}{best}"
              f" in {t1 - t0:.1f}s")
        if patience_counter >= patience:
            print("Early stopping!")
            break

    model.load_state_dict(best_state)
    return history

# Step d: the same network with batch-norm before each activation
def build_deep_model_with_batch_norm(n_hidden, n_neurons, n_inputs, n_outputs):
    layers = [nn.Flatten(), nn.Linear(n_inputs, n_neurons),
              nn.BatchNorm1d(n_neurons), nn.SiLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(n_neurons, n_neurons),
                   nn.BatchNorm1d(n_neurons), nn.SiLU()]

    layers += [nn.Linear(n_neurons, n_outputs)]
    model = torch.nn.Sequential(*layers)
    model.apply(use_he_init)
    return model

n_epochs = 10  # the author uses 100
criterion = nn.CrossEntropyLoss()
results = {}
for name, build in [("plain", build_deep_model),
                    ("batch-norm", build_deep_model_with_batch_norm)]:
    print(f"Training the {name} model")
    torch.manual_seed(42)
    model = build(
        n_hidden=20, n_neurons=100, n_inputs=3 * 32 * 32, n_outputs=10
    ).to(device)
    optimizer = torch.optim.NAdam(model.parameters(), lr=2e-3)
    t0 = time.time()
    history = train_with_early_stopping(model, optimizer, criterion,
                                        train_loader, valid_loader, n_epochs,
                                        patience=5)
    seconds_per_epoch = (time.time() - t0) / len(history["valid_metrics"])
    results[name] = (history, seconds_per_epoch, evaluate(model, test_loader))

for name, (history, seconds_per_epoch, test_accuracy) in results.items():
    valid = history["valid_metrics"]
    print(f"{name}: valid accuracy after 3 epochs {valid[2]:.4f}, "
          f"best {max(valid):.4f}, test accuracy {test_accuracy:.4f}, "
          f"{seconds_per_epoch:.1f}s per epoch")
    plt.plot(range(1, len(valid) + 1), valid, label=name)
plt.xlabel("Epoch")
plt.ylabel("Validation accuracy")
plt.legend()
plt.grid()
```

Expected output: in our run the plain model had a validation accuracy of 0.32
after 3 epochs, a best of 0.42, and a test accuracy of 0.43; the batch-norm
model had 0.38 after 3 epochs (and already 0.38 after the first one, against
0.21), a best of 0.49, and a test accuracy of 0.49. Its training loss also
falls much faster (1.17 against 1.57 after 10 epochs). Both took 3 to 5
seconds per epoch on a shared GPU, too noisy to show the slowdown that
batch-norm's extra layers cause.

## 10. CIFAR10 deep network: a self-normalizing network with SELU
Source: book exercise 8 (part 3 of 5)
Solution: author

Needs: pip install torchvision

This part covers step e of the book's exercise, and assumes part 1: the
starter contains its data loading and training function.

- e. Try replacing batch-norm with SELU, and make the necessary adjustments
  to ensure the network self-normalizes (i.e., standardize the input
  features, use LeCun normal initialization, make sure the DNN contains only
  a sequence of dense layers, etc.).

Build the 20-layer network with SELU activations and no batch-norm. To
standardize the inputs, write a Standardize module that computes the mean
and standard deviation of each input feature over the training images and
applies them in its forward pass, and make it the model's first layer after
Flatten. Initialize the Linear layers with LeCun normal initialization.
Train for at most 10 epochs (seed 42, plain SGD with a learning rate of
1e-3 as in the author's solution, patience 5) and print the best validation
accuracy and the test accuracy.

### Starter
```python
import copy
import time
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# Step a: load CIFAR10, converting the images to float tensors once
def to_tensor_dataset(dataset):
    X = torch.tensor(dataset.data).permute(0, 3, 1, 2).float() / 255
    y = torch.tensor(dataset.targets)
    return TensorDataset(X, y)

train_and_valid_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=True, download=True))
test_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=False, download=True))

torch.manual_seed(42)
train_set, valid_set = torch.utils.data.random_split(
    train_and_valid_set, [45_000, 5_000])

batch_size = 128
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=batch_size)
test_loader = DataLoader(test_set, batch_size=batch_size)

# Step c: evaluation, and training with early stopping
def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += len(y_batch)
    return n_correct / n_total

def train_with_early_stopping(model, optimizer, loss_fn, train_loader,
                              valid_loader, n_epochs, patience=10,
                              scheduler=None):
    history = {"train_losses": [], "valid_metrics": []}
    best_metric = 0.0
    best_state = None
    patience_counter = 0
    for epoch in range(n_epochs):
        total_loss = 0.0
        model.train()
        t0 = time.time()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()  # per-batch schedulers, such as OneCycleLR

        valid_metric = evaluate(model, valid_loader)
        if valid_metric > best_metric:
            best_state = copy.deepcopy(model.state_dict())
            best_metric = valid_metric
            best = " (best)"
            patience_counter = 0
        else:
            patience_counter += 1
            best = ""

        t1 = time.time()
        history["train_losses"].append(total_loss / len(train_loader))
        history["valid_metrics"].append(valid_metric)
        print(f"Epoch {epoch + 1}/{n_epochs}, "
              f"train loss: {history['train_losses'][-1]:.4f}, "
              f"valid accuracy: {valid_metric:.4f}{best}"
              f" in {t1 - t0:.1f}s")
        if patience_counter >= patience:
            print("Early stopping!")
            break

    model.load_state_dict(best_state)
    return history
```

### Hints
1. Define a Standardize module whose constructor takes a sample of images.
   After super().__init__(), flatten the sample from dimension 1 on (with
   torch.flatten and start_dim=1), so each image becomes a row of 3,072
   features.
2. Compute the mean and the standard deviation of each feature along
   dimension 0, with keepdim=True.
3. Store both with register_buffer rather than as plain attributes: they are
   not trainable, but they must follow the model to the GPU and be saved
   with it.
4. Its forward(x) returns (x − mean) / std.
5. Gather all the training images into one tensor by stacking the image of
   every (image, label) pair of train_set with torch.stack, and create the
   Standardize layer from it. Only training images are used, so nothing
   leaks from the validation or test sets.
6. Write use_lecun_init(module): for nn.Linear modules, call
   nn.init.kaiming_normal_ on the weight with mode="fan_in" and
   nonlinearity="linear", and zero the bias. With a gain of 1, Kaiming
   normal has variance 1 / fan_in, which is LeCun normal initialization.
7. Write build_deep_model_with_selu: the layers are nn.Flatten(), the
   standardize layer (after Flatten, since it works on flat features), then
   Linear and nn.SELU() pairs as before, and the output Linear layer. No
   batch-norm: self-normalization needs a plain stack of dense layers.
8. Wrap the layers in nn.Sequential, apply use_lecun_init, and return the
   model.
9. Seed PyTorch with 42, build the model with 20 hidden layers of 100
   neurons, and move it to the device (this also moves the buffers).
10. Create an SGD optimizer with lr=1e-3 and a cross-entropy criterion.
11. Train for up to 10 epochs with patience=5, and print the best validation
    accuracy and the test accuracy.

### Solution
For a network to self-normalize with SELU, the input features must be
standardized, the weights must use LeCun normal initialization, and the
network must be a plain sequence of dense layers. The author standardizes
inside the model, with a small Standardize layer whose mean and standard
deviation are registered as buffers (standardizing the dataset directly and
creating new data loaders would work just as well). PyTorch has no LeCun
initializer as such, but kaiming_normal_ with mode="fan_in" and
nonlinearity="linear" has a gain of 1 and therefore a variance of
1 / fan_in, which is the same thing.

In the author's full run, this model reaches about 45.6% validation
accuracy after 29 epochs: better than both earlier models, with epochs as
fast as the plain model's since there are no batch-norm layers.

```python
import copy
import time
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# Step a: load CIFAR10, converting the images to float tensors once
def to_tensor_dataset(dataset):
    X = torch.tensor(dataset.data).permute(0, 3, 1, 2).float() / 255
    y = torch.tensor(dataset.targets)
    return TensorDataset(X, y)

train_and_valid_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=True, download=True))
test_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=False, download=True))

torch.manual_seed(42)
train_set, valid_set = torch.utils.data.random_split(
    train_and_valid_set, [45_000, 5_000])

batch_size = 128
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=batch_size)
test_loader = DataLoader(test_set, batch_size=batch_size)

# Step c: evaluation, and training with early stopping
def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += len(y_batch)
    return n_correct / n_total

def train_with_early_stopping(model, optimizer, loss_fn, train_loader,
                              valid_loader, n_epochs, patience=10,
                              scheduler=None):
    history = {"train_losses": [], "valid_metrics": []}
    best_metric = 0.0
    best_state = None
    patience_counter = 0
    for epoch in range(n_epochs):
        total_loss = 0.0
        model.train()
        t0 = time.time()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()  # per-batch schedulers, such as OneCycleLR

        valid_metric = evaluate(model, valid_loader)
        if valid_metric > best_metric:
            best_state = copy.deepcopy(model.state_dict())
            best_metric = valid_metric
            best = " (best)"
            patience_counter = 0
        else:
            patience_counter += 1
            best = ""

        t1 = time.time()
        history["train_losses"].append(total_loss / len(train_loader))
        history["valid_metrics"].append(valid_metric)
        print(f"Epoch {epoch + 1}/{n_epochs}, "
              f"train loss: {history['train_losses'][-1]:.4f}, "
              f"valid accuracy: {valid_metric:.4f}{best}"
              f" in {t1 - t0:.1f}s")
        if patience_counter >= patience:
            print("Early stopping!")
            break

    model.load_state_dict(best_state)
    return history

# Step e: the pieces a self-normalizing network needs
class Standardize(nn.Module):
    def __init__(self, sample):
        super().__init__()
        flat = torch.flatten(sample, start_dim=1)
        mean = flat.mean(dim=0, keepdim=True)
        std = flat.std(dim=0, keepdim=True)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        return (x - self.mean) / self.std

all_images = torch.stack([img for img, _ in train_set])
standardize = Standardize(all_images)

def use_lecun_init(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, mode="fan_in",
                                nonlinearity="linear")
        nn.init.zeros_(module.bias)

def build_deep_model_with_selu(n_hidden, n_neurons, n_inputs, n_outputs):
    layers = [nn.Flatten(), standardize,
              nn.Linear(n_inputs, n_neurons), nn.SELU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(n_neurons, n_neurons), nn.SELU()]

    layers += [nn.Linear(n_neurons, n_outputs)]
    model = torch.nn.Sequential(*layers)
    model.apply(use_lecun_init)
    return model

torch.manual_seed(42)
model = build_deep_model_with_selu(
    n_hidden=20, n_neurons=100, n_inputs=3 * 32 * 32, n_outputs=10
).to(device)

optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()
n_epochs = 10  # the author uses 100
history = train_with_early_stopping(model, optimizer, criterion,
                                    train_loader, valid_loader, n_epochs,
                                    patience=5)
print(f"Best validation accuracy: {max(history['valid_metrics']):.4f}")
print(f"Test accuracy: {evaluate(model, test_loader):.4f}")
```

Expected output: the validation accuracy rises fairly steadily from about
0.31 after the first epoch to about 0.42 after 10 epochs, for a test accuracy
of about 0.43. The curve is smoother than in part 1 (plain SGD with a small
learning rate contributes to that), and still improving when the 10 epochs
run out.

## 11. CIFAR10 deep network: alpha dropout and MC dropout
Source: book exercise 8 (part 4 of 5)
Solution: author

Needs: pip install torchvision

This part covers step f of the book's exercise, and assumes parts 1 and 3:
the starter contains the data loading, the training function, the
Standardize layer, and the LeCun initialization function.

- f. Try regularizing the model with alpha dropout. Then, without retraining
  your model, see if you can achieve better accuracy using MC dropout.

Build the SELU network again with an nn.AlphaDropout layer (dropout rate
0.1) after every SELU activation. Train it for at most 10 epochs (seed 42,
NAdam with a learning rate of 1e-3, patience 5) and print its test accuracy
measured the normal way, with dropout off. Then write a function that
evaluates the same trained model with MC dropout: keep the dropout layers
active at inference, make 20 stochastic predictions for each batch, average
the estimated class probabilities, and predict the class with the highest
average. Print the MC dropout test accuracy.

### Starter
```python
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# Step a: load CIFAR10, converting the images to float tensors once
def to_tensor_dataset(dataset):
    X = torch.tensor(dataset.data).permute(0, 3, 1, 2).float() / 255
    y = torch.tensor(dataset.targets)
    return TensorDataset(X, y)

train_and_valid_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=True, download=True))
test_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=False, download=True))

torch.manual_seed(42)
train_set, valid_set = torch.utils.data.random_split(
    train_and_valid_set, [45_000, 5_000])

batch_size = 128
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=batch_size)
test_loader = DataLoader(test_set, batch_size=batch_size)

# Step c: evaluation, and training with early stopping
def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += len(y_batch)
    return n_correct / n_total

def train_with_early_stopping(model, optimizer, loss_fn, train_loader,
                              valid_loader, n_epochs, patience=10,
                              scheduler=None):
    history = {"train_losses": [], "valid_metrics": []}
    best_metric = 0.0
    best_state = None
    patience_counter = 0
    for epoch in range(n_epochs):
        total_loss = 0.0
        model.train()
        t0 = time.time()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()  # per-batch schedulers, such as OneCycleLR

        valid_metric = evaluate(model, valid_loader)
        if valid_metric > best_metric:
            best_state = copy.deepcopy(model.state_dict())
            best_metric = valid_metric
            best = " (best)"
            patience_counter = 0
        else:
            patience_counter += 1
            best = ""

        t1 = time.time()
        history["train_losses"].append(total_loss / len(train_loader))
        history["valid_metrics"].append(valid_metric)
        print(f"Epoch {epoch + 1}/{n_epochs}, "
              f"train loss: {history['train_losses'][-1]:.4f}, "
              f"valid accuracy: {valid_metric:.4f}{best}"
              f" in {t1 - t0:.1f}s")
        if patience_counter >= patience:
            print("Early stopping!")
            break

    model.load_state_dict(best_state)
    return history

# Step e: the pieces a self-normalizing network needs
class Standardize(nn.Module):
    def __init__(self, sample):
        super().__init__()
        flat = torch.flatten(sample, start_dim=1)
        mean = flat.mean(dim=0, keepdim=True)
        std = flat.std(dim=0, keepdim=True)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        return (x - self.mean) / self.std

all_images = torch.stack([img for img, _ in train_set])
standardize = Standardize(all_images)

def use_lecun_init(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, mode="fan_in",
                                nonlinearity="linear")
        nn.init.zeros_(module.bias)
```

### Hints
1. Write build_deep_model_with_alpha_dropout, with the same arguments as the
   SELU builder plus dropout_rate. The first block is nn.Flatten(), the
   standardize layer, Linear(n_inputs, n_neurons), nn.SELU(), and
   nn.AlphaDropout(dropout_rate).
2. Add n_hidden − 1 more blocks of Linear, SELU, and AlphaDropout. Regular
   dropout would break self-normalization; alpha dropout preserves the mean
   and standard deviation of its inputs.
3. Add the output Linear layer, wrap in nn.Sequential, apply use_lecun_init,
   and return the model.
4. Seed PyTorch with 42, build the model with dropout_rate=0.1, and move it
   to the device.
5. Create a NAdam optimizer with lr=1e-3 and a cross-entropy criterion, and
   train for up to 10 epochs with patience=5.
6. Print the test accuracy from evaluate(): it calls model.eval(), so
   dropout is off.
7. Write evaluate_mc_dropout(model, data_loader, n_samples=20). First call
   model.eval(), then loop over model.modules() and call train() on just the
   nn.AlphaDropout modules: only the dropout layers go back to training
   mode.
8. Under torch.no_grad(), loop over the batches and move them to the
   device.
9. For each batch, call the model n_samples times (each call drops
   different neurons), convert each output to probabilities with F.softmax
   along dimension 1, and stack the results into one tensor of shape
   [n_samples, batch, classes].
10. Average over the samples (dimension 0), take the argmax along dimension
    1 as the predicted class, and count the correct predictions.
11. Return correct / total.
12. Seed PyTorch again so the dropout masks are reproducible, and print the
    result of evaluate_mc_dropout() on the test loader.

### Solution
Alpha dropout is the variant of dropout designed for SELU networks: it
keeps the mean and standard deviation of its inputs, so the network stays
self-normalizing. In the author's full run, the regularized model reaches
about 47.7% validation accuracy after 47 epochs, the best of the models so
far.

The author's notebook stops there; the MC dropout half of the step is ours.
MC dropout needs no retraining: the dropout layers are simply left on at
inference, so every forward pass samples a different subnetwork, and
averaging the predicted probabilities over many passes gives a Monte Carlo
estimate that is usually a bit more accurate (and better calibrated) than
the single pass with dropout off. The trick is to put the model in
evaluation mode and then switch only the dropout layers back to training
mode, so any other mode-dependent layer keeps its inference behavior. The
price is n_samples times more computation per prediction.

```python
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# Step a: load CIFAR10, converting the images to float tensors once
def to_tensor_dataset(dataset):
    X = torch.tensor(dataset.data).permute(0, 3, 1, 2).float() / 255
    y = torch.tensor(dataset.targets)
    return TensorDataset(X, y)

train_and_valid_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=True, download=True))
test_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=False, download=True))

torch.manual_seed(42)
train_set, valid_set = torch.utils.data.random_split(
    train_and_valid_set, [45_000, 5_000])

batch_size = 128
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=batch_size)
test_loader = DataLoader(test_set, batch_size=batch_size)

# Step c: evaluation, and training with early stopping
def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += len(y_batch)
    return n_correct / n_total

def train_with_early_stopping(model, optimizer, loss_fn, train_loader,
                              valid_loader, n_epochs, patience=10,
                              scheduler=None):
    history = {"train_losses": [], "valid_metrics": []}
    best_metric = 0.0
    best_state = None
    patience_counter = 0
    for epoch in range(n_epochs):
        total_loss = 0.0
        model.train()
        t0 = time.time()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()  # per-batch schedulers, such as OneCycleLR

        valid_metric = evaluate(model, valid_loader)
        if valid_metric > best_metric:
            best_state = copy.deepcopy(model.state_dict())
            best_metric = valid_metric
            best = " (best)"
            patience_counter = 0
        else:
            patience_counter += 1
            best = ""

        t1 = time.time()
        history["train_losses"].append(total_loss / len(train_loader))
        history["valid_metrics"].append(valid_metric)
        print(f"Epoch {epoch + 1}/{n_epochs}, "
              f"train loss: {history['train_losses'][-1]:.4f}, "
              f"valid accuracy: {valid_metric:.4f}{best}"
              f" in {t1 - t0:.1f}s")
        if patience_counter >= patience:
            print("Early stopping!")
            break

    model.load_state_dict(best_state)
    return history

# Step e: the pieces a self-normalizing network needs
class Standardize(nn.Module):
    def __init__(self, sample):
        super().__init__()
        flat = torch.flatten(sample, start_dim=1)
        mean = flat.mean(dim=0, keepdim=True)
        std = flat.std(dim=0, keepdim=True)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        return (x - self.mean) / self.std

all_images = torch.stack([img for img, _ in train_set])
standardize = Standardize(all_images)

def use_lecun_init(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, mode="fan_in",
                                nonlinearity="linear")
        nn.init.zeros_(module.bias)

# Step f: the SELU network regularized with alpha dropout
def build_deep_model_with_alpha_dropout(n_hidden, n_neurons, n_inputs,
                                        n_outputs, dropout_rate):
    layers = [nn.Flatten(), standardize,
              nn.Linear(n_inputs, n_neurons), nn.SELU(),
              nn.AlphaDropout(dropout_rate)]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(n_neurons, n_neurons), nn.SELU(),
                   nn.AlphaDropout(dropout_rate)]

    layers += [nn.Linear(n_neurons, n_outputs)]
    model = torch.nn.Sequential(*layers)
    model.apply(use_lecun_init)
    return model

torch.manual_seed(42)
model = build_deep_model_with_alpha_dropout(
    n_hidden=20, n_neurons=100, n_inputs=3 * 32 * 32, n_outputs=10,
    dropout_rate=0.1
).to(device)

optimizer = torch.optim.NAdam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()
n_epochs = 10  # the author uses 100
history = train_with_early_stopping(model, optimizer, criterion,
                                    train_loader, valid_loader, n_epochs,
                                    patience=5)
print(f"Test accuracy, dropout off: {evaluate(model, test_loader):.4f}")

# MC dropout: keep dropout active at inference and average the predictions
def evaluate_mc_dropout(model, data_loader, n_samples=20):
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.AlphaDropout):
            module.train()  # only the dropout layers go back to training mode
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_probas = torch.stack([F.softmax(model(X_batch), dim=1)
                                    for _ in range(n_samples)])
            y_pred = y_probas.mean(dim=0).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += len(y_batch)
    return n_correct / n_total

torch.manual_seed(42)
print(f"Test accuracy, MC dropout:  {evaluate_mc_dropout(model, test_loader):.4f}")
```

Expected output: in our run, a test accuracy of 0.3857 with dropout off and
0.4026 with MC dropout: averaging 20 stochastic predictions gains almost 2
points without any retraining. The regularized model learns more slowly than
the SELU model of part 3 (best validation accuracy about 0.39 after 10
epochs), so 10 epochs are too few for it to pull ahead as it does in the
author's full run.

## 12. CIFAR10 deep network: 1cycle scheduling
Source: book exercise 8 (part 5 of 5)
Solution: author

Needs: pip install torchvision

This part covers step g of the book's exercise, and assumes parts 1, 3, and
4: the starter contains the data loading, the training function, the
Standardize layer, the LeCun initialization function, and the builder for
the SELU network with alpha dropout.

- g. Retrain your model using 1cycle scheduling and see if it improves
  training speed and model accuracy.

Retrain the alpha dropout model from scratch (seed 42, NAdam, dropout rate
0.1) for exactly 10 epochs with a OneCycleLR scheduler whose peak learning
rate is 2e-3. The starter's training function already steps the scheduler
after every batch when you pass it one. Set the patience to 20 so early
stopping doesn't cut the cycle short. Print the final learning rate, the
best validation accuracy, and the test accuracy, and compare with part 4,
which trained the same model for 10 epochs at a constant learning rate of
1e-3.

### Starter
```python
import copy
import time
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# Step a: load CIFAR10, converting the images to float tensors once
def to_tensor_dataset(dataset):
    X = torch.tensor(dataset.data).permute(0, 3, 1, 2).float() / 255
    y = torch.tensor(dataset.targets)
    return TensorDataset(X, y)

train_and_valid_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=True, download=True))
test_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=False, download=True))

torch.manual_seed(42)
train_set, valid_set = torch.utils.data.random_split(
    train_and_valid_set, [45_000, 5_000])

batch_size = 128
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=batch_size)
test_loader = DataLoader(test_set, batch_size=batch_size)

# Step c: evaluation, and training with early stopping
def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += len(y_batch)
    return n_correct / n_total

def train_with_early_stopping(model, optimizer, loss_fn, train_loader,
                              valid_loader, n_epochs, patience=10,
                              scheduler=None):
    history = {"train_losses": [], "valid_metrics": []}
    best_metric = 0.0
    best_state = None
    patience_counter = 0
    for epoch in range(n_epochs):
        total_loss = 0.0
        model.train()
        t0 = time.time()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()  # per-batch schedulers, such as OneCycleLR

        valid_metric = evaluate(model, valid_loader)
        if valid_metric > best_metric:
            best_state = copy.deepcopy(model.state_dict())
            best_metric = valid_metric
            best = " (best)"
            patience_counter = 0
        else:
            patience_counter += 1
            best = ""

        t1 = time.time()
        history["train_losses"].append(total_loss / len(train_loader))
        history["valid_metrics"].append(valid_metric)
        print(f"Epoch {epoch + 1}/{n_epochs}, "
              f"train loss: {history['train_losses'][-1]:.4f}, "
              f"valid accuracy: {valid_metric:.4f}{best}"
              f" in {t1 - t0:.1f}s")
        if patience_counter >= patience:
            print("Early stopping!")
            break

    model.load_state_dict(best_state)
    return history

# Step e: the pieces a self-normalizing network needs
class Standardize(nn.Module):
    def __init__(self, sample):
        super().__init__()
        flat = torch.flatten(sample, start_dim=1)
        mean = flat.mean(dim=0, keepdim=True)
        std = flat.std(dim=0, keepdim=True)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        return (x - self.mean) / self.std

all_images = torch.stack([img for img, _ in train_set])
standardize = Standardize(all_images)

def use_lecun_init(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, mode="fan_in",
                                nonlinearity="linear")
        nn.init.zeros_(module.bias)

# Step f: the SELU network regularized with alpha dropout
def build_deep_model_with_alpha_dropout(n_hidden, n_neurons, n_inputs,
                                        n_outputs, dropout_rate):
    layers = [nn.Flatten(), standardize,
              nn.Linear(n_inputs, n_neurons), nn.SELU(),
              nn.AlphaDropout(dropout_rate)]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(n_neurons, n_neurons), nn.SELU(),
                   nn.AlphaDropout(dropout_rate)]

    layers += [nn.Linear(n_neurons, n_outputs)]
    model = torch.nn.Sequential(*layers)
    model.apply(use_lecun_init)
    return model
```

### Hints
1. Seed PyTorch with 42, build the alpha dropout model with 20 hidden layers
   of 100 neurons and dropout_rate=0.1, and move it to the device.
2. Set n_epochs to 10: with 1cycle the schedule's length must be fixed in
   advance.
3. Create a NAdam optimizer with lr=1e-3. The scheduler will override this
   learning rate as soon as it is created.
4. Create torch.optim.lr_scheduler.OneCycleLR on the optimizer. It needs
   the total number of steps, which you give as epochs=n_epochs and
   steps_per_epoch=len(train_loader), plus the peak rate, max_lr=2e-3.
5. Create the cross-entropy criterion.
6. Call train_with_early_stopping with patience=20 and scheduler=scheduler,
   so the scheduler is stepped after every batch.
7. Print the scheduler's last learning rate with get_last_lr(): by the end
   it should be far below where it started.
8. Print the best validation accuracy and the test accuracy.

### Solution
OneCycleLR is a per-batch scheduler: the learning rate starts at max_lr / 25,
climbs to max_lr during the first 30% of the steps, then is annealed down to
a value thousands of times smaller, while the optimizer's momentum (β₁ for
Adam-style optimizers) moves the opposite way. It must be stepped after
every batch, and it raises an error if stepped more times than
epochs × steps_per_epoch.

Two things differ from the author's notebook, apart from the number of
epochs (60 there). His training function calls scheduler.step() once per
epoch, so his run only travels through the first 60 of the schedule's
roughly 21,000 steps: the learning rate barely moves from max_lr / 25, and
the result (46.3% validation accuracy, slightly below the 47.7% of step f)
is not really a 1cycle run. Here the scheduler is stepped after every batch,
as OneCycleLR expects. With the full cycle, the author's max_lr of 1e-2
proved too high for this network when we tried it (training diverged to
chance level), so the peak is lowered to 2e-3.

Whether 1cycle helps depends on the budget. In this short run it does not:
the accuracy ends up below what part 4 reached with a constant learning
rate in the same 10 epochs. This very deep SELU network with alpha dropout
is fragile at higher learning rates, and the peak of the cycle costs it
several epochs. Finding a good max_lr for each model (with a learning rate
range test, for instance) is part of using 1cycle well.

```python
import copy
import time
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# Step a: load CIFAR10, converting the images to float tensors once
def to_tensor_dataset(dataset):
    X = torch.tensor(dataset.data).permute(0, 3, 1, 2).float() / 255
    y = torch.tensor(dataset.targets)
    return TensorDataset(X, y)

train_and_valid_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=True, download=True))
test_set = to_tensor_dataset(torchvision.datasets.CIFAR10(
    root="datasets", train=False, download=True))

torch.manual_seed(42)
train_set, valid_set = torch.utils.data.random_split(
    train_and_valid_set, [45_000, 5_000])

batch_size = 128
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=batch_size)
test_loader = DataLoader(test_set, batch_size=batch_size)

# Step c: evaluation, and training with early stopping
def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += len(y_batch)
    return n_correct / n_total

def train_with_early_stopping(model, optimizer, loss_fn, train_loader,
                              valid_loader, n_epochs, patience=10,
                              scheduler=None):
    history = {"train_losses": [], "valid_metrics": []}
    best_metric = 0.0
    best_state = None
    patience_counter = 0
    for epoch in range(n_epochs):
        total_loss = 0.0
        model.train()
        t0 = time.time()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()  # per-batch schedulers, such as OneCycleLR

        valid_metric = evaluate(model, valid_loader)
        if valid_metric > best_metric:
            best_state = copy.deepcopy(model.state_dict())
            best_metric = valid_metric
            best = " (best)"
            patience_counter = 0
        else:
            patience_counter += 1
            best = ""

        t1 = time.time()
        history["train_losses"].append(total_loss / len(train_loader))
        history["valid_metrics"].append(valid_metric)
        print(f"Epoch {epoch + 1}/{n_epochs}, "
              f"train loss: {history['train_losses'][-1]:.4f}, "
              f"valid accuracy: {valid_metric:.4f}{best}"
              f" in {t1 - t0:.1f}s")
        if patience_counter >= patience:
            print("Early stopping!")
            break

    model.load_state_dict(best_state)
    return history

# Step e: the pieces a self-normalizing network needs
class Standardize(nn.Module):
    def __init__(self, sample):
        super().__init__()
        flat = torch.flatten(sample, start_dim=1)
        mean = flat.mean(dim=0, keepdim=True)
        std = flat.std(dim=0, keepdim=True)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        return (x - self.mean) / self.std

all_images = torch.stack([img for img, _ in train_set])
standardize = Standardize(all_images)

def use_lecun_init(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, mode="fan_in",
                                nonlinearity="linear")
        nn.init.zeros_(module.bias)

# Step f: the SELU network regularized with alpha dropout
def build_deep_model_with_alpha_dropout(n_hidden, n_neurons, n_inputs,
                                        n_outputs, dropout_rate):
    layers = [nn.Flatten(), standardize,
              nn.Linear(n_inputs, n_neurons), nn.SELU(),
              nn.AlphaDropout(dropout_rate)]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(n_neurons, n_neurons), nn.SELU(),
                   nn.AlphaDropout(dropout_rate)]

    layers += [nn.Linear(n_neurons, n_outputs)]
    model = torch.nn.Sequential(*layers)
    model.apply(use_lecun_init)
    return model

# Step g: 1cycle scheduling
torch.manual_seed(42)
model = build_deep_model_with_alpha_dropout(
    n_hidden=20, n_neurons=100, n_inputs=3 * 32 * 32, n_outputs=10,
    dropout_rate=0.1
).to(device)

n_epochs = 10  # the author uses 60
optimizer = torch.optim.NAdam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, epochs=n_epochs, steps_per_epoch=len(train_loader), max_lr=2e-3)
criterion = nn.CrossEntropyLoss()
history = train_with_early_stopping(model, optimizer, criterion,
                                    train_loader, valid_loader, n_epochs,
                                    patience=20, scheduler=scheduler)
print(f"Final learning rate: {scheduler.get_last_lr()[0]:.2e}")
print(f"Best validation accuracy: {max(history['valid_metrics']):.4f}")
print(f"Test accuracy: {evaluate(model, test_loader):.4f}")
```

Expected output: in our run, a final learning rate of 8.81e-09, a best
validation accuracy of 0.3284, and a test accuracy of 0.3238, below the
0.3857 that part 4 reached with a constant learning rate in the same number
of epochs.
