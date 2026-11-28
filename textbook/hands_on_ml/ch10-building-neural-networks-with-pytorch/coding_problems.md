# Chapter 10 — Building Neural Networks with PyTorch

Coding problems for *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Problems 1 and 3 are the book's exercises 13 and 14, and
problems 10 and 11 are its exercise 15 (the CoverType project) split into two
parts; their solutions are the author's, from the end of
handson-mlp-main/10_neural_nets_with_pytorch.ipynb, condensed into standalone
scripts (accuracy is computed by hand instead of with TorchMetrics, so they
run without extra packages, and part 2 trains for 12 epochs instead of 90).
Problems 2 and 5 to 9 used to be flashcards in additional_exercises.md (cards
2 to 7); problem 4 is ours. All of those solutions are ours. No book exercise
was left out; the optional Optuna search of exercise 15 is practiced on a
smaller dataset in problem 9. Problem 8 needs torchvision and problem 9 needs
optuna, which are not in the repo's .venv.

## 1. Gradient of sin(x²y) with autograd
Source: book exercise 13
Solution: author

Use autograd to find the gradient vector of f(x, y) = sin(x²y) at the point
(x, y) = (1.2, 3.4). Print the two partial derivatives. Then check the result
two ways and print both: with a finite-difference approximation using
ε = 0.00005, and with the derivatives you work out by hand.

### Hints
1. Define a function f(x, y) that returns torch.sin of x squared times y.
2. Create x and y as scalar tensors holding 1.2 and 3.4, both with
   requires_grad=True so that autograd tracks them.
3. Call f(x, y) and keep the result: this is the forward pass, which builds
   the computation graph.
4. Call backward() on the result to run the reverse pass.
5. The partial derivatives are now in x.grad and y.grad; print them as Python
   floats with item().
6. For the finite-difference check, set eps = 0.00005 and compute
   (f(x + eps, y) − f(x, y)) / eps, then the same thing for y.
7. For the analytic check, apply the chain rule by hand: ∂f/∂x = 2xy cos(x²y)
   and ∂f/∂y = x² cos(x²y). Compute both with torch.cos and print them.

### Solution
Create the two inputs as leaf tensors that require gradients, run the
function (the forward pass records the graph), and call backward() on the
output: autograd fills in each leaf's grad attribute. The finite-difference
check uses Newton's difference quotient, which is only approximate (float32
rounding is visible with such a small ε), and the analytic check uses the
chain rule: ∂f/∂x = 2xy cos(x²y) and ∂f/∂y = x² cos(x²y).

```python
import torch

def f(x, y):
    return torch.sin(x ** 2 * y)

x = torch.tensor(1.2, requires_grad=True)
y = torch.tensor(3.4, requires_grad=True)
result = f(x, y)
result.backward()
print("autograd:          ", x.grad.item(), y.grad.item())

# Check 1: finite differences
eps = 0.00005
df_dx = (f(x + eps, y) - f(x, y)) / eps
df_dy = (f(x, y + eps) - f(x, y)) / eps
print("finite differences:", df_dx.item(), df_dy.item())

# Check 2: the derivatives worked out by hand
df_dx = 2 * x * y * torch.cos(x ** 2 * y)
df_dy = x ** 2 * torch.cos(x ** 2 * y)
print("analytic:          ", df_dx.item(), df_dy.item())
```

Expected output: autograd and analytic both give about (1.48986, 0.26292);
finite differences give about (1.4901, 0.2623).

## 2. Linear regression with raw tensors and autograd
Source: flashcard a2
Solution: ours

Train a linear regression model on the California housing training set with
batch gradient descent, using only tensors and autograd: no nn.Module, no
loss class, no optimizer. Create the weights w (a column vector, random
normal) and the bias b (zero) yourself, run 20 epochs with a learning rate of
0.4 on the whole training set at once, and print the MSE loss at every epoch.
Finish by printing the predictions for the first three validation instances
next to their targets.

### Starter
```python
import torch
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

housing = fetch_california_housing()
X_train, X_valid, y_train, y_valid = train_test_split(
    housing.data, housing.target, random_state=42)
X_train, X_valid = torch.FloatTensor(X_train), torch.FloatTensor(X_valid)
means = X_train.mean(dim=0, keepdims=True)
stds = X_train.std(dim=0, keepdims=True)
X_train = (X_train - means) / stds
X_valid = (X_valid - means) / stds
y_train = torch.FloatTensor(y_train).reshape(-1, 1)  # column vectors
y_valid = torch.FloatTensor(y_valid).reshape(-1, 1)

torch.manual_seed(42)
n_features = X_train.shape[1]
learning_rate = 0.4
n_epochs = 20
```

### Hints
1. Create w with torch.randn, shape (n_features, 1), and requires_grad=True
   so it is a leaf tensor that autograd tracks.
2. Create b as a scalar tensor equal to 0.0, also with requires_grad=True.
3. Loop over the epochs.
4. Forward pass: the predictions are X_train matrix-multiplied by w, plus b.
   This gives a column vector of shape [m, 1], like y_train.
5. The loss is the mean of the squared differences between the predictions
   and y_train.
6. Call backward() on the loss: this adds ∂loss/∂w to w.grad and ∂loss/∂b to
   b.grad.
7. Open a torch.no_grad() block so the update itself is not recorded in the
   graph.
8. Inside it, subtract learning_rate times w.grad from w in place (with −=),
   and do the same for b.
9. After the update, zero both gradients with grad.zero_(), because
   backward() accumulates rather than overwrites.
10. Print the epoch number and loss.item().
11. After the loop, compute predictions for the first three rows of X_valid
    inside torch.no_grad(), and print them next to y_valid's first three
    values.

### Solution
Everything an optimizer and a loss class would do is written out by hand.
Each autograd step has a job:

- requires_grad=True makes w and b leaf tensors that autograd tracks. Each
  forward pass builds a fresh computation graph on the fly: every result
  computed from them carries a grad_fn recording the operation that produced
  it.
- loss.backward() backpropagates from the loss to the leaves and adds each
  gradient to the leaf's grad attribute.
- The update runs inside torch.no_grad() so it isn't recorded in the graph;
  an in-place update of a leaf that requires grad would raise an error
  anyway.
- backward() accumulates gradients rather than overwriting them, so zero
  them every iteration, or the updates will be silently wrong.
- y_train must be a column vector of shape [m, 1], like y_pred. With shape
  [m], the subtraction would broadcast to [m, m] and quietly compute the
  wrong loss.

This is batch gradient descent: each step uses the whole training set.

```python
import torch
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

housing = fetch_california_housing()
X_train, X_valid, y_train, y_valid = train_test_split(
    housing.data, housing.target, random_state=42)
X_train, X_valid = torch.FloatTensor(X_train), torch.FloatTensor(X_valid)
means = X_train.mean(dim=0, keepdims=True)
stds = X_train.std(dim=0, keepdims=True)
X_train = (X_train - means) / stds
X_valid = (X_valid - means) / stds
y_train = torch.FloatTensor(y_train).reshape(-1, 1)  # column vectors
y_valid = torch.FloatTensor(y_valid).reshape(-1, 1)

torch.manual_seed(42)
n_features = X_train.shape[1]
learning_rate = 0.4
n_epochs = 20

w = torch.randn((n_features, 1), requires_grad=True)
b = torch.tensor(0., requires_grad=True)
for epoch in range(n_epochs):
    y_pred = X_train @ w + b
    loss = ((y_pred - y_train) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad
    w.grad.zero_()
    b.grad.zero_()
    print(f"Epoch {epoch + 1}/{n_epochs}, loss: {loss.item():.4f}")

with torch.no_grad():
    y_pred = X_valid[:3] @ w + b
print("predictions:", y_pred.flatten())
print("targets:    ", y_valid[:3].flatten())
```

Expected output: the loss falls from 16.0134 at epoch 1 to 0.5641 at epoch
20; the predictions are about (0.914, 1.627, 2.612) for targets (0.477,
0.458, 5.000). A linear model this briefly trained is still far off on
individual instances.

## 3. A custom Dense module, two ways
Source: book exercise 14
Solution: author

Create a custom Dense module that replicates the functionality of an
nn.Linear module followed by an nn.ReLU module. Implement it first using the
nn.Linear and nn.ReLU modules (call it Dense), and then reimplement it using
nn.Parameter and the relu() function (call it Dense2), with Kaiming uniform
initialization for the weights and zeros for the biases. For each version,
seed PyTorch with 42, create a layer with 3 inputs and 5 outputs, run it on a
random batch of 2 instances, print the output shape, and print whether the
output matches relu(X Wᵀ + b) computed directly from the layer's parameters.

### Starter
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
```

### Hints
1. Version 1: define a class Dense that subclasses nn.Module, with a
   constructor taking in_features and out_features.
2. In the constructor, call super().__init__() first, then store an
   nn.Linear(in_features, out_features) and an nn.ReLU() as attributes.
   Assigning them to attributes is what registers them as submodules.
3. In forward(), pass X through the linear layer and then through the ReLU,
   and return the result.
4. Test it: seed with torch.manual_seed(42), create Dense(3, 5), draw
   X = torch.randn(2, 3), call the module on X, and print the output's shape.
5. Check it: compute X matrix-multiplied by the transposed weight of the
   inner linear layer, plus its bias, apply relu, and compare with the output
   using torch.allclose.
6. Version 2: define a class Dense2, again a subclass of nn.Module calling
   super().__init__() first.
7. Create the weight as an nn.Parameter wrapping an empty tensor of shape
   (out_features, in_features): the same layout as nn.Linear, one row per
   neuron.
8. Initialize it in place with nn.init.kaiming_uniform_, passing
   nonlinearity="relu".
9. Create the bias as an nn.Parameter of out_features zeros.
10. In forward(), compute z = X times the transposed weight, plus the bias,
    and return F.relu(z).
11. Test and check Dense2 exactly like the first version, using its own
    weight and bias attributes.
12. Finally, print the names and shapes from named_parameters() of both
    modules to see that both expose a weight and a bias.

### Solution
The first version just wraps the two standard modules. The second one owns
its parameters directly: wrapping a tensor in nn.Parameter and assigning it
to an attribute registers it, so parameters() finds it and the optimizer can
update it (a plain tensor attribute would be ignored). The weight has shape
[out_features, in_features], as in nn.Linear, hence the transpose in
forward(). The author first initializes the weights with torch.randn, then
switches to Kaiming initialization because Chapter 11 shows it is the right
choice for ReLU; the script below keeps only that final version.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Dense(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.relu = nn.ReLU()

    def forward(self, X):
        return self.relu(self.linear(X))

torch.manual_seed(42)
dense = Dense(3, 5)
X = torch.randn(2, 3)
y_pred = dense(X)
print(y_pred.shape)
y_pred_check = dense.relu(X @ dense.linear.weight.T + dense.linear.bias)
print("Dense matches:", torch.allclose(y_pred, y_pred_check))

class Dense2(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, X):
        z = X @ self.weight.T + self.bias
        return F.relu(z)

torch.manual_seed(42)
dense2 = Dense2(3, 5)
X = torch.randn(2, 3)
y_pred2 = dense2(X)
print(y_pred2.shape)
y_pred2_check = F.relu(X @ dense2.weight.T + dense2.bias)
print("Dense2 matches:", torch.allclose(y_pred2, y_pred2_check))

for module in (dense, dense2):
    print([(name, tuple(p.shape)) for name, p in module.named_parameters()])
```

Expected output: torch.Size([2, 5]) and a match of True for both versions;
the parameters are linear.weight (5, 3) and linear.bias (5,) for Dense, and
weight (5, 3) and bias (5,) for Dense2.

## 4. A mini-batch training loop with nn.Module, a loss, and an optimizer
Source: ours
Solution: ours

Write the chapter's standard training loop from memory. Build a regression
MLP for California housing with nn.Sequential (8 inputs, hidden layers of 50
and 40 neurons with ReLU, 1 output), and write a function
train(model, optimizer, criterion, train_loader, n_epochs) that runs
mini-batch gradient descent and prints the mean training loss of each epoch.
Train for 10 epochs with nn.MSELoss, SGD with a learning rate of 0.01, and
shuffled batches of 32. Then print the validation RMSE, computed over the
whole validation set at once in evaluation mode.

### Starter
```python
import torch
import torch.nn as nn
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

housing = fetch_california_housing()
X_train, X_valid, y_train, y_valid = train_test_split(
    housing.data, housing.target, random_state=42)
X_train, X_valid = torch.FloatTensor(X_train), torch.FloatTensor(X_valid)
means = X_train.mean(dim=0, keepdims=True)
stds = X_train.std(dim=0, keepdims=True)
X_train = (X_train - means) / stds
X_valid = (X_valid - means) / stds
y_train = torch.FloatTensor(y_train).reshape(-1, 1)
y_valid = torch.FloatTensor(y_valid).reshape(-1, 1)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
```

### Hints
1. Wrap X_train and y_train in a TensorDataset, and create a DataLoader over
   it with batch_size=32 and shuffle=True.
2. Build the model with nn.Sequential: Linear(8, 50), ReLU, Linear(50, 40),
   ReLU, Linear(40, 1). Move it to the device with to(device).
3. Create the optimizer after moving the model: torch.optim.SGD over
   model.parameters() with lr=0.01. Create the criterion: nn.MSELoss().
4. Define train(model, optimizer, criterion, train_loader, n_epochs). Start
   by calling model.train() to put the model in training mode.
5. Loop over the epochs, with a running total_loss set to 0 at the start of
   each one.
6. Loop over the (X_batch, y_batch) pairs from the loader and move both to
   the device.
7. Forward pass: call the model on X_batch to get y_pred.
8. Compute the loss by calling the criterion on y_pred and y_batch, and add
   loss.item() to total_loss.
9. Backpropagate with loss.backward().
10. Update the parameters with optimizer.step(), then reset the gradients
    with optimizer.zero_grad().
11. At the end of the epoch, print total_loss divided by the number of
    batches, len(train_loader).
12. Call train() for 10 epochs.
13. To evaluate, call model.eval(), open a torch.no_grad() block, run the
    model on X_valid moved to the device, compute the mean squared error
    against y_valid, take its square root, and print it.

### Solution
The loop is always the same five steps per batch: move the batch to the
device, forward pass, loss, backward pass, optimizer step followed by
zero_grad(). The model goes to the device before the optimizer is created,
since optimizers keep internal state on the same device as the parameters.
model.train() and model.eval() make no difference for this particular model
(it has no dropout or batch-norm), but calling them is a habit worth
keeping. The validation set is small enough to evaluate in one pass, so the
RMSE is exact; averaging per-batch RMSEs would not be (see the next problem).

```python
import torch
import torch.nn as nn
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

housing = fetch_california_housing()
X_train, X_valid, y_train, y_valid = train_test_split(
    housing.data, housing.target, random_state=42)
X_train, X_valid = torch.FloatTensor(X_train), torch.FloatTensor(X_valid)
means = X_train.mean(dim=0, keepdims=True)
stds = X_train.std(dim=0, keepdims=True)
X_train = (X_train - means) / stds
X_valid = (X_valid - means) / stds
y_train = torch.FloatTensor(y_train).reshape(-1, 1)
y_valid = torch.FloatTensor(y_valid).reshape(-1, 1)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

model = nn.Sequential(
    nn.Linear(8, 50), nn.ReLU(),
    nn.Linear(50, 40), nn.ReLU(),
    nn.Linear(40, 1)
).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
criterion = nn.MSELoss()

def train(model, optimizer, criterion, train_loader, n_epochs):
    model.train()
    for epoch in range(n_epochs):
        total_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        mean_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1}/{n_epochs}, loss: {mean_loss:.4f}")

train(model, optimizer, criterion, train_loader, n_epochs=10)

model.eval()
with torch.no_grad():
    y_pred = model(X_valid.to(device))
    valid_rmse = ((y_pred - y_valid.to(device)) ** 2).mean().sqrt()
print(f"Validation RMSE: {valid_rmse.item():.4f}")
```

Expected output: the loss falls from about 0.68 at epoch 1 to about 0.36 at
epoch 10, and the validation RMSE is about 0.61 (the last digits differ a
little between CPU and GPU).

## 5. Computing the RMSE correctly over mini-batches with a streaming metric
Source: flashcard a3
Solution: ours

The starter creates a regression dataset whose noise grows along the
dataset, an untrained linear model, and a data loader with batches of 32.
Show that averaging a per-batch metric can be wrong, then do it right:

- Write a class StreamingRMSE with the same three methods as a TorchMetrics
  metric: reset(), update(predictions, targets), and compute().
- Write a function evaluate(model, data_loader, metric) that evaluates the
  model batch by batch with that metric.
- Print three numbers: the mean of the per-batch RMSEs, the streaming RMSE
  returned by evaluate(), and the RMSE computed in one go on the full
  dataset. The last two must agree.

### Starter
```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
X = torch.randn(1000, 5)
noise = torch.randn(1000, 1) * torch.linspace(0.1, 5.0, 1000).reshape(-1, 1)
y = X @ torch.tensor([[1.0], [-2.0], [0.5], [3.0], [0.0]]) + noise
model = nn.Linear(5, 1)
data_loader = DataLoader(TensorDataset(X, y), batch_size=32)
device = "cpu"
```

### Hints
1. Define the class StreamingRMSE. Its reset() method sets two running
   totals to zero: the sum of squared errors and the number of values seen.
2. update(predictions, targets) adds the sum of the squared differences
   (as a Python float, via item()) to the first total, and the number of
   elements in targets (numel()) to the second.
3. compute() returns the square root of the first total divided by the
   second: the square root is taken once, at the very end.
4. Have the constructor call reset() so a new metric starts clean.
5. Define evaluate(model, data_loader, metric). Put the model in evaluation
   mode with model.eval() and call metric.reset().
6. Inside a torch.no_grad() block, loop over the batches, move X_batch and
   y_batch to the device, and call metric.update() with the model's
   predictions and y_batch.
7. After the loop, return metric.compute().
8. For the naive version, switch to eval mode and no_grad again, loop over
   the batches, compute each batch's RMSE (square root of the batch's mean
   squared error) and append it to a list; then average the list.
9. For the reference, run the model on the full X under no_grad and compute
   the square root of the mean squared error against y.
10. Print the three numbers.

### Solution
Averaging a per-batch metric can be wrong: the mean of the batch RMSEs isn't
the RMSE over the whole dataset, because the mean of square roots isn't the
square root of the mean (and the last batch is smaller than the others, so
it gets too much weight). You could average an additive metric, like the
MSE weighted by batch size, and take the square root at the end. That is
exactly what a streaming metric does: it accumulates what it needs across
batches, with reset() at the start, update(predictions, targets) for each
batch, and compute() at the end.

TorchMetrics provides such metrics ready-made, with this same interface.
With it installed, the hand-written class can be replaced by
torchmetrics.MeanSquaredError(squared=False).to(device), and evaluate() works
unchanged: the book calls that function evaluate_tm. Note the model.eval()
call and the torch.no_grad() context, and that a TorchMetrics metric must be
moved to the same device as the model.

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
X = torch.randn(1000, 5)
noise = torch.randn(1000, 1) * torch.linspace(0.1, 5.0, 1000).reshape(-1, 1)
y = X @ torch.tensor([[1.0], [-2.0], [0.5], [3.0], [0.0]]) + noise
model = nn.Linear(5, 1)
data_loader = DataLoader(TensorDataset(X, y), batch_size=32)
device = "cpu"

class StreamingRMSE:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum_squared_errors = 0.0
        self.count = 0

    def update(self, predictions, targets):
        self.sum_squared_errors += ((predictions - targets) ** 2).sum().item()
        self.count += targets.numel()

    def compute(self):
        return (self.sum_squared_errors / self.count) ** 0.5

def evaluate(model, data_loader, metric):
    model.eval()
    metric.reset()
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            metric.update(model(X_batch), y_batch)
    return metric.compute()

# Naive: average the per-batch RMSEs
model.eval()
batch_rmses = []
with torch.no_grad():
    for X_batch, y_batch in data_loader:
        batch_mse = ((model(X_batch) - y_batch) ** 2).mean()
        batch_rmses.append(batch_mse.sqrt().item())
print(f"Mean of batch RMSEs: {sum(batch_rmses) / len(batch_rmses):.4f}")

print(f"Streaming RMSE:      {evaluate(model, data_loader, StreamingRMSE()):.4f}")

with torch.no_grad():
    full_rmse = ((model(X) - y) ** 2).mean().sqrt().item()
print(f"Full-dataset RMSE:   {full_rmse:.4f}")
```

Expected output: mean of batch RMSEs 5.1883, streaming RMSE 5.2931,
full-dataset RMSE 5.2931.

## 6. A Wide & Deep network as a custom module
Source: flashcard a4
Solution: ours

Write a custom nn.Module called WideAndDeep for a nonsequential network: the
input goes through a deep stack (two hidden layers of 50 and 40 neurons, each
followed by ReLU), then the stack's output is concatenated with the raw input
and fed to an output layer with a single neuron. Instantiate it for 8
features (seed 42), run it on a random batch of 3 instances and print the
output shape, then print the name and shape of every parameter and the total
number of parameters. Finally, show the classic registration gotcha: write
two tiny modules that each hold three Linear(4, 4) layers, one in a plain
Python list and one in an nn.ModuleList, and print how many parameter tensors
each one reports.

### Starter
```python
import torch
import torch.nn as nn

torch.manual_seed(42)
```

### Hints
1. Define the class WideAndDeep as a subclass of nn.Module, with a
   constructor taking n_features. Call super().__init__() before anything
   else.
2. Create the deep stack as an nn.Sequential stored in an attribute:
   Linear(n_features, 50), ReLU, Linear(50, 40), ReLU.
3. Create the output layer as a Linear with n_features + 40 inputs (the wide
   path plus the deep path) and 1 output.
4. In forward(X), run X through the deep stack.
5. Concatenate X and the deep output along dimension 1 (the feature
   dimension) with torch.concat.
6. Return the output layer applied to the concatenated tensor.
7. Create the model for 8 features, call it (not its forward() method) on
   torch.randn(3, 8), and print the output's shape.
8. Loop over model.named_parameters() and print each name and shape.
9. Sum p.numel() over model.parameters() and print the total.
10. Define a module PlainList whose constructor stores a regular Python list
    of three nn.Linear(4, 4) layers in an attribute, and a module Registered
    that stores the same thing wrapped in nn.ModuleList.
11. Print the length of list(parameters()) for an instance of each.

### Solution
Create the layers in the constructor after calling super().__init__(), and
wire them together in forward(), which can use any Python logic.

Assigning a module or an nn.Parameter to an attribute registers it, so
model.parameters(), which you pass to the optimizer, finds every parameter
recursively, including those inside deep_stack. Plain tensors aren't
included, even with requires_grad=True. Modules or parameters kept in a
regular Python list or dict aren't registered either: use nn.ModuleList or
nn.ModuleDict (nn.ParameterList or nn.ParameterDict for parameters). An
unregistered layer would never be trained, moved to the GPU, or saved. Call
model(X) rather than model.forward(X), so that hooks run.

```python
import torch
import torch.nn as nn

torch.manual_seed(42)

class WideAndDeep(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.deep_stack = nn.Sequential(
            nn.Linear(n_features, 50), nn.ReLU(),
            nn.Linear(50, 40), nn.ReLU())
        self.output_layer = nn.Linear(n_features + 40, 1)

    def forward(self, X):
        deep_output = self.deep_stack(X)
        wide_and_deep = torch.concat([X, deep_output], dim=1)
        return self.output_layer(wide_and_deep)

model = WideAndDeep(n_features=8)
print(model(torch.randn(3, 8)).shape)
for name, param in model.named_parameters():
    print(name, tuple(param.shape))
print("Total parameters:", sum(p.numel() for p in model.parameters()))

class PlainList(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4) for _ in range(3)]  # not registered!

class Registered(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])

print("Plain list:", len(list(PlainList().parameters())), "parameter tensors")
print("ModuleList:", len(list(Registered().parameters())), "parameter tensors")
```

Expected output: torch.Size([3, 1]); the six parameters deep_stack.0.weight
(50, 8), deep_stack.0.bias (50,), deep_stack.2.weight (40, 50),
deep_stack.2.bias (40,), output_layer.weight (1, 48), and output_layer.bias
(1,); 2539 parameters in total; 0 parameter tensors for the plain list and 6
for the ModuleList.

## 7. A custom Dataset that feeds named inputs to a multi-input model
Source: flashcard a5
Solution: ours

The starter defines a Wide & Deep model whose forward() method takes two
separate inputs, X_wide and X_deep, plus synthetic data for it. Write a
custom Dataset, WideAndDeepDataset, whose samples are a dictionary of named
inputs (with keys matching forward()'s argument names) together with the
target. Wrap it in a DataLoader with shuffled batches of 32, fetch one batch
and print the type of the inputs object, the shape of each entry, and the
shape of the targets. Then train the model for 5 epochs with MSELoss and SGD
(learning rate 0.05), passing each batch to the model as keyword arguments,
and print the mean loss of each epoch.

### Starter
```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

class WideAndDeepV2(nn.Module):
    def __init__(self, n_wide, n_deep):
        super().__init__()
        self.deep_stack = nn.Sequential(
            nn.Linear(n_deep, 50), nn.ReLU(),
            nn.Linear(50, 40), nn.ReLU())
        self.output_layer = nn.Linear(n_wide + 40, 1)

    def forward(self, X_wide, X_deep):
        deep_output = self.deep_stack(X_deep)
        wide_and_deep = torch.concat([X_wide, deep_output], dim=1)
        return self.output_layer(wide_and_deep)

torch.manual_seed(42)
X = torch.randn(2000, 8)
y = (X[:, :1] + X[:, 3:4] * X[:, 6:7]) + 0.1 * torch.randn(2000, 1)
X_wide, X_deep = X[:, :5], X[:, 2:]  # features 0-4 and features 2-7
device = "cuda" if torch.cuda.is_available() else "cpu"
```

### Hints
1. Define WideAndDeepDataset as a subclass of torch.utils.data.Dataset. Its
   constructor takes X_wide, X_deep, and y and simply stores them.
2. Implement __len__() to return the number of samples: the length of y.
3. Implement __getitem__(idx): build a dictionary with the keys "X_wide" and
   "X_deep" holding row idx of each input tensor, and return the pair
   (dictionary, y[idx]).
4. Create the dataset, then a DataLoader over it with batch_size=32 and
   shuffle=True.
5. Fetch one batch with next(iter(train_loader)), unpacking it into inputs
   and y_batch. Print type(inputs), each name with the shape of its tensor,
   and y_batch.shape.
6. Create the model with n_wide=5 and n_deep=6 and move it to the device;
   then create the SGD optimizer (lr=0.05) and the MSELoss criterion.
7. Loop over 5 epochs, and inside over the (inputs, y_batch) pairs from the
   loader.
8. Move the batch to the device: rebuild the dictionary with a comprehension
   that calls to(device) on every value, and move y_batch too.
9. Call the model with the dictionary unpacked into keyword arguments (two
   stars), so each entry lands on the forward() argument of the same name.
10. Compute the loss, call backward(), step the optimizer, zero the
    gradients, and accumulate loss.item().
11. Print the epoch's mean loss.

### Solution
A DataLoader only needs an object with __len__() (the number of samples) and
__getitem__(idx) (one sample with its target). TensorDataset provides this
for tensors sharing the same first dimension: for example,
TensorDataset(X_wide, X_deep, y) yields three tensors per batch. For anything
else, subclass torch.utils.data.Dataset. With several inputs, returning a
dictionary of named inputs avoids mixing up their order.

The DataLoader's default collation batches each dictionary entry separately,
so each batch arrives as a dictionary of batched tensors. In the training
loop, unpacking the dictionary into keyword arguments works because the keys
match forward()'s argument names.

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

class WideAndDeepV2(nn.Module):
    def __init__(self, n_wide, n_deep):
        super().__init__()
        self.deep_stack = nn.Sequential(
            nn.Linear(n_deep, 50), nn.ReLU(),
            nn.Linear(50, 40), nn.ReLU())
        self.output_layer = nn.Linear(n_wide + 40, 1)

    def forward(self, X_wide, X_deep):
        deep_output = self.deep_stack(X_deep)
        wide_and_deep = torch.concat([X_wide, deep_output], dim=1)
        return self.output_layer(wide_and_deep)

torch.manual_seed(42)
X = torch.randn(2000, 8)
y = (X[:, :1] + X[:, 3:4] * X[:, 6:7]) + 0.1 * torch.randn(2000, 1)
X_wide, X_deep = X[:, :5], X[:, 2:]  # features 0-4 and features 2-7
device = "cuda" if torch.cuda.is_available() else "cpu"

class WideAndDeepDataset(Dataset):
    def __init__(self, X_wide, X_deep, y):
        self.X_wide, self.X_deep, self.y = X_wide, X_deep, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        inputs = {"X_wide": self.X_wide[idx], "X_deep": self.X_deep[idx]}
        return inputs, self.y[idx]

train_dataset = WideAndDeepDataset(X_wide, X_deep, y)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

inputs, y_batch = next(iter(train_loader))
print(type(inputs))
for name, X_batch in inputs.items():
    print(name, tuple(X_batch.shape))
print("targets", tuple(y_batch.shape))

model = WideAndDeepV2(n_wide=5, n_deep=6).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
criterion = nn.MSELoss()
n_epochs = 5
for epoch in range(n_epochs):
    total_loss = 0.0
    for inputs, y_batch in train_loader:
        inputs = {name: X.to(device) for name, X in inputs.items()}
        y_batch = y_batch.to(device)
        y_pred = model(**inputs)  # keys match forward()'s argument names
        loss = criterion(y_pred, y_batch)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    print(f"Epoch {epoch + 1}/{n_epochs}, loss: {total_loss / len(train_loader):.4f}")
```

Expected output: the inputs object is a dict; X_wide (32, 5), X_deep (32, 6),
targets (32, 1); the loss falls from about 1.02 at epoch 1 to about 0.09 at
epoch 5 (the last digits differ a little between CPU and GPU).

## 8. Loading Fashion MNIST with TorchVision
Source: flashcard a6
Solution: ours

Needs: pip install torchvision

Load Fashion MNIST with TorchVision into the local datasets folder, with a
transform that turns each image into a float32 tensor scaled to the 0–1
range. Load both the training set and the test set, and (after seeding with
42) split the 60,000 training images into 55,000 for training and 5,000 for
validation. Print the three set sizes; the shape, dtype, minimum, and maximum
of the first training image; its label and class name; and the shapes of one
batch from a shuffled DataLoader with a batch size of 32.

### Starter
```python
import torch
import torchvision
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader
```

### Hints
1. Build the transform with T.Compose from two steps: T.ToImage(), which
   converts a PIL image to a TorchVision Image tensor with the channel
   dimension first, and T.ToDtype(torch.float32, scale=True), which converts
   to floats and rescales 0–255 to 0–1.
2. Create the training set with torchvision.datasets.FashionMNIST, passing
   root="datasets", train=True, download=True, and the transform.
3. Create the test set the same way with train=False.
4. Call torch.manual_seed(42) so the split is reproducible.
5. Split the training set with torch.utils.data.random_split, giving it the
   list of sizes [55_000, 5_000].
6. Print the lengths of the three datasets.
7. Index the training subset at 0: you get an (image, label) pair. Print
   the image's shape, dtype, min, and max.
8. The class names live in the classes attribute of the original dataset
   object, not of the subsets: use it to print the name for the label.
9. Create a DataLoader over the training subset with batch_size=32 and
   shuffle=True.
10. Fetch one batch with next(iter(...)) and print the shapes of the images
    and the labels.

### Solution
The pieces, one by one:

- The transform runs on the fly each time a sample is accessed. Without it
  you'd get PIL images with integer pixels from 0 to 255. ToImage converts
  them to TorchVision's Image type (a Tensor subclass) with the channel
  dimension first, and ToDtype(torch.float32, scale=True) converts to floats
  scaled to 0–1.
- root is where the data is stored, download=True fetches it if it's
  missing, and train=False loads the test set instead of the training set.
- random_split() carves out a validation set; call torch.manual_seed() first
  for a reproducible split.

Each image is then a [1, 28, 28] tensor (channels, height, width): PyTorch
puts channels first, unlike Matplotlib or PIL. The class names are in the
original dataset's classes attribute; the subsets returned by random_split()
don't have it.

```python
import torch
import torchvision
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader

toTensor = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])
train_and_valid_data = torchvision.datasets.FashionMNIST(
    root="datasets", train=True, download=True, transform=toTensor)
test_data = torchvision.datasets.FashionMNIST(
    root="datasets", train=False, download=True, transform=toTensor)

torch.manual_seed(42)
train_data, valid_data = torch.utils.data.random_split(
    train_and_valid_data, [55_000, 5_000])
print(len(train_data), len(valid_data), len(test_data))

X_sample, y_sample = train_data[0]
print(X_sample.shape, X_sample.dtype)
print("min:", X_sample.min().item(), "max:", X_sample.max().item())
print("label:", y_sample, "class:", train_and_valid_data.classes[y_sample])

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
X_batch, y_batch = next(iter(train_loader))
print(X_batch.shape, y_batch.shape)
```

Expected output: 55000 5000 10000; torch.Size([1, 28, 28]) torch.float32; min
0.0 and max 1.0; label 9, class Ankle boot; torch.Size([32, 1, 28, 28])
torch.Size([32]).

## 9. Hyperparameter search with Optuna
Source: flashcard a7
Solution: ours

Needs: pip install optuna

Use Optuna to tune a small MLP classifier on scikit-learn's digits dataset
(8 × 8 images, 10 classes; the starter loads and splits it). The model has
one hidden layer with ReLU and is trained with SGD for 20 epochs in batches
of 32. Tune two hyperparameters: the learning rate, between 0.001 and 1.0 on
a log scale, and the number of hidden neurons, between 10 and 200. The
objective returns the validation accuracy, reports it after every epoch, and
lets Optuna prune hopeless trials. Run 20 trials with a TPE sampler seeded
with 42 and a median pruner, then print the best hyperparameters, the best
validation accuracy, and how many trials were pruned.

### Starter
```python
import optuna
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X_train, X_valid, y_train, y_valid = train_test_split(
    digits.data / 16.0, digits.target, test_size=0.25, random_state=42,
    stratify=digits.target)
X_train, X_valid = torch.FloatTensor(X_train), torch.FloatTensor(X_valid)
y_train, y_valid = torch.tensor(y_train), torch.tensor(y_valid)
```

### Hints
1. Define objective(trial): Optuna calls it once per trial, passing a Trial
   object that hands out hyperparameter values.
2. Ask the trial for the learning rate with trial.suggest_float, giving it
   the name "learning_rate", the bounds 1e-3 and 1.0, and log=True so that
   small values get explored as much as large ones.
3. Ask for the hidden layer size with trial.suggest_int, named "n_hidden",
   between 10 and 200.
4. Seed PyTorch, then build the model with nn.Sequential: Linear(64,
   n_hidden), ReLU, Linear(n_hidden, 10). Create an SGD optimizer with the
   suggested learning rate and an nn.CrossEntropyLoss criterion.
5. Loop over 20 epochs. In each, put the model in training mode and loop
   over the training set in slices of 32 rows: forward pass, loss,
   backward(), optimizer step, zero the gradients.
6. At the end of each epoch, switch to eval mode and, under torch.no_grad(),
   compute the validation accuracy: the mean of (argmax of the logits along
   dimension 1 equals y_valid), as a Python float.
7. Report it to Optuna with trial.report(accuracy, epoch).
8. Then ask trial.should_prune(); if it returns True, raise
   optuna.TrialPruned() to abandon the trial.
9. After the last epoch, return the validation accuracy.
10. Outside the function, create the sampler, optuna.samplers.TPESampler
    with seed=42, and the pruner, optuna.pruners.MedianPruner().
11. Create the study with optuna.create_study, passing direction="maximize"
    (Optuna minimizes by default), the sampler, and the pruner.
12. Run study.optimize(objective, n_trials=20).
13. Print study.best_params and study.best_value.
14. Count the trials in study.trials whose state is
    optuna.trial.TrialState.PRUNED, and print the count.

### Solution
What the key calls do:

- The objective asks the Trial for values with suggest_float(),
  suggest_int(), or suggest_categorical(); log=True samples on a log scale,
  so small values get explored too. It returns the validation score.
- Optuna minimizes by default, hence direction="maximize". The default TPE
  sampler learns from past trials to focus on promising regions, which
  usually beats random search. Results end up in study.best_params and
  study.best_value.
- To pass data loaders without globals, wrap the objective with
  functools.partial() or a lambda (here the data is simply global).
- To prune bad trials, pass a pruner such as MedianPruner to create_study(),
  call trial.report(score, epoch) after each epoch, and raise
  optuna.TrialPruned() when trial.should_prune() returns True. The median
  pruner stops a trial whose intermediate score is worse than the median of
  the earlier trials at the same epoch (it lets the first 5 trials run to
  the end).

In the book the same pattern tunes an MLP on Fashion MNIST over 50 trials,
and the author's solution to exercise 15 applies it to CoverType, also
tuning the number of hidden layers.

```python
import optuna
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X_train, X_valid, y_train, y_valid = train_test_split(
    digits.data / 16.0, digits.target, test_size=0.25, random_state=42,
    stratify=digits.target)
X_train, X_valid = torch.FloatTensor(X_train), torch.FloatTensor(X_valid)
y_train, y_valid = torch.tensor(y_train), torch.tensor(y_valid)

def objective(trial):
    learning_rate = trial.suggest_float("learning_rate", 1e-3, 1.0, log=True)
    n_hidden = trial.suggest_int("n_hidden", 10, 200)
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(64, n_hidden), nn.ReLU(),
                          nn.Linear(n_hidden, 10))
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(20):
        model.train()
        for i in range(0, len(X_train), 32):
            loss = criterion(model(X_train[i:i + 32]), y_train[i:i + 32])
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        model.eval()
        with torch.no_grad():
            y_pred = model(X_valid).argmax(dim=1)
            accuracy = (y_pred == y_valid).float().mean().item()
        trial.report(accuracy, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return accuracy

sampler = optuna.samplers.TPESampler(seed=42)
pruner = optuna.pruners.MedianPruner()
study = optuna.create_study(direction="maximize", sampler=sampler,
                            pruner=pruner)
study.optimize(objective, n_trials=20)

print("Best hyperparameters:", study.best_params)
print("Best validation accuracy:", study.best_value)
n_pruned = sum(trial.state == optuna.trial.TrialState.PRUNED
               for trial in study.trials)
print("Pruned trials:", n_pruned)
```

Expected output: a best validation accuracy of roughly 0.97 to 0.98,
typically with a learning rate in the upper part of the range (above 0.1),
and several of the 20 trials pruned. The exact values depend on the Optuna
version.

## 10. CoverType MLP: the dataset and the data loaders
Source: book exercise 15 (part 1 of 2)
Solution: author

Build and train a classification MLP on the CoverType dataset. This first
part covers steps a and b of the book's exercise:

- a. Load the dataset using sklearn.datasets.fetch_covtype() and create a
  custom PyTorch Dataset for this data.
- b. Create data loaders for training, validation, and testing.

Standardize the 54 input features, and shift the targets (which range from 1
to 7) so they start at 0. Seed PyTorch with 42, split the data 80% / 10% /
10%, and use a batch size of 256. Print the size of each split, the shape
and dtype of the first sample and of its target, and the shapes of the first
training batch. The first run downloads about 11 MB to scikit-learn's data
folder.

### Starter
```python
import torch
from sklearn.datasets import fetch_covtype
from torch.utils.data import DataLoader, Dataset, random_split
```

### Hints
1. Define a class CoverTypeDataset that subclasses Dataset.
2. In its constructor, call fetch_covtype() and convert its data attribute
   to a float32 tensor (NumPy gives 64-bit floats; the model's weights will
   be 32-bit).
3. Compute the per-feature means and standard deviations along dimension 0,
   with keepdim=True, and store the standardized inputs, (X − means) / stds,
   in an attribute. Gradient descent works poorly on unscaled inputs.
4. Store the targets as a tensor of dtype torch.long holding target − 1:
   nn.CrossEntropyLoss expects 64-bit integer class indices starting at 0.
5. Implement __len__() to return the number of targets, and
   __getitem__(idx) to return the pair (inputs at idx, target at idx).
6. Create the dataset and seed PyTorch with 42.
7. Compute train_size as 80% of the length and valid_size as 10%, using
   integer arithmetic, and give the test set whatever remains so the three
   sizes add up exactly.
8. Split with random_split, passing the dataset and the list of the three
   sizes. The dataset isn't shuffled by default; random_split takes care of
   that.
9. Create three DataLoaders with batch_size=256. Only the training loader
   needs shuffle=True.
10. Print the three lengths.
11. Take sample 0 of the full dataset and print the shape and dtype of both
    of its elements.
12. Fetch the first batch of the training loader with next(iter(...)) and
    print the shapes of the inputs and the targets.

### Solution
The author's solution wraps the two tensors in a TensorDataset; since the
exercise asks for a custom Dataset, the script below does the same work in a
small Dataset subclass (the __len__() and __getitem__() methods are all a
DataLoader needs). Do not forget to scale the inputs, as gradient descent
might not work well otherwise. The targets range from 1 to 7, but
nn.CrossEntropyLoss expects them to start at 0, which is why we subtract 1.
We also convert the inputs from 64-bit floats to 32-bit floats, and the
targets to 64-bit integers: these are PyTorch's default types for floats and
integers. The dataset is not shuffled or split by default, so we shuffle and
split it with random_split().

```python
import torch
from sklearn.datasets import fetch_covtype
from torch.utils.data import DataLoader, Dataset, random_split

class CoverTypeDataset(Dataset):
    def __init__(self):
        covtype = fetch_covtype()
        X = torch.tensor(covtype.data, dtype=torch.float32)
        means = X.mean(dim=0, keepdim=True)
        stds = X.std(dim=0, keepdim=True)
        self.X = (X - means) / stds
        self.y = torch.tensor(covtype.target - 1, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

covtype_dataset = CoverTypeDataset()

torch.manual_seed(42)
train_size = len(covtype_dataset) * 80 // 100
valid_size = len(covtype_dataset) * 10 // 100
test_size = len(covtype_dataset) - train_size - valid_size
train_dataset, valid_dataset, test_dataset = random_split(
    covtype_dataset, [train_size, valid_size, test_size])

batch_size = 256
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

print(len(train_dataset), len(valid_dataset), len(test_dataset))
sample0, target0 = covtype_dataset[0]
print(sample0.shape, sample0.dtype, target0.shape, target0.dtype)
X_batch, y_batch = next(iter(train_loader))
print(X_batch.shape, y_batch.shape)
```

Expected output: 464809 58101 58102; torch.Size([54]) torch.float32
torch.Size([]) torch.int64; torch.Size([256, 54]) torch.Size([256]).

## 11. CoverType MLP: the model and training on the GPU
Source: book exercise 15 (part 2 of 2)
Solution: author

This part covers steps c and d of the book's exercise, and assumes part 1:
the starter contains its dataset and data loaders.

- c. Build a custom MLP module to tackle this classification task. You can
  optionally use the custom Dense module from the previous exercise.
- d. Train this model on the GPU, and try to reach 93% accuracy on the test
  set. For this, you will likely have to perform hyperparameter search to
  find the right number of layers and neurons per layer, a good learning
  rate and batch size, and so on. You can optionally use Optuna for this.

Scaled-down target: the author reaches about 94.9% by training for 90 epochs
(15 epochs at each of six decreasing learning rates), which takes several
minutes. Here, train for 2 epochs per learning rate, which takes about a
minute on the GPU and should reach roughly 88% on the test set; raise the
number of epochs per learning rate to 15 to go for 93%. Print the training
loss and validation accuracy after each epoch, and the test accuracy at the
end. The
Optuna search is practiced in problem 9.

### Starter
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_covtype
from torch.utils.data import DataLoader, Dataset, random_split

device = "cuda" if torch.cuda.is_available() else "cpu"

# Part 1: the dataset and the data loaders
class CoverTypeDataset(Dataset):
    def __init__(self):
        covtype = fetch_covtype()
        X = torch.tensor(covtype.data, dtype=torch.float32)
        means = X.mean(dim=0, keepdim=True)
        stds = X.std(dim=0, keepdim=True)
        self.X = (X - means) / stds
        self.y = torch.tensor(covtype.target - 1, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

covtype_dataset = CoverTypeDataset()

torch.manual_seed(42)
train_size = len(covtype_dataset) * 80 // 100
valid_size = len(covtype_dataset) * 10 // 100
test_size = len(covtype_dataset) - train_size - valid_size
train_dataset, valid_dataset, test_dataset = random_split(
    covtype_dataset, [train_size, valid_size, test_size])

batch_size = 256
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

n_inputs = 54
n_classes = 7
```

### Hints
1. Define the Dense module from exercise 14: an nn.Parameter weight of shape
   (out_features, in_features) initialized with nn.init.kaiming_uniform_, an
   nn.Parameter bias of zeros, and a forward() that returns the ReLU of X
   times the transposed weight plus the bias.
2. Define CoverTypeModel, an nn.Module whose constructor takes a list
   n_neurons with the size of each hidden layer, plus n_inputs and
   n_classes.
3. In the constructor, build one Dense layer per hidden layer: zip the list
   [n_inputs] + n_neurons with n_neurons to get each layer's (inputs,
   outputs) pair.
4. Append a final nn.Linear from the last hidden size to n_classes. It has
   no activation function, because nn.CrossEntropyLoss expects logits.
5. Wrap the list of layers in nn.Sequential (unpacking it with a star) and
   store it in an attribute, so all the layers are registered. forward()
   just calls it.
6. Write evaluate(model, data_loader), returning the accuracy: put the model
   in eval mode and, under torch.no_grad(), loop over the batches, move them
   to the device, take the argmax of the logits along dimension 1, and count
   how many predictions equal the targets. Return correct / total.
7. Write train(model, optimizer, criterion, train_loader, valid_loader,
   n_epochs): for each epoch, call model.train(), then run the usual loop
   over the training batches (move to the device, forward pass, loss,
   accumulate loss.item(), backward(), optimizer step, zero the gradients).
8. At the end of each epoch, print the mean training loss and the result of
   evaluate() on the validation loader.
9. Seed PyTorch with 42, create CoverTypeModel([200, 100, 50]), and move it
   to the device. Create the nn.CrossEntropyLoss criterion.
10. Loop over the learning rates 0.16, 0.08, 0.04, 0.02, 0.01, and 0.005:
    for each one, create a fresh SGD optimizer with that learning rate and
    call train() for 2 epochs. Halving the learning rate by hand like this
    is a simple learning rate schedule.
11. Finally, print the accuracy returned by evaluate() on the test loader.

### Solution
The model is a stack of the Dense layers from exercise 14 (the version
with Kaiming initialization, which the author's notebook calls Dense3),
followed by a plain nn.Linear output layer. The output layer must not use
any activation function, since nn.CrossEntropyLoss works on logits. The
author shows several equivalent ways to build the model: a plain
nn.Sequential of nn.Linear and nn.ReLU layers, an nn.Sequential of Dense
layers, the flexible custom module used below, or the same module with an
nn.ModuleList and a forward() method that runs each layer in a loop.

As we saw in Chapter 4, it's often helpful to reduce the learning rate at
the end of training, so the author trains in six rounds, halving the
learning rate each time. He tuned these hyperparameters by hand in about 30
minutes of trial and error, without needing a full search. His notebook uses
the chapter's train2() and evaluate_tm() functions with a TorchMetrics
accuracy metric; here the accuracy is computed by hand in an equivalent
evaluate() function, so the script runs without TorchMetrics, and each round
lasts 2 epochs instead of 15.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_covtype
from torch.utils.data import DataLoader, Dataset, random_split

device = "cuda" if torch.cuda.is_available() else "cpu"

# Part 1: the dataset and the data loaders
class CoverTypeDataset(Dataset):
    def __init__(self):
        covtype = fetch_covtype()
        X = torch.tensor(covtype.data, dtype=torch.float32)
        means = X.mean(dim=0, keepdim=True)
        stds = X.std(dim=0, keepdim=True)
        self.X = (X - means) / stds
        self.y = torch.tensor(covtype.target - 1, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

covtype_dataset = CoverTypeDataset()

torch.manual_seed(42)
train_size = len(covtype_dataset) * 80 // 100
valid_size = len(covtype_dataset) * 10 // 100
test_size = len(covtype_dataset) - train_size - valid_size
train_dataset, valid_dataset, test_dataset = random_split(
    covtype_dataset, [train_size, valid_size, test_size])

batch_size = 256
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

n_inputs = 54
n_classes = 7

# Part 2: the model and the training
class Dense(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, X):
        z = X @ self.weight.T + self.bias
        return F.relu(z)

class CoverTypeModel(nn.Module):
    def __init__(self, n_neurons, n_inputs=n_inputs, n_classes=n_classes):
        super().__init__()
        layers = [
            Dense(n_in, n_out)
            for n_in, n_out in zip([n_inputs] + n_neurons, n_neurons)
        ] + [nn.Linear(n_neurons[-1], n_classes)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, X):
        return self.mlp(X)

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

def train(model, optimizer, criterion, train_loader, valid_loader, n_epochs):
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        print(f"Epoch {epoch + 1}/{n_epochs}, "
              f"train loss: {total_loss / len(train_loader):.4f}, "
              f"valid accuracy: {evaluate(model, valid_loader):.4f}")

torch.manual_seed(42)
covtype_model = CoverTypeModel([200, 100, 50]).to(device)
criterion = nn.CrossEntropyLoss()

for learning_rate in [0.16, 0.08, 0.04, 0.02, 0.01, 0.005]:
    print(f"Learning rate: {learning_rate}")
    optimizer = torch.optim.SGD(covtype_model.parameters(), lr=learning_rate)
    train(covtype_model, optimizer, criterion, train_loader, valid_loader,
          n_epochs=2)  # the author uses n_epochs=15

print(f"Test accuracy: {evaluate(covtype_model, test_loader):.4f}")
```

Expected output: the validation accuracy climbs from 0.7920 after the first
epoch to 0.8865 after the twelfth, and the test accuracy is 0.8853 (in our
run on a GPU; expect small differences on other hardware).
