# Chapter 9 — Introduction to Artificial Neural Networks

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problems 1 to 5 and 7 are ours, with our
solutions: the perceptron learning rule, an MLP forward pass, the activation
functions, backpropagation and a full training loop written from scratch in
NumPy, plus MLPClassifier usage from memory. Problem 6 was a flashcard (a6
in additional_exercises.md) and moved here because its answer was code.
Problem 8 is the book's coding exercise 10; its solution is the author's,
from the end of handson-mlp-main/09_artificial_neural_networks.ipynb, with
the number of epochs capped so it runs in a couple of minutes. Book exercise
1 (exploring the TensorFlow Playground in a browser) is left out because it
involves no code.

## 1. The perceptron learning rule from scratch
Source: ours
Solution: ours

Train a single threshold logic unit with the perceptron learning rule, using NumPy only, to tell Iris setosa from the other two species using petal length and petal width (the data is in the starter). Start from zero weights and a zero bias, use a learning rate of 1, and go through the training set one instance at a time, in order, repeating until a full pass makes no mistake. Print the number of passes it took, the learned weights and bias, the training accuracy, and the predictions for two new flowers with petals of 2 × 0.5 cm and 3 × 1 cm. Then fit Scikit-Learn's Perceptron on the same data and print its predictions for the same two flowers.

### Starter
```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import Perceptron

iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = (iris.target == 0).values.astype(int)    # 1 for Iris setosa, else 0
X_new = np.array([[2, 0.5], [3, 1]])
eta = 1.0
```

### Hints
1. Create a weight vector of two zeros and a bias of 0. A plain perceptron trains fine from zeros because there is no hidden layer whose symmetry needs breaking.
2. Loop over epochs with a generous cap, such as 1,000, and count the mistakes made during each epoch, starting from 0.
3. Inside, loop over the instances and their targets one at a time (zip X and y).
4. Compute the unit's output for the instance: z is the dot product of the weights and the instance plus the bias, and the prediction is the step function of z: 1 if z ≥ 0, otherwise 0.
5. Compute the error, the target minus the prediction. It is 0 when the prediction is right, +1 when the unit should have fired and did not, and −1 in the opposite case.
6. If the error is not zero, apply the learning rule: add η × error × x to the weights, and η × error to the bias (the bias behaves like a weight whose input is always 1). Count the mistake.
7. After the inner loop, if the epoch made no mistakes, every training instance is classified correctly: stop.
8. Compute the predictions for the whole training set in one go (X matrix-multiplied by the weights, plus the bias, compared with 0) and print the mean agreement with y.
9. Do the same for X_new and print the predictions.
10. Fit Perceptron(random_state=42) on X and y and print its predict(X_new). Its weights will differ from yours, because it shuffles the instances, but the predictions should agree.

### Solution
A threshold logic unit computes z = wᵀx + b and outputs step(z). The perceptron learning rule updates the weights after each instance: wᵢ ← wᵢ + η(y − ŷ)xᵢ. A correct prediction leaves the weights unchanged; a wrong one moves the decision boundary toward classifying that instance correctly. If the classes are linearly separable, as setosa is from the other two species, the perceptron convergence theorem guarantees that this loop ends.

This is stochastic gradient descent with a particular loss: Scikit-Learn's Perceptron is equivalent to SGDClassifier(loss="perceptron", learning_rate="constant", eta0=1, penalty=None). The boundary it finds is just the first one that makes no mistakes, with no margin and no class probabilities, which is one reason logistic regression is generally preferred.

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import Perceptron

iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = (iris.target == 0).values.astype(int)    # 1 for Iris setosa, else 0
X_new = np.array([[2, 0.5], [3, 1]])
eta = 1.0

w = np.zeros(2)
b = 0.0
for epoch in range(1, 1001):
    n_mistakes = 0
    for x_i, y_i in zip(X, y):
        y_hat = int(w @ x_i + b >= 0)           # step function
        error = y_i - y_hat
        if error != 0:
            w += eta * error * x_i              # the perceptron learning rule
            b += eta * error
            n_mistakes += 1
    if n_mistakes == 0:
        break

print("Epochs:", epoch)
print("Weights:", w.round(2), "bias:", round(b, 2))
print("Training accuracy:", ((X @ w + b >= 0).astype(int) == y).mean())
print("Predictions for the new flowers:", (X_new @ w + b >= 0).astype(int))

per_clf = Perceptron(random_state=42).fit(X, y)
print("sklearn Perceptron predictions: ", per_clf.predict(X_new))
```

Expected output: converges in 3 epochs to weights [-0.6 -0.8] and bias 2.0, with a training accuracy of 1.0. Both your unit and Scikit-Learn's Perceptron predict [1 0] for the new flowers: the first is a setosa, the second is not.

## 2. Forward pass of an MLP that computes XOR
Source: ours
Solution: ours

Write a function forward(X, layers, activation) that computes the output of a fully connected network for a whole batch at once: layers is a list of (W, b) pairs, and each layer computes activation(X·W + b). Then use it with the step function to build the classic two-layer network that solves XOR: 2 inputs, a hidden layer of 2 threshold logic units, and 1 output unit. Set the weights by hand so that one hidden unit computes AND, the other computes OR, and the output fires when OR is on and AND is off. Print the shape of each weight matrix and bias vector, and the network's output for the four inputs (0,0), (0,1), (1,0), (1,1).

### Starter
```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def step(z):
    return (z >= 0).astype(int)


def forward(X, layers, activation):
    ...
```

### Hints
1. In forward(), start with the batch X as the current activations, with one row per instance and one column per feature.
2. Loop over the (W, b) pairs. For each layer, matrix-multiply the current activations by W, add b (broadcasting adds the bias vector to every row), and apply the activation function. The result becomes the input of the next layer.
3. Return the final activations.
4. Shapes: a layer's weight matrix has one row per input and one column per neuron, and its bias vector has one entry per neuron. So the hidden layer's W is 2 × 2 and its b has 2 entries; the output layer's W is 2 × 1 and its b has 1 entry.
5. A step unit with both input weights equal to 1 fires when x₁ + x₂ + b ≥ 0. With a bias of −1.5 that needs both inputs on: AND. With a bias of −0.5 one input is enough: OR.
6. Put those two units side by side: the hidden weight matrix is all ones, and the hidden bias vector is (−1.5, −0.5).
7. The output unit must fire for OR and not AND: give it a weight of −1 from the AND unit, +1 from the OR unit, and a bias of −0.5. Check the three possible cases by hand: (AND, OR) = (0, 0) gives −0.5, (0, 1) gives 0.5, (1, 1) gives −0.5.
8. Call forward() with the two layers and the step function, and print the output next to the inputs.

### Solution
A single layer of threshold logic units can only draw a straight decision boundary, so it cannot compute XOR, but stacking two layers can: the hidden layer turns the inputs into two new features (AND and OR) in which the problem is linearly separable. This is the XOR network from the chapter, written with matrices.

The forward pass of every fully connected layer is the same line: activation(X·W + b), where X has one row per instance, W has shape (inputs, neurons) and b has one entry per neuron. For a hidden layer followed by an output layer the whole network is Y = activation(activation(X·Wh + bh)·Wo + bo).

```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def step(z):
    return (z >= 0).astype(int)


def forward(X, layers, activation):
    A = X
    for W, b in layers:
        A = activation(A @ W + b)
    return A


W_hidden = np.array([[1.0, 1.0],
                     [1.0, 1.0]])        # column 0: AND unit, column 1: OR unit
b_hidden = np.array([-1.5, -0.5])
W_out = np.array([[-1.0],
                  [1.0]])                # fires for OR and not AND
b_out = np.array([-0.5])

print("Hidden layer:", W_hidden.shape, b_hidden.shape)
print("Output layer:", W_out.shape, b_out.shape)

hidden = forward(X, [(W_hidden, b_hidden)], step)
Y = forward(X, [(W_hidden, b_hidden), (W_out, b_out)], step)
for x, h, y in zip(X, hidden, Y):
    print(x, "-> hidden (AND, OR) =", h, "-> XOR =", y[0])
```

Expected output: the shapes are (2, 2) and (2,) for the hidden layer and (2, 1) and (1,) for the output layer. The hidden (AND, OR) values are [0 0], [0 1], [0 1], [1 1] and the XOR outputs are 0, 1, 1, 0.

## 3. Activation functions and their derivatives
Source: ours
Solution: ours

Implement the sigmoid, tanh, ReLU and softplus activation functions with NumPy (do not call np.tanh), together with the derivative of each one. Evaluate them on the grid of z values in the starter and verify every derivative against a numerical one computed with central differences: print the largest absolute difference for each function. Also print the largest difference between your tanh and np.tanh, and a few spot values: sigmoid(0), tanh(0), relu(−2), relu(3) and softplus(0).

### Starter
```python
import numpy as np

z = np.linspace(-5, 5, 200)    # an even number of points, so z = 0 is not on the grid
eps = 1e-6
```

### Hints
1. The sigmoid is σ(z) = 1 / (1 + exp(−z)). Its derivative has a neat form in terms of its own output: σ(z)·(1 − σ(z)).
2. tanh can be written with the sigmoid: tanh(z) = 2σ(2z) − 1. It has the same S-shape but ranges from −1 to 1. Its derivative is 1 − tanh(z)².
3. ReLU is max(0, z): use np.maximum. Its derivative is 1 where z is positive and 0 where it is negative (at exactly 0 it is not differentiable; any value between 0 and 1 is used in practice).
4. softplus is log(1 + exp(z)), a smooth variant of ReLU. Differentiate it and simplify: you get exp(z) / (1 + exp(z)), which is exactly the sigmoid.
5. The central difference approximates a derivative as (f(z + ε) − f(z − ε)) / (2ε). Write one helper that takes a function and returns this for the whole grid.
6. Put the four (name, function, derivative) triples in a list and loop over it, printing the maximum absolute difference between the analytical derivative and the numerical one. Expect values around 1e-9 or smaller.
7. Finally print the maximum absolute difference between your tanh and np.tanh, and the spot values, which you can check by hand: σ(0) = 0.5, tanh(0) = 0, ReLU clips −2 to 0 and leaves 3 alone, and softplus(0) = log(2) ≈ 0.6931.

### Solution
Backpropagation needs the derivative of every activation function, which is why the step function, flat everywhere, had to be replaced before MLPs could be trained with gradient descent. The sigmoid and tanh derivatives can be computed from the function's own output, which is convenient in a backward pass since the output is already available.

The grid avoids z = 0 so that the numerical check does not straddle ReLU's kink. The two S-shaped functions saturate: their derivatives are near 0 for large |z|, which is what slows learning in deep networks, while ReLU's derivative stays at 1 for all positive inputs.

```python
import numpy as np

z = np.linspace(-5, 5, 200)    # an even number of points, so z = 0 is not on the grid
eps = 1e-6


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)


def tanh(z):
    return 2 * sigmoid(2 * z) - 1


def tanh_derivative(z):
    return 1 - tanh(z) ** 2


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


def softplus(z):
    return np.log(1 + np.exp(z))


def softplus_derivative(z):
    return sigmoid(z)


def numerical_derivative(f, z):
    return (f(z + eps) - f(z - eps)) / (2 * eps)


for name, f, df in [("sigmoid", sigmoid, sigmoid_derivative),
                    ("tanh", tanh, tanh_derivative),
                    ("relu", relu, relu_derivative),
                    ("softplus", softplus, softplus_derivative)]:
    max_diff = np.abs(df(z) - numerical_derivative(f, z)).max()
    print(f"{name:8s} max |analytical - numerical| = {max_diff:.1e}")

print("max |tanh - np.tanh| =", f"{np.abs(tanh(z) - np.tanh(z)).max():.1e}")
print("sigmoid(0), tanh(0), relu(-2), relu(3), softplus(0):",
      sigmoid(0.0), tanh(0.0), relu(-2.0), relu(3.0), round(float(softplus(0.0)), 4))
```

Expected output: every analytical derivative matches the numerical one to about 1e-10, your tanh matches np.tanh to about 1e-16, and the last line prints 0.5 0.0 0.0 3.0 0.6931.

## 4. Backpropagation by hand with a gradient check
Source: ours
Solution: ours

For the small regression MLP in the starter (3 inputs, one hidden layer of 4 ReLU neurons, 1 linear output, MSE loss), write a function that runs the forward pass and then computes the gradient of the loss with respect to every parameter (W1, b1, W2, b2) by backpropagation, using NumPy only. Verify your gradients numerically: nudge each individual parameter up and down by a tiny amount, measure the change in the loss, and print for each parameter array its shape and the largest absolute difference between your gradient and the numerical one.

### Starter
```python
import numpy as np

rng = np.random.default_rng(42)
m = 20
X = rng.standard_normal((m, 3))
y = rng.standard_normal((m, 1))
params = {
    "W1": rng.standard_normal((3, 4)) * 0.5, "b1": rng.standard_normal(4) * 0.1,
    "W2": rng.standard_normal((4, 1)) * 0.5, "b2": rng.standard_normal(1) * 0.1,
}


def loss_and_gradients(params, X, y):
    ...
```

### Hints
1. Forward pass, keeping every intermediate result because the backward pass reuses them: Z1 = X·W1 + b1, A1 = ReLU(Z1), then the prediction Y_hat = A1·W2 + b2 (no output activation for regression).
2. The loss is the mean of the squared errors (Y_hat − y)² over the batch.
3. Backward pass, going from the loss back toward the inputs with the chain rule. Start with the gradient of the loss with respect to the predictions: 2·(Y_hat − y) / m. It has the same shape as Y_hat.
4. Output layer: Y_hat = A1·W2 + b2, so the gradient for W2 is A1 transposed, matrix-multiplied by the gradient from step 3, and the gradient for b2 is that gradient summed over the batch (axis 0).
5. Pass the error signal down to the hidden layer's outputs: matrix-multiply the gradient from step 3 by W2 transposed. This says how much each hidden activation contributed to the error.
6. Go through the ReLU: its derivative is 1 where Z1 was positive and 0 elsewhere, so multiply the signal element by element by the mask Z1 > 0.
7. Hidden layer: the gradient for W1 is X transposed times the signal from step 6, and the gradient for b1 is that signal summed over the batch.
8. Return the loss and a dictionary of gradients with the same keys as params. Each gradient must have the same shape as its parameter.
9. Numerical check: for each parameter array, loop over every index (np.ndindex of its shape). Save the entry, add a small ε such as 1e-6 and compute the loss, subtract ε and compute the loss again, restore the entry, and estimate the derivative as the difference of the two losses divided by 2ε.
10. Print the maximum absolute difference between each analytical gradient and its numerical estimate. Values around 1e-9 or smaller mean the backward pass is right.

### Solution
Backpropagation is the chain rule applied layer by layer in reverse: one forward pass computes and stores every layer's output, then one backward pass computes how much each connection contributed to the error, reusing those stored values. For a layer computing Z = A_prev·W + b, if dZ is the gradient of the loss with respect to Z, then the gradient for W is A_prevᵀ·dZ, the gradient for b is the sum of dZ over the batch, and the gradient passed to the previous layer is dZ·Wᵀ, multiplied by the derivative of that layer's activation function.

The numerical check is slow (two forward passes per parameter), which is exactly why backpropagation matters: it gets all the gradients in one forward and one backward pass. Gradient checking is still the standard way to test a hand-written backward pass.

```python
import numpy as np

rng = np.random.default_rng(42)
m = 20
X = rng.standard_normal((m, 3))
y = rng.standard_normal((m, 1))
params = {
    "W1": rng.standard_normal((3, 4)) * 0.5, "b1": rng.standard_normal(4) * 0.1,
    "W2": rng.standard_normal((4, 1)) * 0.5, "b2": rng.standard_normal(1) * 0.1,
}


def loss_and_gradients(params, X, y):
    # Forward pass: keep the intermediate results
    Z1 = X @ params["W1"] + params["b1"]
    A1 = np.maximum(0, Z1)
    Y_hat = A1 @ params["W2"] + params["b2"]
    loss = np.mean((Y_hat - y) ** 2)

    # Backward pass: the chain rule, from the loss back to the first layer
    dY_hat = 2 * (Y_hat - y) / len(X)
    grads = {"W2": A1.T @ dY_hat, "b2": dY_hat.sum(axis=0)}
    dA1 = dY_hat @ params["W2"].T
    dZ1 = dA1 * (Z1 > 0)
    grads["W1"] = X.T @ dZ1
    grads["b1"] = dZ1.sum(axis=0)
    return loss, grads


loss, grads = loss_and_gradients(params, X, y)
print("Loss:", loss.round(4))

eps = 1e-6
for name, value in params.items():
    numerical = np.zeros_like(value)
    for index in np.ndindex(value.shape):
        original = value[index]
        value[index] = original + eps
        loss_plus, _ = loss_and_gradients(params, X, y)
        value[index] = original - eps
        loss_minus, _ = loss_and_gradients(params, X, y)
        value[index] = original
        numerical[index] = (loss_plus - loss_minus) / (2 * eps)
    max_diff = np.abs(grads[name] - numerical).max()
    print(f"{name}: shape {grads[name].shape}, max |backprop - numerical| = {max_diff:.1e}")
```

Expected output: the loss is 0.4976, the gradient shapes are (3, 4), (4,), (4, 1) and (1,), and every difference between backpropagation and the numerical estimate is around 1e-10 or smaller.

## 5. Train an MLP classifier from scratch with mini-batch gradient descent
Source: ours
Solution: ours

Using NumPy only, train an MLP classifier on the moons dataset in the starter: 2 inputs, one hidden layer of 16 ReLU neurons, and 2 output neurons with a softmax, minimizing the cross-entropy with mini-batch gradient descent (batch size 32, learning rate 0.1, 200 epochs, shuffling the training set at every epoch with the starter's rng). Initialize the weights randomly and the biases to zero. Print the training loss every 40 epochs, and at the end the accuracy on the training set and on the test set.

### Starter
```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

rng = np.random.default_rng(42)
n_inputs, n_hidden, n_outputs = 2, 16, 2
learning_rate, n_epochs, batch_size = 0.1, 200, 32
```

### Hints
1. Initialize W1 (2 × 16) and W2 (16 × 2) with small random values; scaling standard normal values by the square root of 2 / (number of inputs of the layer) works well with ReLU. The weights must be random to break the symmetry between hidden neurons. Initialize b1 and b2 to zeros.
2. Write a forward function that returns both the hidden activations and the class probabilities. Hidden layer: ReLU of X·W1 + b1. Output layer: the logits are the hidden activations times W2 plus b2.
3. Softmax turns each row of logits into probabilities: exponentiate and divide by the row sum. Subtract each row's maximum from the logits first, which leaves the result unchanged but avoids overflow.
4. Start the epoch loop. At each epoch, draw a random permutation of the training indices with rng.permutation, then walk through it in slices of batch_size to get the mini-batches.
5. For each mini-batch run the forward pass, then start the backward pass with the gradient of the mean cross-entropy with respect to the logits. For softmax plus cross-entropy it is simply the probabilities minus the one-hot targets, divided by the batch size: copy the probabilities, subtract 1 at each row's true class, and divide.
6. From there it is the same chain rule as in the previous problem: the gradient for W2 is the hidden activations transposed times that signal, and for b2 the signal summed over the batch.
7. Propagate the signal to the hidden layer by multiplying by W2 transposed, and zero it wherever the hidden activation was 0 (ReLU's derivative). Then the gradient for W1 is the batch inputs transposed times this, and for b1 its sum over the batch.
8. Gradient descent step: subtract the learning rate times each gradient from the matching parameter. Compute all four gradients before updating anything, since the gradient for the hidden layer uses the old W2.
9. Every 40 epochs, run the forward pass on the whole training set and print the cross-entropy: minus the mean of the log of the probability given to each instance's true class.
10. After training, predict the class with the highest probability (argmax along axis 1) for the training and test sets and print the mean agreement with the targets.

### Solution
This puts the pieces of the chapter together: random initialization, a forward pass, backpropagation, and a gradient descent step, repeated over mini-batches. The one new ingredient compared with the regression case is the output layer. With a softmax output and the cross-entropy loss, the gradient with respect to the logits collapses to (probabilities − one-hot targets), the same form as the MSE gradient of a linear output, which is why the two are always paired.

Two interleaving half-moons are not linearly separable, so a model without the hidden layer is stuck with a straight boundary (logistic regression gets about 88% on this test set). This is what MLPClassifier does internally, with Adam instead of plain gradient descent.

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

rng = np.random.default_rng(42)
n_inputs, n_hidden, n_outputs = 2, 16, 2
learning_rate, n_epochs, batch_size = 0.1, 200, 32

W1 = rng.standard_normal((n_inputs, n_hidden)) * np.sqrt(2 / n_inputs)
b1 = np.zeros(n_hidden)
W2 = rng.standard_normal((n_hidden, n_outputs)) * np.sqrt(2 / n_hidden)
b2 = np.zeros(n_outputs)


def forward(X):
    A1 = np.maximum(0, X @ W1 + b1)                        # hidden layer, ReLU
    logits = A1 @ W2 + b2
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return A1, exp / exp.sum(axis=1, keepdims=True)        # softmax probabilities


m = len(X_train)
for epoch in range(1, n_epochs + 1):
    shuffled = rng.permutation(m)
    for start in range(0, m, batch_size):
        batch = shuffled[start:start + batch_size]
        X_batch, y_batch = X_train[batch], y_train[batch]
        A1, proba = forward(X_batch)

        # Backward pass: softmax + cross-entropy gives (proba - one-hot) / batch size
        d_logits = proba.copy()
        d_logits[np.arange(len(batch)), y_batch] -= 1
        d_logits /= len(batch)
        dW2 = A1.T @ d_logits
        db2 = d_logits.sum(axis=0)
        dZ1 = (d_logits @ W2.T) * (A1 > 0)
        dW1 = X_batch.T @ dZ1
        db1 = dZ1.sum(axis=0)

        # Gradient descent step
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

    if epoch % 40 == 0:
        _, proba = forward(X_train)
        loss = -np.log(proba[np.arange(m), y_train]).mean()
        print(f"Epoch {epoch}: training loss {loss:.4f}")

train_accuracy = (forward(X_train)[1].argmax(axis=1) == y_train).mean()
test_accuracy = (forward(X_test)[1].argmax(axis=1) == y_test).mean()
print("Training accuracy:", round(train_accuracy, 4))
print("Test accuracy:", round(test_accuracy, 4))
```

Expected output: the training loss falls from about 0.195 at epoch 40 to about 0.082 at epoch 200, and the accuracy is 0.968 on both the training set and the test set.

## 6. Train a regression MLP with MLPRegressor
Source: flashcard a6
Solution: ours

Train a regression MLP on the California housing dataset with Scikit-Learn. Load the data with fetch_california_housing() (a small download the first time), split it into a training set and a test set with train_test_split and random_state=42, and build a pipeline that standardizes the inputs and then trains an MLPRegressor with three hidden layers of 50 neurons each, early stopping, and random_state=42. Print the number of epochs it trained for, the best validation score, and the RMSE and R² on the test set.

### Starter
```python
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

housing = fetch_california_housing()
X_train, X_test, y_train, y_test = train_test_split(
    housing.data, housing.target, random_state=42)
```

### Hints
1. Create an MLPRegressor. Its hidden_layer_sizes argument lists the number of neurons in each hidden layer, so pass three 50s. You do not specify the input or output sizes: they adapt to the data when training starts.
2. Also pass early_stopping=True, so it holds out part of the training set as a validation set and stops when the validation score stops improving, and random_state=42 for reproducible weights and split.
3. Gradient descent converges poorly when the features have very different scales, as they do here, so build a pipeline with make_pipeline: a StandardScaler first, then the MLP.
4. Fit the pipeline on the training set.
5. The fitted MLP keeps the number of epochs it ran in n_iter_ and the best validation score in best_validation_score_; print both. For a regressor that score is the R².
6. Call the pipeline's predict() on the test set and compute the RMSE with root_mean_squared_error.
7. Print the RMSE, and the pipeline's score() on the test set, which is the R² as for every Scikit-Learn regressor.

### Solution
A pipeline standardizes the inputs, which matters because gradient descent converges poorly when features have very different scales. The key hyperparameters:
- hidden_layer_sizes lists the number of neurons in each hidden layer; the input and output sizes adapt to the data when training starts. Hidden layers use ReLU, and the output layer has no activation.
- early_stopping=True holds out 10% of the training set (validation_fraction) and stops once the validation score hasn't improved for 10 consecutive epochs (n_iter_no_change); best_validation_score_ keeps the best score.
- It minimizes the MSE using the Adam optimizer, plus a small ℓ2 penalty whose strength is alpha (0.0001 by default).
- score() returns the R² score, as for every Scikit-Learn regressor.

The code is the book's California housing example. An RMSE of about 0.53 (in units of $100,000) is comparable to what a random forest achieved in chapter 2.

```python
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

housing = fetch_california_housing()
X_train, X_test, y_train, y_test = train_test_split(
    housing.data, housing.target, random_state=42)

mlp_reg = MLPRegressor(hidden_layer_sizes=[50, 50, 50],
                       early_stopping=True, random_state=42)
pipeline = make_pipeline(StandardScaler(), mlp_reg)
pipeline.fit(X_train, y_train)

print("Epochs:", mlp_reg.n_iter_)
print("Best validation score (R²):", round(mlp_reg.best_validation_score_, 4))
y_pred = pipeline.predict(X_test)
print("Test RMSE:", round(root_mean_squared_error(y_test, y_pred), 4))
print("Test R²:", round(pipeline.score(X_test, y_test), 4))
```

Expected output: trains for 45 epochs, with a best validation R² of about 0.79, a test RMSE of about 0.533 and a test R² of about 0.786. Exact values can shift slightly between Scikit-Learn versions.

## 7. Classify digits with MLPClassifier and inspect its confidence
Source: ours
Solution: ours

Train a classification MLP with Scikit-Learn on the digits dataset in the starter (8 × 8 images with pixel values from 0 to 16; the first 1,400 are the training set). Build a pipeline that scales the pixels to the 0–1 range and trains an MLPClassifier with two hidden layers of 100 and 50 neurons and random_state=42. Print the test accuracy. Then look at how confident the model is: print the estimated class probabilities for the first test image (rounded to 3 decimals), and among the test images the model gets wrong, print how many there are and how many were predicted with an estimated probability above 90%.

### Starter
```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

X, y = load_digits(return_X_y=True)
X_train, y_train = X[:1400], y[:1400]
X_test, y_test = X[1400:], y[1400:]
```

### Hints
1. Create an MLPClassifier with hidden_layer_sizes set to 100 then 50 neurons, and random_state=42. As with the regressor, the input and output layers are sized from the data: 64 inputs and 10 softmax outputs here.
2. Build a pipeline with make_pipeline that starts with a MinMaxScaler, which maps each pixel to the 0–1 range, followed by the classifier, and fit it on the training set.
3. The pipeline's score() on the test set is the accuracy; print it.
4. Call the pipeline's predict_proba() on the test set: you get one row per image and one column per class, each row summing to 1. Print the first row rounded to 3 decimals, and the first image's true label.
5. The predicted class is the argmax of each row, and the model's confidence in it is the max of each row.
6. Build a boolean mask of the wrong predictions by comparing the predicted classes with y_test, and print how many there are.
7. Among the wrong ones, count how many have a confidence above 0.9 and print it.

### Solution
MLPClassifier has the same API and hyperparameters as MLPRegressor, but for multiclass tasks its output layer uses softmax, it minimizes the cross-entropy rather than the MSE, score() returns the accuracy rather than R², and predict_proba() returns the estimated class probabilities. A MinMaxScaler is used rather than a StandardScaler because pixels near the edges barely vary across images, and standardizing would inflate them to unit variance and give them more importance than they deserve.

The second half of the problem shows why you should be wary of those probabilities: neural nets tend to be overconfident, especially if they are trained a bit too long, so some of the mistakes come with an estimated probability above 90%. Do not take predict_proba() outputs at face value. The book runs the same code on Fashion MNIST with hidden layers of 200 and 100 neurons and early stopping.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

X, y = load_digits(return_X_y=True)
X_train, y_train = X[:1400], y[:1400]
X_test, y_test = X[1400:], y[1400:]

mlp_clf = MLPClassifier(hidden_layer_sizes=[100, 50], random_state=42)
pipeline = make_pipeline(MinMaxScaler(), mlp_clf)
pipeline.fit(X_train, y_train)
print("Test accuracy:", round(pipeline.score(X_test, y_test), 4))

y_proba = pipeline.predict_proba(X_test)
print("First test image, true class", y_test[0], "- probabilities:", y_proba[0].round(3))

y_pred = y_proba.argmax(axis=1)
confidence = y_proba.max(axis=1)
wrong = y_pred != y_test
print("Wrong predictions:", wrong.sum(), "out of", len(y_test))
print("Wrong with confidence above 90%:", (confidence[wrong] > 0.9).sum())
```

Expected output: a test accuracy of about 0.917. The first test image is a 2 and gets a probability of 0.999 for class 2. There are 33 wrong predictions out of 397, and 10 of them were made with more than 90% confidence. Scikit-Learn prints no warning here, but exact counts can shift slightly between versions.

## 8. Train a deep MLP on the CoverType dataset
Source: book exercise 10
Solution: author

Train a deep MLP on the CoverType dataset. You can load it using sklearn.datasets.fetch_covtype(). See if you can get over 93% accuracy on the test set by fine-tuning the hyperparameters manually and/or using RandomizedSearchCV.

The dataset has 581,012 instances, 54 features and 7 forest cover types (an 11 MB download the first time). Split it with train_test_split and random_state=42, standardize the inputs, and print the test accuracy. Scaled-down target: training until early stopping takes many epochs at roughly 10 seconds each, so cap training at 12 epochs, which takes about 2 minutes and should reach about 90% test accuracy. Remove the cap to chase the book's 93%.

### Starter
```python
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

covtype = fetch_covtype()
X_train, X_test, y_train, y_test = train_test_split(
    covtype.data, covtype.target, random_state=42)
```

### Hints
1. Create an MLPClassifier with three hidden layers of 200, 100 and 50 neurons: a deep, fairly wide network, since there is plenty of data to keep it from overfitting.
2. Turn on early_stopping so that 10% of the training set is held out and training stops when the validation accuracy has not improved for 10 epochs. Set random_state=42, and verbose=True to watch the loss and validation score after each epoch.
3. To keep the run short, cap the number of epochs with max_iter. Scikit-Learn will warn that the optimizer has not converged yet, which is expected here.
4. The features have very different scales (elevations in the thousands next to 0/1 indicator columns), so build a pipeline with a StandardScaler followed by the classifier.
5. Fit the pipeline on the training set. Each epoch goes through about 392,000 training instances in mini-batches of 200.
6. Print the pipeline's score() on the test set, which is the accuracy.
7. To go for the book's 93% target, remove the max_iter cap and let early stopping decide when to stop.

### Solution
The author's solution, with one change: max_iter caps the number of epochs so the script finishes in a couple of minutes. The author uses a pipeline of StandardScaler and an MLPClassifier with hidden layers of 200, 100 and 50 neurons and early stopping, no hyperparameter search, and trains until early stopping kicks in.

The capped run stops while the validation score is still rising, so it lands near 90% rather than 93%; the remaining three points come from simply training longer. The author's uncapped notebook run reports a test accuracy of 0.9326.

```python
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

covtype = fetch_covtype()
X_train, X_test, y_train, y_test = train_test_split(
    covtype.data, covtype.target, random_state=42)

mlp_clf = MLPClassifier(hidden_layer_sizes=[200, 100, 50], early_stopping=True,
                        verbose=True, random_state=42,
                        max_iter=12)    # remove max_iter to train until early stopping
pipeline = make_pipeline(StandardScaler(), mlp_clf)
pipeline.fit(X_train, y_train)
print("Test accuracy:", pipeline.score(X_test, y_test))
```

Expected output: the validation score climbs from about 0.807 after the first epoch to about 0.902 after the twelfth, Scikit-Learn prints a ConvergenceWarning because of the cap, and the test accuracy is about 0.9016. This took about 2 minutes on 4 CPU threads.
