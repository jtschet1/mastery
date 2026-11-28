# Appendix A — Autodiff

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). The book has no exercises for this appendix, so
none of these are the book's. Problems 2 and 5 used to be flashcards in
additional_exercises.md (cards 5 and 9); problems 1, 3, and 4 are ours, and
rebuild the toy implementations of the author's companion notebook
(handson-mlp-main/Appendix_A_autodiff.ipynb) from scratch: numerical
differentiation, forward-mode autodiff on a computation graph, and
reverse-mode autodiff. All the solutions are ours. Every problem uses the
appendix's running example, f(x, y) = x²y + y + 2 at the point (3, 4), where
f = 42, ∂f/∂x = 2xy = 24, and ∂f/∂y = x² + 1 = 10.

## 1. Gradients and Hessians by finite differences
Source: ours
Solution: ours

Write a function gradients(func, vars_list, eps=0.0001) that approximates
the gradient vector of func at the point given by vars_list, for any number
of variables, using Newton's difference quotient: each partial derivative
is (func with that one variable nudged by eps − func at the point) / eps.
Use it to print the gradient of f(x, y) = x²y + y + 2 at (3, 4). Then
approximate the second-order derivatives by applying gradients() to the
functions that compute ∂f/∂x and ∂f/∂y, and print the resulting 2 × 2 matrix
(the exact values are 8, 6, 6, 0). Finally print how many times f was called
to get the gradient of its 2 variables.

### Starter
```python
n_calls = 0

def f(x, y):
    global n_calls
    n_calls += 1
    return x ** 2 * y + y + 2
```

### Hints
1. In gradients(), first evaluate func at the unmodified point by unpacking
   vars_list into its arguments; keep this base value, since every partial
   derivative reuses it.
2. Loop over the indices of vars_list. For each one, make a copy of the list
   and add eps to the element at that index only.
3. Evaluate func at the tweaked point, subtract the base value, divide by
   eps, and append the result to a list of partial derivatives.
4. Return the list.
5. Set n_calls to 0, call gradients(f, [3, 4]), and print the result, then
   print n_calls: it should be the number of variables plus one.
6. For the second derivatives, define dfdx(x, y) as element 0 of
   gradients(f, [x, y]), and dfdy(x, y) as element 1.
7. The first row of the matrix is gradients(dfdx, [3, 4]) and the second row
   is gradients(dfdy, [3, 4]): the approximation is applied to itself.
8. Print the two rows.

### Solution
Finite differences replace the limit in the definition of the derivative
with a small ε. The method is trivial to implement, which makes it a great
way to check gradients computed by other methods, but it has two drawbacks.
It is approximate: a finite ε leaves an error (here ∂f/∂x comes out as about
24.0004 instead of 24), while a much tinier ε would amplify floating-point
rounding. And it needs n + 1 evaluations of the function for n variables,
which is hopeless for networks with millions of parameters.

Applying the approximation to itself gives second derivatives, but the
errors compound: the mixed derivative comes out as about 6.0001 instead
of 6, and the last entry as a tiny nonzero number instead of 0.

```python
n_calls = 0

def f(x, y):
    global n_calls
    n_calls += 1
    return x ** 2 * y + y + 2

def gradients(func, vars_list, eps=0.0001):
    partial_derivatives = []
    base_func_eval = func(*vars_list)
    for idx in range(len(vars_list)):
        tweaked_vars = vars_list[:]
        tweaked_vars[idx] += eps
        tweaked_func_eval = func(*tweaked_vars)
        derivative = (tweaked_func_eval - base_func_eval) / eps
        partial_derivatives.append(derivative)
    return partial_derivatives

n_calls = 0
print("Gradient:", gradients(f, [3, 4]))
print("Calls to f:", n_calls)

def dfdx(x, y):
    return gradients(f, [x, y])[0]

def dfdy(x, y):
    return gradients(f, [x, y])[1]

print("Second derivatives:")
print(gradients(dfdx, [3, 4]))
print(gradients(dfdy, [3, 4]))
```

Expected output: a gradient of about [24.0004, 10.00000000005]; 3 calls to f;
second derivatives of about [7.99999995, 6.0001] and [6.0001, −0.0000014].

## 2. Forward-mode autodiff with dual numbers
Source: flashcard a5
Solution: ours

Write a minimal dual-number class in Python, Dual(value, eps), supporting
addition and multiplication with other dual numbers and with plain numbers
on either side. Use it to compute f(3, 4), ∂f/∂x(3, 4), and ∂f/∂y(3, 4) for
f(x, y) = x·x·y + y + 2, and print them. Also print the value and ε parts of
(3 + 4ε) × (5 + 7ε), which should be 15 and 41.

### Starter
```python
def f(x, y):
    return x * x * y + y + 2
```

### Hints
1. A dual number a + bε is just a pair in memory: give the class a
   constructor that stores value (a) and eps (b), with eps defaulting to
   0.0.
2. Implement __add__(self, other). First promote other to a dual number if
   it is a plain number: a Dual with that value and an ε part of 0.
3. Addition works part by part: return a new Dual whose value is the sum of
   the values and whose eps is the sum of the eps parts.
4. Implement __mul__(self, other), promoting other in the same way.
5. Multiply out (a + bε)(c + dε) and use ε² = 0: the value is ac and the ε
   part is ad + bc. Return a new Dual with those.
6. Python calls __radd__ and __rmul__ when the left operand is a plain
   number (as in 2 + x). Both operations are commutative, so simply make
   __radd__ an alias of __add__ and __rmul__ an alias of __mul__.
7. Multiply Dual(3, 4) by Dual(5, 7) and print the result's value and eps.
8. To differentiate with respect to x, seed x with an ε part of 1 and y with
   0: call f(Dual(3, 1), Dual(4)). The result's value is f(3, 4) and its eps
   is ∂f/∂x.
9. For ∂f/∂y, make a second pass with the seed on y: f(Dual(3), Dual(4, 1)).
10. Print f(3, 4) and the two partial derivatives.

### Solution
A dual number is a + bε, where ε is an infinitesimal such that ε² = 0
(though ε ≠ 0). The arithmetic follows from that: (a + bε) + (c + dε) =
(a + c) + (b + d)ε, and (a + bε)·(c + dε) = ac + (ad + bc)ε. The key property
is h(a + bε) = h(a) + b·h′(a)·ε, so evaluating h(a + ε) yields both h(a) and
h′(a) in a single pass.

Store the value and the ε coefficient, implement the dual-number rules for
addition and multiplication, and promote plain numbers to dual numbers with
an ε part of 0. To differentiate with respect to one input, give it an ε
part of 1 and the others 0: f(Dual(3, 1), Dual(4)) has value 42 and eps 24,
which is ∂f/∂x, and f(Dual(3), Dual(4, 1)).eps is 10, which is ∂f/∂y. This is
forward-mode autodiff computed numerically, without building a derivative
graph. Each input needs its own pass, which is why forward mode is a poor
fit for functions with many inputs.

```python
def f(x, y):
    return x * x * y + y + 2

class Dual:
    def __init__(self, value, eps=0.0):
        self.value, self.eps = value, eps

    def __add__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.value + other.value, self.eps + other.eps)

    def __mul__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.value * other.value,
                    self.value * other.eps + self.eps * other.value)

    __radd__, __rmul__ = __add__, __mul__

product = Dual(3, 4) * Dual(5, 7)
print("(3 + 4ε)(5 + 7ε) =", product.value, "+", product.eps, "ε")

result = f(Dual(3, 1), Dual(4))  # seed x: 3 + ε
print("f(3, 4) =", result.value)
print("df/dx =", result.eps)
result = f(Dual(3), Dual(4, 1))  # seed y: 4 + ε
print("df/dy =", result.eps)
```

Expected output: (3 + 4ε)(5 + 7ε) = 15 + 41 ε; f(3, 4) = 42; df/dx = 24.0;
df/dy = 10.0.

## 3. Symbolic forward-mode autodiff on a toy computation graph
Source: ours
Solution: ours

Build a toy computation graph framework with four node classes: Const (a
constant), Var (a named variable with a value), Add, and Mul (each with two
input nodes a and b). Every node has an evaluate() method that returns its
value, and a gradient(var) method that returns a new graph representing the
node's partial derivative with respect to the variable var: that is
forward-mode autodiff, producing a symbolic result. Build the graph of
f(x, y) = x²y + y + 2 with x = 3 and y = 4, and print f, ∂f/∂x, and ∂f/∂y by
evaluating the corresponding graphs. Because the derivatives are graphs
themselves, differentiate them again and print the four second-order
derivatives (8, 6, 6, 0).

### Hints
1. Const stores a value; its evaluate() returns it. Its gradient(var)
   returns Const(0): the derivative of a constant is 0.
2. Var stores a name and a value; its evaluate() returns the value. Its
   gradient(var) returns Const(1) if the node is the very variable we are
   differentiating with respect to (compare with the is operator), and
   Const(0) otherwise.
3. Add stores its two input nodes a and b. evaluate() returns the sum of
   the evaluations of a and b.
4. Add's gradient(var) applies the sum rule: it returns an Add node whose
   inputs are the gradients of a and b.
5. Mul also stores a and b; evaluate() returns the product of their
   evaluations.
6. Mul's gradient(var) applies the product rule, ∂(u·v) = u·∂v + ∂u·v: it
   returns an Add of two Mul nodes, Mul(a, gradient of b) and Mul(gradient
   of a, b).
7. Create x = Var("x", 3.0) and y = Var("y", 4.0), then build f as
   Add(Mul(Mul(x, x), y), Add(y, Const(2))).
8. Get the derivative graphs with f.gradient(x) and f.gradient(y), and print
   the evaluations of f and of both graphs.
9. Call gradient() again on each derivative graph, with respect to x and to
   y, and print the four evaluations.

### Solution
Forward-mode autodiff traverses the graph from the inputs to the output,
building each node's derivative from the derivatives of its inputs: a
constant gives 0, the variable itself gives 1 and any other variable 0, a
sum gives the sum of the derivatives, and a product follows the product
rule. Here the output of gradient() is itself a computation graph (symbolic
differentiation), so it can be evaluated for any x and y, and differentiated
again to get higher-order derivatives; the results are exact, not
approximations.

The downsides: each call handles a single input variable, so n inputs need n
passes; and the derivative graphs are full of useless operations such as
multiplications by 0 or 1 (this code never prunes them), so for complex
functions they can become huge.

```python
class Const:
    def __init__(self, value):
        self.value = value

    def evaluate(self):
        return self.value

    def gradient(self, var):
        return Const(0)

class Var:
    def __init__(self, name, value=0):
        self.name = name
        self.value = value

    def evaluate(self):
        return self.value

    def gradient(self, var):
        return Const(1) if self is var else Const(0)

class Add:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def evaluate(self):
        return self.a.evaluate() + self.b.evaluate()

    def gradient(self, var):
        return Add(self.a.gradient(var), self.b.gradient(var))

class Mul:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def evaluate(self):
        return self.a.evaluate() * self.b.evaluate()

    def gradient(self, var):
        return Add(Mul(self.a, self.b.gradient(var)),
                   Mul(self.a.gradient(var), self.b))

x = Var("x", 3.0)
y = Var("y", 4.0)
f = Add(Mul(Mul(x, x), y), Add(y, Const(2)))  # f(x, y) = x²y + y + 2

dfdx = f.gradient(x)  # 2xy
dfdy = f.gradient(y)  # x² + 1
print("f =", f.evaluate())
print("df/dx =", dfdx.evaluate())
print("df/dy =", dfdy.evaluate())

print("Second derivatives:")
print(dfdx.gradient(x).evaluate(), dfdx.gradient(y).evaluate())  # 2y, 2x
print(dfdy.gradient(x).evaluate(), dfdy.gradient(y).evaluate())  # 2x, 0
```

Expected output: f = 42.0, df/dx = 24.0, df/dy = 10.0, and the second
derivatives 8.0 6.0 on the first row and 6.0 0.0 on the second.

## 4. Reverse-mode autodiff from scratch
Source: ours
Solution: ours

Rewrite the toy computation graph framework for reverse-mode autodiff, the
method PyTorch's autograd uses. The same four node classes (Const, Var, Add,
Mul) get an evaluate() method that also stores the node's value (the forward
pass), and a backpropagate(gradient) method that receives the derivative of
the final output with respect to this node and passes the right amount on to
the node's inputs (the reverse pass). A Var accumulates what it receives in
a gradient attribute. Build f(x, y) = x²y + y + 2 with x = 3 and y = 4, run
one forward pass and one reverse pass, and print f, ∂f/∂x, and ∂f/∂y. Then
check the result against PyTorch's autograd and print its gradients too.

### Starter
```python
import torch
```

### Hints
1. Const stores its value and returns it from evaluate(). Its
   backpropagate(gradient) does nothing: a constant has no inputs and needs
   no gradient.
2. Var stores a name, a value, and a gradient attribute starting at 0.
   evaluate() returns the value.
3. Var's backpropagate(gradient) adds the incoming gradient to its gradient
   attribute. It must accumulate rather than overwrite, because a variable
   used in several places receives one contribution per use.
4. Add stores inputs a and b. Its evaluate() computes the sum of its inputs'
   evaluations, stores it in self.value, and returns it.
5. Add's backpropagate(gradient) passes the incoming gradient unchanged to
   both a and b, since the local derivative of a sum with respect to each
   input is 1.
6. Mul's evaluate() does the same as Add's with a product. Storing the
   inputs' values during the forward pass matters: the reverse pass needs
   them.
7. Mul's backpropagate(gradient) applies the chain rule: a receives the
   incoming gradient times b's value, and b receives the incoming gradient
   times a's value.
8. Create x = Var("x", 3) and y = Var("y", 4) and build f as
   Add(Mul(Mul(x, x), y), Add(y, Const(2))).
9. Forward pass: call f.evaluate() and keep the result.
10. Reverse pass: call f.backpropagate(1.0), since the derivative of the
    output with respect to itself is 1.
11. Print the result, x.gradient, and y.gradient.
12. For the check, create two PyTorch scalar tensors, 3.0 and 4.0, with
    requires_grad=True, compute x * x * y + y + 2, call backward() on it,
    and print the grad of each tensor.

### Solution
Reverse-mode autodiff makes one forward pass, which computes and stores
every node's value, then one reverse pass from the output down, applying the
chain rule: the gradient a node passes to an input is the gradient it
received times its local derivative with respect to that input. A sum passes
the gradient through unchanged; a product multiplies it by the other
factor's stored value. The variable x feeds both inputs of the node x·x and
y feeds two nodes, so their contributions add up: that is why Var
accumulates, and why PyTorch accumulates into grad.

These two passes give every partial derivative at once, however many inputs
there are, which is why reverse mode suits neural networks: many inputs (the
parameters), one output (the loss). The reverse pass reuses values stored
during the forward pass, which is also why training uses more memory than
inference. This mirrors autograd: evaluate() plays the role of running your
code, the node objects are the graph that autograd records as grad_fn nodes,
and backpropagate(1.0) is loss.backward().

```python
import torch

class Const:
    def __init__(self, value):
        self.value = value

    def evaluate(self):
        return self.value

    def backpropagate(self, gradient):
        pass

class Var:
    def __init__(self, name, value=0):
        self.name = name
        self.value = value
        self.gradient = 0

    def evaluate(self):
        return self.value

    def backpropagate(self, gradient):
        self.gradient += gradient

class Add:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def evaluate(self):
        self.value = self.a.evaluate() + self.b.evaluate()
        return self.value

    def backpropagate(self, gradient):
        self.a.backpropagate(gradient)
        self.b.backpropagate(gradient)

class Mul:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def evaluate(self):
        self.value = self.a.evaluate() * self.b.evaluate()
        return self.value

    def backpropagate(self, gradient):
        self.a.backpropagate(gradient * self.b.value)
        self.b.backpropagate(gradient * self.a.value)

x = Var("x", 3)
y = Var("y", 4)
f = Add(Mul(Mul(x, x), y), Add(y, Const(2)))  # f(x, y) = x²y + y + 2

result = f.evaluate()  # forward pass
f.backpropagate(1.0)   # reverse pass
print("f =", result)
print("df/dx =", x.gradient)
print("df/dy =", y.gradient)

x_t = torch.tensor(3.0, requires_grad=True)
y_t = torch.tensor(4.0, requires_grad=True)
f_t = x_t * x_t * y_t + y_t + 2
f_t.backward()
print("autograd:", x_t.grad.item(), y_t.grad.item())
```

Expected output: f = 42, df/dx = 24.0, df/dy = 10.0, and autograd: 24.0 10.0.

## 5. Second-order derivatives with PyTorch's autograd
Source: flashcard a9
Solution: ours

Use PyTorch's autograd to compute all four second-order partial derivatives
of f(x, y) = x²y + y + 2 at (3, 4). First compute ∂f/∂x and ∂f/∂y in a way
that lets you differentiate them again, and print them (24 and 10). Then
differentiate each of them with respect to x and to y, and print the
resulting 2 × 2 matrix of second derivatives. The exact values are 8, 6, 6,
0, but look closely at what autograd returns for the last one.

### Starter
```python
import torch

x = torch.tensor(3.0, requires_grad=True)
y = torch.tensor(4.0, requires_grad=True)
f = x * x * y + y + 2
```

### Hints
1. Don't use backward() here: it accumulates plain numbers into grad. Use
   torch.autograd.grad(output, inputs), which returns the gradients as a
   tuple, one per input.
2. Compute the first derivatives with torch.autograd.grad(f, [x, y],
   create_graph=True). create_graph=True records the gradient computation
   itself as a graph, so the results can be differentiated again. Unpack the
   tuple into dfdx and dfdy and print them.
3. Differentiate dfdx with respect to [x, y] with another call to
   torch.autograd.grad: this gives ∂²f/∂x² and ∂²f/∂x∂y.
4. Do the same for dfdy. This call needs allow_unused=True: ∂f/∂y = x² + 1
   does not depend on y at all, so y is not in its graph, and without the
   flag grad() raises an error. With it, grad() returns None for that input.
5. Print the two rows. The None stands for a derivative of zero.

### Solution
Use torch.autograd.grad(), which returns the gradients instead of
accumulating them into grad, with create_graph=True so that the gradient
computation is itself recorded as a graph you can differentiate again.

Two gotchas. By default a graph is freed once it has been backpropagated
through, so pass retain_graph=True if you need to go through the same graph
again (create_graph=True implies it; here each derivative graph is used only
once, because both inputs are requested in a single call). And if an input
doesn't affect the output (e.g., differentiating ∂f/∂y = x² + 1 with respect
to y), grad() raises an error unless you pass allow_unused=True, in which
case it returns None for that input.

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
y = torch.tensor(4.0, requires_grad=True)
f = x * x * y + y + 2

dfdx, dfdy = torch.autograd.grad(f, [x, y], create_graph=True)
print("df/dx =", dfdx.item(), " df/dy =", dfdy.item())  # 2xy, x² + 1

d2f_dxdx, d2f_dxdy = torch.autograd.grad(dfdx, [x, y])  # 2y, 2x
d2f_dydx, d2f_dydy = torch.autograd.grad(dfdy, [x, y], allow_unused=True)

print("Second derivatives:")
print(d2f_dxdx, d2f_dxdy)
print(d2f_dydx, d2f_dydy)  # 2x, and None since df/dy doesn't depend on y
```

Expected output: df/dx = 24.0 and df/dy = 10.0; then tensor(8.) tensor(6.) on
the first row and tensor(6.) None on the second.
