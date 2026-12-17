# Appendix A — Autodiff

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The book has no exercises for this appendix, so every
card for it is here. The cards that asked for code (5 and 9) moved to
coding_problems.md, so the numbering here has gaps.

Revision: no card was removed (all of them were technical), but the code in
card 2 was replaced by a formula, and card 7 now uses the book's node names
(n1 to n7) so that it matches its figure. New cards are numbered from 101:
101-104 are foundation cards (Type: foundation) that teach what the other
cards rely on, and 105-107 are scenario cards (Type: scenario). The file is
in study order, so card numbers are not in order. Every card ends with a
`### Choices` block for multiple-choice mode, and some have figures (made by
figures/make_figures.py) and formula blocks; the choices and figures were
written by Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. What is a partial derivative, and what is the gradient of a function with several inputs?
Type: foundation

A partial derivative measures how fast a function's output changes when you nudge one input and hold all the others fixed. For f(x, y), ∂f/∂x is the slope of f along the x direction, and ∂f/∂y is the slope along the y direction. To compute one, treat every other variable as if it were a constant and differentiate as usual.

The gradient is the list (vector) of all the partial derivatives, one per input:

```math
∇f(x, y) = (∂f/∂x, ∂f/∂y)
```

For f(x, y) = x²y + y + 2, the gradient is (2xy, x² + 1), which is (24, 10) at the point (3, 4). The gradient points in the direction in which f increases fastest, so gradient descent steps in the opposite direction to reduce a loss. Training a neural network means computing the gradient of the loss with respect to every parameter, which is the job of autodiff (automatic differentiation).

Pages: 1240-1241 (Autodiff; Manual Differentiation)

### Choices
- A partial derivative is the slope of f when all inputs are nudged at once by the same amount; the gradient is the sum of the partial derivatives, a single number.
+ A partial derivative is the slope of f with respect to one input while the others are held fixed; the gradient is the vector of all the partial derivatives.
- A partial derivative is the derivative of a derivative with respect to the same input; the gradient is the vector holding these second-order derivatives, one per input.
- A partial derivative is an approximate slope obtained by nudging one input by a small ε; the gradient is the exact slope you get as ε shrinks to zero.

## 1. Differentiate f(x, y) = x²y + y + 2 by hand, evaluate both partial derivatives at (3, 4), and explain why manual differentiation doesn't scale.

Treat the other variable as a constant and apply the basic rules: the derivative of a constant is 0, the derivative of xⁿ is n·xⁿ⁻¹, the derivative of a sum is the sum of the derivatives, and constant factors carry through.

- ∂f/∂x = y·∂(x²)/∂x + 0 + 0 = 2xy, which is 2·3·4 = 24 at (3, 4).
- ∂f/∂y = x²·∂y/∂y + 1 + 0 = x² + 1, which is 9 + 1 = 10 at (3, 4).

The result is exact and reusable, but for complex functions like a deep network's loss, deriving it by hand is tedious and error-prone, and it would have to be redone every time the model changes. That's why deep learning frameworks compute gradients automatically.

Pages: 1240-1241 (Manual Differentiation)

### Choices
- ∂f/∂x = 2xy = 24 and ∂f/∂y = x² + 1 = 10; the result is only approximate, and that approximation error grows with the size of the function.
- ∂f/∂x = 2xy + 1 = 25 and ∂f/∂y = x² = 9; the result is exact, but each evaluation needs one extra call of f per parameter.
+ ∂f/∂x = 2xy = 24 and ∂f/∂y = x² + 1 = 10; the result is exact, but deriving it by hand for a large model is tedious and error-prone.
- ∂f/∂x = x² + 1 = 10 and ∂f/∂y = 2xy = 24; the result is exact, but it must be stored as a huge computation graph.

## 102. How is the derivative of a function at a point defined?
Type: foundation

The derivative h′(x₀) is the slope of the function h at the point x₀. Precisely, take the straight line through the point at x₀ and a second point on the curve at x₀ + ε (a secant line). Its slope is the change in h divided by the change in x. The derivative is the limit of that slope as the second point gets infinitely close to the first:

```math
h′(x₀) = lim (ε → 0) of (h(x₀ + ε) − h(x₀)) / ε
```

Here ε is the small step in x, the numerator is how much h changed over that step, and the fraction is the secant's slope. In the limit, the secant becomes the tangent line, which just touches the curve at x₀. For example, with h(x) = 4x² + 6, the slope at x₀ = 3 is 24: a step of 0.5 gives a secant slope of 26, a step of 0.00001 gives about 24.00004, and the limit is exactly 24.

Pages: 1241 (Finite Difference Approximation)

### Choices
- It is the slope of the secant line through x₀ and x₀ + ε for a small fixed step such as ε = 0.00001, which is why derivatives are always slightly approximate.
- It is the limit, as ε goes to 0, of (h(x₀ + ε) − h(x₀)) × ε: the change in h over a tiny step, multiplied by the step size.
- It is the limit, as ε goes to 0, of h(x₀ + ε) / ε: the value of the function just after x₀, divided by the size of the step taken.
+ It is the limit, as ε goes to 0, of (h(x₀ + ε) − h(x₀)) / ε: the slope of a secant line as its second point approaches x₀.

## 2. How does finite difference approximation compute a gradient, and what are its drawbacks and its main practical use?

It takes the definition of the derivative but, instead of taking the limit, plugs in a tiny fixed ε (this formula is called Newton's difference quotient). For each input in turn, nudge that input by ε, see how much the output moved, and divide by ε:

```math
∂f/∂x(x, y) ≈ (f(x + ε, y) − f(x, y)) / ε
∂f/∂y(x, y) ≈ (f(x, y + ε) − f(x, y)) / ε
```

Figure: finite_difference.svg | Left: the secant slope approaches the tangent slope (24) as ε shrinks. Right: the error is smallest for a moderate ε

Drawbacks:
- It's approximate. For f(x, y) = x²y + y + 2 at (3, 4) with ε = 0.00001, ∂f/∂x comes out as about 24.00004 instead of 24. A finite ε leaves an error, while a much tinier ε amplifies floating-point rounding errors.
- It's slow: n parameters need n + 1 evaluations of f (one baseline plus one per nudged input), so 1,000 parameters need at least 1,001 calls. That's hopeless for networks with millions of parameters.

Its main use: it's trivial to implement, so it's a great way to check gradients computed by other methods. If they disagree, the other method is probably buggy.

Pages: 1241-1242 (Finite Difference Approximation)

### Choices
+ It nudges each input by a tiny ε and divides the change in f by ε; it is approximate and needs n + 1 evaluations for n inputs, so it mainly serves to check other methods.
- It nudges each input by a tiny ε and divides the change in f by ε; it is exact and needs only two evaluations whatever the number of inputs, so it is used for training.
- It evaluates f once on numbers of the form a + bε with ε² = 0; it is exact but needs one pass per input, so it mainly suits functions that have few inputs.
- It applies the rules of calculus to produce a formula for each partial derivative; it is exact but tedious and error-prone, so it mainly serves for very small functions.

## 103. What is a computation graph?
Type: foundation

A computation graph is a function broken down into its elementary steps and drawn as a graph. Each node is either an input (a variable or a constant, called a leaf node) or one simple operation such as an addition or a multiplication. Each arrow says which values feed which operation. Evaluating the function means computing the nodes in order, from the inputs to the output: this is a forward pass.

For example, f(x, y) = x²y + y + 2 becomes: n1 = x, n2 = y, n3 = 2 (the leaves), then n4 = n1 × n1, n5 = n4 × n2, n6 = n2 + n3, and the output n7 = n5 + n6. At x = 3 and y = 4, the forward pass gives n4 = 9, n5 = 36, n6 = 6 and n7 = 42.

Figure: computation_graph.svg | The computation graph of f(x, y) = x²y + y + 2, with the value of each node at x = 3, y = 4

Why it matters: every node is so simple that its derivative is known from a basic rule. Autodiff (automatic differentiation) computes the derivative of the whole function by combining these small local derivatives along the graph.

Pages: 1242-1244, 1248-1249 (Forward-Mode Autodiff; Reverse-Mode Autodiff)

### Choices
- It is a plot of a function's output against one of its inputs, on which the derivative at a point can be read off as the slope of the tangent line.
- It is a diagram of a neural network's layers, where each node is a neuron and each arrow is a trainable weight that the optimizer updates at each step.
- It is the list of all the partial derivatives of a function, one per input, stored in the same order in which the inputs appear in the function.
+ It is a function drawn as a graph whose nodes are inputs or elementary operations and whose arrows show which values feed each operation, evaluated from inputs to output.

## 3. Walk through forward-mode autodiff on the computation graph of g(x, y) = 5 + xy to get ∂g/∂x. What kind of result does it produce?

Forward-mode autodiff traverses the computation graph from the inputs to the output, building each node's derivative from the derivatives of the nodes that feed it:

1. Leaves: the constant 5 gives 0, x gives ∂x/∂x = 1, and y gives ∂y/∂x = 0.
2. Product node x·y: the product rule ∂(u·v)/∂x = u·∂v/∂x + v·∂u/∂x gives x·0 + y·1.
3. Sum node: the derivative of a sum is the sum of the derivatives, so ∂g/∂x = 0 + (x·0 + y·1).

After pruning the useless operations (adding 0, multiplying by 0 or 1), this simplifies to ∂g/∂x = y.

Done this way, the output is itself a computation graph: a formula for the derivative. This is called symbolic differentiation. You can evaluate that graph for any x and y, and run forward-mode autodiff on it again to get higher-order derivatives (derivatives of derivatives). The downside is that for complex functions the derivative graph can become huge and hard to simplify, which hurts performance.

Pages: 1242-1245 (Forward-Mode Autodiff)

### Choices
- It walks the graph from the output down to the inputs with the chain rule and returns the numbers ∂g/∂x and ∂g/∂y at one point, both in a single reverse pass.
+ It walks the graph from inputs to output applying a derivative rule at each node, and produces a new graph for ∂g/∂x, here 0 + (x·0 + y·1), which simplifies to y.
- It walks the graph from inputs to output applying a derivative rule at each node, and produces a new graph for ∂g/∂x, here 0 + (x·1 + y·0), which simplifies to x.
- It evaluates g twice, at (x, y) and at (x + ε, y), and produces a number that approximates ∂g/∂x at that one point, with a small error that depends on ε.

## 4. What are dual numbers, and how do they give you both f(3, 4) and ∂f/∂x(3, 4) in one pass for f(x, y) = x²y + y + 2?

A dual number has the form a + bε, where a and b are ordinary numbers and ε is an infinitesimal such that ε² = 0 (though ε ≠ 0). In memory it's just the pair (a, b). The arithmetic follows from ε² = 0:

```math
(a + bε) + (c + dε) = (a + c) + (b + d)ε
(a + bε) × (c + dε) = ac + (ad + bc)ε
h(a + bε) = h(a) + b·h′(a)·ε
```

The last line is the key property: evaluating h(a + ε) yields both the value h(a) (the ordinary part) and the derivative h′(a) (the coefficient of ε).

For ∂f/∂x at (3, 4), evaluate f(3 + ε, 4):
- x² = (3 + ε)² = 9 + 6ε
- x²y = (9 + 6ε)·4 = 36 + 24ε
- x²y + y + 2 = 42 + 24ε

So f(3, 4) = 42 and ∂f/∂x(3, 4) = 24. This is forward-mode autodiff computed numerically (on the fly, with numbers), without building a derivative graph. ∂f/∂y needs a second pass: f(3, 4 + ε) = 42 + 10ε.

Figure: dual_numbers_forward.svg | One forward pass with x = 3 + ε carries the value and the derivative with respect to x through every node

Pages: 1245-1248 (Forward-Mode Autodiff)

### Choices
- Numbers a + bε with ε a tiny float such as 0.00001; f(3 + ε, 4) minus f(3, 4), divided by ε, gives about 24.00004, close to ∂f/∂x.
- Numbers a + bε with ε² = −1; evaluating f(3 + ε, 4) gives 42 + 24ε, whose first part is f(3, 4) and whose ε coefficient is ∂f/∂x.
- Numbers a + bε with ε² = 0; evaluating f(3 + ε, 4 + ε) gives 42 + 34ε, and the ε coefficient holds ∂f/∂x and ∂f/∂y separately in a single pass.
+ Numbers a + bε with ε² = 0; evaluating f(3 + ε, 4) gives 42 + 24ε, whose first part is f(3, 4) and whose ε coefficient is ∂f/∂x.

## 104. What is the chain rule, and why is it the core of autodiff?
Type: foundation

The chain rule says how to differentiate a function of a function. If f depends on x only through an intermediate value n, then the effect of x on f is the effect of x on n times the effect of n on f:

```math
∂f/∂x = ∂f/∂n × ∂n/∂x
```

Here ∂n/∂x is how much n moves when x is nudged, and ∂f/∂n is how much f moves when n is nudged. Example: n = x² and f = 4n. Then ∂n/∂x = 2x and ∂f/∂n = 4, so ∂f/∂x = 4 × 2x = 8x.

Through a longer chain of intermediate values, the rule gives a product with one factor per step. If x reaches f through several paths (it feeds more than one node), the contributions of the paths are added.

It is the core of autodiff (automatic differentiation) because a computation graph is exactly such a chain of simple steps: each node's local derivative is known from a basic rule, and the chain rule multiplies these local derivatives together to get the derivative of the whole function.

Pages: 1250 (Reverse-Mode Autodiff)

### Choices
- It says the derivative of a product u × v is u × ∂v/∂x + v × ∂u/∂x, which lets autodiff handle each multiplication node of a computation graph.
+ It says ∂f/∂x = ∂f/∂n × ∂n/∂x when f depends on x through n, which lets autodiff multiply simple local derivatives along the computation graph.
- It says ∂f/∂x = ∂f/∂n + ∂n/∂x when f depends on x through n, which lets autodiff add up simple local derivatives along the computation graph.
- It says the derivative of a sum of functions is the sum of their derivatives, which lets autodiff treat each path through the computation graph separately.

## 7. Walk through reverse-mode autodiff by hand for f(x, y) = x²y + y + 2 at x = 3, y = 4.

Reverse-mode autodiff makes two passes over the computation graph. Name the nodes as the book does: n1 = x, n2 = y, n3 = 2, n4 = n1 × n1, n5 = n4 × n2, n6 = n2 + n3, and the output f = n7 = n5 + n6.

Forward pass (inputs to output; compute and keep every node's value): n4 = 9, n5 = 36, n6 = 6, n7 = 42.

Reverse pass (output down to the inputs), applying the chain rule ∂f/∂node = ∂f/∂parent × ∂parent/∂node at every node, where the parent is the node it feeds:
- ∂f/∂n7 = 1, since f is n7
- ∂f/∂n5 = 1 and ∂f/∂n6 = 1, since a sum passes the gradient through unchanged
- ∂f/∂n4 = ∂f/∂n5 × n2 = 1 × 4 = 4, since n5 = n4 × n2
- ∂f/∂y = ∂f/∂n5 × n4 + ∂f/∂n6 × 1 = 9 + 1 = 10, because y feeds two nodes and their contributions add up
- ∂f/∂x = ∂f/∂n4 × (n1 + n1) = 4 × 6 = 24, because x feeds n4 twice

Figure: reverse_mode_graph.svg | The reverse pass: each node's gradient is its parent's gradient times a local derivative, using values stored by the forward pass

These two passes give every partial derivative, however many inputs there are. Notice that the reverse pass reused values stored during the forward pass (n1, n2 and n4).

Pages: 1248-1250 (Reverse-Mode Autodiff)

### Choices
- A forward pass computes the node values (9, 36, 6, 42); then one reverse pass per input applies the chain rule, giving ∂f/∂x = 24 first and ∂f/∂y = 10 second.
- A forward pass with x = 3 + ε gives 42 + 24ε, so ∂f/∂x = 24; a second forward pass with y = 4 + ε gives 42 + 10ε, so ∂f/∂y = 10.
+ A forward pass computes and stores the node values (9, 36, 6, 42); then one pass from the output down applies the chain rule, giving ∂f/∂x = 24 and ∂f/∂y = 10.
- A forward pass computes the node values (9, 36, 6, 42); then one pass from the output down applies the chain rule, giving ∂f/∂x = 24 and ∂f/∂y = 9, since y's two paths are averaged.

## 6. How many passes or function evaluations do finite differences, forward-mode, and reverse-mode autodiff need for the gradient of a loss with n parameters, and why?

- Finite differences: n + 1 evaluations of the function, and the result is only approximate.
- Forward mode: n passes through the graph, because each pass (seeding one input with ε) yields the derivatives with respect to a single input. Exact, but 1,000 parameters means 1,000 passes.
- Reverse mode: one forward pass plus one reverse pass per output, whatever n is. A loss is a single output, so two passes give the whole gradient.

Figure: passes_vs_inputs.svg | Finite differences and forward mode cost grows with the number of inputs; reverse mode needs two passes for one output

The chain rule explains the asymmetry. Along a chain x → s₁ → s₂ → … → z, the derivative is a product of local factors:

```math
∂z/∂x = ∂s₁/∂x × ∂s₂/∂s₁ × … × ∂z/∂sₙ
```

Forward mode multiplies these factors starting from the input side, so it must start over for each input. Reverse mode starts from the output side, so the output-side factors are computed once and shared by all the inputs. With few inputs and many outputs, forward mode is cheaper; neural networks have many inputs (the parameters) and one output (the loss), hence reverse mode.

Pages: 1242, 1248, 1250 (Finite Difference Approximation; Forward-Mode Autodiff; Reverse-Mode Autodiff)

### Choices
- Finite differences need 2 evaluations, forward mode needs n passes, and reverse mode needs n + 1 passes, because reverse mode must go back once from the loss to each parameter.
- Finite differences need n + 1 evaluations, forward mode needs 2 passes, and reverse mode needs n passes, because forward mode shares its work across all the inputs.
- Finite differences need n + 1 evaluations and forward and reverse mode both need 2 passes, because both autodiff modes apply the chain rule over the same graph.
+ Finite differences need n + 1 evaluations, forward mode needs n passes (one per input), and reverse mode needs 2 passes (one forward, one reverse per output), sharing output-side work.

## 8. How does PyTorch's autograd map onto reverse-mode autodiff: what plays the role of the graph, the forward pass, and the reverse pass?

Autograd is PyTorch's implementation of reverse-mode autodiff (automatic differentiation).

- The graph: built on the fly as operations run. Every tensor computed from tensors with requires_grad=True gets a grad_fn attribute, an operation-specific object (e.g., MulBackward0) that knows how to send gradients backward through that operation, linked to the grad_fn of its inputs. Gradients are computed for the leaves created with requires_grad=True (typically the model parameters).
- The forward pass: simply running your code. Each grad_fn also saves whatever its local derivative will need (e.g., both factors of a product).
- The reverse pass: loss.backward() walks the graph from the loss back to the leaves, applying the chain rule at each node, summing contributions when a tensor was used several times, and adding the results into each leaf's .grad attribute.

A fresh graph is recorded on every forward pass, containing only the operations that actually ran, so Python loops and conditionals just work. Autodiff also copes with functions that aren't differentiable everywhere, as long as they're differentiable at the points where you evaluate them.

Pages: 543-544, 1250-1251 (Autograd; Reverse-Mode Autodiff)

### Choices
- The graph is compiled once from the model's definition before training; running the model fills in the values, and loss.backward() then nudges each parameter by ε to measure its effect.
+ The graph is recorded on the fly through grad_fn objects as your code runs (the forward pass), and loss.backward() walks it from the loss to the leaves, filling in .grad.
- The graph is recorded on the fly through grad_fn objects as your code runs, and loss.backward() replays it from the leaves to the loss once per parameter, filling in .grad.
- The graph is recorded on the fly as your code runs, and loss.backward() returns a new symbolic graph for the derivative, which the optimizer then evaluates to fill in .grad.

## 10. Why does reverse-mode autodiff make training use much more memory than inference, and how can you trade computation for memory?

The reverse pass needs values from the forward pass: for instance, the derivative of u·v with respect to u is v. So every intermediate result that a backward step depends on (such as each layer's activations, meaning its outputs) must be kept until the reverse pass has used it, whereas inference can discard each activation once the next layer has consumed it. That's also why inference should run under torch.no_grad() or torch.inference_mode(): no graph is recorded, so nothing extra is kept.

With deep networks and large inputs, these stored values can exhaust GPU memory. Besides shrinking the model or the batch, you can offload them to CPU RAM, or keep only some of them (e.g., every other layer's) and recompute the missing ones from the nearest stored value during the reverse pass. This gradient (or activation) checkpointing trades extra computation for memory; PyTorch provides it in torch.utils.checkpoint.

Pages: 552, 750-751, 1250 (Linear Regression Using Tensors and Autograd; GPU RAM Requirements: Inference Versus Training; Reverse-Mode Autodiff)

### Choices
- Training needs one forward pass per parameter, and each pass keeps its own copy of the activations; gradient checkpointing saves memory by running these passes one after another.
- The reverse pass stores one gradient for every parameter, which doubles the size of the model; gradient checkpointing saves memory by writing those gradients to disk between steps.
+ The reverse pass needs the intermediate values of the forward pass, so they must all be kept; gradient checkpointing keeps only some and recomputes the rest, trading time for memory.
- The forward pass builds a symbolic graph of the derivative, which can grow huge; gradient checkpointing saves memory by pruning and simplifying that graph, trading time for memory.

## 105. You wrote the backward pass of a custom operation by hand. For f(x, y) = x²y + y + 2 at (3, 4), it reports ∂f/∂x = 12 and ∂f/∂y = 10. How do you check it, and what is the likely bug?
Type: scenario

Check it against a finite difference approximation, which is slow and approximate but so simple that it is hard to get wrong.

1. Evaluate f at the point, then nudge one input by a small ε (say 0.00001) and evaluate again: (f(3 + ε, 4) − f(3, 4)) / ε ≈ 24.00004, and (f(3, 4 + ε) − f(3, 4)) / ε ≈ 10.0000000003.
2. Compare. Finite differences are never exact, so don't expect equality: 10 versus 10.0000000003 is agreement. But 12 versus 24.00004 is a factor of 2, far beyond approximation error, so the hand-written ∂f/∂x is wrong.
3. Locate the bug. A gradient that is exactly half the right value points at the node x × x: x feeds that product twice, and the contributions of both uses must be added (4 × 3 + 4 × 3 = 24). Sending the gradient to only one operand gives 4 × 3 = 12.

This gradient check costs n + 1 evaluations for n inputs, so run it on a small example, never during real training.

Pages: 1242, 1250 (Finite Difference Approximation; Reverse-Mode Autodiff)

### Choices
- Compare with finite differences: 24.00004 does not equal 24 exactly either, so finite differences cannot settle it; re-derive the formula by hand and trust that derivation instead.
- Compare with forward-mode dual numbers: they give 42 + 12ε, which confirms the value 12, so the error must be in the function f itself and not in the backward pass.
- Compare with finite differences: about 24 for ∂f/∂x, so 12 is wrong; the backward pass probably multiplied by the local derivative where it should have added it at the sum node.
+ Compare with finite differences: about 24 for ∂f/∂x, so 12 is wrong; the backward pass probably counted only one of the two uses of x in x × x.

## 106. A colleague wants to train a network with 1 million parameters using forward-mode autodiff with dual numbers, because it is exact and stores no intermediate values. What is wrong with this plan?
Type: scenario

The accuracy argument is right, and so is the memory argument: a dual-number pass carries each derivative along with its value, so nothing has to be kept for a later pass. The problem is the cost.

1. One forward-mode pass seeds a single input with ε and yields the derivative of the output with respect to that one input only.
2. The gradient of the loss needs the derivative with respect to every parameter, so it takes 1 million passes through the graph per training step.
3. Reverse-mode autodiff gets the same exact gradient in 2 passes (one forward, one reverse), because there is a single output, the loss. That is about 500,000 times less work per step.

So forward mode has the same flaw as finite differences when there are many inputs and few outputs: its cost grows with the number of inputs. The price reverse mode pays is memory, since the forward pass's intermediate values must be kept for the reverse pass. If memory is the real worry, the fix is a smaller batch or gradient checkpointing, not forward mode.

Pages: 1248, 1250 (Forward-Mode Autodiff; Reverse-Mode Autodiff)

### Choices
- Forward mode is only approximate, like finite differences, so the errors of a million partial derivatives would add up and gradient descent would fail to converge.
+ Each forward-mode pass gives the derivative with respect to one input, so a million parameters need a million passes per step, where reverse mode needs two.
- Each forward-mode pass gives the derivatives of one output, so the plan works for a single loss, but it would need a million passes if there were a million outputs.
- Forward mode must build a symbolic derivative graph for every parameter, so the memory it needs would be far larger than what reverse mode stores for its reverse pass.

## 107. You need all the partial derivatives of a function with 3 inputs and 1,000 outputs. Which autodiff mode is cheaper, and how many passes does each need?
Type: scenario

Forward mode is cheaper here. Count the passes through the computation graph:

- Forward mode: one pass per input. Each pass seeds one input (for example with a dual number x + ε) and delivers the derivative of every output with respect to that input. That's 3 passes for the full table of 3 × 1,000 partial derivatives.
- Reverse mode: one forward pass, then one reverse pass per output. Each reverse pass starts from one output and delivers its derivatives with respect to every input. That's 1 + 1,000 = 1,001 passes.

The rule of thumb: forward mode's cost grows with the number of inputs, reverse mode's with the number of outputs. Pick the mode that matches the smaller side. Neural network training is the opposite extreme (millions of inputs, one loss), which is why PyTorch implements reverse mode. In both modes the result is exact, unlike finite differences, which would need 4 evaluations here and give approximate values.

Pages: 1248, 1250 (Forward-Mode Autodiff; Reverse-Mode Autodiff)

### Choices
- Reverse mode: it always needs just 2 passes whatever the function's shape, while forward mode needs one pass per input, so 3 passes here.
- Reverse mode: it needs 1 forward pass plus 3 reverse passes (one per input), while forward mode needs one pass per output, so 1,000 passes here.
+ Forward mode: it needs one pass per input, so 3 passes, while reverse mode needs 1 forward pass plus one reverse pass per output, so 1,001 passes.
- Forward mode: it needs one pass per input-output pair, so 3,000 passes, while reverse mode needs one pass per output for each input, so 3,001 passes.
