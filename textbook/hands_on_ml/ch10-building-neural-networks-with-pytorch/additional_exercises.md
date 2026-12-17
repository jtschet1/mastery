# Chapter 10 — Building Neural Networks with PyTorch

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md. The cards that asked for code (2 to 7) moved to
coding_problems.md, so the numbering here has gaps.

Revision: no card was removed here. Card 8 used to show a code listing; it
now explains the same idea in words (cards are theory only). New cards are
numbered from 101 upward. They cover the concepts behind PyTorch in plain
English, never asking for code: cards marked "Type: foundation" teach the
ideas the other cards (and the book's exercises) build on, and each sits
before the first card that needs it, so file order is study order. Cards
marked "Type: scenario" (120 to 125) are situations from practice to
diagnose. Every card now ends with a "Choices" block for multiple-choice
mode, and some have figures (drawn by figures/make_figures.py) and formula
blocks. All of that is Claude's, like the rest of this file.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. What is a PyTorch tensor, and how does it differ from a NumPy array?
Type: foundation

A tensor is PyTorch's core data structure: a multidimensional array of numbers used for numerical computation. Like a NumPy array, it has:

- a shape (for example [2, 3] for 2 rows and 3 columns),
- a single data type for all its items (floats, integers, booleans or complex numbers; strings and objects are not supported),
- NumPy-style indexing, itemwise arithmetic, and functions such as exp, mean, max and matrix multiplication.

It adds two things a NumPy array lacks:

1. It can live on a GPU or another hardware accelerator, where large operations run much faster.
2. It supports automatic differentiation: PyTorch can record the operations applied to it and compute gradients through them.

Every neural network in PyTorch takes tensors as input and returns tensors, the way Scikit-Learn models take and return NumPy arrays. One practical difference: PyTorch's default float precision is 32 bits, NumPy's is 64 bits.

Pages: 534-536 (PyTorch Fundamentals; PyTorch Tensors)

### Choices
- A multidimensional array like a NumPy array, which can additionally hold strings and arbitrary Python objects, and which uses 64-bit floats by default.
+ A multidimensional array with a shape and a single data type, like a NumPy array, which can also live on a GPU and supports automatic differentiation.
- A tensor registered as a trainable part of a model, so that the model's parameters() method returns it and an optimizer can update it.
- An object that reports how many samples it holds and returns the sample at a given index, so that mini-batches can be drawn from it.

## 1. When moving data between NumPy and PyTorch, what dtype and memory-sharing gotchas should you watch for?

- NumPy floats default to 64 bits, PyTorch's to 32 bits, which is plenty for neural nets, uses half the RAM and speeds up computation. torch.tensor(array) keeps a float64 array's dtype (data type), which wastes memory and time and clashes with a model's float32 weights (you get a dtype mismatch error). Pass dtype=torch.float32, or use torch.FloatTensor(array), which converts to 32 bits.
- torch.tensor() and torch.FloatTensor() copy the data. torch.from_numpy(array) creates a CPU tensor that shares the array's memory: no copy, but modifying one modifies the other.
- Going the other way, tensor.numpy() only works on a CPU tensor that doesn't require gradients, so the general form is tensor.detach().cpu().numpy(): cut the tensor loose from gradient tracking, bring it to the CPU, then convert.

Pages: 536-537 (PyTorch Tensors)

### Choices
- NumPy floats default to 32 bits and PyTorch's to 64, so convert to float64; torch.tensor() shares the array's memory while torch.from_numpy() copies it; numpy() also works on GPU tensors.
- NumPy and PyTorch both default to 64-bit floats, so no conversion is needed; torch.tensor() and torch.from_numpy() both copy the data; numpy() needs a tensor that requires gradients.
+ NumPy floats default to 64 bits and PyTorch's to 32, so convert to float32; torch.tensor() copies the array while torch.from_numpy() shares its memory; numpy() needs a detached CPU tensor.
- NumPy floats default to 64 bits and PyTorch's to 32, but PyTorch converts them silently; torch.FloatTensor() shares the array's memory; numpy() moves the tensor to the CPU by itself.

## 102. What does it mean that a tensor lives on a device, and when does a GPU actually make things faster?
Type: foundation

Every tensor is stored in the memory of one device: the CPU ("cpu"), an Nvidia GPU ("cuda"), Apple silicon ("mps"), and so on. Its device attribute says which. You place a tensor by creating it there or by copying it with to(device).

Three consequences:

1. An operation on GPU tensors runs on the GPU, and its result also lives on the GPU. So a chain of operations can stay there without copying anything back and forth.
2. A model's parameters are tensors too. Moving the model moves all its parameters, and every batch fed to it must be copied to the same device.
3. Copying data between devices is slow compared with computing, and is often the bottleneck. For a shallow model, feeding data to the GPU can cost more than the computation itself.

Why a GPU is fast: it splits a large operation into many small pieces and runs them in parallel on thousands of cores. In the book's test, multiplying 1000 × 1000 matrices was about 29 times faster on a free Colab GPU than on the CPU, but only about 2 times faster for 100 × 100 matrices: a small task cannot be split into many pieces. For many tiny operations, the CPU can even win.

Pages: 540-542 (Hardware Acceleration)

### Choices
- Each tensor lives on all available devices at once and PyTorch picks the fastest one per operation, so transfers cost nothing and small operations gain the most from a GPU.
- Tensors always live in CPU memory and the GPU is used only inside backward(), so moving a model to the GPU speeds up its gradients but not its predictions.
- Each tensor is stored on one device; operations that mix CPU and GPU tensors are moved to the GPU automatically, and the speedup is the same whatever the operation's size.
+ Each tensor is stored on one device; operations on GPU tensors run there and keep results there, transfers between devices are costly, and the speedup is large only for large operations.

## 103. What is autograd, and how does PyTorch use a computation graph to get gradients?
Type: foundation

Autograd (automatic gradients) is PyTorch's implementation of reverse-mode automatic differentiation: it computes exact derivatives of a result with respect to the tensors it was computed from.

How it works:

1. You mark a tensor as a variable to differentiate with respect to by creating it with requires_grad=True.
2. From then on PyTorch records every operation that involves it. Each result carries a grad_fn attribute naming the operation that produced it and knowing how to pass gradients back through it. These links form the computation graph.
3. Calling backward() on the final result walks the graph in reverse, applying the chain rule at each operation, back to the tensors you marked.
4. Each of those tensors now holds, in its grad attribute, the derivative of the result with respect to itself.

Figure: computation_graph.svg | Forward pass records the graph; backward() sends gradients back to the leaf tensors

Smallest example: x = 5 with requires_grad=True, f = x². Then f is 25, and after f.backward(), x.grad is 10, which is the derivative 2x at x = 5.

In training, the final result is the loss and the marked tensors are the model's weights and biases, so one backward() call gives every parameter's gradient.

Pages: 542-544 (Autograd)

### Choices
- PyTorch's optimizer: it subtracts the learning rate times the gradient from every parameter, and then resets all the gradients to zero for the next step.
- PyTorch's numerical differentiation: backward() nudges each tensor by a tiny amount, reruns the computation, and measures how much the result changed.
+ PyTorch's reverse-mode autodiff: operations on tensors that require gradients are recorded in a graph, and backward() walks it in reverse to fill each such tensor's grad attribute.
- PyTorch's model compiler: it parses the Python code of a model and converts it into a static graph that is optimized before any data flows through it.

## 104. What is a leaf tensor, and why does the distinction matter?
Type: foundation

In a computation graph, a leaf tensor is one that was created directly by you (or by a module, as a parameter) rather than computed from other tracked tensors. The graph starts at the leaves. Model weights and biases are leaves; so is x in x = torch.tensor(5.0, requires_grad=True).

A non-leaf (intermediate) tensor is the result of an operation on tracked tensors, such as f = x² or v = u + 1. It has a grad_fn pointing at the operation that created it.

Why it matters:

- backward() propagates gradients from the result all the way back to the leaves, and it is the leaves that require gradients whose grad attribute gets filled. Those are the values gradient descent updates.
- You cannot apply an in-place operation to a leaf that requires gradients while tracking is on: PyTorch raises a RuntimeError, because an in-place change would turn the leaf into a computed result with nowhere to record that. This is why parameter updates happen inside a no_grad() block.
- Intermediate tensors can sometimes be modified in place, depending on whether the backward pass needs their old value.

Pages: 543, 546 (Autograd)

### Choices
- A tensor produced by an operation on tracked tensors, carrying a grad_fn; backward() stores gradients only in these, and none of them can ever be modified in place.
+ A tensor created directly rather than computed from tracked tensors, such as a model parameter; backward() fills the leaves' grad attributes, and such a leaf cannot be modified in place while tracked.
- A tensor cut out of the computation graph, with requires_grad=False, that shares memory with the tensor it came from; gradients never flow through it.
- The final scalar of a computation, such as the loss; backward() must be called on it, and its own grad attribute then holds the gradients of all the parameters.

## 105. Why must gradients be zeroed at every training iteration in PyTorch?
Type: foundation

Because backward() does not replace the stored gradients: it adds to them. Each call accumulates the newly computed gradient into the grad attribute of every tensor that was used. If you call backward() on two results that both used a variable v, v.grad ends up as the sum of the two gradients. (Other frameworks, such as TensorFlow or JAX, simply return the gradients instead.)

In a training loop this means: after iteration 1, grad holds gradient 1. If you don't reset it, after iteration 2 it holds gradient 1 + gradient 2, then the sum of three, and so on. The gradient descent step then uses the sum of all past gradients instead of the current one, so the updates are wrong and usually far too big.

Figure: gradient_accumulation.svg | Minimizing x² by gradient descent, with and without zeroing the gradient

There is no error message, only poor results (and perhaps infinite or NaN values), which makes this bug hard to spot. So each iteration must zero the gradients, either after the update or just before the next backward pass: by hand with grad.zero_() on each parameter, or with the optimizer's zero_grad().

Pages: 544-546 (Autograd)

### Choices
- backward() overwrites each grad attribute, so zeroing only frees memory; skipping it makes training a little slower but produces exactly the same updates.
- backward() raises an error whenever a grad attribute is not zero, so zeroing the gradients is what allows the next backward pass to run at all.
- The optimizer step leaves the parameters holding stale values, and zeroing the gradients is the operation that writes the updated values into them.
+ backward() adds new gradients to those already stored, so without zeroing, each step would use the sum of all past gradients and the updates would be silently wrong.

## 106. Why does the gradient descent update have to run with gradient tracking switched off, and how do no_grad() and detach() differ?
Type: foundation

The update w ← w − η × w.grad is bookkeeping, not part of the model's computation. If it were tracked, PyTorch would try to record the update itself in the computation graph, and since the update modifies a leaf tensor in place, it raises an error instead. So the update must be hidden from autograd.

Two tools do that:

- torch.no_grad() is a context: inside the block, no operation is recorded, whichever tensors are involved. It is the usual choice for the gradient descent step and for inference (making predictions), where skipping the graph also saves memory and time.
- detach() is a method on one tensor: it returns a new tensor that is cut off from the graph (requires_grad=False) but points to the same data in memory. Updating the detached tensor therefore updates the original. It is handy when one particular value should be used without gradients flowing through it, for example for logging or evaluation, or for fine control over which operations contribute to the gradients.

The third way to compute without autograd is simply to use tensors that don't require gradients, which is the default. Zeroing a gradient needs no special context, because gradient tensors themselves don't require gradients. An optimizer's step() and zero_grad() handle all of this internally.

Pages: 544-545, 552, 556 (Autograd; Linear Regression Using Tensors and Autograd; Linear Regression Using PyTorch’s High-Level API)

### Choices
- The update would otherwise reset the gradients to zero; no_grad() copies the tensors to the CPU for the duration of the block, while detach() makes an independent copy with its own memory.
- The update would otherwise run on the wrong device; no_grad() switches layers such as dropout to their evaluation behaviour, while detach() removes a parameter from the optimizer.
+ The update is not part of the model's computation and modifies tracked leaves in place, which is refused; no_grad() stops tracking for a whole block, while detach() gives one untracked tensor sharing the same memory.
- The update needs gradients of gradients, which tracking forbids; no_grad() deletes the grad attributes for the block, while detach() permanently sets requires_grad=False on the original tensor.

## 107. What does autograd save during the forward pass, and why does that decide which in-place operations are safe?
Type: foundation

To compute a gradient during the backward pass, each operation needs some value from the forward pass, and which value depends on its derivative. So each operation saves exactly what its derivative needs:

- Its output: exp, relu, sigmoid, sqrt, tan, tanh. The derivative of exp(x) is exp(x) itself, so keeping the output is enough.
- Its input: abs, cos, log, sin, square. The derivative of cos(x) is −sin(x), which needs x; and abs must know the sign of its input, which its output has lost.
- Both: max, min, norm, prod, std.
- Neither: ceil, floor, mean, round, sum. The derivative of floor is zero everywhere, and that of sum is always 1, so no values are needed.

An in-place operation overwrites a tensor's values. If that tensor was saved for the backward pass, the gradient can no longer be computed, and backward() raises a RuntimeError saying a variable needed for gradient computation was modified by an in-place operation.

Example: z = t.exp() followed by the in-place z += 1 fails at backward(), because exp saved its output z. Replace exp with cos and it works, because cos saved its input t, which was not touched. The fix in the first case is z = z + 1, which creates a new tensor and leaves the saved one intact.

Practical rule: write models without in-place operations first; convert costly ones later if memory matters, checking the outputs are unchanged.

Pages: 546-548 (Autograd)

### Choices
+ Each operation saves what its derivative needs: its output (exp), its input (cos), both, or neither; overwriting a saved tensor in place makes backward() fail.
- Every operation saves a private copy of both its input and its output, so in-place changes are always safe; they are discouraged only because they run slower.
- No operation saves anything, since backward() reruns the forward pass to recompute what it needs; in-place changes therefore fail only on tensors stored on the GPU.
- Each operation saves only its input and never its output, so modifying the output of any operation in place is always safe for the backward pass.

## 108. What does it mean that PyTorch uses dynamic computation graphs (define-by-run)?

It means there is no fixed graph declared in advance. PyTorch builds a new computation graph on the fly during each forward pass, as the operations are actually executed, and uses it for that backward pass.

Consequences:

- The model is ordinary Python code. A forward pass can contain loops and conditionals, and can take a different path for different inputs; whatever ran is what gets recorded and differentiated.
- Debugging is direct: you can print intermediate tensors or step through with a debugger, because values exist as soon as each line runs.

The contrast is a static graph, the model of early TensorFlow: you first describe the whole computation as a graph, then run data through it. That is fast and easy to deploy, but harder to write and debug.

The price of dynamism shows up when exporting a model. Tracing a model (running it once on sample data and recording the operations) captures only the branch that happened to run and unrolls loops, which is why scripting and torch.compile() exist for models with control flow.

Pages: 533, 544, 598 (Building Neural Networks with PyTorch; Autograd; Compiling and Optimizing a PyTorch Model)

### Choices
- The computation graph is declared and compiled once before any data flows through it, which makes models fast and portable, at the price of being harder to write and debug.
- The computation graph is captured by running the model once on sample data and recording the operations, and that recording is then reused for every later input.
+ The computation graph is built on the fly at each forward pass, as the operations run, so models can use ordinary Python loops and conditionals and are easy to debug.
- The computation graph is rebuilt only when a parameter changes shape, so loops and conditionals in a model have to be expressed as tensor operations.

## 109. What is a module in PyTorch, and how does a Parameter differ from an ordinary tensor?
Type: foundation

A module is a building block of a model: an object whose class derives from nn.Module. Layers (nn.Linear), activation functions (nn.ReLU), loss functions (nn.MSELoss) and whole models are all modules, and modules can contain other modules, like LEGO bricks.

A module does two jobs:

1. It holds state: its parameters and its submodules.
2. It defines a computation in its forward() method. You run it by calling the module like a function, which calls forward() internally. Don't call forward() directly: only the function-style call triggers extras such as hooks (functions registered to run at every call, useful for logging or debugging).

A Parameter (nn.Parameter) is a tensor, usable like any other, with one extra property: when it is stored as an attribute of a module, the module registers it. The module's parameters() method returns all the Parameters of the module and of all its submodules, recursively. It does not return ordinary tensors, even ones with requires_grad=True. That list is what you hand to the optimizer, what to(device) moves, and what gets saved.

Example: nn.Linear has two Parameters, a weight matrix (one row per neuron, one column per input) and a bias vector (one per neuron), both initialized randomly. It computes X @ weight.T + bias.

Pages: 553-555 (Linear Regression Using PyTorch’s High-Level API)

### Choices
- A module is any Python function applied to tensors; a Parameter is any tensor created with requires_grad=True, and parameters() returns every such tensor in the program.
+ A module is a building block (an nn.Module subclass) holding parameters and submodules; a Parameter is a tensor that the module registers, so parameters() returns it, unlike an ordinary tensor.
- A module is a container for training data; a Parameter is a hyperparameter such as the learning rate, and parameters() returns the settings used by the optimizer.
- A module is a building block holding parameters and submodules; a Parameter is an ordinary tensor registered as a buffer, which is saved with the model but never trained.

## 110. In a PyTorch training loop, what are the criterion and the optimizer, and what does each one do?
Type: foundation

They are the two helpers that replace the hand-written loss formula and the hand-written gradient descent step.

The criterion is the loss function object, for example an nn.MSELoss instance. It is a module, so you call it like a function with the predictions and the targets, and it returns the loss, a single-number tensor that is still connected to the computation graph. The name criterion distinguishes the function from the loss value it computes at each iteration.

The optimizer, for example torch.optim.SGD, is created with the model's parameters and a learning rate. It does not compute gradients; autograd does that when you call backward() on the loss. The optimizer then:

- step(): updates every parameter using the gradient stored in its grad attribute. For plain SGD this is parameter ← parameter − learning rate × gradient.
- zero_grad(): resets all those gradients for the next iteration.

Both methods disable gradient tracking internally, so no no_grad() block is needed. The same SGD optimizer serves for stochastic, mini-batch or batch gradient descent: that depends only on how much data you feed per step.

So the division of labour is: model computes predictions, criterion computes the loss, backward() computes gradients, optimizer applies them.

Pages: 555-557 (Linear Regression Using PyTorch’s High-Level API)

### Choices
- The criterion computes the gradients of the loss when it is called; the optimizer runs the forward pass and returns the model's predictions for the batch.
- The criterion is the metric used to judge the model on the validation set; the optimizer searches for the best hyperparameter values across many trials.
- The criterion decides when training should stop; the optimizer computes the gradients by calling backward() on each of the model's parameters in turn.
+ The criterion is the loss function object that turns predictions and targets into the loss; the optimizer holds the parameters and, on step(), updates them from their gradients.

## 111. What does nn.Sequential do, and what constrains the sizes of the layers you put in it?

nn.Sequential is a module that chains other modules: called with some inputs, it feeds them to its first module, passes that module's output to the second, and so on, returning the last output. Many networks are just a stack of layers, which makes it one of the most used modules.

For a regression MLP on 8 features, the chain could be Linear 8 → 50, ReLU, Linear 50 → 40, ReLU, Linear 40 → 1. The size rules:

- The first layer's number of inputs must equal the number of input features (8). Its number of outputs is free: it is a hyperparameter.
- Each later linear layer's number of inputs must equal the previous linear layer's number of outputs (50, then 40). Activation modules such as nn.ReLU have no parameters and act item by item, so they leave the shape unchanged.
- The output layer's number of outputs is not free: it must match the targets (1 value here, or one per class for classification).

A size mismatch between consecutive layers gives a shape error at the first forward pass. Sequential cannot express anything but a single chain; a model where data takes two paths needs a custom module.

Pages: 558-559 (Implementing a Regression MLP)

### Choices
- It runs its modules in parallel on the same input and concatenates their outputs, so all the layers must be given the same number of inputs.
- It chains modules, passing each one's output to the next; layer sizes are inferred from the data at the first call, so none of them has to match.
- It stores a variable number of submodules so that they are registered with the model, but you still write the forward() method that calls each one.
+ It chains modules, passing each one's output to the next; each layer's input size must equal the previous output size, the first matching the features and the last the targets.

## 112. What are a Dataset and a DataLoader, and how do they work together to implement mini-batch gradient descent?
Type: foundation

Batch gradient descent computes each gradient on the whole training set, which stops being practical for large datasets and models. Mini-batch gradient descent uses a small batch per step instead, and PyTorch splits the work of producing those batches between two objects.

A dataset represents the data. It needs only two abilities: report how many samples it holds (its length), and return the sample at a given index, target included. TensorDataset is the ready-made version that wraps tensors you already have in memory; a custom dataset can load each sample from anywhere.

A DataLoader wraps a dataset and serves it in batches:

- batch_size sets how many samples go in each batch; the loader stacks them into tensors.
- shuffle=True draws the samples in a new random order at every epoch, which you want for training (not needed for validation or test data).
- Iterating over the loader once yields every batch once: that is one epoch.

Figure: dataloader_batches.svg | A data loader shuffles the dataset's indices and cuts them into mini-batches

The training loop then just loops over the loader, and for each batch runs the forward pass, the loss, the backward pass and the optimizer step. Loader options such as num_workers let worker processes prepare the next batches while the GPU works on the current one.

Pages: 559-560, 563 (Implementing a Regression MLP; Implementing Mini-Batch Gradient Descent Using DataLoaders)

### Choices
- A dataset delivers shuffled mini-batches of the chosen size; a data loader stores the individual samples and returns the one at a given index on request.
+ A dataset reports its length and returns the sample at a given index; a data loader draws from it, optionally reshuffling each epoch, and delivers mini-batches of the chosen size.
- A dataset holds a model's parameters and buffers; a data loader restores them from a file into a model that has exactly the same architecture.
- A dataset reports its length and returns samples by index; a data loader moves each batch to the GPU, runs the forward pass on it and returns the predictions.

## 113. What is the difference between model.eval() and torch.no_grad(), and why does evaluation use both?
Type: foundation

They control two unrelated things, and they are often confused.

model.train() and model.eval() set the mode of the model and all its submodules (model.training holds the current mode as a boolean). The mode changes how certain layers compute: layers such as nn.Dropout and nn.BatchNorm1d behave one way during training and another way when the model is used for evaluation or prediction. The mode has nothing to do with gradients: in eval mode autograd still records the graph.

torch.no_grad() switches off autograd's recording inside its block. It does not change what any layer computes. It only means no computation graph is kept, so PyTorch uses less memory and runs faster, and backward() is not possible.

So for evaluation or inference you want both:

1. model.eval(), so that every layer uses its evaluation behaviour and the outputs are the ones you would get in production.
2. a no_grad() block around the forward passes, because no gradients are needed.

And before training resumes, model.train() must be called again. Forgetting eval() gives wrong outputs with no error; forgetting no_grad() gives right outputs but wastes memory and time.

Pages: 552, 562, 564 (Linear Regression Using Tensors and Autograd; Implementing Mini-Batch Gradient Descent Using DataLoaders; Model Evaluation)

### Choices
- train() and eval() turn gradient tracking on and off, while no_grad() changes how layers such as dropout and batch norm behave; evaluation needs both of them.
- eval() and no_grad() have the same effect, so either one alone is enough for evaluation; calling train() afterwards undoes both of them at once.
+ train() and eval() set a mode that changes how layers such as dropout and batch norm behave, while no_grad() stops the recording of the computation graph; evaluation needs both.
- eval() freezes the parameters so that optimizer steps have no effect, while no_grad() resets the gradients to zero before the evaluation starts; evaluation needs both.

## 114. When do you need a custom module instead of nn.Sequential, and how is one built? Use the Wide & Deep network as the example.

You need a custom module whenever the data does not flow through one single chain of layers.

The Wide & Deep architecture is such a case. The inputs take two routes: a deep path through a stack of hidden layers, and a short (wide) path that carries all or part of the raw inputs straight to the output layer. The output layer receives the two joined together. The deep path can learn complex patterns; the short path lets the network learn simple rules directly, and can carry hand-engineered features. In a plain MLP everything must pass through the full stack, where simple patterns may get distorted.

Figure: wide_and_deep.svg | Wide & Deep: the inputs reach the output layer both through the deep stack and directly

Building a custom module takes three things:

1. A class derived from nn.Module.
2. A constructor that first calls the base class constructor, then creates the layers the model needs and stores them as attributes (which registers their parameters). Here: a Sequential for the deep stack, and an output layer with 40 + 8 = 48 inputs, since it receives the deep output and the raw inputs.
3. A forward() method that says how data flows: run the inputs through the deep stack, concatenate the inputs with the result, feed that to the output layer.

The result is trained and used exactly like any other module. If the number of submodules varies, keep them in an nn.ModuleList or nn.ModuleDict so they are registered.

Pages: 567-569 (Building Nonsequential Models Using Custom Modules)

### Choices
- Pass the layers to nn.Sequential in order; it detects skip connections from the layer sizes and concatenates the raw inputs with the deep output automatically.
- Derive a class from nn.Module and define its backward() method to compute each layer's gradients by hand, since autograd cannot follow paths that branch and merge.
- Train two separate models, one wide and one deep, each with its own optimizer and loss, and average their predictions when the model is used.
+ Derive a class from nn.Module, create the layers in its constructor and describe the data flow in forward(); it is needed when the model is not a single chain of layers.

## 115. Why would a network have several outputs, and how is such a network trained? Explain the auxiliary output.

Three reasons for multiple outputs:

- The task demands it: locating and classifying the main object in a picture needs a regression output and a classification output.
- Multitask learning: several tasks on the same data (facial expression and glasses or no glasses, say) often do better sharing one network, because it learns features useful across tasks.
- Regularization: an auxiliary output attached partway through the network forces that part to learn something useful on its own, without leaning on the rest.

Figure: auxiliary_output.svg | An auxiliary output on the deep stack, trained alongside the main output

Training: the model's forward() returns all the outputs, a loss is computed for each one, and the losses are combined into a single number, because gradient descent minimizes one scalar. The combination is a weighted sum:

```math
loss = 0.8 × main loss + 0.2 × auxiliary loss
```

The main loss gets the larger weight because it is what you care about; the ratio is a regularization hyperparameter to tune. One backward() call on the combined loss sends gradients through both outputs into the shared layers. If the outputs have different targets or loss functions, the dataset must return all the targets.

At evaluation and prediction time, an auxiliary output is simply ignored: it existed only to shape training.

Pages: 573-577 (Building Models with Multiple Outputs)

### Choices
- Several outputs turn the model into an ensemble whose predictions are averaged; each output gets its own optimizer, and the losses are minimized one after the other.
- Extra outputs exist only to speed up inference; a loss is computed for the main output alone, and the other outputs are left out of training.
+ The task may need several predictions, tasks can share features, or an auxiliary output can regularize; each output gets a loss, and a weighted sum of the losses is minimized.
- The task may need several predictions; each output gets its own loss, and backward() is called on whichever loss is the largest at each step.

## 116. How is a batch of images laid out as a tensor in PyTorch, and what does nn.Flatten do?

After TorchVision's transforms, each Fashion MNIST image is a 32-bit float tensor of shape [1, 28, 28], with pixel values scaled to between 0 and 1. The three dimensions are, in order:

1. channels: 1 for a grayscale image (color images usually have 3),
2. height: 28 rows,
3. width: 28 columns.

So X[0, 2, 4] is the pixel in channel 0, row 2, column 4. PyTorch expects the channel dimension first, while many other libraries (Matplotlib, PIL, TensorFlow, OpenCV) expect it last, so the dimensions must be reordered when passing images between them.

A data loader stacks samples along a new first dimension, so a batch of 32 images has shape [32, 1, 28, 28]: batch, channels, height, width.

A linear layer works on the last dimension only and expects one vector of features per sample. nn.Flatten bridges the gap: it has no parameters and just reshapes each sample to a single dimension, keeping the batch dimension. The batch of shape [32, 1, 28, 28] becomes [32, 784], since 1 × 28 × 28 = 784, and the first linear layer must therefore have 784 inputs.

Pages: 580, 582 (Using TorchVision to Load the Dataset; Building the Classifier)

### Choices
- Each image has shape [height, width, channels], channel last; Flatten merges the whole batch into one long vector, so a [32, 1, 28, 28] batch becomes [25088].
- Each image is a 1D tensor of 784 integers from 0 to 255; Flatten scales those values to between 0 and 1 before they reach the first linear layer.
- Each image has shape [channels, height, width], channel first; Flatten removes the channel dimension by averaging over it, so a [32, 3, 28, 28] batch becomes [32, 28, 28].
+ Each image has shape [channels, height, width], channel first; Flatten reshapes each sample to one dimension and keeps the batch dimension, so a [32, 1, 28, 28] batch becomes [32, 784].

## 117. What are logits, how do they relate to probabilities, and why does a PyTorch classifier output logits rather than probabilities?
Type: foundation

Logits are the raw class scores that come out of the last linear layer, before any activation: one real number per class, of any sign and size. Probabilities are what you get by passing the logits through softmax (exponentiate each, divide by the sum), which makes them positive and sum to 1.

Figure: logits_vs_probabilities.svg | The same five-class prediction as logits and as softmax probabilities

Softmax preserves the order, so the predicted class is simply the one with the largest logit; no softmax is needed to make a prediction.

Chapter 9 said a multiclass network should end with softmax, yet the PyTorch model has no activation after its output layer. The reason is the loss: nn.CrossEntropyLoss computes the cross-entropy directly from the logits. Doing softmax and the logarithm together lets it skip costly computations that cancel out (the log undoes the exponential), saving time and memory, and it is more numerically stable than taking the log of probabilities that may have rounded to 0.

The price: the model outputs logits, so whenever you want probabilities you must apply softmax to them yourself. The binary equivalent is nn.BCEWithLogitsLoss with one output neuron: the model outputs one logit, and the sigmoid turns it into the positive class's probability.

Pages: 582-584, 585-586 (Building the Classifier)

### Choices
- Logits are the logarithms of the class probabilities, and the exponential turns them back; CrossEntropyLoss needs them, so the model must end with a LogSoftmax layer.
- Logits are the class probabilities produced by a softmax layer, and argmax turns them into a class; CrossEntropyLoss needs probabilities, so the model must end with a Softmax layer.
+ Logits are the raw class scores from the last layer, and softmax turns them into probabilities; CrossEntropyLoss works on logits directly, which is cheaper and more numerically stable.
- Logits are the raw class scores from the last layer; softmax must be applied before choosing a class, because the largest logit is not always the most probable class.

## 118. Why and how do you weight the classes in the loss when a classification dataset is unbalanced?

A balanced dataset has the same number of instances in every class. In an unbalanced one, the frequent classes contribute most of the loss, so a model trained on it becomes biased toward predicting them: getting the rare classes wrong costs little.

The remedy is to make an error on a rare class count for more, by giving each class a weight in the loss (the weight argument of nn.CrossEntropyLoss): more weight for rare classes, less for frequent ones. A natural choice is a weight inversely proportional to the class's number of instances, then normalized so the weights add up to 1.

```math
raw weight of class k = total instances / instances of class k
weight of class k = raw weight of class k / sum of all raw weights
```

Example with three classes of 900, 700 and 400 instances (2,000 in total): the raw weights are 2000/900 ≈ 2.22, 2000/700 ≈ 2.86 and 2000/400 = 5. Their sum is about 10.08, so the normalized weights are about 0.2205, 0.2835 and 0.4961. Each instance of the rarest class now counts a bit more than twice as much as an instance of the most frequent one, so each class contributes equally to the loss overall.

Pages: 587 (Building the Classifier)

### Choices
- Otherwise the model is biased toward the rare classes; give each class a weight proportional to its number of instances, so that the frequent classes count for more.
- Otherwise the predicted probabilities are overconfident; lower the target class's probability slightly and spread the remainder evenly over the other classes.
- Otherwise the loss is unstable; discard instances of the frequent classes at random in every batch until all the classes have equal weight in the optimizer.
+ Otherwise the model is biased toward the frequent classes; give each class a loss weight inversely proportional to its number of instances, normalized so the weights sum to 1.

## 119. How does Optuna search for hyperparameters? Explain the TPE sampler, log-scale sampling and pruning.

You write an objective function that receives a trial object, asks it for hyperparameter values (a float, an integer or a category, each within a range), builds and trains a model with them, and returns a validation metric. A study calls the objective once per trial and tries to maximize or minimize the returned value.

TPE (Tree-structured Parzen Estimator), the default sampler, is a sequential model-based optimizer: it learns from the results of past trials. It starts with random values, then progressively concentrates on the regions of hyperparameter space that have worked best. Random search, by contrast, draws every trial independently, so TPE usually finds better values in the same time.

Log-scale sampling: for a learning rate between 10⁻⁵ and 10⁻¹, the right scale is unknown, so you sample from a log distribution, which gives every power of ten equal attention.

Figure: log_uniform_sampling.svg | Sampling a learning rate between 0.00001 and 0.1: uniform sampling almost never tries small values

Pruning: a trial that is clearly hopeless (the loss shoots up, or accuracy barely moves) is stopped early to save compute. The objective reports its validation score after each epoch; a pruner such as the MedianPruner stops the trial if it is doing worse than the median of earlier trials at the same epoch. A pruned trial is ignored, so it does not pollute the sampler with a noisy result.

The search space grows exponentially with each added hyperparameter.

Pages: 588-590, 592-593 (Fine-Tuning Neural Network Hyperparameters with Optuna)

### Choices
- TPE tries every combination on a fixed grid of values; log sampling makes large learning rates more likely; pruning removes the least useful neurons from the trained network.
+ TPE learns from past trials to focus on promising regions, unlike random search; log sampling gives every scale of learning rate equal attention; pruning stops clearly bad trials early.
- TPE draws every trial independently at random; log sampling applies a logarithm to the validation loss; pruning deletes completed trials from the study's database.
- TPE follows the gradient of the validation score with respect to the hyperparameters; log sampling records every trial in a log file; pruning stops the best trials once they converge.

## 8. What's the recommended way to save and load a PyTorch model, and why is it better than torch.save(model)?

torch.save(model, path) pickles the whole model object (pickle is Python's way of turning an object into bytes). That's convenient, but loading a pickle can run arbitrary code hidden in the file, so only load trusted files this way (torch.load() needs weights_only=False for it). Pickles are also brittle: they can break across Python versions and folder layouts, and they store only references to your custom classes, so the same code must be importable at load time.

The recommended way is to save the model's state dictionary instead. model.state_dict() returns an ordered dictionary with one entry per parameter (as named by named_parameters()), plus any buffers: tensors registered with register_buffer() that must be stored with the model but are not trained. The file then contains only data, and torch.load() with weights_only=True refuses anything else, so loading is safe and far less fragile.

The catch: a state dictionary has the weights but not the architecture. To load it you first rebuild a model with exactly the same structure, then call its load_state_dict() method with the loaded weights, then eval() before using it. So save the constructor's hyperparameters (number of inputs, hidden sizes, number of classes) in the same file, and build the model from them at load time.

To resume training later, also save the optimizer's state dictionary and information such as the current epoch.

Pages: 594-597 (Saving and Loading PyTorch Models)

### Choices
- Save the whole model object with torch.save(model): the pickle stores the source code of its classes, so it loads safely in any Python environment.
- Convert the model to TorchScript by tracing and save that, because a state dictionary can hold neither buffers nor what is needed to resume training.
- Save the state dictionary alone and load it with weights_only=False; the architecture is then rebuilt automatically from the tensor shapes stored in the dictionary.
+ Save the state dictionary (parameters and buffers) with the architecture's hyperparameters, and load it with weights_only=True into a rebuilt model; a pickled model can run malicious code and breaks easily.

## 120. You write a training loop by hand: forward pass, loss.backward(), then the parameter update inside no_grad(). The loss drops for a few iterations, then swings wildly and ends up as NaN. No error is raised. What is the most likely bug?
Type: scenario

The gradients are never zeroed.

Step by step:

1. In PyTorch, backward() accumulates: it adds the new gradient to whatever each parameter's grad attribute already holds.
2. Iteration 1 is fine, since the gradients start empty. From iteration 2 on, grad holds the sum of all gradients computed so far.
3. The update therefore subtracts the learning rate times a running sum, not the current gradient. While the parameters are far from the minimum all gradients point the same way, so the steps grow, and the loss even drops faster at first.
4. Then the parameters overshoot. The accumulated sum keeps pushing them the old way long after the true gradient has reversed, so they swing back and forth instead of settling, and in a real network the loss can blow up to infinity or NaN.
5. PyTorch cannot know that accumulation was not intended, so there is no error.

Fix: reset the gradients once per iteration, either right after the update or just before the next backward pass, by calling zero_() on each parameter's grad, or by using an optimizer and calling its zero_grad(). A learning rate that is simply too high can produce similar symptoms, so check this first, then the learning rate.

Pages: 544-546 (Autograd)

### Choices
- The learning rate is too low, so the loss drifts aimlessly; raise it tenfold, and keep accumulating the gradients, since that averages out their noise.
- The model was left in evaluation mode, so its layers cannot learn; call model.train() once before the loop starts.
+ The gradients are never zeroed, so each backward() adds to the old ones and the updates use an ever-growing sum; zero the gradients once per iteration.
- The forward pass is not inside the no_grad() block, so the graph keeps growing; wrap the forward pass and the loss computation in no_grad() as well.

## 121. You evaluate a regression model on the validation set in batches of 32. Averaging the RMSE of each batch gives 0.5668, but the square root of the average batch MSE gives 0.6388. Which one is the validation RMSE, and why do they differ?
Type: scenario

0.6388 is the RMSE of the validation set. The other number is the mean of the batch RMSEs, a different and smaller quantity.

Step by step:

1. The RMSE of a set is the square root of the mean of the squared errors over the whole set.
2. Means combine across equal-sized batches: the mean of the batch MSEs equals the overall MSE (the last batch is often smaller, which makes a negligible difference). So averaging batch MSEs, then taking one square root, gives the true RMSE.
3. Square roots do not combine that way: the mean of square roots is not the square root of the mean. Because the square root curve bends downward, the average of batch RMSEs is always at most the true RMSE, and lower whenever batches differ.

Tiny example with two batches whose MSEs are 0.04 and 0.64:

```math
mean of batch RMSEs = (0.2 + 0.8) / 2 = 0.5
true RMSE = √((0.04 + 0.64) / 2) = √0.34 ≈ 0.583
```

General lesson: a metric that is not a plain average over instances cannot be computed per batch and then averaged. Either accumulate the underlying sums and finish the computation at the end, or use a streaming metric (as in the TorchMetrics library), an object that is updated batch by batch and computes the final value correctly.

Pages: 565-566 (Model Evaluation)

### Choices
- They differ because the last batch is smaller than the others; drop that batch and both methods will give 0.5668, which is the correct validation RMSE.
- The mean of the batch RMSEs, 0.5668, is the true RMSE; the square root of the mean MSE is too high because squaring the errors exaggerates the outliers.
- They differ because the evaluation ran without no_grad(), which let the weights change between the two measurements; rerun both inside a no_grad() block.
+ The true RMSE is 0.6388: batch MSEs can be averaged and then square-rooted, but the mean of per-batch square roots is a different, smaller quantity.

## 122. A colleague's Fashion MNIST classifier ends with nn.Softmax and is trained with nn.CrossEntropyLoss. It trains, but slowly, and the loss seems unable to fall below about 1.46 however long it runs. What is wrong?
Type: scenario

The softmax is being applied twice. nn.CrossEntropyLoss expects logits, the raw scores of the last linear layer, and applies the softmax (with the logarithm) itself.

Step by step:

1. The model's own softmax turns the logits into probabilities, all between 0 and 1.
2. The loss treats those probabilities as if they were logits and applies softmax again. But inputs that all lie between 0 and 1 are nearly equal as scores, so the second softmax gives an almost flat distribution.
3. Even a perfect model, outputting 1 for the true class and 0 for the nine others, is seen by the loss as giving the true class a probability of only

```math
exp(1) / (exp(1) + 9 × exp(0)) = 2.718 / 11.718 ≈ 0.232,   and  −log(0.232) ≈ 1.46
```

4. So 1.46 is a floor the loss cannot go below, and near it the gradients through the saturated softmax are tiny, hence the slow training.

Fix: remove the softmax layer so the model outputs logits. To predict a class, take the largest logit. When probabilities are needed, apply softmax to the logits yourself, outside the model. If you really want the model to end with an activation, the matching pairs are LogSoftmax with NLLLoss (multiclass) or Sigmoid with BCELoss (binary), which are slower or less stable.

Pages: 582-584, 586 (Building the Classifier)

### Choices
- CrossEntropyLoss expects log probabilities, so the Softmax layer should be replaced with a LogSoftmax layer, keeping CrossEntropyLoss as the loss.
+ CrossEntropyLoss expects logits and applies softmax itself, so the model's own softmax squashes the scores a second time and the loss cannot get low; remove the Softmax layer.
- CrossEntropyLoss expects one-hot targets, and class indices make it plateau; convert the integer labels to one-hot vectors and keep the Softmax layer.
- The Softmax layer is correct, but the learning rate is too high for probability outputs; divide it by 10 and train for more epochs.

## 123. A training script works on the CPU. To use the GPU you add one line, model = model.to("cuda"), just after the optimizer is created, and change nothing else. The first forward pass fails with an error about tensors being on different devices. What needs fixing?
Type: scenario

Two things: the batches, which cause the error, and the order of the optimizer line, which is a latent problem.

Step by step:

1. Moving the model moves all its parameters into GPU memory.
2. The data loader still yields batches in CPU memory. The first layer then has to combine a CPU tensor (the inputs) with GPU tensors (its weights), and an operation's operands must be on the same device. Hence the error.
3. Fix: at the start of every iteration, copy the inputs and the targets to the model's device before the forward pass. The targets matter too, since the loss combines them with GPU predictions. The same applies in the evaluation loop, and to any metric object that keeps state.
4. The optimizer: some optimizers keep internal state, which is usually allocated on the device the parameters were on when the optimizer was created. So move the model first, then create the optimizer.

Performance notes once it runs: copying each batch is now part of every step, so data transfer can become the bottleneck, especially for a small model; pin_memory=True on the loader speeds up the copies to a CUDA device. Results stay on the GPU, so bring a value back (for example with item() on a single-number loss) only when you need it.

Pages: 541, 560-561, 563 (Hardware Acceleration; Implementing Mini-Batch Gradient Descent Using DataLoaders)

### Choices
- The optimizer is still on the CPU; call the optimizer's own to("cuda") method, and leave the batches on the CPU, since the model moves its inputs itself.
- The loss function has no GPU version; compute the predictions on the GPU, call detach() on them before computing the loss, and leave the batches on the CPU.
- The data loader needs pin_memory=True, which makes it deliver every batch directly in GPU memory; no other change to the script is required.
+ The parameters are now on the GPU but the batches are still on the CPU; copy each batch to the device inside the loop, and create the optimizer after moving the model.

## 124. Your model contains dropout layers. After each epoch you compute validation accuracy inside a torch.no_grad() block. The figure changes each time you recompute it on the same data with the same weights, and it is lower than the accuracy you get after loading the saved model in a separate script that calls eval(). Why?
Type: scenario

The model is still in training mode during your validation pass, so its dropout layers are still active.

Step by step:

1. A model starts in training mode, and your training function called model.train(). Nothing switched it back.
2. Some layers behave differently in the two modes. Dropout, in training mode, randomly zeroes part of the activations on every forward pass. That explains both symptoms: randomness (a different result each pass) and a handicap (lower accuracy than the full network).
3. torch.no_grad() does not help. It only stops autograd from recording the computation graph; it does not change what any layer computes. It is not a substitute for eval().
4. The separate script calls eval(), so there dropout is switched off and the full network is used, giving the higher, stable number. That one is the model's real accuracy.

Fix: call model.eval() at the start of every evaluation or prediction, keep the no_grad() block for speed and memory, and call model.train() again before the next training epoch. You can check the current mode with model.training. The same mistake with batch-norm layers also gives wrong evaluation results, with no error message.

Pages: 562, 564, 594 (Implementing Mini-Batch Gradient Descent Using DataLoaders; Model Evaluation; Saving and Loading PyTorch Models)

### Choices
+ The model is still in training mode, so dropout keeps randomly zeroing activations, which no_grad() does not change; call model.eval() before evaluating and model.train() before training again.
- The no_grad() block makes the forward pass random; remove it during validation so that the predictions are deterministic and match the other script.
- The validation data loader shuffles the data, which changes the accuracy from one pass to the next; create it with shuffle=False.
- The gradients were not zeroed before the evaluation, so they leak into the predictions; call the optimizer's zero_grad() before each validation pass.

## 125. A custom module builds a variable number of hidden layers in a loop and keeps them in an ordinary Python list attribute. The forward pass runs, but the loss barely improves, and counting the values returned by the model's parameters() gives far fewer than expected. What happened?
Type: scenario

The layers in the plain list were never registered with the module, so as far as PyTorch is concerned the model does not own them.

Step by step:

1. A module registers a submodule when it is assigned directly as an attribute. A Python list is not a module, so the layers inside it are invisible to the registration.
2. parameters() returns only registered Parameters, the module's own and its registered submodules'. The hidden layers' weights and biases are missing, hence the low count.
3. The optimizer was created from model.parameters(), so it never updates those layers. They stay at their random initial values, and only the registered layers (the output layer, say) learn. That is why the loss improves only a little.
4. The same invisibility has other effects: to(device) does not move those layers, train() and eval() do not reach them, and the state dictionary does not save them.

The forward pass still works because forward() uses the list directly; nothing complains.

Fix: store a variable number of submodules in an nn.ModuleList (or an nn.ModuleDict for named ones), which registers each of them. For a variable number of individual parameters, the equivalents are nn.ParameterList and nn.ParameterDict. A quick check for any custom model: count the parameters and compare with what the architecture should have.

Pages: 554, 569 (Linear Regression Using PyTorch’s High-Level API; Building Nonsequential Models Using Custom Modules)

### Choices
- Layers kept in a list end up sharing one set of weights, so they collapse into a single layer; create each layer with a different random seed.
- Layers kept in a list are always run in evaluation mode, so they cannot learn; call train() on each layer of the list before the training loop.
- Layers kept in a list lose the requires_grad flag on their weights; set requires_grad=True on every weight and bias, and keep the plain list.
+ Layers kept in a plain list are not registered, so parameters() misses them and the optimizer never updates them; store them in an nn.ModuleList instead.
