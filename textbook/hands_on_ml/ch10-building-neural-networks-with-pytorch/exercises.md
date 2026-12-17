# Chapter 10 — Building Neural Networks with PyTorch

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. Answers below
are the author's, from the exercise solutions at the end of
`handson-mlp-main/10_neural_nets_with_pytorch.ipynb`, converted to plain
text for the flashcard app.

Added by Claude, not the author: the "Choices" block under each card (the
multiple-choice options) and the figures (drawn by figures/make_figures.py).
No card was removed from this file: every book question here is technical.
In answer 12, the author's starred Python argument names are spelled out in
words, because asterisks are markup the flashcard app does not show.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; coding_problems.md has the full text, with hints and the
author's solutions from the same notebook.

- 13. Use autograd to find the gradient of f(x, y) = sin(x²y) at (x, y) =
  (1.2, 3.4).
- 14. Write a custom Dense module (Linear + ReLU), first with nn.Linear and
  nn.ReLU, then with nn.Parameter and relu().
- 15. Build and train an MLP classifier for CoverType on the GPU: a custom
  Dataset, train/valid/test loaders, a custom MLP module, and hyperparameter
  search (optionally Optuna) to reach 93%.

## 1. PyTorch is similar to NumPy is many ways, but it offers some extra features. Can you name the most important ones?

PyTorch is similar to NumPy in many ways, but it offers some extra features. The main ones are:
- Auto-differentiation
- Support for hardware accelerators
- Includes optimizers and ready-to-use neural net components

Pages: 533-535 (Building Neural Networks with PyTorch; PyTorch Fundamentals)

### Choices
- Multidimensional arrays with a shape and a data type, itemwise math operations on them, and indexing and slicing with the same syntax as Python lists.
+ Automatic differentiation, support for hardware accelerators such as GPUs, and built-in optimizers and ready-to-use neural network components.
- Support for arrays of strings and objects, 64-bit floats by default for extra precision, and static computation graphs that are compiled before running.
- Automatic differentiation, automatic tuning of every model's hyperparameters, and a built-in training loop, so that you never have to write one yourself.

## 2. What is the difference between torch.exp() and torch.exp_(), or between torch.relu() and torch.relu_()?

torch.exp() returns a copy of the input tensor while torch.exp_() modifies it in place. Similarly, torch.relu() returns a copy while torch.relu_() modifies in place.

Pages: 538 (PyTorch Tensors)

### Choices
- The versions without an underscore modify the input tensor in place; the versions ending in an underscore return a new tensor and leave the input unchanged.
- The versions without an underscore are tracked by autograd; the versions ending in an underscore run with gradient tracking disabled, as inside a no_grad() block.
+ The versions without an underscore return a new tensor and leave the input unchanged; the versions ending in an underscore modify the input tensor in place.
- The versions without an underscore always run on the CPU; the versions ending in an underscore run on whichever device the tensor currently lives on.

## 3. What are two ways to create a new tensor on the GPU?

To create a new tensor on the GPU, you can use one of the following methods:
- Set the device argument when calling torch.tensor(), torch.rand(), or other functions that create new tensors. For example, torch.randn(10, device="cuda") creates a new tensor on the CUDA GPU, with 10 random elements.
- Create a new tensor on the CPU, then transfer it to the GPU by calling its to() method, for example torch.randn(10).to("cuda"). However, it's more efficient to create the tensor directly on the GPU.
- The *_like() functions such as ones_like() and zeros_like() create a new tensor on the same device as another tensor. They also use the same data type.
- Lastly, if you execute an operation on a tensor that lives on the GPU, the result will generally be a new tensor on the GPU (unless you use an in-place operation such as torch.exp_()).

Pages: 540-541 (Hardware Acceleration)

### Choices
+ Pass the device argument to the function that creates the tensor, or create the tensor on the CPU and then copy it to the GPU with its to() method.
- Pass requires_grad=True to the function that creates the tensor, or create it inside a no_grad() block, since both of these place the result in GPU memory.
- Create the tensor with torch.from_numpy(), which shares its memory with the GPU, or call the tensor's numpy() method, which moves its data to the GPU.
- Create the tensor on the CPU and call its detach() method, or call its item() method, since both of these return a copy that lives on the GPU.

## 4. What are three ways to perform tensor computations without using autograd?

Here are three ways to perform tensor computations without using autograd:
- Manipulate tensors created with requires_grad=False (which is the default).
- Run the computations inside a with torch.no_grad(): block.
- Call the detach() method on the tensor you want to manipulate without autograd.

Pages: 543-545 (Autograd)

### Choices
- Call backward() before the computation, call zero_() on the tensors' gradients, or switch the model to evaluation mode with its eval() method.
- Move the tensors to the CPU, convert them to 64-bit floats, or use only in-place operations, whose names end with an underscore.
- Use tensors created with requires_grad=True, run the computation inside a torch.no_grad() block, or call the optimizer's step() method first.
+ Use tensors created with requires_grad=False (the default), run the computation inside a torch.no_grad() block, or call detach() on the tensor first.

## 5. Will the following code cause a RuntimeError? What if you replace the second line with z = t.cos_().exp()? And what if you replace it with z = t.exp().cos_()? t = torch.tensor(2.0, requires_grad=True); z = t.cos().exp_(); z.backward() How about the following code, will it cause an error? And what if you replace the third line with w = v.cos_() * v.sin()? Will w have the same value in both cases? u = torch.tensor(2.0, requires_grad=True); v = u + 1; w = v.cos() * v.sin_(); w.backward()

Here's what happens in each case:
- The first code sample will work fine, it will not cause a RuntimeError: indeed, the cos() method creates a new (non-leaf) tensor, then exp_() modifies it in place. During the backward pass, PyTorch is able to backpropagate through the exp_() operation because the derivative of exp(x) is exp(x), so PyTorch doesn't need to know what the input x was, it can just use the output of the forward pass (i.e., exp(x)) during the backward pass.
- If you replace z = t.cos().exp_() with z = t.cos_().exp() then you will get a RuntimeError on that line ("a leaf Variable that requires grad is being used in an in-place operation"). Indeed, t is a leaf tensor (since it was created directly by the user, not the result of any computation) and you cannot apply an in-place operation on a leaf tensor with requires_grad=True.
- If you replace z = t.cos().exp_() with z = t.exp().cos_(), then you will get a RuntimeError ("one of the variables needed for gradient computation has been modified by an inplace operation") during the backward pass. Indeed, the exp() operation relies on the fact that the derivative of exp(t) is exp(t), so it doesn't need to store the tensor t for the backward pass, instead it relies on the fact that it can just use the tensor returned by t.exp() (let's call it e). So far so good. But when we call the cos_() operation, it knows that it will need its input during the backward pass (since the derivative of cos(e) is –sin(e)), so it keeps a copy of its input tensor e. Next, it tries to modify the original e in-place, and in doing so it notices that this tensor is needed by another operation (exp()) for the backward pass, so it knows that something is fishy and it raises a RuntimeError.
- The second code example will fail during backpropagation, with a RuntimeError. It's a very similar error to the previous one: the cos() operation stores a reference to its input tensor v, since v will be needed during the backward pass. Indeed, the derivative of cos(v) is –sin(v), so we need to save v. Next, the sin_() operation creates a copy of its input v (since it's an in-place operation, it knows that it must create a copy, not just preserve a reference) then it proceeds to modify the original v, but this tensor is needed to compute the gradient of cos(v), so PyTorch raises a RuntimeError.
- If you replace w = v.cos() * v.sin_() with w = v.cos_() * v.sin(), then there is no longer any RuntimeError. Indeed, the cos_() operation creates a copy of its input v so it can compute –sin(v) during the backward pass. The sin() operation is not in-place so it keeps a reference to its input v, not a copy. Backprop then runs just fine. However, there's a catch: by the time the sin() operation runs, its input v is no longer equal to 3.0, but instead it's equal to cos(3.0) since the cos_() modified v in place. As a result, w = v.cos() * v.sin_() does not give the same result as w = v.cos_() * v.sin(). The former computes cos(3) * sin(3) while the latter computes cos(3) * sin(cos(3)). And of course the gradients change as well. That's why you should be very careful with in-place operations: they can make your code faster, sure, but they can also make it silently wrong.

Pages: 546-548 (Autograd)

### Choices
- First snippet: all three variants fail at once, since any in-place operation is refused once a tensor requires gradients. Second snippet: both versions run and give the same value of w.
+ First snippet: cos().exp_() works, cos_().exp() fails at once (in-place on a leaf), exp().cos_() fails during backward. Second snippet: cos() * sin_() fails during backward; cos_() * sin() runs but gives a different w.
- First snippet: cos().exp_() fails during backward, cos_().exp() works, exp().cos_() works. Second snippet: cos() * sin_() works; cos_() * sin() fails during backward, and w would be the same in both.
- First snippet: no variant raises an error, but each one gives a different, silently wrong gradient. Second snippet: both versions fail at once, because v is a leaf tensor that requires gradients.

## 6. Suppose you create a Linear(100, 200) module. How many neurons does it have? What is the shape of is weight and bias parameters? What input shape does it expect? What output shape does it produce?

A Linear(100, 200) module has 200 neurons: one per output. Its weight tensor has a shape of [200, 100] and its bias parameter has a shape of [200]. It expects its inputs to have a shape of [..., 100], for example [32, 100], or [32, 64, 100]. It treats all dimensions independently, except for the last one. The output shape is identical to the input shape, except that the last dimension is replaced with 200. For example, if the input shape is [32, 64, 100], then the output shape is [32, 64, 200].

Figure: linear_shapes.svg | Shapes going through a Linear(100, 200) module, for a batch of 32

Pages: 553-555 (Linear Regression Using PyTorch’s High-Level API)

### Choices
- 100 neurons; weight of shape [100, 200] and bias of shape [100]; inputs of shape [..., 200]; outputs of the same shape with the last dimension replaced by 100.
- 200 neurons; weight of shape [100, 200] and bias of shape [100]; inputs of shape [100, ...]; outputs of the same shape with the first dimension replaced by 200.
+ 200 neurons; weight of shape [200, 100] and bias of shape [200]; inputs of shape [..., 100]; outputs of the same shape with the last dimension replaced by 200.
- 300 neurons; weight of shape [200, 100] and bias of shape [200, 1]; inputs of shape [100] only, one instance at a time; outputs of shape [200].

## 7. What are the main steps of a PyTorch training loop?

The main steps of a PyTorch training loop are:
- Prepare a batch of samples from the training set. You can use a DataLoader for this.
- Optionally transfer these samples to the GPU (typically using X_batch.to(device) and y_batch.to(device)).
- Run the inputs through the model, for example y_pred = model(X_batch).
- Compute the loss, for example loss = criterion(y_pred, y_true).
- Backpropagate through the loss using loss.backward().
- Perform an optimizer step: optimizer.step().
- Zero out the gradients: optimizer.zero_grad() (alternatively, you can do this before the backward pass, which may be safer if the gradients are non-zero before the training loop starts).
- The whole training loop is often split into epochs, but this is optional.

Figure: training_loop.svg | The steps of one training iteration, repeated for every mini-batch

Pages: 556-557, 560-561 (Linear Regression Using PyTorch’s High-Level API; Implementing Mini-Batch Gradient Descent Using DataLoaders)

### Choices
- Get a batch, run the model, zero the gradients, take an optimizer step, compute the loss, then call backward() on the loss to finish the iteration.
- Get a batch, run the model inside a no_grad() block, compute the loss, call backward() on the model, then let the data loader update the parameters.
- Switch the model to evaluation mode, get a batch, run the model, compute the loss, take an optimizer step, then call backward() to prepare the next batch.
+ Get a batch, move it to the device, run the model, compute the loss, call backward() on the loss, take an optimizer step, then zero the gradients.

## 8. Why is it recommended to create the optimizer after the model is moved to the GPU?

It is recommended to create the optimizer after the model is moved to the GPU because most optimizers have some internal state, and this state is usually allocated on the same device as the model parameters.

Pages: 561 (Implementing Mini-Batch Gradient Descent Using DataLoaders)

### Choices
- Moving the model to the GPU zeroes all of its gradients, so an optimizer created earlier would take its first step with gradients that are missing.
+ Most optimizers keep some internal state, usually allocated on the same device as the model's parameters, so the parameters should already be on the GPU.
- The optimizer makes its own copy of the parameters when it is created, so one created earlier would keep updating the old CPU copies of the weights.
- The optimizer picks its default learning rate from the device type, so one created on the CPU would use a learning rate that is too small for a GPU.

## 9. What DataLoader options should you generally set to speed up training when using a GPU?

To speed up training when using a GPU, you should generally set the following DataLoader options:
- Set the data loader's num_workers argument to the number of processes you want to use for data loading and preprocessing. This will often speed up training by pre-fetching the next batches on the CPU while the GPU is still working on the current batch. The optimal number depends on your platform, hardware, and workload, so you should experiment with different values.
- Set the data loader's prefetch_factor argument to control the number of batches that each worker pre-fetches.
- If spawning and synchronizing workers causes too much overhead (especially on Windows), you can try setting persistent_workers=True to reuse the same workers across epochs.

Pages: 563-564 (Implementing Mini-Batch Gradient Descent Using DataLoaders)

### Choices
- Set shuffle=False so that batches load in order, set batch_size to 1 so that each transfer is small, and set drop_last=True to skip the incomplete final batch.
- Set num_workers to 0 so that loading happens on the GPU itself, and set prefetch_factor to 0 so that no memory is spent on batches that are not needed yet.
+ Set num_workers so that worker processes prepare the next batches on the CPU meanwhile, tune prefetch_factor (batches fetched ahead per worker), and try persistent_workers=True to reuse the workers.
- Set shuffle=True so that the GPU sees varied batches, which shortens each epoch, and set persistent_workers=False so that the workers restart fresh at every epoch.

## 10. What are the main classification losses provided by PyTorch, and when should you use each of them?

The main classification losses provided by PyTorch are:
- nn.CrossEntropyLoss: this is generally the loss you want to use for multiclass classification, as it's efficient and numerically stable. This loss works directly on logits, not probabilities, so your model must not include the softmax activation function on the output layer. As a result, whenever you need to estimate probabilities, you must call the F.softmax() function on the logits output by the model.
- nn.BCEWithLogitsLoss (BCE stands for binary cross-entropy): this is usually the loss you want to use for binary classification, for the same reason as nn.CrossEntropyLoss. Just like the previous loss, it works directly with logits, so your model must not include the sigmoid activation function on the output layer. Whenever you need to estimate probabilities, you must call the F.sigmoid() function on the logits output by the model. Note that some people prefer to use nn.CrossEntropyLoss even for binary classification, as it makes the code more consistent regardless of the number of classes, at a tiny computational and memory cost.
- nn.NLLLoss (NLL stands for negative log-likelihood): this is an alternative to nn.CrossEntropyLoss for multiclass classification. To use it, your model must output log probabilities rather than logits. This can be done using nn.LogSoftmax() or F.log_softmax(). This approach is a bit slower than using CrossEntropyLoss, but it can be useful if you want your model to output log probabilities rather than logits, or when you wish to tweak the probability distribution before computing the final loss (indeed, it is sometimes easier to modify log probabilities rather than logits). Whenever you need to estimate probabilities, you must call torch.exp() on the model's outputs.
- nn.BCELoss: this loss is an alternative to nn.BCEWithLogitsLoss for binary classification. It assumes that your model outputs probabilities rather than logits, so your model's output layer must use the sigmoid activation function. This can be convenient if you want your model to output probabilities directly, but it's a bit slower and less numerically stable than using BCEWithLogitsLoss.

Pages: 582-584, 586 (Building the Classifier)

### Choices
+ CrossEntropyLoss for multiclass and BCEWithLogitsLoss for binary tasks, both taking logits; NLLLoss takes log probabilities and BCELoss takes probabilities, as slower or less stable alternatives.
- CrossEntropyLoss for binary and BCEWithLogitsLoss for multiclass tasks, both taking probabilities; NLLLoss takes logits and BCELoss takes log probabilities, as faster and more stable alternatives.
- CrossEntropyLoss for multiclass and BCEWithLogitsLoss for binary tasks, both taking probabilities from a softmax or sigmoid output layer; NLLLoss and BCELoss take raw logits instead.
- MSELoss for multiclass and HuberLoss for binary tasks, both taking logits; CrossEntropyLoss and BCELoss are kept for evaluation, where the model outputs probabilities.

## 11. Why is it important to call model.train() before training and model.eval() before evaluation?

Calling model.train() before training and model.eval() before evaluation is important because some layers (such as nn.Dropout, nn.BatchNorm1d or nn.BatchNorm2d) don't behave in the same way during training and evaluation, therefore we must tell the model in which mode it should run.

Pages: 562 (Implementing Mini-Batch Gradient Descent Using DataLoaders)

### Choices
- train() turns gradient tracking on and eval() turns it off, so evaluation uses less memory and runs faster because no computation graph is recorded.
- train() moves the model to the GPU and eval() moves it back to the CPU, so that the evaluation metrics can be computed with NumPy.
- train() resets the gradients to zero and eval() freezes the parameters, so that evaluation batches cannot change the model's weights.
+ Some layers, such as dropout and batch norm, behave differently during training and during evaluation, so the model must be told which mode it is in.

## 12. What is the difference between torch.jit.trace() and torch.jit.script()?

Both torch.jit.trace() and torch.jit.script() attempt to capture your model's computation graph and turn it into TorchScript code that can be optimized, saved, and deployed to various platforms. However, these functions work very differently:
- The torch.jit.trace() function runs your model with a tracing tensor that captures which operations are executed. It's quite simple and works well for simple models, but it cannot capture conditionals (e.g., if, elif, else, match): it only captures the branch of the conditional that is actually executed during tracing. Similarly, if your model contains a loop (e.g., for or while) then tracing will not capture the loop itself, it will only capture the repeated operations.
- The torch.jit.script() function actually parses your Python code to generate TorchScript code. This allows it to detect conditionals (as long as the conditions are tensors), and also capture loops. However, it only works with a subset of Python: you cannot use global variables, Python generators (yield), complex list comprehensions, variable length function arguments (star-args or double-star-kwargs), or match statements. Moreover, types must be fixed (a function cannot return an integer in some cases and a float in others), and you can only call other functions if they also respect these rules, so no standard library, no third-party libraries, etc.

Pages: 598-599 (Compiling and Optimizing a PyTorch Model)

### Choices
- script() runs the model on sample data and records the operations executed, so it misses untaken branches; trace() parses the Python code, so it handles conditionals and loops.
+ trace() runs the model on sample data and records the operations executed, so it misses untaken branches; script() parses the Python code, so it handles conditionals and loops, within a subset of Python.
- trace() compiles the model just in time by hooking into the Python bytecode as it runs; script() exports the model to the ONNX format for use outside Python.
- trace() saves only the model's state dictionary, which holds its parameters and buffers; script() pickles the whole model object, with references to its custom classes.
