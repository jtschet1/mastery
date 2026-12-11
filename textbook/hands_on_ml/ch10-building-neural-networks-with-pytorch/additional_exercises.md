# Chapter 10 — Building Neural Networks with PyTorch

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md; the two files together make 14 cards for this chapter. The
cards that asked for code (2 to 7) moved to coding_problems.md, so the
numbering here has gaps.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 1. When moving data between NumPy and PyTorch, what dtype and memory-sharing gotchas should you watch for?

- NumPy floats default to 64 bits, PyTorch's to 32 bits, which is plenty for neural nets and uses half the RAM. torch.tensor(array) keeps a float64 array's dtype, which wastes memory and time and clashes with float32 model weights (you get a dtype mismatch error). Pass dtype=torch.float32, or use torch.FloatTensor(array), which converts to 32 bits.
- torch.tensor() and torch.FloatTensor() copy the data. torch.from_numpy(array) creates a CPU tensor that shares the array's memory: no copy, but modifying one modifies the other.
- Going the other way, tensor.numpy() only works on a CPU tensor that doesn't require gradients, so the general form is tensor.detach().cpu().numpy().

Pages: 536-537 (PyTorch Tensors)

## 8. What's the recommended way to save and load a PyTorch model, and why is it better than torch.save(model)?

torch.save(model, path) pickles the whole model object. That's convenient, but loading a pickle can run arbitrary code, so only load trusted files (torch.load() needs weights_only=False for this). Pickles are also brittle across Python versions and folder layouts, and your custom classes must be importable at load time.

Saving model.state_dict() is safer: it's an OrderedDict of the parameters (as named by named_parameters()) plus any buffers registered with register_buffer(), and loading it with weights_only=True only accepts data. You must rebuild the exact same architecture first, so save its hyperparameters alongside:

```python
torch.save({"model_state_dict": model.state_dict(),
            "model_hyperparameters": {"n_inputs": 28 * 28, "n_hidden1": 300,
                                      "n_hidden2": 100, "n_classes": 10}},
           "my_model.pt")

loaded = torch.load("my_model.pt", weights_only=True)
new_model = ImageClassifier(**loaded["model_hyperparameters"])
new_model.load_state_dict(loaded["model_state_dict"])
new_model.eval()
```

To resume training later, also save the optimizer's state_dict() and information like the current epoch.

Pages: 594-597 (Saving and Loading PyTorch Models)
