# Chapter 13 — Processing Sequences Using RNNs and CNNs

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. Answers below
are the author's, from the exercise solutions at the end of
`handson-mlp-main/13_processing_sequences_using_rnns_and_cnns.ipynb`,
converted to plain text for the flashcard app.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; see the book for the full text. Exercises 9, 10 and 11 are
coding problems in coding_problems.md: 9 and 10 with the author's solutions
from the same notebook, 11 with ours. Exercise 12 is not a coding problem,
since it needs your own voice recordings.

- 9. Tweak the Seq2Seq model to forecast both rail and bus ridership for the
  next 14 days (28 outputs instead of 14).
- 10. Train a model on the Bach chorales dataset to predict the next time
  step (four notes), then use it to generate Bach-like music one note at a
  time.
- 11. Train a sketch classifier on the QuickDraw dataset: concatenate each
  sketch's pen strokes into one sequence, plus a stroke-progress feature. No
  author solution yet.
- 12. Record yourself saying "yes" and "no", split the recordings into words
  with torchaudio's Vad, convert them to mel spectrograms, and train a
  binary classification RNN. No author solution yet.

### Changes in the flashcard revision

Card 1 (think of a few applications for each kind of RNN) was removed: it asks
for a list of applications rather than how anything works; the three kinds of
network are taught by additional card 103 instead. The remaining cards keep
their numbers. Every card now ends with a `### Choices` block (multiple-choice
options), and card 6 has a figure; the choices and the figure were written by
Claude, not the author. The author's answers themselves are unchanged.

## 2. How many dimensions must the inputs of an RNN layer have? What does each dimension represent? What about its outputs?

An RNN layer must have three-dimensional inputs: if you set batch_first=True when creating the RNN layer, the first dimension is the batch dimension (its size is the batch size), the second dimension represents the time (its size is the number of time steps), and the third dimension holds the inputs at each time step (its size is the number of input features per time step). For example, if you want to process a batch containing 5 time series of 10 time steps each, with 2 values per time step (e.g., the temperature and the wind speed), the shape will be [5, 10, 2]. The outputs are also three-dimensional, with the same first two dimensions, but the last dimension is equal to the number of neurons. For example, if an RNN layer with 32 neurons processes the batch we just discussed, the output will have a shape of [5, 10, 32]. If you set batch_first=False (which is the default), then the first two dimensions are swapped.

Pages: 828, 830-831 (Forecasting Using a Simple RNN)

### Choices
- Three dimensions: batch, features (channels), then time steps; the outputs keep that layout, with the channel dimension equal to the number of kernels in the layer.
+ Three dimensions: batch, time steps, then features per step (with batch_first=True); the outputs are also 3D, with the last dimension equal to the number of recurrent neurons.
- Two dimensions: batch, then all the time steps and features flattened together; the outputs are also 2D, with one column per recurrent neuron in the layer.
- Three dimensions: batch, time steps, then features per step; the outputs are 2D, [batch, neurons], because a recurrent layer only returns its state after the last time step.

## 3. How can you build a deep sequence-to-sequence RNN in PyTorch?

To build a deep sequence-to-sequence RNN in PyTorch, the simplest and most efficient option is to use the nn.RNN, nn.LSTM, or nn.GRU modules and set the num_layers hyperparameter to the desired number of layers. However, if you need more flexibility (e.g., to add dropout or layer norm between time steps), you must create a custom module and implement the recurrent loop manually. For this, you can use the nn.RNNCell, nn.LSTMCell, or nn.GRUCell modules and run them at each step, passing them both the inputs and the hidden states.

Pages: 833-834, 844, 853-854 (Forecasting Using a Deep RNN; Forecasting Using a Sequence-to-Sequence Model; LSTM cells)

### Choices
- Stack several nn.RNNCell modules in an nn.Sequential; a cell processes whole sequences, so the stack runs the time loop and per-step layer norm by itself.
- Set hidden_size on nn.RNN, nn.LSTM or nn.GRU to the number of layers you want; each extra hidden unit adds one more recurrent layer on top of the previous one.
+ Set num_layers on nn.RNN, nn.LSTM or nn.GRU; if you need dropout or layer norm between time steps, write the loop yourself with nn.RNNCell, nn.LSTMCell or nn.GRUCell.
- Stack CausalConv1d layers with kernel size 2 inside nn.RNN, doubling the dilation rate at each layer, so that every extra layer doubles the number of time steps the network remembers.

## 4. Suppose you have a daily univariate time series, and you want to forecast the next seven days using an RNN. Which architecture should you use?

If you have a daily univariate time series, and you want to forecast the next seven days, the simplest RNN architecture you can use is a stack of RNN layers, using seven neurons in the output RNN layer. You can then train this model using random windows from the time series (e.g., sequences of 30 consecutive days as the inputs, and a vector containing the values of the next 7 days as the target). This is a sequence-to-vector RNN. Alternatively, you could use a sequence-to-sequence RNN. You can train this model using random windows from the time series, with sequences of the same length as the inputs as the targets. Each target sequence should have seven values per time step (e.g., for time step t, the target should be a vector containing the values at time steps t + 1 to t + 7).

Pages: 840-842 (Forecasting Several Time Steps Ahead; Forecasting Using a Sequence-to-Sequence Model)

### Choices
+ Either a sequence-to-vector RNN whose output layer has seven neurons (target: the next seven values), or a sequence-to-sequence RNN that outputs the next seven values at every time step.
- A sequence-to-vector RNN with a single output, trained on next-day targets and run seven times on its own forecasts; it is the best design because the errors average out over the steps.
- A vector-to-sequence RNN: feed it the latest known value as the same input vector at every step, and let it emit seven outputs, one for each future day.
- Seven separate sequence-to-sequence RNNs, one per forecast day, since a recurrent layer can only produce a single output value at each time step.

## 5. What are the main difficulties when training RNNs? How can you handle them?

The two main difficulties when training RNNs are unstable gradients (exploding or vanishing) and a very limited short-term memory. These problems both get worse when dealing with long sequences. To alleviate the unstable gradients problem, you can use a smaller learning rate, use a saturating activation function such as the hyperbolic tangent (which is the default), and possibly use gradient clipping, Layer Normalization, or dropout at each time step. To tackle the limited short-term memory problem, you can use LSTM or GRU layers (this also helps with the unstable gradients problem). That said, more recent architectures such as Transformers and State-Space Models (SSMs, see Appendix E) have a much longer memory.

Pages: 846-849 (Handling Long Sequences; Fighting the Unstable Gradients Problem; Tackling the Short-Term Memory Problem)

### Choices
- Unstable gradients and a very limited short-term memory; the first is eased by nonsaturating activations such as ReLU and batch norm between time steps, the second by gradient clipping.
- Accumulating errors and nonstationary data; the first is avoided by forecasting all the future steps in one shot, the second is reduced by differencing the series before training.
- Overfitting to the window length and slow training; the first is eased by shuffling the values inside each window, the second by replacing tanh with a nonsaturating activation.
+ Unstable gradients and a very limited short-term memory; the first is eased by a smaller learning rate, tanh, gradient clipping, layer norm or dropout, the second by LSTM or GRU cells.

## 6. Can you sketch the LSTM cell’s architecture?

An LSTM cell's architecture looks complicated, but it's actually not too hard if you understand the underlying logic. The cell has a short-term state vector and a long-term state vector. At each time step, the inputs and the previous short-term state are fed to a simple RNN cell and three gates: the forget gate decides what to remove from the long-term state, the input gate decides which part of the output of the simple RNN cell should be added to the long-term state, and the output gate decides which part of the long-term state should be output at this time step (after going through the tanh activation function). The new short-term state is equal to the output of the cell. See Figure 13–12.

Figure: lstm_cell.svg | An LSTM cell: the long-term state c runs along the top (forget, then add), and the output gate filters tanh(c) into the short-term state h

Pages: 849-852 (LSTM cells)

### Choices
- One state vector h; a main tanh layer plus two sigmoid gates: z both keeps old content and blocks new content, and r decides how much of the previous state the main layer sees.
+ Two states, short-term h and long-term c; a main tanh layer plus three sigmoid gates: forget erases parts of c, input adds parts of the main layer's output to c, output filters tanh(c) into h.
- Two states, short-term h and long-term c; three sigmoid gates: forget chooses which parts of the main layer's output enter c, input erases parts of c, and output filters h into c.
- Two states, short-term h and long-term c; three tanh gates whose outputs, between −1 and +1, are added to c to forget, store or read memories, then a sigmoid layer produces h.

## 7. Why would you want to use 1D convolutional layers in an RNN?

An RNN layer is fundamentally sequential: in order to compute the outputs at time step t, it has to first compute the outputs at all earlier time steps. This makes it impossible to parallelize (unless the RNN is fully linear, as in modern SSMs, see Appendix E). On the other hand, a 1D convolutional layer lends itself well to parallelization since it does not hold a state between time steps. In other words, it has no memory: the output at any time step can be computed based only on a small window of values from the inputs without having to know all the past values. Moreover, since a 1D convolutional layer is not recurrent, it suffers less from unstable gradients. One or more 1D convolutional layers can be useful in an RNN to efficiently preprocess the inputs, for example to reduce their temporal resolution (downsampling) and thereby help the RNN layers detect long-term patterns. In fact, it is possible to use only convolutional layers, for example by building a WaveNet architecture.

Pages: 857-859 (Using 1D convolutional layers to process sequences; WaveNet)

### Choices
- They hold a longer memory than LSTM cells, because each kernel keeps a hidden state across the whole sequence, so the recurrent layers after them no longer need gates.
- They make the model causal: without a convolutional layer in front, a recurrent layer's output at time step t would depend on the inputs at later time steps.
+ They hold no state, so they run in parallel and suffer less from unstable gradients; with a stride above 1 they shorten the sequence, helping the recurrent layers detect longer patterns.
- They apply layer normalization just before the activation at each time step, which stabilizes training and which nn.RNN cannot do without a recurrent loop written by hand.

## 8. Which neural network architecture could you use to classify videos?

To classify videos based on their visual content, one possible architecture could be to take (say) one frame per second, then run every frame through the same convolutional neural network (e.g., a pretrained Xception model, possibly frozen if your dataset is not large), feed the sequence of outputs from the CNN to a sequence-to-vector RNN, and finally run its output through a softmax layer, giving you all the class probabilities. For training you would use cross entropy as the cost function. If you wanted to use the audio for classification as well, you could use a stack of strided 1D convolutional layers to reduce the temporal resolution from thousands of audio frames per second to just one per second (to match the number of images per second), and concatenate the output sequence to the inputs of the sequence-to-vector RNN (along the last dimension). However, transformers and SSMs are much better choices for video classification (see Chapters 15, 16, and Appendix E).

Pages: 802, 857-858 (Input and Output Sequences; Using 1D convolutional layers to process sequences)

### Choices
- Run sampled frames through the same CNN, feed the feature vectors to a sequence-to-sequence RNN, and train it with the MSE to predict the next frame's features.
- Run the middle frame through a CNN, feed its feature vector to a vector-to-sequence RNN at every time step, and let the RNN emit one class probability per step.
- Concatenate every frame's pixels into one long vector, feed it to a sequence-to-vector RNN as a single time step, and end with one sigmoid output per frame.
+ Run sampled frames through the same CNN, feed the resulting sequence of feature vectors to a sequence-to-vector RNN, and end with a softmax layer trained with cross entropy.
