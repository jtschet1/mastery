# Chapter 13 — Processing Sequences Using RNNs and CNNs

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md. Cards 5, 6 and 7 asked for code, so they moved to
coding_problems.md earlier (the remaining cards keep their numbers).

What changed in the flashcard revision: no card was removed from this file,
but the code listings were taken out of cards 8, 9, 11 and 12 (cards are
theory only; the code lives in coding_problems.md) and the older answers were
made more self-contained, with formulas in display blocks. New cards are
numbered from 101 upward so they can never collide with an old number, and
they sit where they belong in study order, so numbers are not in order.
Cards marked `Type: foundation` (101-106, 108-112) teach a concept the other
cards rely on; cards marked `Type: scenario` (113-118) are situations to
diagnose. Card 107 is an ordinary new card. Every card ends with a
`### Choices` block for multiple-choice mode, and several have figures (made
by figures/make_figures.py); all of these were written by Claude, not the
author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. What is a recurrent neuron, and what does it mean to unroll a recurrent network through time?
Type: foundation

A recurrent neuron is a neuron with a connection pointing backward: at each time step t (also called a frame) it receives the current input x(t) and also its own output from the previous time step, ŷ(t−1). At the first step there is no previous output, so it is set to zero. A recurrent layer is the same idea with many neurons: every neuron receives the whole input vector x(t) and the layer's whole previous output vector ŷ(t−1), so each neuron has two sets of weights, one for the inputs and one for the previous outputs.

Unrolling through time means drawing that one neuron (or layer) once per time step, left to right, with the feedback connection becoming an arrow from each copy to the next. Nothing new is created: every copy is the same cell with the same weights. The unrolled picture is how you reason about an RNN, and how it is trained.

Figure: rnn_unrolled.svg | One recurrent cell with a feedback loop (left) is the same thing as a chain of copies of that cell, one per time step (right)

Pages: 795-797 (Recurrent Neurons and Layers)

### Choices
- A neuron whose weights change at every time step; unrolling means creating a separate neuron, with its own weights, for each step of the sequence.
+ A neuron that receives its own previous output along with the current input; unrolling means drawing that same neuron once per time step, with shared weights.
- A neuron that slides a small kernel along the sequence and holds no state; unrolling means listing every position of the sliding window in turn.
- A neuron that receives the whole sequence at once as one flattened vector; unrolling means reshaping that vector back into one input per time step.

## 1. Write the output equation of a layer of simple recurrent neurons for a whole mini-batch, and explain each term and its shape.

At time step t, the layer combines the current inputs with its own outputs from the previous step, then applies the activation function:

```math
Ŷ(t) = φ( X(t) Wₓ + Ŷ(t−1) Wŷ + b )
```

- X(t), shape m × n_inputs: the inputs at step t for the m instances in the mini-batch.
- Wₓ, shape n_inputs × n_neurons: the weights for the current inputs.
- Ŷ(t−1), shape m × n_neurons: the layer's outputs at the previous step, all zeros at t = 0.
- Wŷ, shape n_neurons × n_neurons: the recurrent weights, applied to the previous outputs.
- b, size n_neurons: the bias vector. φ is the activation function (tanh by default in PyTorch's nn.RNN).

Stacking Wₓ on top of Wŷ gives one matrix W of shape (n_inputs + n_neurons) × n_neurons, so the same thing can be written as φ([X(t) Ŷ(t−1)] W + b), where the two matrices in brackets are concatenated side by side. The same W and b are used at every time step. Because Ŷ(t−1) itself depends on X(t−1) and Ŷ(t−2), and so on, Ŷ(t) is a function of every input since t = 0.

Pages: 798-799 (Recurrent Neurons and Layers)

### Choices
- Ŷ(t) = φ(X(t)Wₓ + b): each step is computed from the current inputs only, with a different weight matrix Wₓ of shape n_inputs × n_neurons learned for every time step.
- Ŷ(t) = φ(X(t)Wₓ + X(t−1)Wŷ + b): the current and the previous inputs are both weighted, with Wₓ and Wŷ each of shape n_inputs × n_neurons and shared across steps.
+ Ŷ(t) = φ(X(t)Wₓ + Ŷ(t−1)Wŷ + b): current inputs times Wₓ (n_inputs × n_neurons) plus previous outputs times Wŷ (n_neurons × n_neurons), with the same weights at every step.
- Ŷ(t) = φ(X(t)Wₓ) ⊗ Ŷ(t−1) + b: the current inputs are multiplied element-wise by the previous outputs, with Wₓ of shape n_inputs × n_neurons shared across steps.

## 102. What is a memory cell, and what is the difference between a cell's hidden state and its output?
Type: foundation

A memory cell (or just cell) is any part of a neural network that preserves some state across time steps. A single recurrent neuron or a layer of recurrent neurons is the most basic cell: since its output depends on all the earlier inputs, it has a form of memory. A basic cell can only learn short patterns, typically about 10 steps long (it depends on the task); the gated cells later in the chapter (LSTM, GRU) manage roughly 10 times longer.

The hidden state h(t) is what the cell carries from one step to the next. It is a function of the current inputs and the previous state:

```math
h(t) = f( x(t), h(t−1) )
```

The output ŷ(t) is what the cell hands to the next layer at step t. In a basic cell the output simply equals the state, but in more complex cells they can differ: an LSTM cell, for example, carries a long-term state that it never outputs directly. Feeding back the hidden state rather than the output is called state feedback, and it is the usual design today.

Pages: 800-801 (Memory Cells)

### Choices
- The hidden state is the set of weights the cell learns during training, while the output is the prediction; in every kind of cell the two are different tensors.
- The hidden state is what the cell passes to the layer above at each step, while the output is what it carries to the next time step; in a basic cell both are zero at first.
- The hidden state is the long-term memory and the output is the short-term memory; every cell, including a basic recurrent layer, keeps the two as separate vectors.
+ The hidden state is what the cell carries from one time step to the next, while the output is what it emits at that step; in a basic cell the two are equal, in others they can differ.

## 103. What are sequence-to-sequence, sequence-to-vector, vector-to-sequence and encoder-decoder networks?
Type: foundation

They are the four ways to wire an RNN's inputs and outputs:

- Sequence-to-sequence: an input at every step and an output at every step. Example: feed the last N days of a series and train the outputs to be the same series shifted one day into the future.
- Sequence-to-vector: an input at every step, but all outputs are ignored except the last one. Example: read a review word by word and output one sentiment score.
- Vector-to-sequence: one input vector, fed again at every step, and an output at every step. Example: an image (or a CNN's output for it) in, a caption out.
- Encoder-decoder: a sequence-to-vector network (the encoder) followed by a vector-to-sequence network (the decoder). Example: translation. The encoder turns the whole source sentence into one vector, and the decoder unfolds it into the target sentence.

Figure: seq_patterns.svg | The four input/output patterns of a recurrent network

The encoder-decoder beats translating on the fly with a plain sequence-to-sequence RNN because the last words of a sentence can change how its first words should be translated, so the model must see the whole sentence before it starts writing.

Pages: 801-803 (Input and Output Sequences)

### Choices
- Sequence-to-vector keeps an output at every step; sequence-to-sequence keeps only the last one; an encoder-decoder is a vector-to-sequence network followed by a sequence-to-vector network.
+ Sequence-to-sequence keeps an output at every step; sequence-to-vector keeps only the last one; vector-to-sequence repeats one input vector; an encoder-decoder is sequence-to-vector then vector-to-sequence.
- Sequence-to-sequence keeps an output at every step; sequence-to-vector averages all the outputs; vector-to-sequence feeds the vector at the first step only; an encoder-decoder is two sequence-to-sequence networks.
- Sequence-to-sequence needs inputs and outputs of different lengths; sequence-to-vector needs a fixed input length; an encoder-decoder is a sequence-to-sequence network that translates each word as it arrives.

## 2. How does backpropagation through time (BPTT) train a recurrent network?

Backpropagation through time is ordinary backpropagation applied to the unrolled network, which is a feedforward network with one copy of the cell per time step:

1. Forward pass through the unrolled network, producing an output at each step.
2. Compute the loss on the output sequence. The loss may ignore some outputs; a sequence-to-vector model only uses the last one.
3. Propagate the gradients backward. They enter only through the outputs the loss uses, then travel back to earlier steps through the hidden states.
4. The same parameters W and b are used at every step, so each parameter's gradient adds up the contributions from all the steps. One gradient descent step then updates them.

Figure: bptt.svg | BPTT with a loss that uses only the last three outputs: gradients enter through those outputs and flow back through every earlier step

PyTorch's autograd does all of this, whether you loop over the time steps yourself or call nn.RNN. The catch is that the unrolled network is as deep as the sequence is long, so long sequences train slowly and are prone to unstable gradients.

Pages: 803-804, 846 (Training RNNs; Handling Long Sequences)

### Choices
- It trains a separate copy of the cell for each time step, each with its own weights, running regular backpropagation on one step at a time from last to first.
- It unrolls the network and backpropagates only through the last time step, since the hidden states of earlier steps are treated as constants with no gradient.
+ It unrolls the network through time and runs regular backpropagation on it; since the weights are shared across steps, each parameter's gradient sums the contributions from every step.
- It replaces gradient descent with a recurrence that carries the weight updates forward from step to step, so no backward pass through the sequence is needed.

## 104. What are a time series, forecasting, seasonality, a trend and autocorrelation?
Type: foundation

A time series is data with values at different time steps, usually at regular intervals (daily ridership, hourly temperature). With one value per time step it is univariate; with several (bus and rail ridership each day) it is multivariate. Forecasting means predicting future values, and it is the most common task; others are imputation (filling in missing past values), classification and anomaly detection.

- Seasonality: a pattern that repeats with a fixed period. Chicago ridership repeats every week (weekly seasonality) and, more noisily, every year.
- Trend: a long-term rise or fall, such as ridership declining steadily from 2016 to 2019. A rolling average (the mean over, say, the last 12 months) smooths out the seasonality and makes the trend visible.
- Autocorrelation: a series is autocorrelated when it is correlated with a lagged copy of itself. Ridership lagged by 7 days tracks the actual series closely, which is why copying last week's value forecasts it well.

Pages: 808, 811-812, 815 (Forecasting a Time Series)

### Choices
+ Seasonality is a pattern repeating with a fixed period, a trend is a long-term rise or fall, and autocorrelation means the series is correlated with a lagged copy of itself.
- Seasonality is a long-term rise or fall, a trend is a pattern repeating with a fixed period, and autocorrelation means two different series move together over time.
- Seasonality is the noise left after removing the trend, a trend is the rolling average of that noise, and autocorrelation means a series has several values at each time step.
- Seasonality is a pattern repeating with a fixed period, a trend is a long-term rise or fall, and autocorrelation means the statistical properties of the series stay constant over time.

## 105. What is differencing, what is a stationary time series, and why difference a series before modelling it?
Type: foundation

Differencing replaces each value by its change from an earlier value: y(t) − y(t−k) for a lag k. A stationary series is one whose statistical properties stay the same over time, with no trend and no seasonality. Stationary series are easier to study, and classical models such as ARMA assume them, so differencing is the standard way to get closer to one:

- One-step differencing gives the slope of the series, so a linear trend becomes a constant: [3, 5, 7, 9, 11] becomes [2, 2, 2, 2]. A quadratic trend needs two rounds: [1, 4, 9, 16, 25, 36] becomes [3, 5, 7, 9, 11], then [2, 2, 2, 2]. In general d rounds remove polynomial trends up to degree d.
- Differencing with a lag equal to the season's period (7 days, 12 months) removes that seasonality, and the trend along with it.

Figure: differencing.svg | Subtracting the value from 7 days earlier removes the weekly pattern and turns the steady decline into a roughly constant negative value

To forecast, predict the differenced series, then add back the past values that were subtracted.

Pages: 809, 816-819 (Forecasting a Time Series; The ARMA Model Family)

### Choices
- Differencing subtracts the series' mean and divides by its standard deviation; it makes a series stationary by putting every value on the same scale.
- Differencing replaces each value by the average of the last few values; it makes a series stationary by smoothing out the noise so only the trend remains.
- Differencing subtracts an earlier value from each value; it makes a series less stationary, which is needed because ARMA models can only fit trends and seasonality.
+ Differencing subtracts an earlier value from each value; it removes trend and seasonality, moving the series toward stationarity (statistical properties constant over time).

## 3. What is naive forecasting, and which metrics does the chapter use to compare forecasts against it?

Naive forecasting copies a past value as the forecast, usually the latest known one (tomorrow will be like today). For the Chicago ridership data, copying the value from 7 days earlier works better, because the series has a strong weekly seasonality. It needs no training and is often surprisingly hard to beat, so it sets the bar that every model must clear. Writing yᵢ for a target and ŷᵢ for its forecast, over m forecasts:

```math
MAE  = (1/m) ∑ |ŷᵢ − yᵢ|
MAPE = (1/m) ∑ |ŷᵢ − yᵢ| / |yᵢ|
MSE  = (1/m) ∑ (ŷᵢ − yᵢ)²
```

- MAE (mean absolute error): the average miss, in the series' own units (riders).
- MAPE (mean absolute percentage error): each error is divided by its target, so series of different sizes can be compared. With naive forecasts, rail had the lower MAE (about 42,143 against 43,916) but the higher MAPE (9.0% against 8.3%), simply because bus ridership is larger.
- MSE (mean squared error): squares each error, so large misses dominate. Prefer it when big errors hurt disproportionately.

Pages: 808, 811-812 (Forecasting a Time Series)

### Choices
- Forecasting with a weighted sum of the last p values and the last q forecast errors; it is judged with the MAE, which squares each error, and the MSE, which divides it by the target.
+ Copying a past value as the forecast (the latest one, or the one a season earlier); it is judged with the MAE in the series' units, the MAPE as a fraction of the target, and the MSE.
- Copying the mean of the whole training series as the forecast; it is judged with the MAE in the series' units, and with the MAPE, which penalizes large errors quadratically.
- Copying a past value as the forecast (the latest one, or the one a season earlier); it is judged with the MAPE in the series' units and the MAE as a fraction of the target.

## 4. Explain the ARMA forecasting equation, and what ARIMA and SARIMA add to it.

ARMA (autoregressive moving average) forecasts the next value as a weighted sum of recent values plus a weighted sum of its own recent forecast errors:

```math
ŷ(t) = ∑ᵢ₌₁..p αᵢ y(t−i) + ∑ᵢ₌₁..q θᵢ ε(t−i),   with ε(t) = y(t) − ŷ(t)
```

Here y(t) is the series' value at step t, ŷ(t) the forecast and ε(t) the forecast error. The first sum is the autoregressive part: regression on the last p values, with learned weights αᵢ. The second is the moving average part: a correction built from the last q forecast errors, with learned weights θᵢ. The numbers p and q are hyperparameters. ARMA assumes the series is stationary (no trend, no seasonality).

- ARIMA (I for integrated) first differences the series d times, which removes polynomial trends up to degree d, then applies ARMA, then adds back what differencing subtracted. The number d is called the order of integration.
- SARIMA (S for seasonal) also models a seasonal pattern of period s in the same way: P, D and Q play the roles of p, d and q, but at lags s, 2s, 3s and so on. That makes seven hyperparameters in total.

Pages: 817-820 (The ARMA Model Family)

### Choices
- ARMA sums the last p values and the last q values of a second series; ARIMA adds an intercept that absorbs the trend, and SARIMA adds one extra weight per day of the season.
- ARMA sums the last p forecast errors and a moving average of the last q values; ARIMA adds a seasonal component of period s, and SARIMA adds d rounds of differencing on top of it.
- ARMA sums the last p values only; ARIMA adds a weighted sum of the last q forecast errors, and SARIMA adds a rolling average over one seasonal period to smooth the inputs.
+ ARMA sums the last p values and the last q forecast errors with learned weights; ARIMA adds d rounds of differencing first, and SARIMA adds a seasonal copy (P, D, Q) with period s.

## 106. How do you turn one long time series into a training set, how should you split it, and should you shuffle it?
Type: foundation

Chop the series into every possible window of a fixed length, and pair each window with the value (or values) that come right after it. With a window of 56 days and a one-day-ahead task, each training instance is 56 consecutive values (time steps t − 55 to t) and its target is the value at t + 1. A series of length L gives L − 56 such instances, and neighbouring windows overlap heavily.

Figure: sliding_windows.svg | Every window of consecutive values is one training instance, and its target is the value that follows it

Splitting: split across time, with the training period first, then the validation period, then the test period, so the model is always evaluated on data later than anything it trained on.

Shuffling: shuffle the windows, not their contents. Gradient descent expects training instances to be independent and identically distributed, so the windows should come in random order, but the values inside each window must stay in time order.

The chapter also divides the ridership counts by one million so the values sit near the 0-1 range, which suits the default weight initialization and learning rate.

Pages: 822-825 (Preparing the Data for Machine Learning Models)

### Choices
- Cut the series into non-overlapping windows; split the windows at random into training, validation and test sets; never shuffle, since order within a batch carries the time information.
+ Use every window of consecutive values as an instance, with the following value as its target; split across time; shuffle the order of the windows but not the values inside them.
- Use every window of consecutive values as an instance, with the window's own mean as its target; split across time; shuffle the values inside each window to make them independent.
- Use each single value as an instance, with the next value as its target; split across time; keep the instances in time order so the recurrent layer's state carries over between batches.

## 107. In the chapter's simple RNN forecaster, why is there a linear layer after the recurrent layer, and what is it applied to?

The recurrent layer's last hidden state is not a usable forecast, for two reasons:

- Its size is wrong. The hidden state has one dimension per recurrent neuron (32 in the chapter), while the target has one value (tomorrow's ridership) or 14 values (the next two weeks).
- Its range is wrong. The recurrent layer uses the tanh activation, which only outputs values between −1 and +1, while the scaled ridership values occasionally exceed +1.

So a linear layer (no activation) maps the hidden state to the right number of outputs with an unrestricted range. In a sequence-to-vector model it is applied only to the output at the last time step, which summarizes the whole window. In a sequence-to-sequence model it is applied to the output of every time step: a linear layer acts on the last dimension of its input, so given a [batch, time, hidden] tensor it produces [batch, time, outputs].

For reference, the recurrent module returns two things: the top layer's outputs at every time step, and the final state of each layer.

Pages: 826-831, 844-845 (Forecasting Using a Simple RNN; Forecasting Using a Sequence-to-Sequence Model)

### Choices
- The recurrent layer cannot be trained by backpropagation on its own, so a linear layer is needed to receive the gradients; it is applied to the inputs before the recurrent layer.
- The recurrent layer outputs one value per time step, so a linear layer is needed to average them into one forecast; it is applied to the flattened [batch, time] outputs.
+ The hidden state has one value per recurrent neuron, each squashed into −1 to +1 by tanh, so a linear layer maps it to the right output size and range; it is applied to the last step's output.
- The hidden state has one value per recurrent neuron, each unbounded because of tanh, so a linear layer squashes it into the 0 to 1 range; it is applied to the first step's output.

## 8. How can a model trained to forecast one step ahead produce a 14-day forecast, and what's the catch?

Use it autoregressively, meaning the model's own outputs are fed back as inputs:

1. Give the model the latest window of real values and get its forecast for the next day.
2. Append that forecast to the end of the input sequence, as if it had actually happened.
3. Run the model again to get the day after, and repeat until you have 14 forecasts.

The catch is that errors accumulate. Each mistake becomes an input to every later forecast, so the forecasts drift further from reality the further ahead they go. Use this only for a small number of steps.

Figure: autoregressive_drift.svg | A one-step model that is only slightly wrong stays close at first, then drifts as each forecast is built on earlier forecasts

The alternative is to train the model to output all 14 values in one shot: each window's target becomes the vector of the next 14 values, and the output layer gets 14 neurons. Its day-14 forecast is still less accurate than its day-1 forecast, but errors are not compounded. The two can be combined: forecast 14 days at once, append them to the inputs, and run the model again for the following 14.

Pages: 837-838, 840-841 (Forecasting Several Time Steps Ahead)

### Choices
- Retrain the model 14 times, once for each horizon, using targets 1 to 14 days ahead; the catch is that the 14 models cannot share any of their weights.
- Feed it the same input window 14 times and average the 14 outputs; the catch is that the average is smoother than the real series, so the peaks are underestimated.
- Feed each forecast back in as the next input and repeat 14 times; the catch is that the model becomes non-causal, since its inputs now contain values from the future.
+ Feed each forecast back in as the next input and repeat 14 times; the catch is that errors accumulate, since every mistake becomes an input to all the later forecasts.

## 9. Why train a sequence-to-sequence forecaster when you only use its last time step's forecast, and how does the chapter build its targets?

In the sequence-to-sequence version, the model forecasts the next 14 values at every time step, not only at the last one: at step 0 it outputs forecasts for steps 1 to 14, at step 1 for steps 2 to 15, and so on. The target for a window is therefore a sequence as long as the window, holding a 14-value vector at each step (consecutive windows of the series, each shifted by one step).

The benefit is in training. The loss now has a term for every time step instead of only the last, so:

- many more error gradients flow into the model;
- they do not have to travel back through as many time steps, since they enter at every step. This stabilizes training and speeds up convergence;
- the model predicts from input sequences of every length, which may reduce overfitting to the training window length.

It is not cheating that the targets contain values that also appear in the inputs: an RNN is causal, meaning its output at step t depends only on inputs up to step t. After training, keep only the last time step's 14 forecasts. The chapter's sequence-to-sequence model reaches a validation mean absolute error of 23,350 for the next day and 35,315 for day 14.

Pages: 841-845 (Forecasting Using a Sequence-to-Sequence Model)

### Choices
+ Forecasting the next 14 values at every step puts a loss term at every step, so more gradients flow and travel less far back in time; the targets are 14-value windows shifted by one step.
- Forecasting the next 14 values at every step lets the model look at future inputs during training, which makes it more accurate; the targets are the input window shifted by 14 steps.
- Forecasting one value at every step and feeding it back in avoids accumulating errors, since each forecast is corrected by the next real input; the targets are the inputs shifted by one step.
- Forecasting the next 14 values at the last step only keeps the gradients from vanishing, since they enter at one place; the targets are single 14-value vectors, one per window.

## 108. Why are RNNs prone to unstable gradients, and why is tanh preferred over ReLU inside them?
Type: foundation

Unstable gradients means that the gradients either shrink toward zero (vanish) or grow without bound (explode) as they are propagated back through many layers, so training crawls or diverges. An RNN run over many time steps is, once unrolled, a very deep network, so it has this problem like any deep network.

Recurrence adds a twist. The same weights are applied at every time step. Suppose an update makes the outputs at the first step slightly larger. The same weights then make the second step's outputs slightly larger again, and the third's, and so on, until the outputs explode. A nonsaturating activation such as ReLU has no upper limit, so it does nothing to stop this, and can make an RNN less stable. A saturating activation such as the hyperbolic tangent (tanh) flattens out at −1 and +1, so the outputs stay bounded. That is why tanh is the default.

Figure: tanh_vs_relu.svg | tanh levels off at −1 and +1, so repeated application cannot blow up; ReLU grows without limit

Other remedies: a smaller learning rate, monitoring the gradient sizes and applying gradient clipping (capping the gradients during backpropagation), good initialization, dropout, and layer normalization.

Pages: 846-847 (Handling Long Sequences; Fighting the Unstable Gradients Problem)

### Choices
- An unrolled RNN is shallow, so its gradients are too large; tanh is preferred because it is nonsaturating, so it keeps the gradients from shrinking as they flow back through time.
+ An unrolled RNN is very deep and reuses the same weights at every step, so small increases compound; tanh is preferred because it saturates, keeping the outputs between −1 and +1.
- An unrolled RNN is very deep and reuses the same weights at every step, so small increases compound; ReLU is preferred in practice because it never saturates, so its gradient never vanishes.
- An RNN forgets its first inputs because information is lost at every step; tanh is preferred because it stores those inputs in a separate long-term state protected by gates.

## 109. Why does batch normalization work poorly inside a recurrent layer, and what is used instead?
Type: foundation

Batch normalization (BN) standardizes each feature using the mean and standard deviation computed across the instances of the mini-batch, then rescales and shifts it with learned parameters. Layer normalization (LN) does the same standardization, but across the features of a single instance, so it does not depend on the other instances in the batch.

In an RNN, there are two places a normalization layer could go:

- Between recurrent layers (vertically, from one layer of a deep RNN to the next). BN can be used here, and was found to be slightly better than nothing.
- Between time steps (horizontally, inside the memory cell). BN gives poor results here: the same BN layer, with the same parameters, would be applied at every time step, whatever the actual scale and offset of the inputs and hidden state at that step.

Layer norm tends to work a bit better within recurrent layers. It is usually applied at each time step, just before the activation function. PyTorch's nn.RNN does not support it (nor dropout between time steps; its dropout argument only adds dropout after each recurrent layer), so you have to write the loop over time steps yourself. Layer norm does not always help; it tends to work better in gated cells (LSTM, GRU).

Pages: 847-848 (Fighting the Unstable Gradients Problem)

### Choices
- Batch norm cannot be differentiated through time, so it blocks the gradients between steps; dropout between time steps is used instead, which nn.RNN applies through its dropout argument.
- Batch norm normalizes across the features of one instance, which erases the hidden state; layer norm, which normalizes across the batch, is applied after each stack of recurrent layers.
+ One batch norm layer with the same parameters would be reused at every time step regardless of each step's scale; layer norm, applied before the activation at each step, tends to work better.
- One batch norm layer would be needed per time step, which costs too many parameters; layer norm, applied only between recurrent layers and never between time steps, is used instead.

## 110. Write the LSTM cell's equations, and explain what each one computes.
Type: foundation

An LSTM (long short-term memory) cell keeps two state vectors: a short-term state h(t), which is also its output, and a long-term state c(t). At each step, the current input x(t) and the previous short-term state h(t−1) are fed to four fully connected layers:

```math
i(t) = σ( Wxiᵀ x(t) + Whiᵀ h(t−1) + bi )
f(t) = σ( Wxfᵀ x(t) + Whfᵀ h(t−1) + bf )
o(t) = σ( Wxoᵀ x(t) + Whoᵀ h(t−1) + bo )
g(t) = tanh( Wxgᵀ x(t) + Whgᵀ h(t−1) + bg )
c(t) = f(t) ⊗ c(t−1) + i(t) ⊗ g(t)
y(t) = h(t) = o(t) ⊗ tanh( c(t) )
```

- σ is the logistic (sigmoid) function, with outputs from 0 to 1, and ⊗ is element-wise multiplication. Multiplying by a value near 0 closes a gate, near 1 opens it.
- g(t) is the main layer: the candidate new content, computed as a simple RNN cell would.
- f(t) is the forget gate: which parts of the old long-term state to keep.
- i(t) is the input gate: which parts of g(t) to add to the long-term state.
- o(t) is the output gate: which parts of the long-term state (passed through tanh) to read out as h(t) and y(t).
- Each W and b is the weight matrix or bias of one of the four layers.

Figure: lstm_cell.svg | The long-term state c runs along the top: multiplied by the forget gate, then added to; the output gate filters tanh(c) into h

The key line is the fifth: the long-term state is only multiplied by a gate and added to, so a memory can pass through many steps almost untouched.

Pages: 849-853 (LSTM cells)

### Choices
- c(t) = z(t) ⊗ c(t−1) + (1 − z(t)) ⊗ g(t): a single gate z decides both how much old state to keep and how much new content to write, and the whole state is output at every step.
- c(t) = i(t) ⊗ c(t−1) + f(t) ⊗ g(t) and h(t) = o(t) ⊗ tanh(c(t)): the input gate scales the old long-term state, the forget gate admits the new content, the output gate reads out.
+ c(t) = f(t) ⊗ c(t−1) + i(t) ⊗ g(t) and h(t) = o(t) ⊗ tanh(c(t)): the forget gate scales the old long-term state, the input gate admits new content, the output gate reads out.
- c(t) = f(t) ⊗ c(t−1) + i(t) ⊗ g(t) and h(t) = tanh(o(t) + c(t)): the gates are tanh layers with outputs from −1 to +1, added to the states rather than multiplied.

## 10. Write the GRU cell's equations, and explain how the GRU simplifies the LSTM cell.

The GRU (gated recurrent unit) cell is a simplified LSTM cell. For one instance at time step t, with input x(t) and previous state h(t−1):

```math
z(t) = σ( Wxzᵀ x(t) + Whzᵀ h(t−1) + bz )
r(t) = σ( Wxrᵀ x(t) + Whrᵀ h(t−1) + br )
g(t) = tanh( Wxgᵀ x(t) + Whgᵀ (r(t) ⊗ h(t−1)) + bg )
h(t) = z(t) ⊗ h(t−1) + (1 − z(t)) ⊗ g(t)
```

Here σ is the sigmoid function (outputs between 0 and 1), ⊗ is element-wise multiplication, and each W and b is a layer's weight matrix or bias. Compared with the LSTM:

- One state vector h(t) replaces the separate short-term and long-term states.
- One gate controller, z(t), does the work of both the forget gate and the input gate. Where z is near 1, the old state is kept and the candidate g(t) is ignored; where it is near 0, the old content is erased and g(t) is written. So a memory location is always erased before something new is stored in it.
- There is no output gate: the full state is output at every step. Instead a new gate, r(t), controls how much of the previous state is shown to the main layer g(t).

A GRU often performs as well as an LSTM, with fewer parameters. Both still struggle with patterns longer than about 100 time steps.

Pages: 854-856 (GRU cells)

### Choices
- It keeps the LSTM's two states but drops the forget gate, so the long-term state is never erased; the input and output gates are computed from the long-term state instead of the short-term one.
- It merges the two states into one and replaces all the gates with a single tanh layer, so it has no gates at all; this makes it identical to a simple recurrent cell with twice as many neurons.
- It keeps separate forget, input and output gates, each a sigmoid layer fed with x(t) and h(t−1), and a long-term state c(t) that is only multiplied by a gate and added to.
+ It merges the two states into one, lets a single gate z act as both forget and input gate, and drops the output gate; a gate r controls how much old state the main layer sees.

## 111. What is a 1D convolutional layer, and what do its kernel size, stride and padding do to a sequence?
Type: foundation

A 1D convolutional layer slides several small kernels (also called filters) along a sequence. At each position, a kernel computes a weighted sum of the few consecutive time steps under it (across all the input features), so each kernel learns to detect one very short pattern, no longer than the kernel size. Each kernel produces one output sequence, called a 1D feature map; with 10 kernels the output can be seen as a single sequence with 10 features per step. The layer keeps no state from one position to the next, unlike a recurrent layer.

- Kernel size: how many consecutive time steps each output looks at.
- Stride: how far the kernel moves between outputs. A stride of 2 produces roughly half as many output steps (downsampling).
- Padding: with "same" padding and a stride of 1, zeros are added at the ends so the output is as long as the input. With "valid" padding (none), the output is shorter, since the kernel must fit entirely inside the sequence.

Whenever the output is shorter than the input, the training targets must be adjusted to line up with it. In PyTorch, a 1D convolutional layer expects the features dimension before the time dimension, the opposite of a batch-first recurrent layer, so the last two dimensions must be swapped before and after it.

Pages: 857 (Using 1D convolutional layers to process sequences)

### Choices
- It applies the same recurrent cell to a small window of steps, carrying a hidden state between windows; a larger stride lengthens the output, and "valid" padding keeps the length unchanged.
- It slides small kernels along the sequence, each detecting a short pattern; a stride above 1 or "same" padding shortens the output, while "valid" padding with stride 1 keeps the length unchanged.
+ It slides small kernels along the sequence, each detecting a short pattern, with no state; a stride above 1 or "valid" padding shortens the output, while "same" padding with stride 1 keeps the length.
- It spreads each kernel's inputs apart by a rate that doubles at each layer; a stride above 1 widens the receptive field, while "same" padding makes the layer unable to see future steps.

## 11. When a strided 1D convolutional layer feeds a GRU, as in the chapter's downsampling model, what changes about the sequence and the targets?

The chapter's model puts a 1D convolutional layer (kernel size 4, stride 2, no padding) in front of a GRU layer, followed by a linear output layer. The convolution shortens the sequence by about half, and the targets must be changed to match its outputs.

Figure: conv1d_downsampling.svg | With kernel size 4 and stride 2, output step 0 summarizes input steps 0 to 3, output step 1 summarizes steps 2 to 5, and so on

- Cropping. The first output is computed from input steps 0 to 3, so the first thing it can honestly forecast is steps 4 to 17, not steps 1 to 14. The targets for the first three input steps are dropped.
- Downsampling. Because of the stride, there is only one output for every two input steps, so only every second remaining target is kept.

The kernel is at least as large as the stride, so no input step is skipped: the layer can learn to keep the useful information and drop only details. Because the GRU now sees a sequence half as long, it can detect patterns twice as long in the original series, so the chapter doubles the window to 112 days (which gives 55 steps after the convolution).

Shapes also need care: the convolutional layer wants [batch, features, time], while the batch-first GRU wants [batch, time, features], so the last two dimensions are swapped before and after the convolution.

Pages: 857-859 (Using 1D convolutional layers to process sequences)

### Choices
- The sequence keeps its length, since the kernel overlaps its neighbours; the targets are unchanged, but the window must be halved because the GRU now sees each input step twice.
- The sequence becomes about half as long; the targets are averaged in pairs so that each output forecasts the mean of the two input steps that it summarizes.
- The sequence becomes about twice as long, since each kernel emits several outputs; the targets are repeated twice, and the window is halved to keep the GRU's cost the same.
+ The sequence becomes about half as long; the first three targets are dropped, because the first output already sees input steps 0 to 3, and then every second target is kept.

## 112. What does it mean for a sequence model to be causal, and why does it matter for training and for forecasting?
Type: foundation

A model is causal if its output at time step t depends only on the inputs at steps up to t. It cannot look ahead.

Why it matters:

- Training with overlapping targets. In sequence-to-sequence forecasting, the target at step t contains values that appear later in the same input window. That is only legitimate if the output at step t cannot see those later inputs. With a causal model it is not cheating; with a non-causal one, the model would simply copy the answers and learn nothing useful.
- Forecasting. At prediction time the future does not exist yet, so a model that relied on future inputs during training would have nothing to rely on.

Which models are causal:

- A recurrent layer that reads left to right is causal by construction: its state at step t was built from steps 0 to t only.
- A 1D convolutional layer is causal only if its kernel never covers a future step. Padding equally on both sides ("same" padding) centres the kernel, so each output sees a few future steps. Padding on the left only fixes this: WaveNet pads each layer's input on the left with as many zeros as the dilation rate, which also keeps the sequence length unchanged.

Pages: 842, 861 (Forecasting Using a Sequence-to-Sequence Model; WaveNet)

### Choices
+ Its output at step t depends only on inputs up to step t; this is what makes it legitimate to train with targets that overlap later inputs, and it holds for RNNs and left-padded convolutions.
- Its output at step t depends on the whole input sequence; this is what lets it use later inputs to correct earlier forecasts, and it holds for RNNs and for convolutions with "same" padding.
- Its output at step t depends only on the input at step t; this is what lets it run in parallel over all time steps, and it holds for convolutions but not for recurrent layers.
- Its output at step t depends only on inputs up to step t; this is what prevents errors from accumulating when forecasts are fed back in, and it holds for convolutions padded on the right.

## 12. How does a WaveNet-style stack of dilated causal convolutions work?

WaveNet handles sequences with no recurrent layer at all. It stacks 1D convolutional layers with a kernel size of 2, and doubles the dilation rate at every layer: 1, 2, 4, 8, and so on. The dilation rate is how far apart a neuron's inputs are: with dilation 4, a neuron combines the current step and the step 4 positions earlier.

Figure: wavenet_dilation.svg | Each layer combines two inputs, twice as far apart as in the layer below, so the number of input steps one output can see doubles per layer

The receptive field, meaning the span of input steps one output depends on, doubles with each layer: 2 steps after the first layer, 4 after the second, 8 after the third, and 1,024 after ten layers (dilations 1 to 512). Lower layers learn short-term patterns and higher layers long-term ones. Ten such layers act like one convolutional layer with a kernel of size 1,024, but far faster and with far fewer parameters, which is why WaveNet can process audio with tens of thousands of time steps per second, where even LSTM and GRU cells fail.

To stay causal and keep the sequence length, each layer's input is padded on the left only, with as many zeros as its dilation rate. Since the length never changes, the full per-step targets can be used with no cropping.

The original paper stacked that block of ten layers three times. The chapter's simplified version uses dilations 1, 2, 4, 8 twice, each layer followed by ReLU, then a linear output layer.

Pages: 859-862 (WaveNet)

### Choices
- It stacks convolutional layers with a stride that doubles at every layer, so the sequence is halved each time; ten layers shrink 1,024 steps to one, and padding on both sides keeps it causal.
+ It stacks convolutional layers with kernel size 2 and a dilation rate that doubles at every layer, so the receptive field doubles too; padding on the left only keeps it causal.
- It stacks convolutional layers with kernel size 2 and a dilation rate that doubles at every layer, so the receptive field grows by 2 steps per layer; padding on the right only keeps it causal.
- It stacks GRU layers, each reading every second output of the layer below, so higher layers hold longer memories; reading left to right is what keeps it causal.

## 113. You swap tanh for ReLU in a simple RNN that reads 200-step sequences. After a few hundred training steps the loss jumps around, then becomes NaN. What is happening, and what do you try?
Type: scenario

This is the unstable gradients problem in its exploding form, and the swap to ReLU made it worse.

Reasoning:

1. Unrolled over 200 time steps, the RNN is a 200-layer network that applies the same weights at every layer.
2. If an update makes the outputs slightly larger at one step, the same weights make them larger again at the next step, and so on. Over 200 steps a small growth factor compounds into huge activations, and the gradients explode in the same way.
3. ReLU is nonsaturating: it has no upper bound, so nothing stops the growth. Once numbers overflow, the loss becomes NaN.

What to try, roughly in this order:

- Go back to tanh, which saturates at −1 and +1 and is the default for exactly this reason.
- Lower the learning rate.
- Monitor the gradient norms, and add gradient clipping.
- Add layer normalization inside the cell, just before the activation (this needs a hand-written loop over time steps).
- Consider LSTM or GRU cells, or shortening the sequence with a strided 1D convolutional layer, since 200 steps is also beyond a simple cell's memory.

Batch normalization between time steps is not a fix; it gives poor results there.

Pages: 846-848 (Handling Long Sequences; Fighting the Unstable Gradients Problem)

### Choices
- The network is forgetting its first inputs, so the loss has nothing to fit; keep ReLU, and add batch normalization between time steps to restore the early signal.
- The gradients are vanishing, since ReLU outputs zero for negative inputs; raise the learning rate, and remove any gradient clipping so that the updates become large enough.
+ The outputs and gradients are exploding, since shared weights compound growth and ReLU has no upper bound; return to tanh, lower the learning rate, and clip the gradients.
- The model is overfitting to the window length, which shows up as NaN on long windows; keep ReLU, and shuffle the values inside each window as regularization.

## 114. You have yearly financial data for 10,000 companies from 2001 to 2019. A colleague trains on 8,000 companies and tests on the other 2,000, using all the years for both, and reports an excellent test error. What should worry you?
Type: scenario

The test error is probably optimistically biased, because the test set is not independent of the training set.

Reasoning:

1. With time series, the default is to split across time: train on the earlier period, validate on a later one, test on the latest. That mimics real use, where the model always predicts a future it has not seen.
2. Splitting along another dimension, such as across companies, is sometimes acceptable, and it is tempting because it gives a longer training period. But it is only sound if the units are roughly independent.
3. Companies are not. Whole economic sectors rise and fall together, so many of the 2,000 test companies are strongly correlated with training companies over the very same years. The model has in effect already seen what happened to the test companies' sectors in each year.
4. So the test error measures something easier than the real task, and the true generalization error on future years will be worse.

What to do: hold out the most recent years for validation and testing (for all companies), or at least check the model on a period later than anything in the training set before trusting the number.

Pages: 825 (Preparing the Data for Machine Learning Models)

### Choices
- The training set is too small: with only 8,000 companies the model will underfit, so the reported test error is pessimistic and more companies should be moved into training.
+ Companies are correlated within the same years, so the test set is not independent of the training set and its error is optimistically biased; split across time instead.
- The windows were not shuffled within each company, so gradient descent saw correlated batches; shuffling the years inside every company's series would remove the bias.
- The series were not differenced first, so the test error is inflated by the shared trend; differencing each company's series would make the split across companies sound.

## 115. Your LSTM forecasts next-day rail ridership with a validation mean absolute error of 40,500 riders on March-May 2019, and a colleague calls it a success. Using the chapter's numbers, is it?
Type: scenario

No. An error number means nothing until it is set against baselines, and this one barely clears the weakest of them.

The chapter's results for the same series and roughly the same period (mean absolute error, in riders):

- Naive forecasting (copy the value from 7 days earlier): 42,143.
- SARIMA, a classical statistical model: 32,041.
- A linear model on the last 56 days: 37,726.
- A simple RNN with 32 neurons: 30,659. A three-layer RNN: 29,273.
- A simple RNN that also sees bus ridership and tomorrow's day type: 23,227.

So 40,500 is only about 4% better than copying last week's value, and worse than a linear model, SARIMA and a plain RNN. Something is wrong with the LSTM rather than right.

What to check:

1. Input scaling: the chapter divides ridership by one million so values sit near the 0-1 range.
2. The learning rate and training length (the book notes LSTMs may need some hyperparameter tuning here).
3. That the model reads the right time steps, with windows built correctly.
4. Whether informative inputs are missing: tomorrow's day type (weekday, Saturday, Sunday or holiday) is known in advance and helps a lot.

Pages: 811, 821, 826, 829, 834, 836 (Forecasting a Time Series; The ARMA Model Family; Forecasting Using a Linear Model; Forecasting Using a Simple RNN; Forecasting Using a Deep RNN; Forecasting Multivariate Time Series)

### Choices
- Yes: any error below 10% of typical ridership is a success, and since LSTM cells have a long-term memory they cannot do worse than a simple RNN on the same data.
- No: the error should be judged with the MSE instead, because the MAE cannot be compared between models; once converted, the LSTM would likely beat all the baselines.
- Yes: it beats naive forecasting at 42,143, which is the only baseline that matters; classical models such as SARIMA are not comparable to neural networks.
+ No: it barely beats naive forecasting at 42,143 and is worse than SARIMA at 32,041, a linear model and a simple RNN, so the model or its training has a problem to find.

## 116. You forecast 14 days by running a one-step-ahead RNN repeatedly on its own outputs. Days 1 to 3 are accurate, but by days 10 to 14 the forecasts have drifted far from reality. Why, and what are the alternatives?
Type: scenario

This is error accumulation, the known weakness of forecasting one step at a time.

Reasoning:

1. The model was trained only on windows of real values, to predict the next real value.
2. From day 2 on, its input window contains its own earlier forecasts, treated as if they had happened. Each forecast carries a small error.
3. Those errors are now inputs, so they cause further errors, which are fed back in again. By day 10 a large part of the recent window is made of forecasts built on forecasts, and the errors have compounded.

Alternatives:

- Train a sequence-to-vector model to output all 14 values in one shot: each window's target is the vector of the next 14 values. It never consumes its own outputs, so nothing compounds. Its day-14 forecast is still less accurate than its day-1 forecast, simply because the far future is harder.
- Better, train a sequence-to-sequence model that forecasts the next 14 values at every time step, and use only the last step's output. The extra loss terms stabilize and speed up training.
- To go beyond 14 days, forecast 14 at a time and feed those back in, which compounds far fewer times than feeding back one day at a time.

Pages: 837-838, 840-842 (Forecasting Several Time Steps Ahead; Forecasting Using a Sequence-to-Sequence Model)

### Choices
+ Each forecast becomes an input to the later ones, so errors accumulate; train a model that outputs all 14 values at once, as a sequence-to-vector or sequence-to-sequence model.
- The RNN forgets the start of its window after about 10 steps, so late forecasts lack context; switch to LSTM cells and keep feeding forecasts back one day at a time.
- The series is not stationary, so the forecasts follow the trend away from the data; difference the series twice and keep feeding forecasts back one day at a time.
- Each forecast becomes an input to the later ones, so the model is no longer causal; pad the inputs on the left only, as WaveNet does, to restore causality.

## 117. You put a 1D convolutional layer (kernel size 4, stride 2, no padding) in front of your GRU forecaster, with 112-day input windows and per-step targets of length 112. Training fails with a shape mismatch in the loss. What went wrong, and how do you fix the targets?
Type: scenario

The convolution shortened the sequence, but the targets still have one entry per input step.

Step by step:

1. Output length. With no padding, the kernel must fit inside the sequence, and it moves 2 steps at a time:

```math
output length = floor( (112 − 4) / 2 ) + 1 = 55
```

So the GRU and the output layer produce 55 forecasts per window, while the targets hold 112.

2. Which targets match which outputs. Output 0 is computed from input steps 0 to 3, so it has already seen step 3; the earliest forecast it can make is for the steps after 3 (steps 4 to 17 for a 14-day forecast). In the original targets, that is the entry at index 3. Entries 0, 1 and 2 must be dropped: no output has seen so little.
3. Output 1 sees steps 2 to 5, so it matches the target at index 5, output 2 the one at index 7, and so on. Keep every second target from index 3: indices 3, 5, 7, ..., 111, which is exactly 55 targets.

Simply truncating the targets to the first 55 would make the shapes agree but pair each output with the wrong target: output 1 would be asked to forecast from step 2 after having seen step 5, so it could cheat. The alternative that avoids all this is stride 1 with padding that preserves the length (left padding only, to stay causal).

Pages: 857-859 (Using 1D convolutional layers to process sequences)

### Choices
- The layer outputs 56 steps, half of 112; keep every second target starting from index 0, since the first output corresponds to the first input step.
- The layer outputs 109 steps, since only the kernel size shortens a sequence; drop the first three targets and keep all the others at their original spacing.
+ The layer outputs 55 steps; drop the first three targets, since the first output has already seen steps 0 to 3, then keep every second one from there.
- The layer outputs 55 steps; keep the first 55 targets and discard the rest, since each output forecasts from the same position as the input step with its index.

## 118. You must classify one-second audio clips sampled 16,000 times per second. An LSTM fed the raw samples trains very slowly and never beats chance. Why, and what does the chapter suggest instead?
Type: scenario

The sequences are far too long for a recurrent network.

Why:

1. Each clip is a sequence of 16,000 time steps. Unrolled, the LSTM is a 16,000-layer network, so training is very slow and gradients are unstable.
2. Memory is the bigger problem. LSTM and GRU cells handle longer patterns than simple cells, but they still have a hard time with long-term patterns in sequences of 100 steps or more. The sounds that distinguish the classes span thousands of samples.
3. Recurrent layers cannot be parallelized across time steps, so nothing makes up for the length.

What to do:

- Shorten the sequence before the recurrent layers. A stack of strided 1D convolutional layers (stride 2 halves the length each time, with a kernel at least as large as the stride so no sample is skipped) can cut 16,000 steps down to a length a GRU or LSTM can handle, while learning which details to keep.
- Or drop recurrence entirely and use a WaveNet-style stack of dilated causal convolutions. Doubling the dilation rate at each layer doubles the receptive field, so ten layers cover 1,024 samples and repeating the block covers more. This architecture was designed for raw audio.

In both cases the convolutional layers hold no state, so they run in parallel and suffer less from unstable gradients.

Pages: 856-857, 859-860, 863 (GRU cells; Using 1D convolutional layers to process sequences; WaveNet)

### Choices
- The LSTM is overfitting 16,000 inputs per clip; add dropout between time steps and layer normalization, then train for longer on the raw samples.
- LSTM cells cannot process inputs with a single feature per step; duplicate the audio into several channels, then switch to GRU cells, which have fewer parameters.
- The sequences are too short for the long-term state to fill up; concatenate several clips into longer sequences so that the forget gate has something to learn.
+ LSTM cells struggle beyond about 100 steps and 16,000 is far more; shorten the sequence with strided 1D convolutional layers, or use dilated convolutions as in WaveNet.
