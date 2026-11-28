# Chapter 13 — Processing Sequences Using RNNs and CNNs

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problems 1, 3, 6 and 7 are ours: from-scratch
implementations of the chapter's building blocks, with our solutions.
Problems 2, 4 and 5 were flashcards (additional exercises 6, 5 and 7) that
asked for code; their solutions are ours, following the chapter's code.
Problems 8 to 13 are the book's exercises 9, 10 and 11. Exercises 9 (two
parts) and 10 (three parts) use the author's solutions from the end of
handson-mlp-main/13_processing_sequences_using_rnns_and_cnns.ipynb,
condensed into standalone scripts: the torchmetrics metrics are replaced by a
few lines of plain PyTorch, the Bach model is trained on a subsample for a
few epochs, and the audio synthesizer is left out. The author has not
published a solution for exercise 11 (QuickDraw), so that one is ours, on a
small subset of three classes. Book exercise 12 (record yourself saying yes
and no, then train an audio classifier) is left out: it needs your own voice
recordings and TorchAudio, so there is no dataset a script could load.
Problem 4 needs statsmodels, which is not in the repo's .venv (pip install
statsmodels).

## 1. A recurrent layer's forward pass from scratch
Source: ours
Solution: ours

Implement rnn_forward(X, W_x, W_y, b): the forward pass of a layer of simple
recurrent neurons over a whole mini-batch of sequences, using only matrix
products, additions and tanh. X has shape [batch, time steps, inputs]. Return
the outputs at every time step, shape [batch, time steps, neurons], and the
final state, shape [batch, neurons].

The starter creates an nn.RNN layer and extracts its weights in the book's
notation, so you can check your function against it: print the two shapes,
and whether your outputs and final state match what nn.RNN returns.

### Starter
```python
import torch
import torch.nn as nn

torch.manual_seed(42)
rnn = nn.RNN(input_size=3, hidden_size=5, batch_first=True)
X = torch.randn(4, 10, 3)  # 4 sequences, 10 time steps, 3 features

# nn.RNN stores its weights transposed, and has two bias vectors
W_x = rnn.weight_ih_l0.detach().T  # [n_inputs, n_neurons]
W_y = rnn.weight_hh_l0.detach().T  # [n_neurons, n_neurons]
b = (rnn.bias_ih_l0 + rnn.bias_hh_l0).detach()  # [n_neurons]

def rnn_forward(X, W_x, W_y, b):
    ...
```

### Hints
1. Read the batch size and the number of time steps from X's shape, and the
   number of neurons from W_y's shape.
2. The layer has no previous outputs at the first time step, so start with a
   state of zeros of shape [batch, neurons].
3. Loop over the time steps. At each step, take that step's inputs for the
   whole batch: X indexed at that step along dimension 1, shape
   [batch, inputs].
4. Apply the layer's equation: the new state is tanh of (the step's inputs
   times W_x, plus the previous state times W_y, plus b). The same W_x, W_y
   and b are used at every step.
5. Append each new state to a list.
6. After the loop, stack the list along dimension 1 to get
   [batch, time steps, neurons], and return it with the last state.
7. Call your function and print the shapes of its two results.
8. Call the nn.RNN layer on X inside torch.no_grad(). It returns the outputs
   and the final state; the final state has an extra leading dimension for
   the layer index, so take item 0.
9. Compare both pairs with torch.allclose (tolerance about 1e-6) and print
   the results.

### Solution
At time step t, a layer of recurrent neurons combines the current inputs
with its own outputs from the previous step:
Ŷ(t) = φ(X(t) Wx + Ŷ(t−1) Wŷ + b), where X(t) is [batch, inputs], Wx is
[inputs, neurons], Ŷ(t−1) is [batch, neurons] (all zeros at t = 0), Wŷ is
[neurons, neurons], b has one value per neuron, and φ is tanh by default in
nn.RNN. Because Ŷ(t−1) depends on the earlier steps, Ŷ(t) depends on all the
inputs since t = 0. Training this loop with autograd is backpropagation
through time: the loop is the unrolled network.

For a simple RNN the output at each step is also the hidden state, so the
last output and the final state are the same tensor. nn.RNN does the same
computation (much faster on a GPU thanks to cuDNN) but returns the final
state with shape [num_layers, batch, neurons].

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
rnn = nn.RNN(input_size=3, hidden_size=5, batch_first=True)
X = torch.randn(4, 10, 3)  # 4 sequences, 10 time steps, 3 features

# nn.RNN stores its weights transposed, and has two bias vectors
W_x = rnn.weight_ih_l0.detach().T  # [n_inputs, n_neurons]
W_y = rnn.weight_hh_l0.detach().T  # [n_neurons, n_neurons]
b = (rnn.bias_ih_l0 + rnn.bias_hh_l0).detach()  # [n_neurons]

def rnn_forward(X, W_x, W_y, b):
    batch_size, n_steps, _ = X.shape
    Y = torch.zeros(batch_size, W_y.shape[0])  # no previous outputs yet
    outputs = []
    for t in range(n_steps):
        Y = torch.tanh(X[:, t] @ W_x + Y @ W_y + b)
        outputs.append(Y)
    return torch.stack(outputs, dim=1), Y

outputs, last_state = rnn_forward(X, W_x, W_y, b)
print("Outputs:", outputs.shape, " Last state:", last_state.shape)

with torch.no_grad():
    ref_outputs, ref_last_state = rnn(X)
print("Outputs match:", torch.allclose(outputs, ref_outputs, atol=1e-6))
print("Last state matches:",
      torch.allclose(last_state, ref_last_state[0], atol=1e-6))
```

Expected output: Outputs: torch.Size([4, 10, 5])  Last state:
torch.Size([4, 5]); Outputs match: True; Last state matches: True.

## 2. A sliding-window dataset for time series
Source: flashcard a6
Solution: ours

Write the chapter's TimeSeriesDataset: a torch.utils.data.Dataset that turns
one long series of shape [length, n_features] into (window, target) pairs,
where each window is window_length consecutive time steps and the target is
the time step right after it.

Test it on the toy series 0, 1, 2, 3, 4, 5 (as a [6, 1] tensor) with a window
length of 3: print the dataset's length and every (window, target) pair.
Then wrap it in a DataLoader with batch size 2 and shuffle=True (seed 0) and
print the shape of each batch.

### Starter
```python
import torch
from torch.utils.data import DataLoader

my_series = torch.tensor([[0], [1], [2], [3], [4], [5]])
```

### Hints
1. Subclass torch.utils.data.Dataset. The constructor just stores the series
   and the window length.
2. Implement __len__: a window needs window_length steps plus one more step
   for its target, so the number of pairs is the series length minus the
   window length.
3. Implement __getitem__ for an index idx. Raise an IndexError if idx is
   past the end, so that a plain for loop over the dataset stops.
4. Compute end = idx + window_length, the first index after the window.
5. The window is the slice of the series from idx to end, and the target is
   the series at index end. Return both.
6. Create the dataset for the toy series with window length 3, print its
   length, and loop over it printing each window (flattened to a list) and
   its target.
7. Seed PyTorch with 0, create a DataLoader with batch size 2 and
   shuffle=True, and print the shapes of X and y for each batch.

### Solution
Every run of window_length consecutive values becomes an input, and the
value right after it becomes the target. Keep the series 2D even when it is
univariate (the chapter uses df[["rail"]] rather than df["rail"]), so a
DataLoader yields batches of shape [batch, window_length, n_features], which
is what a recurrent layer with batch_first=True expects. The training loader
uses shuffle=True, which shuffles whole windows (so batches are closer to
IID), not the values inside them. On real data, split the training,
validation and test sets across time, and scale the values to roughly the
0–1 range (the chapter divides ridership by one million).

```python
import torch
from torch.utils.data import DataLoader

my_series = torch.tensor([[0], [1], [2], [3], [4], [5]])

class TimeSeriesDataset(torch.utils.data.Dataset):
    def __init__(self, series, window_length):
        self.series = series  # shape [length, n_features]
        self.window_length = window_length

    def __len__(self):
        return len(self.series) - self.window_length

    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError("dataset index out of range")
        end = idx + self.window_length  # first index after the window
        window = self.series[idx : end]
        target = self.series[end]
        return window, target

my_dataset = TimeSeriesDataset(my_series, window_length=3)
print("Length:", len(my_dataset))
for window, target in my_dataset:
    print("Window:", window.flatten().tolist(), " Target:", target.tolist())

torch.manual_seed(0)
my_loader = DataLoader(my_dataset, batch_size=2, shuffle=True)
for X, y in my_loader:
    print("X:", X.shape, " y:", y.shape)
```

Expected output: Length: 3; windows [0, 1, 2], [1, 2, 3] and [2, 3, 4] with
targets [3], [4] and [5]; then two batches, with X of shape [2, 3, 1] then
[1, 3, 1], and y of shape [2, 1] then [1, 1].

## 3. Naive forecasting and its MAE and MAPE
Source: ours
Solution: ours

The starter downloads the Chicago Transit Authority daily ridership data (to
datasets/) and loads it into a DataFrame df indexed by date, with a bus and a
rail column. The series has a strong weekly seasonality, so use naive
forecasting: predict each day's ridership by copying the value from 7 days
earlier.

For the period from March 1 to May 31, 2019, compute and print the mean
absolute error (MAE) and the mean absolute percentage error (MAPE) of these
naive forecasts, for bus and for rail. Compute the two metrics yourself with
pandas arithmetic rather than with a metrics library.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import pandas as pd

def download_and_extract_ridership_data():
    tarball_path = Path("datasets/ridership.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/ridership.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")

download_and_extract_ridership_data()
path = Path("datasets/ridership/CTA_-_Ridership_-_Daily_Boarding_Totals.csv")
df = pd.read_csv(path, parse_dates=["service_date"])
df.columns = ["date", "day_type", "bus", "rail", "total"]  # shorter names
df = df.sort_values("date").set_index("date")
df = df.drop("total", axis=1)  # no need for total, it's just bus + rail
df = df.drop_duplicates()  # remove duplicated months (2011-10 and 2014-07)
```

### Hints
1. Keep only the bus and rail columns.
2. Build the naive forecasts by shifting the series 7 rows down with the
   DataFrame's shift method: each day then holds the value from one week
   earlier. Do this on the full series, before selecting the period, so the
   first week of March can look back into February.
3. Select the period 2019-03 to 2019-05 from both the forecasts and the true
   values using date-string slicing on the index.
4. The errors are the true values minus the forecasts.
5. The MAE is the mean of the absolute errors, per column.
6. The MAPE is the mean, per column, of the absolute value of each error
   divided by the true value for that day.
7. Print the MAE rounded to whole riders and the MAPE as a percentage.

### Solution
Naive forecasting copies a past value as the forecast. Here the value from 7
days earlier works well because the series is highly correlated with a
one-week-lagged copy of itself. It needs no training and is often
surprisingly hard to beat, so it sets the bar every model must clear.

The MAE is the average miss in riders. The MAPE divides each error by the
target, so it can be compared across series of different scales: rail has
the lower MAE but the higher MAPE, simply because bus ridership is larger.
The errors are the same thing as the 7-day differenced series,
df.diff(7), which is how the chapter computes them.

```python
from pathlib import Path
import tarfile
import urllib.request

import pandas as pd

def download_and_extract_ridership_data():
    tarball_path = Path("datasets/ridership.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/ridership.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")

download_and_extract_ridership_data()
path = Path("datasets/ridership/CTA_-_Ridership_-_Daily_Boarding_Totals.csv")
df = pd.read_csv(path, parse_dates=["service_date"])
df.columns = ["date", "day_type", "bus", "rail", "total"]  # shorter names
df = df.sort_values("date").set_index("date")
df = df.drop("total", axis=1)  # no need for total, it's just bus + rail
df = df.drop_duplicates()  # remove duplicated months (2011-10 and 2014-07)

series = df[["bus", "rail"]]
naive_forecasts = series.shift(7)["2019-03":"2019-05"]  # value 7 days before
targets = series["2019-03":"2019-05"]
errors = targets - naive_forecasts

mae = errors.abs().mean()
mape = (errors / targets).abs().mean()
for name in ["bus", "rail"]:
    print(f"{name}: MAE {mae[name]:,.0f} riders, MAPE {mape[name]:.1%}")
```

Expected output: bus: MAE 43,916 riders, MAPE 8.3%; rail: MAE 42,143 riders,
MAPE 9.0%.

## 4. Fit a SARIMA model with statsmodels
Source: flashcard a5
Solution: ours

Needs: pip install statsmodels (not in the repo's .venv).

Using the ridership DataFrame df loaded by the starter, fit a SARIMA model
to the daily rail ridership from January 1 to May 31, 2019, with p = 1,
d = 0, q = 0 and seasonal P = 0, D = 1, Q = 1, s = 7, and print its forecast
for June 1, 2019, next to the true value and the naive forecast (the value
from May 25).

One forecast proves little, so then evaluate the model the way the chapter
does: for every day from March 1 to May 31, 2019, fit the same model on the
data from January 1 up to the previous day, forecast that day, and print the
MAE over the period.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

def download_and_extract_ridership_data():
    tarball_path = Path("datasets/ridership.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/ridership.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")

download_and_extract_ridership_data()
path = Path("datasets/ridership/CTA_-_Ridership_-_Daily_Boarding_Totals.csv")
df = pd.read_csv(path, parse_dates=["service_date"])
df.columns = ["date", "day_type", "bus", "rail", "total"]  # shorter names
df = df.sort_values("date").set_index("date")
df = df.drop("total", axis=1)  # no need for total, it's just bus + rail
df = df.drop_duplicates()  # remove duplicated months (2011-10 and 2014-07)
```

### Hints
1. Select the rail column from 2019-01-01 to 2019-05-31 and call asfreq("D")
   on it to set the daily frequency explicitly; otherwise statsmodels has to
   guess it and warns.
2. Create an ARIMA object. Unlike Scikit-Learn, the data goes to the
   constructor, not to fit. Pass order=(1, 0, 0) for (p, d, q) and
   seasonal_order=(0, 1, 1, 7) for (P, D, Q, s).
3. Call fit(), which returns the fitted results object, then call its
   forecast() method: with no argument it forecasts the next day, as a
   one-element Series.
4. Print that forecast, the true rail value for 2019-06-01 and the rail
   value for 2019-05-25.
5. For the evaluation, build the period with pd.date_range from 2019-03-01
   to 2019-05-31.
6. Loop over the period shifted back by one day (the date range's shift
   method with −1), so each loop value is the last day of training data for
   one forecast.
7. Inside the loop, create and fit a new ARIMA model with the same orders on
   the rail series from January 1 up to that day, call forecast(), and
   append the single forecast value to a list.
8. Turn the list into a Series indexed by the period, subtract the true
   values for the period, and print the mean of the absolute differences.

### Solution
The ARIMA class covers the whole ARMA family: order gives p, d and q, and
seasonal_order gives P, D, Q and the seasonal period s. Unlike Scikit-Learn,
you pass the data to the constructor, not to fit(). asfreq("D") sets the
daily frequency explicitly; otherwise statsmodels has to guess it and warns.

One day's forecast proves little (here it is no better than the naive
forecast), so the chapter loops over every day from March to May 2019,
refitting on the data up to the previous day and forecasting the next one,
then computes the MAE over the period: about 32,041, clearly better than the
naive forecast's 42,143. To pick hyperparameters, grid search small values
(p, q, P, Q usually 0 to 2; d and D usually 0 or 1; s is the main seasonal
period, 7 here) and keep the lowest MAE. ACF/PACF analysis or the AIC/BIC
are more principled alternatives.

```python
from pathlib import Path
import tarfile
import urllib.request

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

def download_and_extract_ridership_data():
    tarball_path = Path("datasets/ridership.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/ridership.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")

download_and_extract_ridership_data()
path = Path("datasets/ridership/CTA_-_Ridership_-_Daily_Boarding_Totals.csv")
df = pd.read_csv(path, parse_dates=["service_date"])
df.columns = ["date", "day_type", "bus", "rail", "total"]  # shorter names
df = df.sort_values("date").set_index("date")
df = df.drop("total", axis=1)  # no need for total, it's just bus + rail
df = df.drop_duplicates()  # remove duplicated months (2011-10 and 2014-07)

origin, today = "2019-01-01", "2019-05-31"
rail_series = df.loc[origin:today]["rail"].asfreq("D")
model = ARIMA(rail_series,
              order=(1, 0, 0),              # p, d, q
              seasonal_order=(0, 1, 1, 7))  # P, D, Q, s
model = model.fit()
y_pred = model.forecast()  # forecast for the next day, 2019-06-01
print(f"SARIMA forecast: {y_pred.iloc[0]:,.1f}")
print(f"Target:          {df['rail'].loc['2019-06-01']:,}")
print(f"Naive forecast:  {df['rail'].loc['2019-05-25']:,}")

start_date, end_date = "2019-03-01", "2019-05-31"
time_period = pd.date_range(start_date, end_date)
y_preds = []
for today in time_period.shift(-1):
    model = ARIMA(rail_series[origin:today],  # train on data up to "today"
                  order=(1, 0, 0),
                  seasonal_order=(0, 1, 1, 7))
    model = model.fit()  # note that we retrain the model every day!
    y_preds.append(model.forecast().iloc[0])

y_preds = pd.Series(y_preds, index=time_period)
mae = (y_preds - rail_series[time_period]).abs().mean()
print(f"MAE from March to May: {mae:,.1f}")
```

Expected output: SARIMA forecast: 427,758.6; Target: 379,044; Naive
forecast: 426,932; MAE from March to May: 32,040.7 (the last digits can vary
slightly with the statsmodels version).

## 5. A sequence-to-vector forecaster with nn.RNN
Source: flashcard a7
Solution: ours

Build the chapter's sequence-to-vector forecaster, SimpleRnnModel: an nn.RNN
layer followed by a linear head applied to the last time step's output. Then
train it to forecast tomorrow's rail ridership from the previous 56 days.

The starter loads the ridership data, scales rail ridership to millions,
splits it across time, and builds the windowed datasets and loaders. First
print the shapes of the two tensors that the model's nn.RNN layer returns
for one training batch. Then train with the Huber loss and SGD (learning
rate 0.05, momentum 0.95) for 50 epochs, compute the validation MAE after
each epoch, and print the best validation MAE in riders. The target is to
beat naive forecasting (about 42,000) clearly.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_and_extract_ridership_data():
    tarball_path = Path("datasets/ridership.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/ridership.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")

download_and_extract_ridership_data()
path = Path("datasets/ridership/CTA_-_Ridership_-_Daily_Boarding_Totals.csv")
df = pd.read_csv(path, parse_dates=["service_date"])
df.columns = ["date", "day_type", "bus", "rail", "total"]  # shorter names
df = df.sort_values("date").set_index("date")
df = df.drop("total", axis=1)  # no need for total, it's just bus + rail
df = df.drop_duplicates()  # remove duplicated months (2011-10 and 2014-07)

class TimeSeriesDataset(torch.utils.data.Dataset):
    def __init__(self, series, window_length):
        self.series = series
        self.window_length = window_length

    def __len__(self):
        return len(self.series) - self.window_length

    def __getitem__(self, idx):
        end = idx + self.window_length  # first index after the window
        return self.series[idx : end], self.series[end]

rail_train = torch.FloatTensor(df[["rail"]]["2016-01":"2018-12"].values / 1e6)
rail_valid = torch.FloatTensor(df[["rail"]]["2019-01":"2019-05"].values / 1e6)

window_length = 56
torch.manual_seed(42)
train_set = TimeSeriesDataset(rail_train, window_length)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
valid_set = TimeSeriesDataset(rail_valid, window_length)
valid_loader = DataLoader(valid_set, batch_size=32)
```

### Hints
1. Define an nn.Module whose constructor takes the input size, hidden size
   and output size. Create an nn.RNN layer with batch_first=True, and a
   linear layer from the hidden size to the output size.
2. In forward, call the RNN layer on X, which has shape
   [batch, time, input_size]. It returns two things: the outputs at every
   time step, and the final hidden state.
3. Keep only the last time step of the outputs (index −1 along dimension 1)
   and pass it through the linear layer. Return that.
4. Seed PyTorch and create the model with input size 1, hidden size 32 and
   output size 1, on the device.
5. Take one batch from the training loader, call the model's RNN layer on
   it directly, and print the shapes of the outputs and of the final state.
6. Create the Huber loss and an SGD optimizer with learning rate 0.05 and
   momentum 0.95.
7. Loop over 50 epochs. In each epoch, set the model to training mode and
   loop over the training batches: move them to the device, compute the
   predictions and the loss, backpropagate, step the optimizer and zero the
   gradients.
8. After each epoch, switch to eval mode and, with autograd off, sum the
   absolute errors over all validation batches and divide by the number of
   validation targets to get the MAE.
9. Keep track of the lowest validation MAE seen so far.
10. After training, multiply the best MAE by one million (the data was
    scaled to millions of riders) and print it.

### Solution
nn.RNN returns two tensors. outputs holds the top layer's hidden state at
every time step, with shape [batch, time, hidden_size]. last_state holds
each layer's hidden state after the final step, with shape
[num_layers, batch, hidden_size]; batch_first does not apply to it. A
sequence-to-vector model only uses the last time step's output.

The linear head is needed for two reasons: the hidden state has hidden_size
values while the target has output_size, and tanh (nn.RNN's default
activation) only outputs values between −1 and 1, while the targets can
exceed 1. nn.RNN starts from a zero hidden state and uses cuDNN's optimized
kernels on Nvidia GPUs, so it is much faster than a hand-written loop over
time steps. The chapter's training function also reduces the learning rate
when the validation MAE plateaus; this plain loop does without it.

```python
from pathlib import Path
import tarfile
import urllib.request

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_and_extract_ridership_data():
    tarball_path = Path("datasets/ridership.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/ridership.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")

download_and_extract_ridership_data()
path = Path("datasets/ridership/CTA_-_Ridership_-_Daily_Boarding_Totals.csv")
df = pd.read_csv(path, parse_dates=["service_date"])
df.columns = ["date", "day_type", "bus", "rail", "total"]  # shorter names
df = df.sort_values("date").set_index("date")
df = df.drop("total", axis=1)  # no need for total, it's just bus + rail
df = df.drop_duplicates()  # remove duplicated months (2011-10 and 2014-07)

class TimeSeriesDataset(torch.utils.data.Dataset):
    def __init__(self, series, window_length):
        self.series = series
        self.window_length = window_length

    def __len__(self):
        return len(self.series) - self.window_length

    def __getitem__(self, idx):
        end = idx + self.window_length  # first index after the window
        return self.series[idx : end], self.series[end]

rail_train = torch.FloatTensor(df[["rail"]]["2016-01":"2018-12"].values / 1e6)
rail_valid = torch.FloatTensor(df[["rail"]]["2019-01":"2019-05"].values / 1e6)

window_length = 56
torch.manual_seed(42)
train_set = TimeSeriesDataset(rail_train, window_length)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
valid_set = TimeSeriesDataset(rail_valid, window_length)
valid_loader = DataLoader(valid_set, batch_size=32)

class SimpleRnnModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, output_size)

    def forward(self, X):  # X: [batch, time, input_size]
        outputs, last_state = self.rnn(X)
        return self.output(outputs[:, -1])

torch.manual_seed(42)
model = SimpleRnnModel(input_size=1, hidden_size=32, output_size=1).to(device)

X_batch, y_batch = next(iter(train_loader))
outputs, last_state = model.rnn(X_batch.to(device))
print("outputs:", outputs.shape, " last_state:", last_state.shape)

loss_fn = nn.HuberLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.95)
best_mae = float("inf")
for epoch in range(50):
    model.train()
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        loss = loss_fn(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    model.eval()
    total_error = 0.0
    with torch.no_grad():
        for X_batch, y_batch in valid_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            total_error += (model(X_batch) - y_batch).abs().sum().item()
    best_mae = min(best_mae, total_error / len(valid_set))

print(f"Best validation MAE: {best_mae * 1e6:,.0f}")
```

Expected output: outputs: torch.Size([32, 56, 32])  last_state:
torch.Size([1, 32, 32]); then a best validation MAE of roughly 30,000 riders
(30,276 in our run on a GPU; the book reports 30,659 with its own training
function), well below the naive forecast's 42,143.

## 6. An LSTM cell from scratch
Source: ours
Solution: ours

Implement lstm_cell(x, h, c, W_ih, W_hh, b_ih, b_hh): one time step of an
LSTM cell for a mini-batch, using only matrix products, sigmoid and tanh.
x is [batch, inputs], h (the short-term state) and c (the long-term state)
are [batch, neurons]. Return the new h and c.

The starter creates an nn.LSTMCell and hands you its parameters. PyTorch
stacks the four layers' weights in one matrix, in the order input gate,
forget gate, main (candidate) layer, output gate: W_ih is [4 × neurons,
inputs], W_hh is [4 × neurons, neurons], and the two biases are
[4 × neurons]. Run your cell over the 6 time steps of the starter's batch,
starting from zero states, do the same with the nn.LSTMCell, and print
whether the final h and c match.

### Starter
```python
import torch
import torch.nn as nn

torch.manual_seed(42)
cell = nn.LSTMCell(input_size=3, hidden_size=5)
X = torch.randn(4, 6, 3)  # 4 sequences, 6 time steps, 3 features
W_ih, W_hh = cell.weight_ih.detach(), cell.weight_hh.detach()
b_ih, b_hh = cell.bias_ih.detach(), cell.bias_hh.detach()

def lstm_cell(x, h, c, W_ih, W_hh, b_ih, b_hh):
    ...
```

### Hints
1. All four layers inside the cell are fed the same thing: the current
   inputs x and the previous short-term state h. Compute them in one go:
   x times the transpose of W_ih, plus h times the transpose of W_hh, plus
   both biases. The result has shape [batch, 4 × neurons].
2. Split that result into four equal chunks along dimension 1, in PyTorch's
   order: input gate, forget gate, main layer, output gate.
3. The three gate controllers use the sigmoid activation, so their outputs
   are between 0 (closed) and 1 (open). The main layer uses tanh.
4. Update the long-term state: multiply the old c by the forget gate (drop
   some memories), and add the main layer's output multiplied by the input
   gate (store some new ones).
5. Compute the new short-term state: pass the new c through tanh and
   multiply it by the output gate.
6. Return the new h and c.
7. Create zero tensors for h and c of shape [batch, neurons], and loop over
   the time steps, feeding X at that step and the current states to your
   function and replacing h and c with what it returns.
8. Do the same loop with the nn.LSTMCell inside torch.no_grad(): it is
   called with the step's inputs and a tuple (h, c), and returns the new
   tuple.
9. Compare the final h and c from both loops with torch.allclose and print
   the results, along with the shape of h.

### Solution
An LSTM cell keeps two state vectors: h, the short-term state (also the
cell's output), and c, the long-term state. Four fully connected layers look
at the current inputs x and the previous short-term state h. The main layer
g (tanh) analyzes them as a basic RNN cell would. The other three are gate
controllers with sigmoid outputs: the forget gate f decides which parts of
the long-term state to erase, the input gate i decides which parts of g to
add to it, and the output gate o decides which parts of the long-term state
to read and output at this time step:

c(t) = f(t) ⊗ c(t−1) + i(t) ⊗ g(t), then h(t) = o(t) ⊗ tanh(c(t)).

Because c only goes through a multiplication and an addition at each step,
gradients flow along it much more easily than through a simple RNN's
repeated tanh, which is what lets LSTMs capture longer-term patterns.
nn.LSTM runs this cell over a whole sequence; nn.LSTMCell is the one-step
version for hand-written loops.

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
cell = nn.LSTMCell(input_size=3, hidden_size=5)
X = torch.randn(4, 6, 3)  # 4 sequences, 6 time steps, 3 features
W_ih, W_hh = cell.weight_ih.detach(), cell.weight_hh.detach()
b_ih, b_hh = cell.bias_ih.detach(), cell.bias_hh.detach()

def lstm_cell(x, h, c, W_ih, W_hh, b_ih, b_hh):
    gates = x @ W_ih.T + h @ W_hh.T + b_ih + b_hh  # [batch, 4 * neurons]
    i, f, g, o = gates.chunk(4, dim=1)
    i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
    g = torch.tanh(g)
    c = f * c + i * g       # forget some memories, store some new ones
    h = o * torch.tanh(c)   # read part of the long-term state
    return h, c

h, c = torch.zeros(4, 5), torch.zeros(4, 5)
for t in range(X.shape[1]):
    h, c = lstm_cell(X[:, t], h, c, W_ih, W_hh, b_ih, b_hh)

h_ref, c_ref = torch.zeros(4, 5), torch.zeros(4, 5)
with torch.no_grad():
    for t in range(X.shape[1]):
        h_ref, c_ref = cell(X[:, t], (h_ref, c_ref))

print("h shape:", h.shape)
print("h matches:", torch.allclose(h, h_ref, atol=1e-6))
print("c matches:", torch.allclose(c, c_ref, atol=1e-6))
```

Expected output: h shape: torch.Size([4, 5]); h matches: True; c matches:
True.

## 7. Causal dilated convolutions and a WaveNet-style stack
Source: ours
Solution: ours

Write CausalConv1d, a subclass of nn.Conv1d that keeps the sequence length
but never looks at future time steps, and WavenetModel(input_size,
hidden_size, output_size): a stack of eight CausalConv1d layers with kernel
size 2 and dilation rates 1, 2, 4, 8, 1, 2, 4, 8, each followed by ReLU,
then a linear head. The model takes [batch, time, features] and returns
[batch, time, output_size].

With the starter's random batch (8 sequences, 56 steps, 5 features), hidden
size 32 and output size 14: print the output shape; show that the model is
causal by changing the inputs at time step 40 and printing the first time
step at which the outputs change; and measure the receptive field by
backpropagating from the outputs at the last time step and counting how many
input time steps receive a nonzero gradient.

### Starter
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
X = torch.randn(8, 56, 5)
```

### Hints
1. CausalConv1d subclasses nn.Conv1d and only overrides forward. A kernel of
   size k with dilation d spans (k − 1) × d steps before the current one, so
   that is how much padding is needed to keep the length.
2. In forward, compute that amount from the layer's kernel_size and dilation
   attributes (both are one-element tuples), pad the time axis with F.pad on
   the left only, given as (left, right), then call the parent's forward.
   With zeros only on the left, each output sees the current step and past
   steps, never future ones.
3. In WavenetModel's constructor, loop over the dilations (1, 2, 4, 8)
   twice. For each, append a CausalConv1d with kernel size 2 and that
   dilation, then a ReLU. The first layer goes from input_size to
   hidden_size channels; the others from hidden_size to hidden_size.
4. Wrap the layers in an nn.Sequential and add a linear layer from
   hidden_size to output_size.
5. In forward, nn.Conv1d wants [batch, channels, time], so permute the last
   two dimensions of X, apply the convolution stack, permute back, and apply
   the linear head, which acts on the last dimension at every time step.
6. Seed PyTorch, create the model, run X through it and print the output
   shape.
7. For the causality check, clone X, add 1 to every feature at time step 40
   in the clone, and run both through the model inside torch.no_grad().
8. Find the time steps where the two outputs differ: take the absolute
   difference, reduce over the batch and output dimensions, and look at
   which steps are nonzero. Print the first one.
9. For the receptive field, clone X again and call requires_grad_() on the
   clone. Run the model, sum the outputs at the last time step, and call
   backward on that sum.
10. Count the time steps where the input's gradient is nonzero (reduce the
    absolute gradient over the batch and feature dimensions first), and
    print the count next to the formula 1 + (k − 1) × the sum of the
    dilations.

### Solution
WaveNet stacks 1D convolutional layers with kernel size 2 whose dilation
rate (the spacing between each neuron's inputs) doubles at every layer.
Each layer adds (k − 1) × dilation steps to the receptive field, so it grows
exponentially with depth while the number of parameters grows linearly:
lower layers learn short-term patterns and higher layers long-term ones,
with no recurrence. Here the receptive field is 1 + (1 + 2 + 4 + 8) × 2 = 31
time steps.

To stay causal while keeping the sequence length, each layer pads only on
the left, by (kernel_size − 1) × dilation. Changing the inputs at step 40
therefore leaves outputs 0 to 39 untouched, and the output at the last step
(55) only depends on inputs 25 to 55.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
X = torch.randn(8, 56, 5)

class CausalConv1d(nn.Conv1d):
    def forward(self, X):
        padding = (self.kernel_size[0] - 1) * self.dilation[0]
        X = F.pad(X, (padding, 0))  # (left, right) padding of the time axis
        return super().forward(X)

class WavenetModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        layers = []
        for dilation in (1, 2, 4, 8) * 2:
            conv = CausalConv1d(input_size, hidden_size, kernel_size=2,
                                dilation=dilation)
            layers += [conv, nn.ReLU()]
            input_size = hidden_size
        self.convs = nn.Sequential(*layers)
        self.output = nn.Linear(hidden_size, output_size)

    def forward(self, X):
        Z = X.permute(0, 2, 1)  # [batch, features, time]
        Z = self.convs(Z)
        Z = Z.permute(0, 2, 1)  # back to [batch, time, hidden]
        return self.output(Z)

torch.manual_seed(42)
model = WavenetModel(input_size=5, hidden_size=32, output_size=14)
print("Output shape:", model(X).shape)

X_changed = X.clone()
X_changed[:, 40] += 1.0
with torch.no_grad():
    diff = (model(X) - model(X_changed)).abs().amax(dim=(0, 2))  # per step
print("First changed output step:", diff.nonzero()[0].item())

X_grad = X.clone().requires_grad_()
model(X_grad)[:, -1].sum().backward()
steps_used = X_grad.grad.abs().amax(dim=(0, 2)) > 0
print("Receptive field:", steps_used.sum().item(), "steps, formula:",
      1 + (2 - 1) * sum((1, 2, 4, 8) * 2))
print("Earliest input step used:", steps_used.nonzero()[0].item())
```

Expected output: Output shape: torch.Size([8, 56, 14]); First changed output
step: 40; Receptive field: 31 steps, formula: 31; Earliest input step used:
25.

## 8. Rail and bus seq2seq forecasting: the dataset
Source: book exercise 9 (part 1 of 2)
Solution: author

Try to tweak the Seq2SeqModel model to forecast both rail and bus ridership
for the next 14 days. The model will now need to predict 28 values instead
of 14.

Part 1 is the data. The starter loads the ridership data and builds the
chapter's multivariate series: 5 features per day (rail and bus ridership in
millions, then the next day's type one-hot encoded), as the tensors
mulvar_train and mulvar_valid. Write a dataset class,
Seq2SeqRailBusDataset(series, window_length, forecast_ahead), whose items
are (window, target) pairs for a sequence-to-sequence model: window is
window_length consecutive days, shape [window_length, 5], and target holds,
for every time step of the window, the rail and bus ridership of the
following forecast_ahead days, shape [window_length, 2, forecast_ahead].

Create training and validation sets with a 56-day window and 14 days ahead,
and loaders with batch size 32. Print the number of windows in each set, the
shapes of one window and target, a check that the target at the last time
step of the first window equals days 56 to 69 of the series, a check that
the target at the first time step equals days 1 to 14, and the shapes of one
training batch.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_and_extract_ridership_data():
    tarball_path = Path("datasets/ridership.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/ridership.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")

download_and_extract_ridership_data()
path = Path("datasets/ridership/CTA_-_Ridership_-_Daily_Boarding_Totals.csv")
df = pd.read_csv(path, parse_dates=["service_date"])
df.columns = ["date", "day_type", "bus", "rail", "total"]  # shorter names
df = df.sort_values("date").set_index("date")
df = df.drop("total", axis=1)  # no need for total, it's just bus + rail
df = df.drop_duplicates()  # remove duplicated months (2011-10 and 2014-07)

# 5 features per day: rail, bus, and the next day's type one-hot (A, U, W)
df_mulvar = df[["rail", "bus"]] / 1e6  # use both rail & bus series as input
df_mulvar["next_day_type"] = df["day_type"].shift(-1)  # we know tomorrow's type
df_mulvar = pd.get_dummies(df_mulvar, dtype=float)  # one-hot encode day type
mulvar_train = torch.FloatTensor(df_mulvar["2016-01":"2018-12"].values)
mulvar_valid = torch.FloatTensor(df_mulvar["2019-01":"2019-05"].values)
```

### Hints
1. Subclass torch.utils.data.Dataset and store the series, the window length
   and the number of days to forecast.
2. Work out __len__: the last window must still have forecast_ahead days
   after it, so the count is the series length minus the window length minus
   forecast_ahead, plus 1.
3. In __getitem__, raise an IndexError when the index is past the end, then
   compute end = idx + window_length and slice the window from idx to end
   (all 5 features).
4. The targets for the whole window all come from one stretch of the series:
   the first time step forecasts days idx + 1 onward, and the last time step
   forecasts up to day end + forecast_ahead − 1. Slice that stretch, from
   idx + 1 to end + forecast_ahead, keeping only the first two columns (rail
   and bus). Its shape is [window_length + forecast_ahead − 1, 2].
5. Turn that stretch into sliding windows with the tensor's unfold method
   along dimension 0, with size forecast_ahead and step 1. unfold appends
   the window as a new last dimension, so the result has shape
   [window_length, 2, forecast_ahead]: one row per time step, then rail or
   bus, then the 14 days.
6. Return the window and the target.
7. Create the two datasets with window length 56 and forecast_ahead 14, and
   the two loaders with batch size 32, shuffling only the training set
   (after seeding PyTorch).
8. Print the lengths, then get item 0 of the training set and print the two
   shapes.
9. For the last-step check, compare target[-1] with the series rows 56 to
   69, columns 0 and 1, transposed to [2, 14], using torch.equal. For the
   first-step check, compare target[0] with rows 1 to 14 the same way.
10. Take one batch from the training loader and print its shapes.

### Solution
This is the author's dataset. It is the chapter's Seq2SeqDataset with one
change: the target keeps the first two columns of the series (rail and bus)
instead of only rail, so the targets have a shape of [56, 2, 14] instead of
[56, 14]. Tensor.unfold() builds the per-step targets as sliding windows
over the stretch of days that follows each time step.

Training a sequence-to-sequence model this way, with a forecast at every
time step rather than only the last, gives the loss a term per step: many
more error gradients, which do not have to flow back through as many time
steps, so training is faster and more stable. It is not cheating even though
the targets overlap the inputs, because an RNN is causal: each output only
depends on past inputs.

```python
from pathlib import Path
import tarfile
import urllib.request

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_and_extract_ridership_data():
    tarball_path = Path("datasets/ridership.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/ridership.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")

download_and_extract_ridership_data()
path = Path("datasets/ridership/CTA_-_Ridership_-_Daily_Boarding_Totals.csv")
df = pd.read_csv(path, parse_dates=["service_date"])
df.columns = ["date", "day_type", "bus", "rail", "total"]  # shorter names
df = df.sort_values("date").set_index("date")
df = df.drop("total", axis=1)  # no need for total, it's just bus + rail
df = df.drop_duplicates()  # remove duplicated months (2011-10 and 2014-07)

# 5 features per day: rail, bus, and the next day's type one-hot (A, U, W)
df_mulvar = df[["rail", "bus"]] / 1e6  # use both rail & bus series as input
df_mulvar["next_day_type"] = df["day_type"].shift(-1)  # we know tomorrow's type
df_mulvar = pd.get_dummies(df_mulvar, dtype=float)  # one-hot encode day type
mulvar_train = torch.FloatTensor(df_mulvar["2016-01":"2018-12"].values)
mulvar_valid = torch.FloatTensor(df_mulvar["2019-01":"2019-05"].values)

class Seq2SeqRailBusDataset(torch.utils.data.Dataset):
    def __init__(self, series, window_length, forecast_ahead):
        self.series = series
        self.window_length = window_length
        self.forecast_ahead = forecast_ahead

    def __len__(self):
        return len(self.series) - self.window_length - self.forecast_ahead + 1

    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError("dataset index out of range")
        end = idx + self.window_length  # 1st index after window
        window = self.series[idx : end]
        target_period = self.series[idx + 1 : end + self.forecast_ahead, :2]
        target = target_period.unfold(dimension=0, size=self.forecast_ahead,
                                      step=1)
        return window, target

window_length = 56
forecast_ahead = 14
torch.manual_seed(42)
train_set = Seq2SeqRailBusDataset(mulvar_train, window_length, forecast_ahead)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
valid_set = Seq2SeqRailBusDataset(mulvar_valid, window_length, forecast_ahead)
valid_loader = DataLoader(valid_set, batch_size=32)

window, target = train_set[0]
print("Train windows:", len(train_set), " Valid windows:", len(valid_set))
print("Window:", window.shape, " Target:", target.shape)
# the target at the last time step = the 14 days right after the window
print("Last step OK:", torch.equal(target[-1], mulvar_train[56:70, :2].T))
# the target at the first time step = days 1 to 14
print("First step OK:", torch.equal(target[0], mulvar_train[1:15, :2].T))
X_batch, Y_batch = next(iter(train_loader))
print("Batch:", X_batch.shape, Y_batch.shape)
```

Expected output: Train windows: 1027  Valid windows: 82; Window:
torch.Size([56, 5])  Target: torch.Size([56, 2, 14]); Last step OK: True;
First step OK: True; Batch: torch.Size([32, 56, 5])
torch.Size([32, 56, 2, 14]).

## 9. Rail and bus seq2seq forecasting: the model
Source: book exercise 9 (part 2 of 2)
Solution: author

Part 2 of book exercise 9: forecast both rail and bus ridership for the next
14 days with a sequence-to-sequence model, 28 values per time step instead
of 14.

This part assumes part 1: the starter contains the data loading and the
Seq2SeqRailBusDataset, with train_loader and valid_loader yielding inputs of
shape [batch, 56, 5] and targets of shape [batch, 56, 2, 14]. Write the
model, with outputs of the same shape as the targets, and train it with the
Huber loss and SGD (learning rate 1.0, momentum 0.95) for 65 epochs, halving
the learning rate whenever the validation MAE has not improved for 5 epochs.
Print the validation MAE every 5 epochs and the best one at the end, in
riders (the MAE is averaged over all time steps, both series and all 14
days). Then use the model to forecast the 14 days that follow the first 56
days of the validation period, and print the MAE of that forecast for rail
and for bus. Training takes a few seconds on a GPU.

### Starter
```python
from pathlib import Path
import tarfile
import urllib.request

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_and_extract_ridership_data():
    tarball_path = Path("datasets/ridership.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/ridership.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")

download_and_extract_ridership_data()
path = Path("datasets/ridership/CTA_-_Ridership_-_Daily_Boarding_Totals.csv")
df = pd.read_csv(path, parse_dates=["service_date"])
df.columns = ["date", "day_type", "bus", "rail", "total"]  # shorter names
df = df.sort_values("date").set_index("date")
df = df.drop("total", axis=1)  # no need for total, it's just bus + rail
df = df.drop_duplicates()  # remove duplicated months (2011-10 and 2014-07)

# 5 features per day: rail, bus, and the next day's type one-hot (A, U, W)
df_mulvar = df[["rail", "bus"]] / 1e6  # use both rail & bus series as input
df_mulvar["next_day_type"] = df["day_type"].shift(-1)  # we know tomorrow's type
df_mulvar = pd.get_dummies(df_mulvar, dtype=float)  # one-hot encode day type
mulvar_train = torch.FloatTensor(df_mulvar["2016-01":"2018-12"].values)
mulvar_valid = torch.FloatTensor(df_mulvar["2019-01":"2019-05"].values)

class Seq2SeqRailBusDataset(torch.utils.data.Dataset):
    def __init__(self, series, window_length, forecast_ahead):
        self.series = series
        self.window_length = window_length
        self.forecast_ahead = forecast_ahead

    def __len__(self):
        return len(self.series) - self.window_length - self.forecast_ahead + 1

    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError("dataset index out of range")
        end = idx + self.window_length  # 1st index after window
        window = self.series[idx : end]
        target_period = self.series[idx + 1 : end + self.forecast_ahead, :2]
        target = target_period.unfold(dimension=0, size=self.forecast_ahead,
                                      step=1)
        return window, target

window_length = 56
forecast_ahead = 14
torch.manual_seed(42)
train_set = Seq2SeqRailBusDataset(mulvar_train, window_length, forecast_ahead)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
valid_set = Seq2SeqRailBusDataset(mulvar_valid, window_length, forecast_ahead)
valid_loader = DataLoader(valid_set, batch_size=32)
```

### Hints
1. Define an nn.Module that takes the input size, the hidden size, the
   output length (14 days) and the output size (2 series). Create an nn.LSTM
   layer with batch_first=True, and a linear layer from the hidden size to
   output length × output size values (28). Store the output length and
   size.
2. In forward, read the batch size and sequence length from X's shape, run
   the LSTM to get its outputs at every time step ([batch, time, hidden]),
   and apply the linear layer, which acts on the last dimension so it runs
   at every time step and gives [batch, time, 28].
3. Reshape the 28 values with view to [batch, time, output size, output
   length], that is [batch, 56, 2, 14], to match the targets' layout.
4. Write a function that computes the MAE over a loader: eval mode, autograd
   off, sum the absolute errors over every batch and divide by the total
   number of target values.
5. Write the training function. Create the Huber loss, an SGD optimizer with
   the given learning rate and momentum 0.95, and a ReduceLROnPlateau
   scheduler in "min" mode with the given patience and factor.
6. For each epoch: training mode, then for each batch move it to the
   device, compute the loss between the model's output and the target,
   backpropagate, step the optimizer and zero the gradients.
7. After each epoch compute the validation MAE, append it to a list, pass it
   to the scheduler's step method, and print it every fifth epoch (times one
   million to get riders).
8. Return the smallest validation MAE, in riders.
9. Seed PyTorch, create the model with input size 5, hidden size 32, output
   length 14 and output size 2 on the device, and call the training function
   with learning rate 1.0, 65 epochs, patience 5 and factor 0.5. Print the
   result.
10. To forecast, switch to eval mode and turn off autograd. Take the first
    56 rows of mulvar_valid, add a batch dimension, and run the model: the
    output is [1, 56, 2, 14].
11. Only the last time step's output is a forecast of the days after the
    window: index the batch with 0 and the time with −1 to get [2, 14].
12. The true values are rows 56 to 69 of mulvar_valid, columns 0 and 1,
    transposed. For each of rail and bus, print the mean absolute difference
    times one million.

### Solution
This is the author's model. It is the chapter's sequence-to-sequence model
based on an LSTM, with a head that outputs 28 values per time step instead
of 14; forward() reshapes them to [batch, time, 2, 14] so they line up with
the targets from part 1. The training settings are the ones the author uses
for the chapter's seq2seq models: Huber loss, SGD with momentum, a high
learning rate that is halved on plateaus.

After training, only the last time step's forecasts are used: Y_preds[0, -1]
holds the 14-day rail forecast in row 0 and the bus forecast in row 1. The
author's torchmetrics MAE is replaced here by the hand-written
evaluate_mae(). The author notes that the result looks reasonably good, and
that you could train for longer and tune the hyperparameters to do better.

```python
from pathlib import Path
import tarfile
import urllib.request

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_and_extract_ridership_data():
    tarball_path = Path("datasets/ridership.tgz")
    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/ridership.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")

download_and_extract_ridership_data()
path = Path("datasets/ridership/CTA_-_Ridership_-_Daily_Boarding_Totals.csv")
df = pd.read_csv(path, parse_dates=["service_date"])
df.columns = ["date", "day_type", "bus", "rail", "total"]  # shorter names
df = df.sort_values("date").set_index("date")
df = df.drop("total", axis=1)  # no need for total, it's just bus + rail
df = df.drop_duplicates()  # remove duplicated months (2011-10 and 2014-07)

# 5 features per day: rail, bus, and the next day's type one-hot (A, U, W)
df_mulvar = df[["rail", "bus"]] / 1e6  # use both rail & bus series as input
df_mulvar["next_day_type"] = df["day_type"].shift(-1)  # we know tomorrow's type
df_mulvar = pd.get_dummies(df_mulvar, dtype=float)  # one-hot encode day type
mulvar_train = torch.FloatTensor(df_mulvar["2016-01":"2018-12"].values)
mulvar_valid = torch.FloatTensor(df_mulvar["2019-01":"2019-05"].values)

class Seq2SeqRailBusDataset(torch.utils.data.Dataset):
    def __init__(self, series, window_length, forecast_ahead):
        self.series = series
        self.window_length = window_length
        self.forecast_ahead = forecast_ahead

    def __len__(self):
        return len(self.series) - self.window_length - self.forecast_ahead + 1

    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError("dataset index out of range")
        end = idx + self.window_length  # 1st index after window
        window = self.series[idx : end]
        target_period = self.series[idx + 1 : end + self.forecast_ahead, :2]
        target = target_period.unfold(dimension=0, size=self.forecast_ahead,
                                      step=1)
        return window, target

window_length = 56
forecast_ahead = 14
torch.manual_seed(42)
train_set = Seq2SeqRailBusDataset(mulvar_train, window_length, forecast_ahead)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
valid_set = Seq2SeqRailBusDataset(mulvar_valid, window_length, forecast_ahead)
valid_loader = DataLoader(valid_set, batch_size=32)

class Seq2SeqRailBusModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_length, output_size):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, output_length * output_size)
        self.output_length = output_length
        self.output_size = output_size

    def forward(self, X):
        B, L, _ = X.shape
        outputs, last_state = self.rnn(X)
        preds = self.output(outputs)
        return preds.view(B, L, self.output_size, self.output_length)

def evaluate_mae(model, data_loader):
    model.eval()
    total_error, n_values = 0.0, 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            total_error += (model(X_batch) - y_batch).abs().sum().item()
            n_values += y_batch.numel()
    return total_error / n_values

def fit_and_evaluate(model, train_loader, valid_loader, lr, n_epochs=50,
                     patience=20, factor=0.1):
    loss_fn = nn.HuberLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.95)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=patience, factor=factor)
    valid_maes = []
    for epoch in range(n_epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            loss = loss_fn(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        valid_maes.append(evaluate_mae(model, valid_loader))
        scheduler.step(valid_maes[-1])
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1}/{n_epochs}, "
                  f"valid MAE: {valid_maes[-1] * 1e6:,.0f}")
    return min(valid_maes) * 1e6

torch.manual_seed(42)
model = Seq2SeqRailBusModel(input_size=5, hidden_size=32,
                            output_length=14, output_size=2).to(device)
best_mae = fit_and_evaluate(model, train_loader, valid_loader, lr=1.0,
                            n_epochs=65, patience=5, factor=0.5)
print(f"Best validation MAE: {best_mae:,.0f}")

# forecast the 14 days that follow the first 56-day validation window
model.eval()
with torch.no_grad():
    X = mulvar_valid[:window_length].unsqueeze(dim=0)  # shape [1, 56, 5]
    Y_preds = model(X.to(device))                      # shape [1, 56, 2, 14]
    Y_pred = Y_preds[0, -1].cpu()                      # shape [2, 14]
Y_true = mulvar_valid[window_length : window_length + 14, :2].T  # [2, 14]
for index, name in enumerate(["rail", "bus"]):
    mae = (Y_pred[index] - Y_true[index]).abs().mean().item() * 1e6
    print(f"{name}: MAE over the 14 forecast days: {mae:,.0f}")
```

Expected output: the validation MAE falls from about 110,000 at
epoch 5 to about 50,000 at epoch 65, with a best validation MAE of about
47,000 (47,220 in our run on a GPU). The 14-day forecast after the first
validation window has an MAE of about 22,000 for rail and 27,000 for bus
(21,931 and 27,018 in our run). Exact numbers vary a little across hardware.

## 10. Bach chorales: load and preprocess the data
Source: book exercise 10 (part 1 of 3)
Solution: author

Download the Bach chorales dataset and unzip it. It is composed of 382
chorales composed by Johann Sebastian Bach. Each chorale is 100 to 640 time
steps long, and each time step contains 4 integers, where each integer
corresponds to a note's index on a piano (except for the value 0, which
means that no note is played). Train a model (recurrent, convolutional, or
both) that can predict the next time step (four notes), given a sequence of
time steps from a chorale. Then use this model to generate Bach-like music,
one note at a time: you can do this by giving the model the start of a
chorale and asking it to predict the next time step, then appending these
time steps to the input sequence and asking the model for the next note, and
so on. Also make sure to check out Google's Coconet model, which was used
for a nice Google doodle about Bach.

Part 1 is the data. The starter downloads the dataset (to datasets/) and
loads it into the dictionary chorales, with "train", "valid" and "test"
lists of integer tensors of shape [chords, 4]. Notes range from 36 to 81,
plus 0 for silence. Following the author's approach, the model will predict
one note at a time, so prepare each chorale like this:

- Flatten it into one long sequence of notes (each chord becomes four
  consecutive notes) and prepend a start-of-sequence token.
- Encode the notes as class indices from 0 to 47: 0 for silence, 1 for the
  start token, and notes 36 to 81 shifted down to 2 to 47.
- Write preprocess_note_indices(note_indices, length=None), which turns a
  sequence of class indices into the model's inputs, 51 features per step:
  the one-hot encoded note (48 values), the note's position within its chord
  (0 to 3), the chord's index modulo 4, and the progress through the chorale
  (from 0 to 1; length is the planned total length, defaulting to the
  sequence's length).
- Write BachDataset(chorales, window_length, step=1), whose items are
  (inputs, targets) windows: window_length consecutive preprocessed steps,
  shape [window_length, 51], and the class indices of the same window
  shifted one step into the future, shape [window_length]. step is the
  spacing between the starts of consecutive windows.

Create training and validation sets with window_length=128 and step=4 (a
scaled-down choice: one window per chord instead of one per note, which
makes training 4 times faster). Print the number of chorales per subset, the
number of windows, the shapes of the first training item, its first 9 input
notes and target notes as class indices, and the 3 extra features of its
first 6 steps.

### Starter
```python
import csv
from pathlib import Path
import tarfile
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_bach_chorales():
    bach_chorales_dir = Path("datasets/jsb_chorales")
    if not bach_chorales_dir.exists():
        tarball_path = Path("datasets/jsb_chorales.tgz")
        if not tarball_path.exists():
            Path("datasets").mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve("https://homl.info/bach", tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")
    return bach_chorales_dir

def load_chorales(bach_chorales_dir):
    chorales = {"train": [], "valid": [], "test": []}
    for subset, chorale_list in chorales.items():
        for chorale_path in sorted((bach_chorales_dir / subset).glob("*.csv")):
            with chorale_path.open() as f:
                reader = csv.reader(f)
                next(reader)  # skip header row
                chorale = [[int(note) for note in row] for row in reader]
                chorale_list.append(torch.tensor(chorale))
    return chorales

chorales = load_chorales(download_bach_chorales())
```

### Hints
1. Start with preprocess_note_indices. One-hot encode the class indices
   with F.one_hot and 48 classes, and convert the result to float32.
2. If no length was given, use the length of the sequence.
3. Build a column of step positions: torch.arange over the sequence length
   as float32 (on the same device as the input), reshaped to one column,
   minus 1. Subtracting 1 makes the start token position −1, so that the
   first real note is position 0.
4. From that column derive the three extra features: position modulo 4 (the
   note's place in its chord), position modulo 16 floor-divided by 4 (the
   chord's index modulo 4), and position divided by (length − 1) (the
   progress).
5. Concatenate the one-hot matrix and the three columns along the last
   dimension, giving 51 features per step, and return it.
6. In BachDataset's constructor, create an empty list of windows and a
   one-element tensor holding the start token, 1.
7. For each chorale, flatten it to a 1D sequence of notes with view(−1).
8. Convert the notes to class indices by subtracting 34 and applying ReLU:
   36 to 81 become 2 to 47, and silence (0) stays 0. Prepend the start
   token with torch.cat.
9. Preprocess the whole sequence of indices once, to get the inputs for
   every step of this chorale.
10. Loop over window start positions from 0 to the number of notes minus
    the window length, with the given step. For each, append a pair to the
    list: the inputs from start to start + window_length, and the class
    indices from start + 1 to start + window_length + 1 (the same window
    shifted by one).
11. __len__ returns the number of windows and __getitem__ returns one pair.
12. Create the two datasets and print the counts, the shapes of item 0, the
    argmax of the first 48 features of its first 9 steps (which recovers the
    input notes), the first 9 targets, and features 48 to 50 of the first 6
    steps.

### Solution
This is the author's preprocessing. Predicting all four notes of a chord in
one shot risks producing notes that do not go well together, so each chord
is turned into an arpeggio and the model predicts one note at a time, given
all the previous notes: a sequence-to-sequence setup where the target is the
input window shifted one step into the future. In the output below, the
target notes are simply the input notes shifted left by one.

The start-of-sequence token gives the model something to start from. Notes
are one-hot encoded (48 classes is a manageable number; embeddings are
introduced in the next chapter). The three extra features tell the model
where each note lives: its index within the chord, the chord index modulo 4
(useful because most chorales are in 4/4), and the progress through the
chorale, which later lets us control the length of a generated chorale and
helps the model prepare a finale. The windows are views into each chorale's
preprocessed tensor, so they take little extra memory. The only change from
the author's code is the step argument, used to subsample the windows.

```python
import csv
from pathlib import Path
import tarfile
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_bach_chorales():
    bach_chorales_dir = Path("datasets/jsb_chorales")
    if not bach_chorales_dir.exists():
        tarball_path = Path("datasets/jsb_chorales.tgz")
        if not tarball_path.exists():
            Path("datasets").mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve("https://homl.info/bach", tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")
    return bach_chorales_dir

def load_chorales(bach_chorales_dir):
    chorales = {"train": [], "valid": [], "test": []}
    for subset, chorale_list in chorales.items():
        for chorale_path in sorted((bach_chorales_dir / subset).glob("*.csv")):
            with chorale_path.open() as f:
                reader = csv.reader(f)
                next(reader)  # skip header row
                chorale = [[int(note) for note in row] for row in reader]
                chorale_list.append(torch.tensor(chorale))
    return chorales

chorales = load_chorales(download_bach_chorales())

def preprocess_note_indices(note_indices, length=None):
    notes_one_hot = F.one_hot(note_indices, num_classes=48).to(torch.float32)
    if length is None:
        length = len(note_indices)

    idx = torch.arange(len(note_indices), dtype=torch.float32,
                       device=note_indices.device).view(-1, 1) - 1
    return torch.cat([
        notes_one_hot,
        idx % 4,            # note index within the chord (0 to 3)
        idx % 16 // 4,      # chord index modulo 4
        idx / (length - 1)  # progress within the chorale
    ], dim=-1)

class BachDataset(torch.utils.data.Dataset):
    def __init__(self, chorales, window_length, step=1):
        self.chorales = chorales
        self.windows = []
        sos = torch.tensor([1])
        for chorale in chorales:
            notes = chorale.view(-1)
            note_indices = torch.cat([sos, F.relu(notes - 34)])
            X = preprocess_note_indices(note_indices)
            for index in range(0, len(notes) - window_length, step):
                self.windows.append((
                    X[index : index + window_length],
                    note_indices[index + 1 : index + window_length + 1]
                ))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return self.windows[index]

window_length = 128
train_set = BachDataset(chorales["train"], window_length, step=4)
valid_set = BachDataset(chorales["valid"], window_length, step=4)

print("Chorales:", {subset: len(c) for subset, c in chorales.items()})
print("First chords of the first chorale:", chorales["train"][0][:2].tolist())
print("Windows:", len(train_set), "train,", len(valid_set), "valid")
X, y = train_set[0]
print("X:", X.shape, " y:", y.shape)
print("Input notes: ", X[:9, :48].argmax(dim=1).tolist())
print("Target notes:", y[:9].tolist())
print("Extra features of steps 0 to 5:")
print([[round(value, 3) for value in row] for row in X[:6, 48:].tolist()])
```

Expected output: Chorales: {'train': 229, 'valid': 76, 'test': 77};
first chords [[74, 70, 65, 58], [74, 70, 65, 58]]; Windows: 47900 train,
15976 valid; X: torch.Size([128, 51])  y: torch.Size([128]); Input notes:
[1, 40, 36, 31, 24, 40, 36, 31, 24]; Target notes: [40, 36, 31, 24, 40, 36,
31, 24, 40]. The extra features are [3.0, 3.0, -0.001] for the start token
(its position is −1), then [0.0, 0.0, 0.0], [1.0, 0.0, 0.001],
[2.0, 0.0, 0.003], [3.0, 0.0, 0.004] and [0.0, 1.0, 0.005].

## 11. Bach chorales: build and train the model
Source: book exercise 10 (part 2 of 3)
Solution: author

Part 2 of book exercise 10: train a model (recurrent, convolutional, or
both) that predicts the next note of a Bach chorale given the previous
notes.

This part assumes part 1: the starter loads the chorales and contains
preprocess_note_indices and BachDataset, so train_loader and valid_loader
yield inputs of shape [batch, 128, 51] and targets of shape [batch, 128]
holding class indices from 0 to 47. Build the author's model: four causal
1D convolutional layers with kernel size 2, 32 filters and dilation rates 1,
2, 4 and 8, each followed by ReLU and batch norm, then an LSTM layer with 64
units, then a linear layer producing the 48 note logits at every time step.
Its output must have shape [batch, 48, time], the layout nn.CrossEntropyLoss
expects for sequences. Print the output shape for one batch.

Scaled-down target: train with NAdam (learning rate 1e-3) for 5 epochs on
the subsampled windows, printing the training loss and the validation
accuracy (fraction of notes predicted correctly) after each epoch. This
takes well under a minute on a GPU and should reach a validation accuracy
above 80%.

### Starter
```python
import csv
from pathlib import Path
import tarfile
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_bach_chorales():
    bach_chorales_dir = Path("datasets/jsb_chorales")
    if not bach_chorales_dir.exists():
        tarball_path = Path("datasets/jsb_chorales.tgz")
        if not tarball_path.exists():
            Path("datasets").mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve("https://homl.info/bach", tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")
    return bach_chorales_dir

def load_chorales(bach_chorales_dir):
    chorales = {"train": [], "valid": [], "test": []}
    for subset, chorale_list in chorales.items():
        for chorale_path in sorted((bach_chorales_dir / subset).glob("*.csv")):
            with chorale_path.open() as f:
                reader = csv.reader(f)
                next(reader)  # skip header row
                chorale = [[int(note) for note in row] for row in reader]
                chorale_list.append(torch.tensor(chorale))
    return chorales

chorales = load_chorales(download_bach_chorales())

def preprocess_note_indices(note_indices, length=None):
    notes_one_hot = F.one_hot(note_indices, num_classes=48).to(torch.float32)
    if length is None:
        length = len(note_indices)

    idx = torch.arange(len(note_indices), dtype=torch.float32,
                       device=note_indices.device).view(-1, 1) - 1
    return torch.cat([
        notes_one_hot,
        idx % 4,            # note index within the chord (0 to 3)
        idx % 16 // 4,      # chord index modulo 4
        idx / (length - 1)  # progress within the chorale
    ], dim=-1)

class BachDataset(torch.utils.data.Dataset):
    def __init__(self, chorales, window_length, step=1):
        self.chorales = chorales
        self.windows = []
        sos = torch.tensor([1])
        for chorale in chorales:
            notes = chorale.view(-1)
            note_indices = torch.cat([sos, F.relu(notes - 34)])
            X = preprocess_note_indices(note_indices)
            for index in range(0, len(notes) - window_length, step):
                self.windows.append((
                    X[index : index + window_length],
                    note_indices[index + 1 : index + window_length + 1]
                ))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return self.windows[index]

window_length = 128
train_set = BachDataset(chorales["train"], window_length, step=4)
valid_set = BachDataset(chorales["valid"], window_length, step=4)

torch.manual_seed(42)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=256)
```

### Hints
1. Write CausalConv1d as a subclass of nn.Conv1d that overrides forward: pad
   the time axis on the left only, by (kernel size − 1) × dilation, using
   F.pad, then call the parent's forward. The output has the same length as
   the input and never depends on future steps.
2. In BachModel's constructor, loop four times, with dilation 2 to the power
   of the loop index. Each time, append a CausalConv1d (kernel size 2, that
   dilation), a ReLU and an nn.BatchNorm1d. The first convolution has 51
   input channels and the rest have 32.
3. Wrap those layers in an nn.Sequential. Then create an nn.LSTM from 32
   inputs to 64 hidden units with batch_first=True, and a linear layer from
   64 to 48.
4. In forward, the input is [batch, time, features] but Conv1d wants
   [batch, channels, time]: swap dimensions 1 and 2 with transpose, apply
   the convolution stack, and swap back.
5. Run the LSTM and keep its outputs at every time step, then apply the
   linear layer to get [batch, time, 48].
6. Swap dimensions 1 and 2 once more so the classes are in dimension 1, and
   return that.
7. Write an evaluate function: eval mode, autograd off; for each batch take
   the argmax over dimension 1 (the classes) to get the predicted note at
   every step, count how many equal the targets, and divide by the total
   number of target notes (numel).
8. Write the train function: for each epoch set training mode, loop over the
   batches (move to device, forward, cross-entropy loss, backward, optimizer
   step, zero the gradients), and print the mean loss and the validation
   accuracy.
9. Take one validation batch and print the shape a freshly created model
   outputs for it.
10. Seed PyTorch, create the model on the device, an NAdam optimizer with
    learning rate 1e-3 and a cross-entropy loss, and train for 5 epochs.

### Solution
This is the author's model: a small WaveNet-like stack of four causal
convolutional layers with doubling dilation rates, interspersed with batch
norm layers for better convergence, then one LSTM layer to try to capture
long-term patterns, and a linear layer to produce the note logits. Every
layer is causal (the convolutions pad on the left only, and the LSTM reads
left to right), so the prediction at each step only depends on the notes
before it, which is what makes training on shifted targets valid.

nn.CrossEntropyLoss expects the class dimension right after the batch
dimension, hence the final transpose to [batch, 48, time]. The author trains
on every window (step 1) with a learning rate of 1e-4 for 5 epochs; here
the windows are subsampled and the learning rate is raised to 1e-3 so that
a few seconds of training are enough, and the torchmetrics accuracy is
replaced by a hand-written evaluate(). The author did not tune the
hyperparameters much, so feel free to iterate: for example, replace the LSTM
with more convolutional layers, or change the number of layers, the learning
rate or the optimizer.

```python
import csv
from pathlib import Path
import tarfile
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_bach_chorales():
    bach_chorales_dir = Path("datasets/jsb_chorales")
    if not bach_chorales_dir.exists():
        tarball_path = Path("datasets/jsb_chorales.tgz")
        if not tarball_path.exists():
            Path("datasets").mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve("https://homl.info/bach", tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")
    return bach_chorales_dir

def load_chorales(bach_chorales_dir):
    chorales = {"train": [], "valid": [], "test": []}
    for subset, chorale_list in chorales.items():
        for chorale_path in sorted((bach_chorales_dir / subset).glob("*.csv")):
            with chorale_path.open() as f:
                reader = csv.reader(f)
                next(reader)  # skip header row
                chorale = [[int(note) for note in row] for row in reader]
                chorale_list.append(torch.tensor(chorale))
    return chorales

chorales = load_chorales(download_bach_chorales())

def preprocess_note_indices(note_indices, length=None):
    notes_one_hot = F.one_hot(note_indices, num_classes=48).to(torch.float32)
    if length is None:
        length = len(note_indices)

    idx = torch.arange(len(note_indices), dtype=torch.float32,
                       device=note_indices.device).view(-1, 1) - 1
    return torch.cat([
        notes_one_hot,
        idx % 4,            # note index within the chord (0 to 3)
        idx % 16 // 4,      # chord index modulo 4
        idx / (length - 1)  # progress within the chorale
    ], dim=-1)

class BachDataset(torch.utils.data.Dataset):
    def __init__(self, chorales, window_length, step=1):
        self.chorales = chorales
        self.windows = []
        sos = torch.tensor([1])
        for chorale in chorales:
            notes = chorale.view(-1)
            note_indices = torch.cat([sos, F.relu(notes - 34)])
            X = preprocess_note_indices(note_indices)
            for index in range(0, len(notes) - window_length, step):
                self.windows.append((
                    X[index : index + window_length],
                    note_indices[index + 1 : index + window_length + 1]
                ))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return self.windows[index]

window_length = 128
train_set = BachDataset(chorales["train"], window_length, step=4)
valid_set = BachDataset(chorales["valid"], window_length, step=4)

torch.manual_seed(42)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=256)

class CausalConv1d(nn.Conv1d):
    def forward(self, X):
        padding = (self.kernel_size[0] - 1) * self.dilation[0]
        X = F.pad(X, (padding, 0))
        return super().forward(X)

class BachModel(nn.Module):
    def __init__(self, n_inputs=51, conv_dim=32, lstm_dim=64, n_notes=48):
        super().__init__()
        conv_layers = []
        for idx in range(4):
            conv_layers += [
                CausalConv1d(n_inputs, conv_dim, kernel_size=2, dilation=2**idx),
                nn.ReLU(),
                nn.BatchNorm1d(conv_dim),
            ]
            n_inputs = conv_dim

        self.conv_stack = nn.Sequential(*conv_layers)
        self.lstm = nn.LSTM(input_size=conv_dim, hidden_size=lstm_dim,
                            batch_first=True)
        self.output = nn.Linear(lstm_dim, n_notes)

    def forward(self, X):
        Z = X.transpose(1, 2)
        Z = self.conv_stack(Z)
        Z = Z.transpose(1, 2)
        Z, _ = self.lstm(Z)
        Z = self.output(Z)
        return Z.transpose(1, 2)  # [batch, 48 note classes, time]

def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += y_batch.numel()
    return n_correct / n_total

def train(model, optimizer, loss_fn, train_loader, valid_loader, n_epochs):
    for epoch in range(n_epochs):
        total_loss = 0.0
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        print(f"Epoch {epoch + 1}/{n_epochs}, "
              f"train loss: {total_loss / len(train_loader):.4f}, "
              f"valid accuracy: {evaluate(model, valid_loader):.4f}")

X_batch, y_batch = next(iter(valid_loader))
print("Logits:", BachModel()(X_batch).shape)

torch.manual_seed(42)
bach_model = BachModel().to(device)
optimizer = torch.optim.NAdam(bach_model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()
train(bach_model, optimizer, criterion, train_loader, valid_loader,
      n_epochs=5)
```

Expected output: Logits: torch.Size([256, 48, 128]); the training
loss falls from about 0.83 in the first epoch to about 0.42 in the fifth, and
the validation accuracy stays around 83% from the first epoch on (0.8322
after epoch 5 in our run). The numbers vary slightly from run to run on a
GPU.

## 12. Bach chorales: generate music
Source: book exercise 10 (part 3 of 3)
Solution: author

Part 3 of book exercise 10: use the model to generate Bach-like music, one
note at a time, by giving it the start of a chorale, asking it to predict
the next note, appending that note to the input sequence, asking for the
next note, and so on.

This part assumes parts 1 and 2: the starter contains the data preparation
and the model, and trains bach_model for 3 epochs (under a minute on a
GPU). Write generate_chorale(model, seed_chords, num_chords), which takes a
tensor of seed chords of shape [n, 4] and returns a chorale of num_chords
chords (seed included) as a tensor of shape [num_chords, 4] holding piano
note numbers, always picking the most likely next note. Then write
generate_chorale_v2 with an extra temperature argument, which samples the
next note at random from the predicted probabilities instead.

Use the first 8 chords of the second validation chorale as the seed and
generate 32-chord chorales. Print the seed chords, then the first 6
generated chords of the greedy version, then, for temperatures 0.6, 1.0 and
1.1 (seeding PyTorch with 42 before each), the number of distinct chords
among the 24 generated ones and the first 6 generated chords. There is no
audio here: to listen to the result, the author's notebook has a small
synthesizer (play_chords).

### Starter
```python
import csv
from pathlib import Path
import tarfile
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_bach_chorales():
    bach_chorales_dir = Path("datasets/jsb_chorales")
    if not bach_chorales_dir.exists():
        tarball_path = Path("datasets/jsb_chorales.tgz")
        if not tarball_path.exists():
            Path("datasets").mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve("https://homl.info/bach", tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")
    return bach_chorales_dir

def load_chorales(bach_chorales_dir):
    chorales = {"train": [], "valid": [], "test": []}
    for subset, chorale_list in chorales.items():
        for chorale_path in sorted((bach_chorales_dir / subset).glob("*.csv")):
            with chorale_path.open() as f:
                reader = csv.reader(f)
                next(reader)  # skip header row
                chorale = [[int(note) for note in row] for row in reader]
                chorale_list.append(torch.tensor(chorale))
    return chorales

chorales = load_chorales(download_bach_chorales())

def preprocess_note_indices(note_indices, length=None):
    notes_one_hot = F.one_hot(note_indices, num_classes=48).to(torch.float32)
    if length is None:
        length = len(note_indices)

    idx = torch.arange(len(note_indices), dtype=torch.float32,
                       device=note_indices.device).view(-1, 1) - 1
    return torch.cat([
        notes_one_hot,
        idx % 4,            # note index within the chord (0 to 3)
        idx % 16 // 4,      # chord index modulo 4
        idx / (length - 1)  # progress within the chorale
    ], dim=-1)

class BachDataset(torch.utils.data.Dataset):
    def __init__(self, chorales, window_length, step=1):
        self.chorales = chorales
        self.windows = []
        sos = torch.tensor([1])
        for chorale in chorales:
            notes = chorale.view(-1)
            note_indices = torch.cat([sos, F.relu(notes - 34)])
            X = preprocess_note_indices(note_indices)
            for index in range(0, len(notes) - window_length, step):
                self.windows.append((
                    X[index : index + window_length],
                    note_indices[index + 1 : index + window_length + 1]
                ))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return self.windows[index]

window_length = 128
train_set = BachDataset(chorales["train"], window_length, step=4)
valid_set = BachDataset(chorales["valid"], window_length, step=4)

torch.manual_seed(42)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=256)

class CausalConv1d(nn.Conv1d):
    def forward(self, X):
        padding = (self.kernel_size[0] - 1) * self.dilation[0]
        X = F.pad(X, (padding, 0))
        return super().forward(X)

class BachModel(nn.Module):
    def __init__(self, n_inputs=51, conv_dim=32, lstm_dim=64, n_notes=48):
        super().__init__()
        conv_layers = []
        for idx in range(4):
            conv_layers += [
                CausalConv1d(n_inputs, conv_dim, kernel_size=2, dilation=2**idx),
                nn.ReLU(),
                nn.BatchNorm1d(conv_dim),
            ]
            n_inputs = conv_dim

        self.conv_stack = nn.Sequential(*conv_layers)
        self.lstm = nn.LSTM(input_size=conv_dim, hidden_size=lstm_dim,
                            batch_first=True)
        self.output = nn.Linear(lstm_dim, n_notes)

    def forward(self, X):
        Z = X.transpose(1, 2)
        Z = self.conv_stack(Z)
        Z = Z.transpose(1, 2)
        Z, _ = self.lstm(Z)
        Z = self.output(Z)
        return Z.transpose(1, 2)  # [batch, 48 note classes, time]

def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += y_batch.numel()
    return n_correct / n_total

def train(model, optimizer, loss_fn, train_loader, valid_loader, n_epochs):
    for epoch in range(n_epochs):
        total_loss = 0.0
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        print(f"Epoch {epoch + 1}/{n_epochs}, "
              f"train loss: {total_loss / len(train_loader):.4f}, "
              f"valid accuracy: {evaluate(model, valid_loader):.4f}")

torch.manual_seed(42)
bach_model = BachModel().to(device)
optimizer = torch.optim.NAdam(bach_model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()
train(bach_model, optimizer, criterion, train_loader, valid_loader,
      n_epochs=3)
```

### Hints
1. In generate_chorale, compute the total sequence length the model will
   see: 4 notes per chord times num_chords, plus 1 for the start token.
2. Move the seed chords to the device and flatten them into a 1D sequence
   of notes.
3. Convert the notes to class indices exactly as in the dataset (subtract
   34, apply ReLU) and prepend the start token (a long tensor holding 1, on
   the device).
4. Loop while the sequence is shorter than the target length.
5. Inside the loop, preprocess the whole sequence so far with
   preprocess_note_indices, passing the target length as the length
   argument, so the progress feature reflects how far along the finished
   chorale will be.
6. With autograd off, add a batch dimension and run the model. The output
   is [1, 48, sequence length].
7. Take the logits at the last time step (batch 0, all classes, time −1),
   and pick the class with the highest logit with argmax, keeping the
   dimension so it stays a one-element tensor.
8. Append that index to the sequence with torch.cat and loop again.
9. After the loop, convert class indices back to notes: indices below 2
   (silence and the start token) stay as they are, the others get 34 added.
   The tensor's where method does this in one call.
10. Drop the start token and reshape the rest to rows of 4 notes. Return
    it.
11. generate_chorale_v2 is the same except for how the next note is chosen:
    divide the last step's logits by the temperature, turn them into
    probabilities with softmax, and draw one index from them with
    torch.multinomial.
12. Put the model in eval mode (batch norm must use its running statistics
    when fed a single sequence), take the seed chords, and run the greedy
    version for 32 chords. Print rows 8 to 13, the first generated chords.
13. For each temperature, seed PyTorch, run the sampling version, count the
    distinct chords among rows 8 onward (for instance by building a set of
    tuples), and print the count and rows 8 to 13.

### Solution
These are the author's two generation functions. The seed chords are
converted to an arpeggio, the format the model was trained on, and the model
predicts the next note, then the next, and so on; at the end the notes are
grouped 4 by 4 into chords again. The whole sequence is fed again at every
step, which is simple but wasteful; it is fine for a few hundred notes.

The greedy version has one major flaw: it is too conservative. The model
never takes a risk, and since repeating the previous notes generally sounds
good enough, it tends to produce very repetitive chorales, and always the
same one for a given seed. The second version picks the next note at random
according to the predicted probabilities. The temperature controls how
daring it is: dividing the logits by a temperature above 1 brings the
probabilities closer together (more surprising notes), while a temperature
below 1 sharpens them (closer to greedy). In the output, higher temperatures
give more distinct chords. The author's code is unchanged except that the
progress printout and the audio playback are removed, and the model is
trained only briefly.

```python
import csv
from pathlib import Path
import tarfile
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_bach_chorales():
    bach_chorales_dir = Path("datasets/jsb_chorales")
    if not bach_chorales_dir.exists():
        tarball_path = Path("datasets/jsb_chorales.tgz")
        if not tarball_path.exists():
            Path("datasets").mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve("https://homl.info/bach", tarball_path)
        with tarfile.open(tarball_path) as tarball:
            tarball.extractall(path="datasets", filter="data")
    return bach_chorales_dir

def load_chorales(bach_chorales_dir):
    chorales = {"train": [], "valid": [], "test": []}
    for subset, chorale_list in chorales.items():
        for chorale_path in sorted((bach_chorales_dir / subset).glob("*.csv")):
            with chorale_path.open() as f:
                reader = csv.reader(f)
                next(reader)  # skip header row
                chorale = [[int(note) for note in row] for row in reader]
                chorale_list.append(torch.tensor(chorale))
    return chorales

chorales = load_chorales(download_bach_chorales())

def preprocess_note_indices(note_indices, length=None):
    notes_one_hot = F.one_hot(note_indices, num_classes=48).to(torch.float32)
    if length is None:
        length = len(note_indices)

    idx = torch.arange(len(note_indices), dtype=torch.float32,
                       device=note_indices.device).view(-1, 1) - 1
    return torch.cat([
        notes_one_hot,
        idx % 4,            # note index within the chord (0 to 3)
        idx % 16 // 4,      # chord index modulo 4
        idx / (length - 1)  # progress within the chorale
    ], dim=-1)

class BachDataset(torch.utils.data.Dataset):
    def __init__(self, chorales, window_length, step=1):
        self.chorales = chorales
        self.windows = []
        sos = torch.tensor([1])
        for chorale in chorales:
            notes = chorale.view(-1)
            note_indices = torch.cat([sos, F.relu(notes - 34)])
            X = preprocess_note_indices(note_indices)
            for index in range(0, len(notes) - window_length, step):
                self.windows.append((
                    X[index : index + window_length],
                    note_indices[index + 1 : index + window_length + 1]
                ))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return self.windows[index]

window_length = 128
train_set = BachDataset(chorales["train"], window_length, step=4)
valid_set = BachDataset(chorales["valid"], window_length, step=4)

torch.manual_seed(42)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=256)

class CausalConv1d(nn.Conv1d):
    def forward(self, X):
        padding = (self.kernel_size[0] - 1) * self.dilation[0]
        X = F.pad(X, (padding, 0))
        return super().forward(X)

class BachModel(nn.Module):
    def __init__(self, n_inputs=51, conv_dim=32, lstm_dim=64, n_notes=48):
        super().__init__()
        conv_layers = []
        for idx in range(4):
            conv_layers += [
                CausalConv1d(n_inputs, conv_dim, kernel_size=2, dilation=2**idx),
                nn.ReLU(),
                nn.BatchNorm1d(conv_dim),
            ]
            n_inputs = conv_dim

        self.conv_stack = nn.Sequential(*conv_layers)
        self.lstm = nn.LSTM(input_size=conv_dim, hidden_size=lstm_dim,
                            batch_first=True)
        self.output = nn.Linear(lstm_dim, n_notes)

    def forward(self, X):
        Z = X.transpose(1, 2)
        Z = self.conv_stack(Z)
        Z = Z.transpose(1, 2)
        Z, _ = self.lstm(Z)
        Z = self.output(Z)
        return Z.transpose(1, 2)  # [batch, 48 note classes, time]

def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += y_batch.numel()
    return n_correct / n_total

def train(model, optimizer, loss_fn, train_loader, valid_loader, n_epochs):
    for epoch in range(n_epochs):
        total_loss = 0.0
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        print(f"Epoch {epoch + 1}/{n_epochs}, "
              f"train loss: {total_loss / len(train_loader):.4f}, "
              f"valid accuracy: {evaluate(model, valid_loader):.4f}")

torch.manual_seed(42)
bach_model = BachModel().to(device)
optimizer = torch.optim.NAdam(bach_model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()
train(bach_model, optimizer, criterion, train_loader, valid_loader,
      n_epochs=3)

def generate_chorale(model, seed_chords, num_chords):
    target_length = num_chords * 4 + 1
    notes = seed_chords.to(device).view(-1)
    sos = torch.tensor([1], dtype=torch.long, device=device)
    note_indices = torch.cat([sos, F.relu(notes - 34)])
    while len(note_indices) < target_length:
        X = preprocess_note_indices(note_indices, target_length)
        with torch.no_grad():
            new_note_logits = model(X.unsqueeze(0))

        new_note_index = new_note_logits[0, :, -1].argmax(keepdim=True)
        note_indices = torch.cat([note_indices, new_note_index])

    notes = note_indices.where(note_indices < 2, note_indices + 34)
    return notes[1:].reshape(-1, 4)

def generate_chorale_v2(model, seed_chords, num_chords, temperature=1):
    target_length = num_chords * 4 + 1
    notes = seed_chords.to(device).view(-1)
    sos = torch.tensor([1], dtype=torch.long, device=device)
    note_indices = torch.cat([sos, F.relu(notes - 34)])
    while len(note_indices) < target_length:
        X = preprocess_note_indices(note_indices, target_length)
        with torch.no_grad():
            new_note_logits = model(X.unsqueeze(0))

        new_note_probas = F.softmax(new_note_logits[0, :, -1] / temperature,
                                    dim=0)
        new_note_index = torch.multinomial(new_note_probas, num_samples=1)
        note_indices = torch.cat([note_indices, new_note_index])

    notes = note_indices.where(note_indices < 2, note_indices + 34)
    return notes[1:].reshape(-1, 4)

bach_model.eval()
seed_chords = chorales["valid"][1][:8]
print("Seed chords:", seed_chords.tolist())

torch.manual_seed(42)
chorale = generate_chorale(bach_model, seed_chords, 32).cpu()
print("Greedy:", chorale.shape)
print(chorale[8:14].tolist())

for temperature in (0.6, 1.0, 1.1):
    torch.manual_seed(42)
    chorale = generate_chorale_v2(bach_model, seed_chords, 32,
                                  temperature).cpu()
    n_distinct = len({tuple(chord) for chord in chorale[8:].tolist()})
    print(f"Temperature {temperature}: {n_distinct} distinct chords "
          f"out of {len(chorale) - 8} generated")
    print(chorale[8:14].tolist())
```

Expected output: three epochs of training (validation accuracy
about 83%), the 8 seed chords (starting with [67, 64, 60, 60]), then a greedy
chorale of shape torch.Size([32, 4]) whose chords are mostly repeated in
pairs or fours (in our run it started [69, 65, 60, 53] four times, then
[67, 64, 60, 48] twice). With sampling, the number of distinct chords among
the 24 generated grows with the temperature: 7, 10 and 15 in our run for
temperatures 0.6, 1.0 and 1.1. The generated notes vary from run to run on a
GPU, because the short training is not exactly reproducible.

## 13. QuickDraw sketch classification with an RNN
Source: book exercise 11
Solution: ours

Train a classification model for the QuickDraw dataset, which contains
millions of sketches of various objects. Start by downloading the simplified
data for a few classes (e.g., ant.ndjson, axe.ndjson, and bat.ndjson). Each
NDJSON file contains one JSON object per line, which you can parse using
Python's json.loads() function. This will give you a list of sketches, where
each sketch is represented as a Python dictionary. In each dictionary, the
"drawing" entry contains a list of pen strokes. You can convert this list to
a 3D float tensor where the dimensions are [strokes, x coordinates, y
coordinates]. Since an RNN takes a single sequence as input, you will need
to concatenate all the strokes for each sketch into a single sequence. It's
best to add an extra feature to allow the RNN to know how far along each
stroke it currently is (e.g., from 0 to 1). In other words, the model will
receive a sequence where each time step has three features: the x and y
coordinates of the pen, and the progress ratio along the current stroke.

Scaled-down target: three classes (ant, axe, bat), 3,000 sketches each. The
starter's download_quickdraw function streams the first 3,000 lines of a
class's file into datasets/quickdraw/ (about 4 MB in total, instead of 60+
MB per class) and returns the path. In the simplified data each stroke is a
pair of lists, [x coordinates, y coordinates], with values from 0 to 255.
Sketches have different lengths, so you will need to pad the batches. Split
the 9,000 sketches into 7,000 for training, 1,000 for validation and 1,000
for testing, train a recurrent classifier for 10 epochs (under a minute on
a GPU), print the validation accuracy after each epoch and the test accuracy
at the end. Aim for a test accuracy of about 90%.

### Starter
```python
import json
from pathlib import Path
import urllib.request

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"
class_names = ["ant", "axe", "bat"]
n_per_class = 3000

def download_quickdraw(class_name, n_sketches):
    # each full file has over 100,000 sketches (60+ MB): stream it and keep
    # only the first n_sketches lines
    path = Path(f"datasets/quickdraw/{class_name}_{n_sketches}.ndjson")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = ("https://storage.googleapis.com/quickdraw_dataset/full/"
               f"simplified/{class_name}.ndjson")
        with urllib.request.urlopen(url) as response:
            lines = [response.readline().decode() for _ in range(n_sketches)]
        path.write_text("".join(lines))
    return path
```

### Hints
1. Write sketch_to_sequence(drawing). For each stroke, build a float tensor
   from its two lists and transpose it so it has one row per pen position
   and two columns (x, y); divide by 255 to scale the coordinates to 0-1.
2. Still for each stroke, build the progress feature: evenly spaced values
   from 0 to 1, one per pen position (torch.linspace), as a column.
3. Concatenate the coordinates and the progress column into [points, 3],
   collect these for all the strokes, and concatenate them along the time
   axis into one sequence of shape [total points, 3].
4. Loop over the class names with their index as the label. Download the
   class's file, parse each line with json.loads, convert the "drawing"
   entry to a sequence, and append the sequence and the label to two lists.
5. Seed PyTorch, shuffle the indices with torch.randperm, build a list of
   (sequence, label) pairs in that order, and slice it into 7,000 training,
   1,000 validation and 1,000 test pairs.
6. Sequences in a batch have different lengths, so write a collate
   function for the DataLoader: record each sequence's length, zero-pad the
   sequences to the longest one with pad_sequence (batch_first=True), and
   return the padded batch, the lengths and the labels as tensors.
7. Create the three loaders, passing the collate function, and shuffling
   only the training set.
8. Define the model: a 2-layer nn.GRU with 3 input features and 64 hidden
   units (batch_first=True), and a linear layer from 64 to 3 classes.
9. In forward, wrap the padded batch with pack_padded_sequence, giving it
   the lengths, batch_first=True and enforce_sorted=False. The GRU then
   stops at each sequence's true end instead of reading the padding.
10. The GRU's second return value is the final hidden state of each layer,
    taken at each sequence's own last step. Pass the top layer's state
    (index −1) to the linear layer and return the logits.
11. Write an evaluate function that returns the accuracy over a loader
    (eval mode, autograd off, argmax of the logits compared to the labels).
12. Seed PyTorch, create the model on the device, an NAdam optimizer with
    learning rate 2e-3 and a cross-entropy loss.
13. Train for 10 epochs: for each batch, move the inputs and labels to the
    device (the lengths stay on the CPU), compute the loss, backpropagate,
    step and zero the gradients. Print the mean loss and the validation
    accuracy after each epoch, and the test accuracy at the end.

### Solution
The author has not published a solution for this exercise, so this one is
ours. Each sketch becomes one sequence with three features per time step:
the pen's x and y coordinates scaled to 0-1, and the progress along the
current stroke from 0 to 1. The progress feature is what tells the model
where one stroke ends and the next begins (it drops back to 0), which would
otherwise be invisible once the strokes are concatenated.

The sequences have different lengths (from a handful of points to over a
hundred), so each batch is zero-padded to its longest sequence, and
pack_padded_sequence tells the GRU each sequence's true length. That way
the final hidden state is the state after each sketch's last real point,
not after a run of padding zeros. This is a sequence-to-vector model: only
the top layer's final state goes to the classification head. A GRU is used
rather than a simple RNN because sketches are long enough for a simple RNN
to forget their beginning. To do better, use more sketches per class, a
bidirectional GRU, or a few Conv1d layers before the GRU.

```python
import json
from pathlib import Path
import urllib.request

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"
class_names = ["ant", "axe", "bat"]
n_per_class = 3000

def download_quickdraw(class_name, n_sketches):
    # each full file has over 100,000 sketches (60+ MB): stream it and keep
    # only the first n_sketches lines
    path = Path(f"datasets/quickdraw/{class_name}_{n_sketches}.ndjson")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = ("https://storage.googleapis.com/quickdraw_dataset/full/"
               f"simplified/{class_name}.ndjson")
        with urllib.request.urlopen(url) as response:
            lines = [response.readline().decode() for _ in range(n_sketches)]
        path.write_text("".join(lines))
    return path

def sketch_to_sequence(drawing):
    # drawing = list of strokes, each stroke = [x coordinates, y coordinates]
    steps = []
    for xs, ys in drawing:
        xy = torch.tensor([xs, ys], dtype=torch.float32).T / 255.  # [points, 2]
        progress = torch.linspace(0, 1, len(xs)).view(-1, 1)
        steps.append(torch.cat([xy, progress], dim=1))
    return torch.cat(steps)  # [total points, 3]

sequences, labels = [], []
for label, class_name in enumerate(class_names):
    path = download_quickdraw(class_name, n_per_class)
    for line in path.read_text().splitlines():
        sketch = json.loads(line)
        sequences.append(sketch_to_sequence(sketch["drawing"]))
        labels.append(label)
print("Sketches:", len(sequences), "- first sequence:", sequences[0].shape)

torch.manual_seed(42)
shuffled = torch.randperm(len(sequences)).tolist()
dataset = [(sequences[i], labels[i]) for i in shuffled]
train_set, valid_set, test_set = dataset[:7000], dataset[7000:8000], dataset[8000:]

def collate(batch):
    seqs, ys = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in seqs])
    X = pad_sequence(seqs, batch_first=True)  # zero-pad to the longest
    return X, lengths, torch.tensor(ys)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True,
                          collate_fn=collate)
valid_loader = DataLoader(valid_set, batch_size=256, collate_fn=collate)
test_loader = DataLoader(test_set, batch_size=256, collate_fn=collate)

class SketchClassifier(nn.Module):
    def __init__(self, n_features=3, hidden_size=64, n_classes=3):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden_size, num_layers=2,
                          batch_first=True)
        self.output = nn.Linear(hidden_size, n_classes)

    def forward(self, X, lengths):
        packed = pack_padded_sequence(X, lengths, batch_first=True,
                                      enforce_sorted=False)
        _outputs, last_state = self.gru(packed)  # skips the padding
        return self.output(last_state[-1])       # top layer's final state

def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X, lengths, y in data_loader:
            y_pred = model(X.to(device), lengths).argmax(dim=1).cpu()
            n_correct += (y_pred == y).sum().item()
            n_total += len(y)
    return n_correct / n_total

torch.manual_seed(42)
model = SketchClassifier().to(device)
optimizer = torch.optim.NAdam(model.parameters(), lr=2e-3)
criterion = nn.CrossEntropyLoss()
for epoch in range(10):
    model.train()
    total_loss = 0.0
    for X, lengths, y in train_loader:
        loss = criterion(model(X.to(device), lengths), y.to(device))
        total_loss += loss.item()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    print(f"Epoch {epoch + 1}, train loss: {total_loss / len(train_loader):.4f}, "
          f"valid accuracy: {evaluate(model, valid_loader):.4f}")
print(f"Test accuracy: {evaluate(model, test_loader):.4f}")
```

Expected output: Sketches: 9000 - first sequence: torch.Size([59, 3]);
the training loss falls from about 0.83 to about 0.24 and the validation
accuracy climbs from about 81% to about 91%; the test accuracy is about 91%
(0.9100 in our run on a GPU).

