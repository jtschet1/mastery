# Appendix B — Mixed Precision and Quantization

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). The book has no exercises for this appendix, so
none of these are the author's. Problems 1, 2 and 7 are ours: low-level
implementations of the appendix's core ideas (the float32 bit layout, linear
quantization, and fake quantization with the straight-through estimator).
Problems 3, 4, 5, 6 and 8 were flashcards (additional exercises 11, 8, 13, 14
and 16) that asked for code. All solutions are ours, following the code in
the appendix and in
handson-mlp-main/Appendix_B_mixed_precision_and_quantization.ipynb. Problem 8
needs bitsandbytes and accelerate, which are not in the repo's .venv (pip
install bitsandbytes accelerate), plus an NVIDIA GPU.

## 1. Decode a float32 from its bits
Source: ours
Solution: ours

Write decode_float32(x), which takes a Python float, gets the 32 bits of its
float32 representation, splits them into the sign bit S, the 8 exponent bits
E and the 23 fraction bits F, and recomputes the value from S, E and F using
the IEEE 754 formulas (normalized numbers, subnormal numbers, zero, infinity
and NaN). Return S, E, F and the recomputed value.

For each test value in the starter, print S, E, F, the recomputed value,
and whether it equals the float32 value that Python's struct module
round-trips (the starter's to_float32 helper).

### Starter
```python
import math
import struct

def to_float32(x):
    # round a Python float (64 bits) to the nearest float32
    return struct.unpack(">f", struct.pack(">f", x))[0]

test_values = [1.0, -0.15625, 0.1, 3.4028235e38, 1e-45, 0.0, float("inf")]

def decode_float32(x):
    ...
```

### Hints
1. Get the raw bits as an integer: pack x as a big-endian float32 with
   struct.pack and format ">f", then unpack those 4 bytes as a big-endian
   unsigned 32-bit integer with format ">I".
2. The sign is the top bit: shift the integer right by 31.
3. The exponent is the next 8 bits: shift right by 23 and mask with 0xFF.
4. The fraction is the low 23 bits: mask with 0x7FFFFF.
5. Compute the sign factor: −1 to the power S.
6. Handle E = 255 first: the value is infinity (with the sign) if F is 0,
   and NaN otherwise.
7. If E = 0 the number is subnormal (or zero when F is also 0): the value is
   sign × F × 2 to the power −149. There is no implicit leading 1.
8. Otherwise the number is normalized: sign × 2 to the power (E − 127) ×
   (1 + F × 2 to the power −23). The exponent is stored with a bias of 127,
   and the fraction is the part of the significand after the implicit
   leading 1.
9. Return S, E, F and the value.
10. Loop over the test values, call the function, and print the fields and
    whether the value equals to_float32(x). Python floats are 64-bit, so
    all these computations are exact.

### Solution
IEEE 754 float32 has 1 sign bit S, 8 exponent bits E (0 to 255) and 23
fraction bits F. For normalized numbers (E from 1 to 254, the usual case)
the value is (−1)^S · 2^(E−127) · (1 + F · 2^−23): the exponent is stored
with a bias of 127, and the last factor, the significand, holds the
significant digits. Subnormal numbers (E = 0, F > 0) are (−1)^S · F · 2^−149
and cover the tiniest magnitudes, down to about 1.4 × 10^−45. E = 0 with
F = 0 is ±0, and E = 255 is ±∞ if F = 0 and NaN otherwise.

The output shows why 0.1 is not exactly representable (the recomputed value
is 0.10000000149011612), that the largest float32 has E = 254 and all
fraction bits set, and that 1e-45 rounds to the smallest subnormal, F = 1.
Other float formats only change the split: float16 has 5 exponent bits (bias
15) and 10 fraction bits, bfloat16 has 8 and 7. Exponent bits buy range;
fraction bits buy precision.

```python
import math
import struct

def to_float32(x):
    # round a Python float (64 bits) to the nearest float32
    return struct.unpack(">f", struct.pack(">f", x))[0]

test_values = [1.0, -0.15625, 0.1, 3.4028235e38, 1e-45, 0.0, float("inf")]

def decode_float32(x):
    bits = struct.unpack(">I", struct.pack(">f", x))[0]
    S = bits >> 31
    E = (bits >> 23) & 0xFF
    F = bits & 0x7FFFFF
    sign = (-1) ** S
    if E == 255:
        value = sign * math.inf if F == 0 else math.nan
    elif E == 0:
        value = sign * F * 2.0 ** -149                   # subnormal or zero
    else:
        value = sign * 2.0 ** (E - 127) * (1 + F * 2.0 ** -23)  # normalized
    return S, E, F, value

for x in test_values:
    S, E, F, value = decode_float32(x)
    print(f"{x!r:>14}: S={S} E={E:3d} F={F:7d} -> {value!r}"
          f"  match: {value == to_float32(x)}")
```

Expected output: one line per value, all ending with match: True. 1.0 is
S=0 E=127 F=0; -0.15625 is S=1 E=124 F=2097152; 0.1 is S=0 E=123 F=5033165,
recomputed as 0.10000000149011612; 3.4028235e+38 is S=0 E=254 F=8388607;
1e-45 is S=0 E=0 F=1, recomputed as 1.401298464324817e-45; 0.0 is all zeros;
inf is S=0 E=255 F=0.

## 2. Linear quantization from scratch
Source: ours
Solution: ours

Implement asymmetric and symmetric linear quantization with plain tensor
arithmetic (no torch.quantize_per_tensor):

- quantize_asymmetric(w, n_bits) maps the range [min, max] of w onto the
  unsigned integers 0 to 2^n − 1 and returns the integers, the scale and the
  zero point.
- quantize_symmetric(w, n_bits) maps w onto signed integers from
  −(2^(n−1) − 1) to 2^(n−1) − 1 and returns the integers and the scale.
- dequantize(q, scale, zero_point=0) recovers approximate floats.

Print, for the starter's w with 8-bit asymmetric quantization: the scale,
the zero point, the integers and the dequantized values. Then the largest
absolute quantization error for 8 bits and for 4 bits. Then, for the
starter's w_sym with 8-bit symmetric quantization: the integers and the
dequantized values.

### Starter
```python
import torch

w = torch.tensor([0.1, -0.1, 0.6, 0.0])
w_sym = torch.tensor([0.0, -0.94, 0.92, 0.93])
```

### Hints
1. In quantize_asymmetric, compute the number of integer steps available:
   2 to the power n_bits, minus 1 (255 for 8 bits).
2. The scale is the float size of one integer step: (max of w − min of w)
   divided by that number.
3. The zero point is the integer that represents 0.0. The minimum must map
   to integer 0, so the zero point is minus the rounded value of min / scale.
4. Quantize: divide w by the scale, round, add the zero point, and clamp the
   result to the range 0 to 2^n − 1. Return it as an integer tensor, along
   with the scale and the zero point.
5. In quantize_symmetric, the largest integer is 2 to the power
   (n_bits − 1), minus 1 (127 for 8 bits). The scale is the largest absolute
   value in w divided by that integer. There is no zero point: 0.0 maps to
   0.
6. Quantize: divide by the scale, round, clamp to minus and plus the largest
   integer, and return the integers and the scale.
7. dequantize is one line: the scale times (the integers minus the zero
   point).
8. Run the asymmetric functions on w with 8 bits and print the scale, zero
   point, integers and dequantized values.
9. For the error, loop over 8 and 4 bits: quantize, dequantize, and print
   the maximum absolute difference from w.
10. Run the symmetric functions on w_sym with 8 bits and print the integers
    and dequantized values.

### Solution
Asymmetric linear quantization maps the range [a, b] of the weights linearly
onto the integers 0 to 2^n − 1: s = (b − a) / (2^n − 1) is the scale (the
float step between consecutive integers), z = −round(a / s) is the zero
point (the integer that represents 0.0), and q = round(w / s) + z.
Dequantization approximately recovers each float, w ≈ s · (q − z); the error
is the quantization noise, which grows as n shrinks. A useful property is
that 0.0 maps exactly to z and comes back as exactly 0.0, which matters for
sparse weights and for the zeros that ReLU outputs.

Symmetric quantization maps values to signed integers centered on zero with
no zero point: q = round(w / s) with s = max |w| / (2^(n−1) − 1). It is
simpler and a bit faster, but wastes part of the integer range if the
values are not centered on zero. In practice symmetric quantization is
generally preferred for weights, and asymmetric quantization for
activations, especially after ReLU.

```python
import torch

w = torch.tensor([0.1, -0.1, 0.6, 0.0])
w_sym = torch.tensor([0.0, -0.94, 0.92, 0.93])

def quantize_asymmetric(w, n_bits=8):
    q_max = 2 ** n_bits - 1
    scale = (w.max() - w.min()) / q_max
    zero_point = -(w.min() / scale).round()
    q = ((w / scale).round() + zero_point).clamp(0, q_max)
    return q.to(torch.int32), scale, zero_point

def quantize_symmetric(w, n_bits=8):
    q_max = 2 ** (n_bits - 1) - 1
    scale = w.abs().max() / q_max
    q = (w / scale).round().clamp(-q_max, q_max)
    return q.to(torch.int32), scale

def dequantize(q, scale, zero_point=0):
    return scale * (q - zero_point)

q, scale, zero_point = quantize_asymmetric(w, n_bits=8)
print(f"scale: {scale:.6f}, zero point: {zero_point:.0f}")
print("quantized:  ", q.tolist())
print("dequantized:", dequantize(q, scale, zero_point))

for n_bits in (8, 4):
    q, scale, zero_point = quantize_asymmetric(w, n_bits)
    error = (dequantize(q, scale, zero_point) - w).abs().max()
    print(f"{n_bits} bits: max abs error {error:.4f}")

q, scale = quantize_symmetric(w_sym, n_bits=8)
print("symmetric quantized:  ", q.tolist())
print("symmetric dequantized:", dequantize(q, scale))
```

Expected output: scale: 0.002745, zero point: 36; quantized: [72, 0, 255,
36]; dequantized: tensor([ 0.0988, -0.0988, 0.6012, 0.0000]); 8 bits: max
abs error 0.0012; 4 bits: max abs error 0.0067; symmetric quantized: [0,
-127, 124, 126]; symmetric dequantized: tensor([ 0.0000, -0.9400, 0.9178,
0.9326]).

## 3. Quantize a tensor with torch.quantize_per_tensor
Source: flashcard a11
Solution: ours

Use PyTorch's quantized tensors to quantize the starter's w to 8 bits, first
asymmetrically (unsigned integers), then symmetrically (signed integers).
For each, print the quantized tensor, its raw integers, and its dequantized
values.

### Starter
```python
import torch

w = torch.tensor([0.1, -0.1, 0.6, 0.0])
```

### Hints
1. For the asymmetric version, compute the scale as (max − min) / 255 and
   the zero point as minus the rounded value of min / scale.
2. Call torch.quantize_per_tensor with the float tensor, the scale, the zero
   point, and the quantized dtype for unsigned 8-bit integers, torch.quint8.
3. Print the quantized tensor. It displays the dequantized values together
   with the scheme, scale and zero point.
4. Print the raw stored integers with the tensor's int_repr() method, and
   the floats recovered by its dequantize() method.
5. For the symmetric version, the scale is the largest absolute value
   divided by 127 and the zero point is 0.
6. Call torch.quantize_per_tensor again, this time with the signed dtype
   torch.qint8, and print the same three things.

### Solution
Pass the float tensor, the scale, the zero point and a quantized dtype. You
get a quantized tensor that stores the integers together with the scale and
zero point. torch.quint8 holds unsigned 8-bit integers (for asymmetric
quantization) and torch.qint8 signed ones (for symmetric quantization).
Printing a quantized tensor shows its dequantized values along with the
scheme (per_tensor_affine), scale and zero_point, while int_repr() returns
the raw integers and dequantize() the approximate floats.

torch.quantize_per_channel() instead gives each channel its own scale and
zero point: more precise, at the cost of storing more quantization
parameters.

```python
import torch

w = torch.tensor([0.1, -0.1, 0.6, 0.0])

s = (w.max() - w.min()) / 255.  # asymmetric, 8 bits
z = -(w.min() / s).round()
qw = torch.quantize_per_tensor(w, scale=s, zero_point=z, dtype=torch.quint8)
print(qw)
print("integers:   ", qw.int_repr())
print("dequantized:", qw.dequantize())

s_sym = w.abs().max() / 127.  # symmetric: zero point 0, signed integers
qw_sym = torch.quantize_per_tensor(w, scale=s_sym, zero_point=0,
                                   dtype=torch.qint8)
print(qw_sym)
print("integers:   ", qw_sym.int_repr())
print("dequantized:", qw_sym.dequantize())
```

Expected output: the first tensor prints as tensor([ 0.0988, -0.0988,
0.6012, 0.0000], ..., dtype=torch.quint8, quantization_scheme=
torch.per_tensor_affine, scale=0.002745..., zero_point=36), with integers
[72, 0, 255, 36]. The second prints as tensor([ 0.0992, -0.0992, 0.6000,
0.0000], ..., dtype=torch.qint8, ..., scale=0.004724..., zero_point=0), with
integers [21, -21, 127, 0]. Recent PyTorch versions also print a warning
that quantized tensors are deprecated; the code still works with the repo's
PyTorch 2.14.

## 4. A mixed-precision training loop
Source: flashcard a8
Solution: ours

Write train_mpt(model, optimizer, criterion, train_loader, n_epochs), a
mixed-precision training loop using torch.autocast and
torch.amp.GradScaler, and use it to train the starter's small regression
MLP on random data for 10 epochs. Print the total loss of each epoch. Also
print the dtype of the model's output inside an autocast block and the dtype
of the model's parameters, to see which parts run in 16 bits.

The starter uses float16 on a CUDA GPU and falls back to bfloat16 on the
CPU.

### Starter
```python
import torch
import torch.nn as nn
from torch.amp import GradScaler
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.bfloat16

torch.manual_seed(42)
model = nn.Sequential(nn.Linear(10, 100), nn.ReLU(), nn.Linear(100, 1))
model = model.to(device)
X_train = torch.randn(1000, 10)
y_train = torch.randn(1000, 1)
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32)
optimizer = torch.optim.NAdam(model.parameters(), lr=0.01)
mse = nn.MSELoss()
```

### Hints
1. At the top of train_mpt, create a GradScaler for the device, with an
   initial scale of 2 to the power 16. It will multiply the loss by that
   factor so small gradients do not underflow in float16.
2. Put the model in training mode and loop over the epochs, keeping a
   running total of the loss, then over the batches, moving each batch to
   the device.
3. Open a torch.autocast context with the device type and the 16-bit dtype.
   Inside it, and only inside it, run the forward pass and compute the loss.
4. Add the loss value to the running total.
5. Instead of calling backward on the loss directly, pass the loss to the
   scaler's scale method and call backward on the result: this
   backpropagates the scaled-up loss.
6. Instead of calling the optimizer's step directly, call the scaler's step
   method with the optimizer: it unscales the gradients first, and skips the
   step if any gradient is infinite or NaN.
7. Call the scaler's update method so it can adjust the scale factor (down
   after a bad step, up periodically otherwise), then zero the gradients.
8. Print the epoch's total loss at the end of each epoch.
9. Call train_mpt for 10 epochs.
10. For the dtype check, run the model on one batch inside an autocast
    block with torch.no_grad() and print the output's dtype, then print the
    dtype of the first parameter.

### Solution
Only the forward pass and the loss computation go inside the autocast
context. Under autocast the parameters stay fp32, but the operations that
benefit most from 16 bits, such as matrix multiplications and convolutions,
run in float16, while operations like reductions, which gain little and
could lose precision, do not. That is why the output is float16 while the
parameters are still float32.

scaler.scale(loss).backward() backpropagates the scaled loss, so the
gradients are scaled up too and do not underflow. scaler.step(optimizer)
unscales the gradients and skips the step if any is infinite or NaN, and
scaler.update() adjusts the scale factor (dynamic loss scaling). The
optimizer updates the fp32 weights, so small updates to large weights are
not rounded away. With the Hugging Face Trainer, just set fp16=True or
bf16=True in TrainingArguments.

```python
import torch
import torch.nn as nn
from torch.amp import GradScaler
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.bfloat16

torch.manual_seed(42)
model = nn.Sequential(nn.Linear(10, 100), nn.ReLU(), nn.Linear(100, 1))
model = model.to(device)
X_train = torch.randn(1000, 10)
y_train = torch.randn(1000, 1)
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32)
optimizer = torch.optim.NAdam(model.parameters(), lr=0.01)
mse = nn.MSELoss()

def train_mpt(model, optimizer, criterion, train_loader, n_epochs):
    scaler = GradScaler(device=device, init_scale=2.0**16)
    model.train()
    for epoch in range(n_epochs):
        total_loss = 0.
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            with torch.autocast(device_type=device, dtype=dtype):
                y_pred = model(X_batch)
                loss = criterion(y_pred, y_batch)
            total_loss += loss.item()
            scaler.scale(loss).backward()  # backprop the scaled loss
            scaler.step(optimizer)  # unscale the grads; skip if inf/NaN
            scaler.update()  # adjust the scale factor
            optimizer.zero_grad()
        print(f"Epoch {epoch + 1}, loss: {total_loss:.3f}")

train_mpt(model, optimizer, mse, train_loader, n_epochs=10)

with torch.no_grad(), torch.autocast(device_type=device, dtype=dtype):
    y_pred = model(X_train[:3].to(device))
print("Output dtype under autocast:", y_pred.dtype)
print("Parameter dtype:", next(model.parameters()).dtype)
```

Expected output: the epoch loss decreases steadily from about 32.2 in
epoch 1 to about 27.5 in epoch 10 (the targets are random noise, so it cannot
go much lower); Output dtype under autocast: torch.float16; Parameter dtype:
torch.float32. On the CPU the output dtype is torch.bfloat16 and the losses
differ slightly.

## 5. Post-training dynamic quantization
Source: flashcard a13
Solution: ours

Apply post-training dynamic quantization to the starter's small MLP (it
stands in for a trained model) so that its linear layers use 8-bit integer
weights. Print the quantized model, the dtype of its first layer's weights,
the shape and dtype of its predictions for the starter's batch X, and the
largest absolute difference between the quantized model's predictions and
the original model's.

### Starter
```python
import platform

import torch
import torch.nn as nn

torch.manual_seed(42)
model = nn.Sequential(nn.Linear(10, 100), nn.ReLU(), nn.Linear(100, 1))
# [...] pretend the 32-bit model is trained here
X = torch.randn(3, 10)

machine = platform.machine().lower()
engine = "qnnpack" if ("arm" in machine or "aarch64" in machine) else "x86"
```

### Hints
1. Import quantize_dynamic from torch.ao.quantization.
2. Select the quantization engine for the CPU the model will run on by
   assigning the starter's engine string to torch.backends.quantized.engine.
3. Call quantize_dynamic with the model, a set containing the layer types to
   quantize (just nn.Linear here), and dtype=torch.qint8. It returns a new
   model; the original is left unchanged.
4. Print the quantized model: the linear layers are now
   DynamicQuantizedLinear layers.
5. The quantized layer's weight is a method, not an attribute: call it on
   the first layer and print its dtype.
6. Call the quantized model on X as usual, with float inputs, and print the
   output's shape and dtype.
7. Run the original model on X inside torch.no_grad() and print the maximum
   absolute difference between the two outputs.

### Solution
Pick the quantization engine for the CPU you will run on ("x86" or "fbgemm"
for x86 CPUs, "qnnpack" for ARM and mobile), then tell quantize_dynamic()
which layer types to quantize. Each nn.Linear becomes a
DynamicQuantizedLinear layer with int8 weights. At inference, it quantizes
its float inputs on the fly (computing a new scale and zero point for each
batch), multiplies integers using 32-bit integer accumulators, and
dequantizes the result, so the next layer receives floats as usual. RNN
layer types can be included in the set too.

Dynamic quantization needs no calibration data and adapts to each input, so
the outputs stay close to the original model's. Gotcha:
torch.ao.quantization's engines only target CPUs (there is none for CUDA or
other accelerators), so for GPUs use a library such as bitsandbytes or the
separate TorchAO library.

```python
import platform

import torch
import torch.nn as nn

torch.manual_seed(42)
model = nn.Sequential(nn.Linear(10, 100), nn.ReLU(), nn.Linear(100, 1))
# [...] pretend the 32-bit model is trained here
X = torch.randn(3, 10)

machine = platform.machine().lower()
engine = "qnnpack" if ("arm" in machine or "aarch64" in machine) else "x86"

from torch.ao.quantization import quantize_dynamic

torch.backends.quantized.engine = engine
qmodel = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
print(qmodel)
print("Weight dtype:", qmodel[0].weight().dtype)

y_pred = qmodel(X)  # float inputs and outputs, but quantized internally
print("Predictions:", y_pred.shape, y_pred.dtype)
with torch.no_grad():
    y_ref = model(X)
print(f"Max abs difference: {(y_pred - y_ref).abs().max():.4f}")
```

Expected output: a Sequential whose layers 0 and 2 are
DynamicQuantizedLinear layers with dtype=torch.qint8 (layer 1 is still the
ReLU); Weight dtype: torch.qint8; Predictions: torch.Size([3, 1])
torch.float32; Max abs difference: 0.0029 (a small value; the exact digits
can depend on the CPU's quantization engine). PyTorch 2.14 also prints
warnings that torch.ao.quantization is deprecated in favor of the separate
TorchAO library; the code still works.

## 6. Post-training static quantization
Source: flashcard a14
Solution: ours

Apply post-training static quantization to a small MLP with layers
Linear(10, 100), ReLU, Linear(100, 1). Build the model so that it can be
statically quantized, keep its float predictions for the starter's X_test
for comparison, calibrate it on the starter's calibration_loader, and
convert it. Print the converted model, the dtype of each quantized layer's
weights, and the largest absolute difference between the predictions before
and after quantization.

### Starter
```python
import platform

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

machine = platform.machine().lower()
engine = "qnnpack" if ("arm" in machine or "aarch64" in machine) else "x86"

torch.manual_seed(42)
X_train = torch.randn(1000, 10)
y_train = torch.randn(1000, 1)
calibration_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32)
X_test = torch.randn(3, 10)
```

### Hints
1. Import get_default_qconfig, QuantStub and DeQuantStub from
   torch.ao.quantization.
2. Build the model as an nn.Sequential that starts with a QuantStub and
   ends with a DeQuantStub, with the three layers in between. The stubs mark
   where tensors enter and leave the quantized part; until conversion they
   just pass the data through.
3. A real model would be trained in fp32 at this point. Put the model in
   eval mode and, with autograd off, save its predictions for X_test.
4. Set the quantization engine (torch.backends.quantized.engine) and assign
   the default qconfig for that engine to the model's qconfig attribute. It
   specifies the quantized dtype, the scheme, and which observers to use.
5. Call torch.ao.quantization.prepare on the model with inplace=True. This
   inserts observers that will record the ranges of the activations.
6. Calibrate: loop over the calibration loader and simply run each batch of
   inputs through the model. No labels, no loss, no gradients needed.
7. Call torch.ao.quantization.convert with inplace=True: the observers are
   removed and the layers are swapped for quantized modules that use the
   recorded ranges.
8. Print the model, then loop over named_modules and, for every module that
   has a weight, call weight() and print its dtype.
9. Run the converted model on X_test (floats in, floats out) and print the
   maximum absolute difference from the saved float predictions.

### Solution
Static quantization quantizes the weights ahead of time, like dynamic
quantization, but also fixes the activations' scales and zero points in
advance, using typical ranges measured on a calibration dataset. The steps:
QuantStub and DeQuantStub mark where tensors enter and leave the quantized
part of the model. The qconfig for the chosen engine specifies the quantized
dtype, the quantization scheme, and the observers that track the ranges of
weights and activations. prepare() inserts the observers into the model
(e.g., MinMaxObserver, or HistogramObserver, which finds the range that
minimizes quantization error). Running representative batches lets the
observers record typical activation ranges. convert() removes the observers
and swaps in quantized modules (Quantize, QuantizedLinear, DeQuantize): the
model still takes and returns floats but computes with integers internally.

Since the activation ranges are fixed, the whole network can compute with
integers, which is faster than dynamic quantization but a little less
precise. It is best for CNNs and maximum inference speed, and mandatory on
edge devices without a floating-point unit.

```python
import platform

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

machine = platform.machine().lower()
engine = "qnnpack" if ("arm" in machine or "aarch64" in machine) else "x86"

torch.manual_seed(42)
X_train = torch.randn(1000, 10)
y_train = torch.randn(1000, 1)
calibration_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32)
X_test = torch.randn(3, 10)

from torch.ao.quantization import get_default_qconfig, QuantStub, DeQuantStub

model = nn.Sequential(QuantStub(),
                      nn.Linear(10, 100), nn.ReLU(), nn.Linear(100, 1),
                      DeQuantStub())
# [...] pretend the 32-bit model is trained here
model.eval()
with torch.no_grad():
    y_float = model(X_test)

torch.backends.quantized.engine = engine
model.qconfig = get_default_qconfig(engine)
torch.ao.quantization.prepare(model, inplace=True)  # insert observers
for X_batch, _ in calibration_loader:  # calibration
    model(X_batch)
torch.ao.quantization.convert(model, inplace=True)  # swap in quantized layers
print(model)

for name, module in model.named_modules():
    if hasattr(module, "weight"):
        print(name, module.weight().shape, module.weight().dtype)

y_quantized = model(X_test)  # float inputs & outputs, integers inside
print(f"Max abs difference: {(y_quantized - y_float).abs().max():.4f}")
```

Expected output: a Sequential made of Quantize (dtype=torch.quint8),
QuantizedLinear(in_features=10, out_features=100, ...), ReLU,
QuantizedLinear(in_features=100, out_features=1, ...) and DeQuantize; the two
weights, of shapes [100, 10] and [1, 100], both have dtype torch.qint8; Max
abs difference: 0.0134 (larger than with dynamic quantization, but still
small; the exact digits can depend on the CPU's quantization engine).
PyTorch 2.14 also prints warnings that torch.ao.quantization is deprecated;
the code still works.

## 7. Fake quantization with the straight-through estimator
Source: ours
Solution: ours

Quantization-aware training rests on two ideas: fake quantization in the
forward pass, and the straight-through estimator in the backward pass.
Implement both in raw PyTorch.

Write fake_quantize(w, n_bits), which quantizes w symmetrically to n_bits
and immediately dequantizes it (so the result is a float tensor that only
takes a few distinct values), in such a way that gradients flow through it
as if it were the identity function.

First, for the starter's w, print the gradient of the sum of the plainly
rounded values and the gradient of the sum of fake_quantize(w, 4), to see
the difference. Then train the starter's linear regression with its weights
fake-quantized to 3 bits in every forward pass (200 steps of SGD with
learning rate 0.1), and print the final loss computed with the quantized
weights, the quantized weights themselves, and the number of distinct
values they take.

### Starter
```python
import torch

w = torch.tensor([0.1, -0.4, 0.6, 0.25], requires_grad=True)

torch.manual_seed(42)
X = torch.randn(200, 8)
true_weights = torch.tensor([0.9, -0.6, 0.3, 0.0, 0.6, -0.3, 0.9, -0.9])
y = X @ true_weights
```

### Hints
1. In fake_quantize, compute the largest integer for symmetric
   quantization: 2 to the power (n_bits − 1), minus 1.
2. Compute the scale: the largest absolute value in w divided by that
   integer. Detach w for this computation so the scale is treated as a
   constant.
3. Quantize and dequantize in one go: divide w by the scale, round, clamp
   to minus and plus the largest integer, and multiply by the scale again.
4. Rounding has a zero gradient almost everywhere, so returning that value
   directly would block training. Instead return w plus the detached
   difference (quantized − w). Its value equals the quantized value, but
   autograd only sees the w term, so the gradient passes through unchanged.
5. For the first demo, call backward on the sum of the rounded value of
   w / 0.1 times 0.1, print w.grad, and then reset the gradient to None.
6. Call backward on the sum of fake_quantize(w, 4) and print w.grad again.
7. For training, seed PyTorch and create the weights to train: a tensor of
   8 small random values (for example 0.1 times torch.randn) with
   requires_grad turned on. Don't start from all zeros: the scale would be
   zero and the division would produce NaNs.
8. Create an SGD optimizer over that tensor with learning rate 0.1.
9. Loop 200 times: fake-quantize the weights to 3 bits, compute the
   predictions X times the quantized weights, compute the MSE against y,
   zero the gradients, backpropagate and step. The optimizer updates the
   underlying float weights.
10. After training, compute the quantized weights and the loss once more
    with autograd off, and print the loss, the weights, and how many
    distinct values they contain (torch.unique).

### Solution
With fake quantization the weights are quantized and immediately
dequantized in the forward pass, so the model experiences exactly the noise
that real quantization will add and learns to cope with it. The optimizer
still updates full-precision weights, so many small updates can accumulate
until a weight crosses over to the next quantization level.

Rounding has zero gradient almost everywhere, so backpropagation uses the
straight-through estimator: the backward pass treats fake quantization as
the identity function, letting gradients through unchanged. The expression
w + (w_q − w).detach() does exactly that: its value is w_q, but its
gradient with respect to w is 1. This works because the loss surface is
fairly smooth locally, so the gradient at the rounded value is close to the
gradient at the original one. With 3 bits there are only 7 levels (−3 to 3
times the scale), yet training finds weights that fit the data well, here
because the true weights happen to lie on such a grid. In PyTorch,
torch.ao.quantization.prepare_qat() inserts fake-quantization modules that
do this for you.

```python
import torch

w = torch.tensor([0.1, -0.4, 0.6, 0.25], requires_grad=True)

torch.manual_seed(42)
X = torch.randn(200, 8)
true_weights = torch.tensor([0.9, -0.6, 0.3, 0.0, 0.6, -0.3, 0.9, -0.9])
y = X @ true_weights

def fake_quantize(w, n_bits):
    q_max = 2 ** (n_bits - 1) - 1
    scale = w.detach().abs().max() / q_max
    w_q = (w / scale).round().clamp(-q_max, q_max) * scale
    return w + (w_q - w).detach()  # value of w_q, gradient of w

((w / 0.1).round() * 0.1).sum().backward()
print("Gradient through round():", w.grad.tolist())
w.grad = None
fake_quantize(w, n_bits=4).sum().backward()
print("Gradient through the STE:", w.grad.tolist())

torch.manual_seed(42)
weights = (0.1 * torch.randn(8)).requires_grad_()
optimizer = torch.optim.SGD([weights], lr=0.1)
for step in range(200):
    loss = ((X @ fake_quantize(weights, n_bits=3) - y) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    w_q = fake_quantize(weights, n_bits=3)
    loss = ((X @ w_q - y) ** 2).mean()
print(f"Final loss with quantized weights: {loss:.6f}")
print("Quantized weights:", [round(value, 3) for value in w_q.tolist()])
print("Distinct values:", len(torch.unique(w_q)))
```

Expected output: Gradient through round(): [0.0, 0.0, 0.0, 0.0];
Gradient through the STE: [1.0, 1.0, 1.0, 1.0]; Final loss with quantized
weights: 0.000000; Quantized weights: [0.9, -0.6, 0.3, 0.0, 0.6, -0.3, 0.9,
-0.9]; Distinct values: 7.

## 8. Load an LLM in 4 bits with bitsandbytes
Source: flashcard a16
Solution: ours

Needs: pip install bitsandbytes accelerate (not in the repo's .venv), and an
NVIDIA GPU. The first run downloads TinyLlama (about 2.2 GB) to the Hugging
Face cache.

Load the TinyLlama/TinyLlama-1.1B-Chat-v1.0 causal language model quantized
to 4 bits with the Transformers library and bitsandbytes, using NF4
quantization and bfloat16 as the compute dtype. Print the model's memory
footprint in GB, then generate 10 new tokens after the prompt "Wow!" and
print the decoded text.

### Starter
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
```

### Hints
1. Describe the quantization with a BitsAndBytesConfig: turn on 4-bit
   loading, set the 4-bit quantization type to "nf4", and set the 4-bit
   compute dtype to torch.bfloat16.
2. Load the model with AutoModelForCausalLM.from_pretrained, passing the
   model id, device_map="auto" (so it is placed on the GPU), and the config
   as the quantization_config argument. The weights are quantized as they
   are loaded; there is no separate step.
3. Print the model's size: its get_memory_footprint() method returns bytes,
   so divide by 1e9. The fp32 model would take about 4.4 GB.
4. Load the tokenizer for the same model id with
   AutoTokenizer.from_pretrained.
5. Tokenize the prompt with return_tensors="pt", take the input_ids and
   move them to the model's device.
6. Call the model's generate method with the input ids and
   max_new_tokens=10, exactly as with an unquantized model.
7. Decode the first output sequence with the tokenizer, skipping special
   tokens, and print it.

### Solution
Describe the quantization with a BitsAndBytesConfig and pass it to
from_pretrained(). The weights are quantized to 4 bits as they are loaded
onto the GPU, with no extra step, and you then use the model normally (e.g.,
call generate()). Whenever some weights are needed during inference, they
are dequantized on the fly to the compute dtype (bfloat16 here), the
computation runs in that precision, and the dequantized copy is dropped, so
memory use stays low. NF4 places its 16 values at the quantiles of a normal
distribution, which suits trained weights.

Setting bnb_4bit_use_double_quant=True also quantizes the quantization
constants, saving a bit more memory. bitsandbytes is designed for NVIDIA
GPUs (with limited CPU and AMD support), and it also offers 8-bit versions
of optimizers such as Adam.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

bnb_config = BitsAndBytesConfig(load_in_4bit=True,
                                bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(
    model_id, device_map="auto", quantization_config=bnb_config)
print(f"Memory footprint: {model.get_memory_footprint() / 1e9:.2f} GB")

tokenizer = AutoTokenizer.from_pretrained(model_id)
input_ids = tokenizer("Wow!", return_tensors="pt").input_ids.to(model.device)
output_ids = model.generate(input_ids, max_new_tokens=10)
print(tokenizer.decode(output_ids[0], skip_special_tokens=True))
```

Expected output: a memory footprint well under 1 GB (the 1.1 billion
weights take about 4.4 GB in fp32), then the prompt followed by 10 generated
tokens. This solution was not run when the problem was written, because the
packages are missing from the repo's .venv.
