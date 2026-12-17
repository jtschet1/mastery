# Appendix B — Mixed Precision and Quantization

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The book has no exercises for this appendix, so every
card for it is here. Cards 8, 11, 13, 14 and 16 asked for code, so they moved
to coding_problems.md (the remaining cards keep their numbers).

Revision: card 19 (the GGUF file format, names like Q4_K_M, and loading
pre-quantized models from the Hugging Face Hub) was removed because it was
about tooling and file logistics rather than a technique; the one technical
idea in it, per-block quantization, is now taught by card 104. Cards 4 and 15
were refocused on the concepts instead of the library calls, and the code in
card 3 was replaced by prose. New cards are numbered from 101: 101-105 are
foundation cards (Type: foundation) that teach what the other cards rely on,
and 106-108 are scenario cards (Type: scenario). The file is in study order,
so card numbers are not in order. Every card ends with a `### Choices` block
for multiple-choice mode, and some have figures (made by
figures/make_figures.py) and formula blocks; the choices and figures were
written by Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 1. Estimate the memory needed to train a 1-billion-parameter model in fp32 with Adam. Why does this motivate lower precision and quantization?

Each fp32 (32-bit float) parameter takes 4 bytes, so the weights alone need 4 GB; inference also needs room for the current batch's activations (the layers' outputs). Training adds a gradient per parameter (another 4 GB) and the Adam optimizer's two extra values per parameter (8 GB): about 16 GB before counting the activations saved for the backward pass, which often dominate. Big tensors also cost time moving data between CPU and GPU, plus storage, download time and energy.

Switching to 16-bit floats halves the size of the weights and activations. Quantizing the weights (storing them as small integers) to 8 bits divides their size by almost 4 (almost 8 with 4 bits), and integer arithmetic is also faster and more energy efficient: on smartphones, int8 operations are typically 2 to 4 times faster than fp32 and use 5 to 10 times less energy.

Pages: 1252-1253, 1264 (Mixed Precision and Quantization; Quantization)

### Choices
- About 8 GB before activations: 4 GB of weights plus 4 GB of gradients, since Adam reuses the gradients; 16-bit floats halve this and 8-bit integers halve it again.
+ About 16 GB before activations: 4 GB of weights, 4 GB of gradients and 8 GB for Adam's two values per parameter; 16-bit floats halve this and 8-bit weights are almost 4 times smaller.
- About 12 GB before activations: 4 GB of weights, 4 GB of gradients and 4 GB for Adam's one value per parameter; 16-bit floats divide this by 4 and 8-bit weights by 8.
- About 32 GB before activations: 8 GB of weights, 8 GB of gradients and 16 GB for Adam's two values per parameter; 16-bit floats halve this and 8-bit weights are almost 4 times smaller.

## 2. How is a float32 number laid out in bits, and how do you compute its value?

A float stores a number in a binary version of scientific notation: a sign, an exponent (a power of 2 that sets the magnitude) and a fraction (the significant digits). IEEE 754 float32 has 1 sign bit S, 8 exponent bits E (0 to 255) and 23 fraction bits F (0 to 2²³ − 1):

```math
normalized (E from 1 to 254):   v = (−1)ˢ × 2ᴱ⁻¹²⁷ × (1 + F × 2⁻²³)
subnormal (E = 0, F > 0):       v = (−1)ˢ × F × 2⁻¹⁴⁹
```

- Normalized numbers are the usual case. The exponent is stored with a bias of 127 so that it can be negative, and the last factor, a number from 1 up to almost 2, is called the significand.
- Subnormal numbers cover the tiniest magnitudes, down to about 1.4 × 10⁻⁴⁵.
- E = 0 and F = 0 gives ±0; E = 255 gives ±infinity if F = 0, and NaN (not a number) otherwise.

The largest float32 is about 3.4 × 10³⁸. Other float formats only change the split: float16 has 5 exponent bits (bias 15) and 10 fraction bits, bfloat16 has 8 and 7, and fp8 E4M3 has 4 and 3. Exponent bits buy range; fraction bits buy precision.

Figure: float_bit_layouts.svg | The same three fields in every format; only the number of exponent and fraction bits changes

Pages: 1253-1256 (Common Number Representations)

### Choices
- 1 sign bit, 8 exponent bits and 23 fraction bits; a normalized value is (−1)ˢ × 2ᴱ × F × 2⁻²³, so the exponent is used as is and can never be negative.
- 1 sign bit, 23 exponent bits and 8 fraction bits; a normalized value is (−1)ˢ × 2ᴱ⁻¹²⁷ × (1 + F × 2⁻⁸), with the exponent stored with a bias of 127.
+ 1 sign bit, 8 exponent bits and 23 fraction bits; a normalized value is (−1)ˢ × 2ᴱ⁻¹²⁷ × (1 + F × 2⁻²³), with the exponent stored with a bias of 127.
- 1 sign bit, 5 exponent bits and 10 fraction bits, padded to 32 bits; a normalized value is (−1)ˢ × 2ᴱ⁻¹⁵ × (1 + F × 2⁻¹⁰), with a bias of 15.

## 101. What do dynamic range, underflow and overflow mean for a floating-point format?
Type: foundation

A float format can only represent magnitudes between a smallest and a largest positive value. The dynamic range is the ratio between these two. It is set by the number of exponent bits.

- Underflow: a result smaller in magnitude than the smallest representable value is rounded to zero. In training, a gradient or weight update that underflows is simply ignored.
- Overflow: a result larger than the largest representable value is rounded to infinity. Once a weight is infinite, the loss becomes infinite or NaN (not a number), and training fails.

The ranges of the common formats:
- float32: about 1.4 × 10⁻⁴⁵ to 3.4 × 10³⁸
- float16: about 6.0 × 10⁻⁸ to 65,504
- bfloat16: about 9.2 × 10⁻⁴¹ to 3.4 × 10³⁸

Figure: float_ranges.svg | float16 covers a far narrower band of magnitudes than float32 or bfloat16, so it underflows and overflows much sooner

So in float16 a gradient of 10⁻⁹ becomes 0, and a value of 100,000 becomes infinity, while both are unremarkable numbers in float32.

Pages: 1253, 1258-1259 (Common Number Representations; Reduced Precision Models)

### Choices
+ Dynamic range is the ratio of the largest to the smallest positive representable value; underflow rounds a too-small result to zero, and overflow rounds a too-large result to infinity.
- Dynamic range is the number of significant digits a format keeps; underflow rounds a too-small result to the smallest positive value, and overflow rounds a too-large result to the largest finite value.
- Dynamic range is the ratio of the largest to the smallest positive representable value; underflow rounds a too-large negative result to minus infinity, and overflow rounds a too-large positive result to infinity.
- Dynamic range is the gap between two neighbouring representable values; underflow is the loss of a small update added to a large weight, and overflow is the wrap-around of an integer.

## 102. Why can adding a small number to a large float leave it unchanged, and how do the fraction bits control this?
Type: foundation

A float cannot represent every number, only a grid of values, and the grid gets coarser as the magnitude grows. Between 2ᵉ and 2ᵉ⁺¹ the fraction bits divide the interval into equal steps, so with f fraction bits the spacing between neighbouring values is:

```math
spacing = 2ᵉ⁻ᶠ   for values between 2ᵉ and 2ᵉ⁺¹
```

Any result is rounded to the nearest value on the grid, so adding less than half a spacing changes nothing.

Example: 123 lies between 2⁶ = 64 and 2⁷ = 128, so e = 6.
- bfloat16 has 7 fraction bits: spacing 2⁻¹ = 0.5. Then 123 + 0.045 rounds back to 123: the update is lost.
- float16 has 10 fraction bits: spacing 2⁻⁴ = 0.0625. Then 123 + 0.045 rounds to 123.0625: inexact, but a step in the right direction. An update of 0.03, less than half of 0.0625, would be lost.
- float32 has 23 fraction bits: spacing 2⁻¹⁷, about 0.000008, so the update survives almost exactly.

Figure: float_spacing.svg | Near 123, bfloat16 can only store multiples of 0.5, while float16 can store multiples of 0.0625

This is a precision problem (too few fraction bits), not underflow: 0.045 is perfectly representable on its own.

Pages: 1253-1254, 1259 (Common Number Representations; Reduced Precision Models)

### Choices
- Because the small number is below the smallest positive value of the format, so it underflows to zero before the addition; more exponent bits make that smallest value smaller.
- Because the sum exceeds the largest value the format can hold, so it is clamped to the large number; more exponent bits raise that largest value.
- Because floats are spaced evenly at a fixed distance set by the fraction bits, whatever their magnitude, so any update below half that fixed distance is always rounded away.
+ Because the spacing between representable floats grows with their magnitude, and a sum is rounded to the nearest one; more fraction bits make that spacing finer.

## 3. How are weights quantized to fewer than 8 bits usually stored in memory?

Memory is addressed in bytes (8 bits), so smaller values are packed several per byte:

- 4-bit values: two per byte. One value goes in the high 4 bits and the other in the low 4 bits; for example, 12 and 5 are stored as the byte 12 × 16 + 5 = 197, and recovered by a bit shift and a bit mask.
- 2-bit values: four per byte.
- Ternary weights (each is −1, 0 or +1): five per byte. Add 1 to each weight to get five digits that are 0, 1 or 2, and read them as a number in base 3. Since 3⁵ = 243 ≤ 256, any five such digits fit in one byte. For example, the byte 178 is 20121 in base 3 (2·81 + 0·27 + 1·9 + 2·3 + 1); subtracting 1 from each digit gives the weights 1, −1, 0, 1, 0. That is 8 / 5 = 1.6 bits per weight, 20 times less than fp32 (32-bit floats).
- 1-bit weights: eight per byte, each bit meaning −1 or +1 (sometimes 0 or 1). But keeping reasonable accuracy with such severe quantization is very hard.

Pages: 1256 (Common Number Representations)

### Choices
- Each weight still occupies a whole byte, with the unused high bits set to zero, so the saving comes only from faster integer arithmetic and not from memory.
+ Several are packed into each byte: two 4-bit values, four 2-bit values, or five ternary values read as a base-3 number, which is 1.6 bits per weight.
- Several are packed into each byte: two 4-bit values, four 2-bit values, or eight ternary values at one bit each, which is 1 bit per weight.
- Several are packed into each 32-bit float: the float's fraction bits hold up to five 4-bit weights, and its exponent bits hold their shared scale.

## 4. What does converting a trained 32-bit model to half precision do, and why is that safer than training in 16 bits from the start?

Half precision means 16-bit floats (float16). Converting a trained fp32 (32-bit float) model rounds every parameter to the nearest float16 value. In PyTorch this is model.half().

- Effect: the model's size is halved, usually with little impact on its quality. It also typically runs almost twice as fast, because many GPUs have 16-bit float optimizations and there is less data to move between CPU and GPU.
- Consequence: the model now expects 16-bit inputs and produces 16-bit outputs.

Why it is safe after training: the weights are already good, and rounding each one slightly only perturbs the model's outputs a little.

Why training in float16 from scratch is risky: training relies on huge numbers of tiny updates. In float16, gradient updates smaller than about 6 × 10⁻⁸ underflow to zero, small updates to much larger weights are rounded away, and values above 65,504 overflow to infinity. Any of these can make training stall or fail. You can still build a model directly in 16 bits (by setting the data type of every layer), but expect possible convergence issues.

Pages: 1257-1258 (Reduced Precision Models)

### Choices
- It maps every parameter to an 8-bit integer with a scale and a zero point, dividing the size by almost 4; that is safe after training because the weight range no longer changes.
- It rounds every parameter to a 16-bit float, halving the size at a large cost in quality; training in 16 bits from the start avoids that cost because the model adapts to the rounding.
+ It rounds every parameter to a 16-bit float, halving the size with little quality loss; training in 16 bits instead risks underflow, overflow and lost small updates.
- It keeps a 32-bit primary copy of every parameter plus a 16-bit copy for the forward pass; that is safer than pure 16-bit training because updates are applied in 32 bits.

## 5. Compare float16 and bfloat16 for training. What can go wrong with each?

Both use 16 bits, split differently between the exponent (which sets the range) and the fraction (which sets the precision):

- float16 (5 exponent bits, 10 fraction bits) is more precise but only covers about 6 × 10⁻⁸ to 65,504. Gradient updates smaller than about 6 × 10⁻⁸ underflow (are rounded to zero) and are ignored, while values above 65,504 overflow to infinity, which soon makes the loss infinite or NaN (not a number).
- bfloat16 (8 exponent bits, 7 fraction bits; the b is for Google Brain) has roughly float32's range, about 9.2 × 10⁻⁴¹ to 3.4 × 10³⁸, so underflow and overflow are rarely an issue. But its low precision can swallow small updates to large weights: 123 + 0.045 rounds back to 123 in bfloat16 (float16 gives 123.0625), so training can stall. It has also historically had less hardware support.

If you still hit convergence issues with both, switch to mixed-precision training, which keeps the weights and their updates in 32 bits.

Pages: 1258-1259 (Reduced Precision Models)

### Choices
- float16 has a wide range but few fraction bits, so it loses small updates to large weights; bfloat16 has more fraction bits but a narrow range, so it underflows and overflows.
+ float16 has more fraction bits but a narrow range, so it underflows and overflows; bfloat16 has float32's range but few fraction bits, so it loses small updates to large weights.
- float16 and bfloat16 have the same range and precision; bfloat16 simply stores its bits in the order that suits accelerators, so it trains faster where the hardware supports it.
- float16 has more fraction bits but a narrow range, so it underflows and overflows; bfloat16 uses 8 exponent bits and 23 fraction bits, so it has neither problem but takes more memory.

## 6. What is loss scaling, why does float16 training need it, and how does dynamic loss scaling choose the factor?

Many gradients are smaller than float16's smallest positive value (about 6 × 10⁻⁸), so they underflow: they are rounded to zero and ignored. Loss scaling multiplies the loss by a large factor (e.g., 256, or 2¹⁶). Because backpropagation is linear in the loss, every gradient is multiplied by the same factor, which lifts the small ones into the representable range.

Two cautions:
- The gradients must be scaled back down (divided by the factor) before the optimizer step, ideally in fp32 (32-bit floats) so they don't underflow again.
- Too large a factor causes overflows instead: infinite or NaN gradients.

Choosing the factor: you can measure gradient statistics during a short fp32 run and pick a fixed factor that is large enough to avoid underflows and small enough to avoid overflows. Or use dynamic loss scaling: if any gradient is infinite or NaN, skip that optimizer step and reduce the factor (e.g., halve it); otherwise, increase it periodically (e.g., double it every 2,000 steps). PyTorch's torch.amp.GradScaler implements this.

Pages: 1258-1259, 1262-1263 (Reduced Precision Models; Mixed-Precision Training)

### Choices
- It divides the loss by a large factor so that large gradients do not overflow in float16; the dynamic version doubles the factor on each overflow and halves it periodically.
- It multiplies the learning rate by a large factor so that tiny updates are not rounded away in float16; the dynamic version halves the factor whenever the loss increases.
- It multiplies the loss by a large factor so that small gradients do not underflow in float16; the dynamic version doubles the factor on each overflow and halves it periodically.
+ It multiplies the loss by a large factor so that small gradients do not underflow in float16; the dynamic version halves the factor on each overflow and raises it periodically.

## 7. Walk through one iteration of mixed-precision training. Why does it use less memory than fp32 training despite keeping two copies of the weights?

Mixed-precision training (MPT) does the heavy computations in 16 bits but keeps the weights and their updates in 32 bits (fp32):

1. Keep a primary copy of the parameters in fp32, and make a 16-bit copy of them.
2. Run the forward pass with the 16-bit weights, so the activations (the layers' outputs) are 16-bit too.
3. Scale up the loss by a large factor to prevent gradient underflow, and backpropagate in 16 bits.
4. Switch to fp32 to scale the gradients back down, where they can't underflow.
5. Apply the optimizer step to the fp32 primary weights, so small updates to large weights aren't rounded away (fp32 has 23 fraction bits).

Figure: mixed_precision_loop.svg | The forward and backward passes run in 16 bits; the gradients are unscaled and applied to the 32-bit weights

The parameters take 50% more memory than in fp32 training (4 + 2 bytes each), but most training memory goes to the activations kept for the backward pass, which are now 16-bit. So mixed precision needs only a bit more than half the memory, and it typically runs about twice as fast (depending on the model, batch size and hardware). After training, you can drop the fp32 copy and keep a pure 16-bit model.

Pages: 1260-1262 (Mixed-Precision Training)

### Choices
- Forward and backward passes run in 32 bits and only the optimizer step uses a 16-bit copy of the weights; memory drops because the optimizer state, the largest part, is halved.
+ Forward and backward passes use a 16-bit copy of the weights with a scaled-up loss, and the update is applied to the 32-bit weights; memory drops because the activations are 16-bit.
- Forward and backward passes use a 16-bit copy of the weights with a scaled-up loss, and the update is applied to the 16-bit copy; memory drops because the 32-bit weights stay on the CPU.
- Forward and backward passes use weights quantized to 8-bit integers, and the update is applied to the 32-bit weights; memory drops because integer activations are 4 times smaller.

## 103. What is quantization in deep learning, and what are dequantization and quantization noise?
Type: foundation

Quantization means mapping continuous values to a small set of discrete ones. In deep learning it usually means converting parameters, and often activations (the layers' outputs) too, from 32-bit floats to 8-bit integers, or even 4 bits or fewer. The goals are a smaller model (8-bit weights are almost 4 times smaller than fp32) and faster, more energy-efficient integer arithmetic. Some embedded devices cannot do floating-point operations at all, so their models must be fully quantized.

- Dequantization is the reverse mapping: turning each integer back into an approximate float.
- Quantization noise is the difference between the dequantized value and the original. Many different floats share one integer, so the original cannot be recovered exactly. For example, 0.1 might be stored as the byte 72 and come back as 0.0988: the noise is 0.0012.

With 8 bits the noise usually costs only a little accuracy. With 6 bits, 4 bits or fewer it hurts more, and it is cumulative: each layer adds its own noise to already noisy inputs, so deeper networks suffer more.

Pages: 1264, 1266 (Quantization; Linear Quantization)

### Choices
- Quantization converts 32-bit floats to 16-bit floats; dequantization converts them back, and quantization noise is the underflow and overflow caused by the narrower range.
+ Quantization maps floats to a few discrete values, usually small integers; dequantization maps them back approximately, and quantization noise is the error left after the round trip.
- Quantization removes the weights with the smallest magnitude; dequantization restores them from a stored copy, and quantization noise is the accuracy lost while they are missing.
- Quantization maps floats to a few discrete values, usually small integers; dequantization maps them back exactly, and quantization noise is the random jitter added on purpose during training.

## 9. Explain asymmetric linear quantization to n-bit unsigned integers: the scale, the zero point, and dequantization.

It maps the float range [a, b], where a is the smallest value in the tensor w and b the largest, linearly onto the integers 0 to 2ⁿ − 1 (0 to 255 for 8 bits):

```math
s = (b − a) / (2ⁿ − 1)
z = −round(a / s)
qᵢ = round(wᵢ / s) + z      (clamped between 0 and 2ⁿ − 1)
wᵢ ≈ s × (qᵢ − z)           (dequantization)
```

- wᵢ is the i-th float and qᵢ the integer that replaces it.
- s, the scale, is the float distance between two consecutive integers.
- z, the zero point, is the integer that represents the float 0.0.
- Dequantization approximately recovers each float. The error is the quantization noise; it grows as n shrinks and accumulates through deep networks.

Figure: quantization_number_line.svg | Weights in [−0.1, 0.6] mapped to bytes: −0.1 becomes 0, 0.0 becomes the zero point 36, and 0.6 becomes 255

For example, with 8 bits and weights in [−0.1, 0.6], s = 0.7 / 255 ≈ 0.002745 and z = 36, so 0.1 becomes round(36.43) + 36 = 72, which dequantizes to 0.002745 × 36 ≈ 0.0988. A useful property: 0.0 maps exactly to z and comes back as exactly 0.0, which matters for sparse weights (many zeros) and for the many zeros that the ReLU activation function outputs.

Pages: 1264-1266 (Linear Quantization)

### Choices
- It maps values to signed integers from −127 to +127 using a scale s = max|w| / 127 and no zero point, so that the float 0.0 always becomes the integer 0.
- It maps [min, max] linearly onto 0 to 2ⁿ − 1: the scale s is the number of integers per unit of float, the zero point z is the integer for the minimum, and w ≈ s × q + z.
- It places the 2ⁿ integer codes at the quantiles of a normal distribution, so the codes are denser near zero; the scale s stretches that distribution to cover [min, max].
+ It maps [min, max] linearly onto 0 to 2ⁿ − 1: the scale s is the float step between integers, the zero point z is the integer for 0.0, and w ≈ s × (q − z).

## 10. How does symmetric linear quantization differ from asymmetric quantization, and when would you use each?

Symmetric quantization maps values to signed integers centered on zero, with no zero point:

```math
qᵢ = round(wᵢ / s)   with   s = maxᵢ |wᵢ| / (2ⁿ⁻¹ − 1)
```

Here s is the scale (the float step between consecutive integers), set by the largest absolute value in the tensor. With n = 8 bits the integers run from −127 to +127 (leaving out −128 keeps the range symmetric), and 0.0 always maps to 0. Asymmetric quantization instead maps the actual range [min, max] onto 0 to 255, using a zero point z to say which integer means 0.0.

The trade-offs:
- Symmetric is simpler and often a bit faster, since there's no zero point to handle. But if the values aren't centered on zero, part of the integer range goes unused: all-positive values would only use 0 to 127, so precision suffers.
- Asymmetric fits the actual range, so it's more precise for skewed data.

Figure: symmetric_vs_asymmetric.svg | On all-positive values, symmetric quantization wastes the negative half of its integers, doubling the step size

In practice, symmetric quantization is generally preferred for weights, which tend to be fairly symmetric around zero, and asymmetric quantization for activations, especially after ReLU, which outputs only nonnegative values.

Pages: 1267-1269 (Linear Quantization)

### Choices
- Symmetric uses a zero point and unsigned integers and is the more precise of the two; it suits activations, while asymmetric, with no zero point, suits weights.
- Symmetric computes its scale per batch at inference time while asymmetric fixes it with calibration data; symmetric suits transformers, and asymmetric suits CNNs.
+ Symmetric uses signed integers centered on zero with no zero point; it is simpler and suits weights, while asymmetric fits skewed ranges such as ReLU activations.
- Symmetric uses signed integers centered on zero with no zero point; it wastes no integers on skewed data, so it suits ReLU activations, while asymmetric suits weights.

## 104. What do per-tensor, per-channel and per-block quantization mean, and what is the trade-off between them?
Type: foundation

Quantization parameters (the scale, and the zero point if there is one) are computed from the range of a group of values. The three terms say how large that group is:

- Per-tensor: one set of parameters for a whole weight tensor (a whole layer's weights). Cheapest to store: for an 8-bit convolutional layer with 18,432 weights, the overhead is just 8 bytes (two 32-bit floats).
- Per-channel: one set per channel (for example, per convolution kernel).
- Per-block: the tensor is split into small blocks (for example 32 or 64 weights each), and each block gets its own parameters.

The trade-off is space for precision. A single outlier forces a large scale on every value that shares its parameters, which wastes integer codes on empty range. Smaller groups confine the damage: each group's scale fits its own range, so the quantization noise is lower. The price is storing more quantization parameters. This matters most at low bit widths, which is why 4-bit schemes for large language models typically quantize per block.

Pages: 1267, 1275, 1281-1282 (Linear Quantization; Static quantization; Using Pre-Quantized Models)

### Choices
- They say how many bits each weight gets: per-tensor uses 8 bits everywhere, per-channel picks a bit width per channel, and per-block per block; fewer bits save space but lose precision.
- They say when the ranges are measured: per-tensor once after training, per-channel on calibration data, and per-block on every input batch; later measurement is more precise but slower.
+ They say which values share one scale and zero point: a whole tensor, one channel, or a small block of weights; smaller groups are more precise but store more parameters.
- They say which values share one scale and zero point: a whole tensor, one channel, or a small block of weights; smaller groups are less precise but store fewer parameters.

## 105. What is the difference between post-training quantization (PTQ) and quantization-aware training (QAT)?
Type: foundation

They differ in when the model meets quantization.

- Post-training quantization (PTQ) takes an already trained float model and quantizes it, with no further training. It is quick and needs at most a small calibration dataset. But the model never had a chance to adapt, so its accuracy degrades, especially at 4 bits or fewer. PTQ comes in two forms, dynamic and static, which differ in how activations are handled.
- Quantization-aware training (QAT) trains or fine-tunes the model with fake quantization: values are quantized and immediately dequantized during training, so the model experiences the quantization noise and learns weights that cope with it. After training it is quantized for real and stays fairly accurate, even with aggressive quantization.

Rule of thumb: start with PTQ because it is cheap. If the accuracy drop is unacceptable, or you need very few bits, pay for QAT, which needs training data and compute.

Pages: 1269-1270, 1275 (Linear Quantization; Static quantization; Quantization-Aware Training (QAT))

### Choices
- PTQ computes activation ranges on the fly for every batch, while QAT fixes them once using a calibration dataset; PTQ is more accurate and QAT is faster.
- PTQ quantizes only the weights and keeps activations in floats, while QAT quantizes both weights and activations; PTQ suits GPUs and QAT suits edge devices.
- PTQ trains the model with simulated quantization noise, while QAT quantizes a finished model without retraining; PTQ is costlier but usually keeps more accuracy.
+ PTQ quantizes a finished model without retraining, while QAT trains with simulated quantization noise so the model adapts; QAT is costlier but usually keeps more accuracy.

## 12. What's the difference between dynamic and static quantization, and when is each a good fit?

Both are forms of post-training quantization (quantizing an already trained model). Weights are fixed after training, so their range is known and they can always be quantized ahead of time. The difference is how activations (the layers' inputs and outputs) are handled, since their range depends on the inputs:

- Dynamic quantization computes each activation's range, and hence its scale and zero point, on the fly for every batch. Each quantized layer takes floats, quantizes them, computes with integers, and dequantizes its result. It needs no calibration data and adapts to each input, so it loses less accuracy, but the extra work makes it slower. It's best for MLPs, RNNs and transformers.
- Static quantization runs a representative calibration dataset through the model once, while observers record typical activation ranges, then reuses those fixed parameters for all inputs, so the whole network can compute with integers. It's faster but less precise, which makes it best for CNNs and maximum inference speed, and it's mandatory on edge devices without a floating-point unit.

Both degrade accuracy somewhat, especially at 4 bits or fewer.

Pages: 1265-1266, 1270-1272, 1275 (Linear Quantization; Dynamic quantization; Static quantization)

### Choices
- Dynamic fixes activation ranges once from a calibration dataset, so it is faster; static recomputes them for every batch, so it is more accurate but slower.
+ Dynamic recomputes activation ranges for every batch, so it is more accurate but slower; static fixes them once from a calibration dataset, so it is faster and fully integer.
- Dynamic quantizes the weights again at every training step so that the model adapts to the noise; static quantizes them once after training, so it is cheaper but less accurate.
- Dynamic recomputes weight ranges for every batch, so it is more accurate but slower; static fixes the weight ranges once, and both keep activations in floats.

## 15. How does quantization-aware training work, and how do gradients get through the rounding?

Quantization-aware training (QAT) trains the model, or fine-tunes a pretrained one for a few epochs at a low learning rate, with fake quantization: in the forward pass, weights and some activations are quantized and immediately dequantized. The values stay floats but land on the quantization grid (for example, 0.42 might become the 4-bit integer 7 and come back as 0.39). The model therefore experiences exactly the noise that real quantization will add, and learns to cope with it. This loses less accuracy than post-training quantization and makes aggressive quantization (4 bits or less) practical.

The obstacle: quantization rounds to the nearest integer, and rounding is a staircase. Its gradient is zero almost everywhere (and undefined at the jumps), so backpropagation would deliver zero gradient to every weight.

The fix is the straight-through estimator (STE): during the backward pass, pretend the fake quantization was the identity function, so gradients pass through it unchanged. This works because the loss surface is fairly smooth locally, so the gradient at the rounded value is close to the gradient at the original one.

Figure: straight_through_estimator.svg | Forward: values snap to the grid. Backward: the staircase's zero slope is replaced by the identity's slope of 1

After training, the model is converted to a truly quantized one. In PyTorch, prepare_qat() inserts the fake quantization operations and convert() does the final conversion.

Pages: 1275-1277 (Quantization-Aware Training (QAT))

### Choices
- It quantizes the model for real before training and updates the integer weights directly; gradients are rounded to the nearest integer so that the weights stay on the quantization grid.
- It quantizes and dequantizes values in the forward pass so the model adapts to the noise; the backward pass multiplies gradients by the scale s, which is the true slope of rounding.
+ It quantizes and dequantizes values in the forward pass so the model adapts to the noise; the backward pass treats that rounding as the identity, the straight-through estimator.
- It adds random Gaussian noise to the weights in the forward pass so the model becomes robust; the backward pass needs no change because adding noise has a gradient of 1.

## 17. What is NF4 quantization, and which techniques does QLoRA combine to fine-tune huge models on a single GPU?

NF4 (4-bit NormalFloat) is a nonlinear 4-bit scheme. A 4-bit code has 16 possible values; in linear quantization they are evenly spaced, but in NF4 each code stands for a float between −1 and +1 placed at the quantiles of a zero-centered normal distribution, so the values are closer together near zero. Trained weights roughly follow such a bell-shaped distribution, so NF4 spends its precision where most weights are, which reduces the quantization error.

Figure: nf4_levels.svg | The 16 NF4 values crowd around zero, where most weights lie; a linear 4-bit code spreads them evenly

QLoRA combines:
- a frozen pretrained model quantized to NF4;
- LoRA adapters: small low-rank matrices added beside the frozen weights, which are the only weights trained during fine-tuning;
- activation checkpointing: keep only some activations during the forward pass and recompute the others during the backward pass, saving memory;
- paged optimizers, which use NVIDIA unified memory to move pages of data automatically between GPU and CPU RAM, absorbing memory spikes on long sequences;
- double quantization, which quantizes the quantization parameters themselves.

With it, the authors fine-tuned a 65-billion-parameter model on a single 48 GB GPU with only a small accuracy drop.

Pages: 1279 (Quantizing LLMs Using the bitsandbytes Library)

### Choices
- NF4 spaces its 16 values evenly between −1 and +1; QLoRA quantizes the whole model this way and then fine-tunes all of its 4-bit weights with a paged optimizer.
- NF4 stores each weight as a 4-bit float with a 2-bit exponent; QLoRA trains the model from scratch in NF4 using mixed precision, loss scaling and activation checkpointing.
- NF4 finds, layer by layer, the 4-bit weights that best reproduce each layer's outputs; QLoRA then trains small LoRA adapters on top of that frozen quantized model.
+ NF4 places its 16 values at the quantiles of a normal distribution, denser near zero; QLoRA freezes a model quantized this way and trains only small LoRA adapters.

## 18. How do GPTQ and AWQ quantize LLM weights to 4 bits while limiting the accuracy loss?

Both are post-training, weight-only methods for large language models (LLMs): the weights are stored in 4 bits and dequantized when needed, while activations stay in floating point, which suits inference but not training.

- GPTQ treats quantization as an optimization problem, one layer at a time: it finds the 4-bit weights that minimize the mean squared error (MSE) between the layer's outputs with the original weights and with the quantized ones. It then feeds the approximate outputs to the next layer and repeats, all the way to the output layer.
- AWQ (activation-aware weight quantization) protects the salient weights: those that multiply the largest activations on a calibration dataset (roughly the top 0.1% to 1%), since errors on them matter most. Keeping them in float16 would work but mixing 4-bit and 16-bit weights isn't hardware-friendly. So AWQ scales the salient weights up before quantizing, which makes their rounding error relatively smaller, and scales the matching activations down to compensate (usually folded into the previous operation). It searches for the scale factor that gives the lowest quantization error.

You can apply both with the Hugging Face Optimum library.

Pages: 1280-1281 (Using Pre-Quantized Models)

### Choices
+ GPTQ optimizes each layer's 4-bit weights to reproduce that layer's original outputs; AWQ scales up the weights that meet the largest activations so they lose less precision.
- GPTQ scales up the weights that meet the largest activations so they lose less precision; AWQ optimizes each layer's 4-bit weights to reproduce that layer's original outputs.
- GPTQ fine-tunes the whole model with fake quantization and the straight-through estimator; AWQ keeps the largest 1% of the weights in float16 beside the 4-bit ones.
- GPTQ places the 16 values of its 4-bit code at the quantiles of a normal distribution; AWQ quantizes the activations, using a calibration dataset to fix their ranges.

## 20. Besides lower precision and quantization, what other techniques can shrink a model?

- Architecture changes before training: fewer layers or fewer neurons per layer, or weights shared across layers (as in the ALBERT model).
- Pruning: remove the weights with the smallest magnitude or the smallest effect on the loss, or entire channels, layers or attention heads.
- Distillation: train a small student model to reproduce a large teacher model's outputs.
- Layer fusion: after training, fold a batch-norm layer into the linear or convolutional layer just before it. At inference a batch-norm layer just applies a fixed linear operation, and two linear operations in a row equal a single one. Fuse before quantizing: fewer layers means less quantization noise.
- Low-rank factorization: replace a big weight matrix with the product of two thin ones. For example, a linear layer from 10,000 inputs to 20,000 outputs (about 200 million parameters) becomes a layer from 10,000 to 100 followed by one from 100 to 20,000 (about 3 million), with far less computation. The middle size trades accuracy for size, and a trained layer can be factorized with SVD (singular value decomposition).

Pages: 1282-1284 (Using Pre-Quantized Models)

### Choices
- Pruning (training a small student to imitate a large teacher), distillation (removing the least important weights), layer fusion, and low-rank factorization of big weight matrices.
- Pruning the least important weights, distilling into a smaller student, fusing batch-norm into the preceding layer before training starts, and replacing two thin matrices by one large one.
+ A smaller or weight-sharing architecture, pruning the least important weights, distilling into a small student, fusing batch-norm into the preceding layer, and low-rank factorization.
- A smaller or weight-sharing architecture, loss scaling, gradient checkpointing, paged optimizers, and dynamic computation of the activation ranges for every input batch.

## 106. You train a model directly in float16. The loss first turns into NaN after a few hundred steps; with a lower learning rate it no longer explodes but stalls far above the fp32 run's loss. What is happening, and what do you do?
Type: scenario

Both symptoms come from float16's limits, but from different ones.

1. The NaN is overflow. float16's largest value is 65,504; some activation, gradient or weight exceeded it and became infinity, and from there the loss becomes infinite or NaN (not a number).
2. The stall has two possible causes. Underflow: gradients smaller than about 6 × 10⁻⁸ are rounded to zero. Lost updates: float16 has only 10 fraction bits, so near a weight of 1.0 the representable values are about 0.001 apart, and any update smaller than half of that is rounded away. A lower learning rate makes the updates smaller, so more of them vanish.
3. Partial fixes: loss scaling lifts small gradients above the underflow threshold, but it does nothing for updates that are too small relative to the weights. bfloat16 has float32's range, so it cures overflow and underflow, but with only 7 fraction bits it loses small updates even sooner.
4. The real fix is mixed-precision training: run the forward and backward passes in 16 bits with a scaled loss, but keep the primary weights in fp32 (32-bit floats, 23 fraction bits) and apply the unscaled gradients there. In PyTorch that is an autocast context plus a GradScaler.

Pages: 1258-1262 (Reduced Precision Models; Mixed-Precision Training)

### Choices
- The NaN is underflow and the stall is overflow; switch to bfloat16, whose extra fraction bits give it both a wider range and finer precision than float16.
- The NaN is overflow past 65,504 and the stall comes from gradients clipped at that maximum; multiply the loss by a large factor so that gradients grow and training resumes.
+ The NaN is overflow past 65,504 and the stall comes from underflowing gradients and updates too small for the weights; use mixed-precision training with fp32 primary weights.
- The NaN is overflow past 65,504 and the stall comes from the model being too small to fit the data; quantize the weights to 8-bit integers to regularize and speed up training.

## 107. A CNN reaches 91% accuracy in fp32. After 8-bit static post-training quantization, calibrated on 32 images of a single class, it drops to 78%. What do you check and try, in order?
Type: scenario

Static quantization fixes each activation's scale and zero point once, from the ranges seen during calibration, and reuses them forever. So the first suspect is the calibration.

1. Calibration data. It must be a representative sample of what the model will see in production. With 32 images of one class, the recorded ranges are too narrow or skewed; real activations outside them are clamped. Recalibrate on a few hundred varied images.
2. Outliers. If a few extreme activations stretch the range, most values share too few integers. Use observers that are less sensitive to outliers: a moving average of the min and max, or a histogram observer that searches for the range with the lowest quantization error.
3. Granularity. Quantize the weights per channel instead of per tensor, so each kernel gets its own scale.
4. Fuse layers first. Fold each batch-norm layer into the preceding convolution before quantizing: fewer layers means less accumulated quantization noise.
5. If the drop is still too large, fine-tune for a few epochs with quantization-aware training at a low learning rate, so the model adapts to the noise. Dynamic quantization also loses less accuracy, but it is slower and not fully integer.

Pages: 1272-1275, 1277, 1283 (Static quantization; Quantization-Aware Training (QAT); Using Pre-Quantized Models)

### Choices
- Recompute the weight ranges, since they change with each input batch; then switch from 8 bits to 4 bits to reduce the noise, and finally apply loss scaling to the quantized model.
- Recalibrate with the training labels so that the observers can minimize the loss; then switch to symmetric quantization for the ReLU outputs, and finally retrain from scratch in float16.
- Recalibrate on a single, cleaner image so the ranges are tight; then quantize per tensor instead of per channel, and insert extra batch-norm layers to absorb the quantization noise.
+ Recalibrate on a representative sample of production data; then try outlier-robust observers, per-channel quantization and fusing batch-norm layers, and finally fine-tune with quantization-aware training.

## 108. A layer's activations come out of a ReLU and range from 0 to 6. A colleague quantizes them to 8 bits with symmetric quantization, "because it is simpler". How much precision does this waste, and what would you use?
Type: scenario

Work out the step size (the scale s) in both modes.

1. Symmetric: the integers run from −127 to +127 and s = max|w| / 127 = 6 / 127 ≈ 0.047. But ReLU outputs are never negative, so the integers −127 to −1 are never used. Only 128 of the codes do any work: effectively 7 bits.
2. Asymmetric: the range [0, 6] maps onto 0 to 255, so s = (6 − 0) / 255 ≈ 0.024, and the zero point is z = 0. All 256 codes are used.
3. Compare: the symmetric step is twice as large, so the worst-case rounding error doubles (about 0.024 instead of 0.012). One bit of precision is thrown away, on every activation of that layer, and quantization noise accumulates from layer to layer.

So use asymmetric quantization for these activations. It still represents 0.0 exactly (as the zero point), which matters because ReLU outputs many exact zeros. The colleague's argument holds for weights, which are usually fairly symmetric around zero: there, symmetric quantization wastes little and saves handling a zero point.

Pages: 1267-1269 (Linear Quantization)

### Choices
- Nothing is wasted: symmetric and asymmetric quantization both spread 256 codes over the range 0 to 6, so they have the same step, and symmetric is preferable because it is faster.
+ Half the codes are wasted: the negative integers are never used, so the step is 6 / 127 instead of 6 / 255; asymmetric quantization uses all 256 codes.
- Half the codes are wasted: the positive integers are never used, so the step is 6 / 127 instead of 6 / 255; per-channel symmetric quantization uses all 256 codes.
- The zero is wasted: symmetric quantization cannot represent 0.0 exactly, so ReLU's zeros come back as small nonzero values; asymmetric quantization fixes this with its zero point.
