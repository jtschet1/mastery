# Chapter 12 — Deep Computer Vision Using Convolutional Neural Networks

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problems 1, 2, 3, 5 and 6 are ours: from-scratch
implementations of the chapter's building blocks, with our solutions.
Problems 4 and 7 were flashcards (additional exercises 6 and 8) that asked
for code; their solutions are ours, following the chapter's code. Problems 8
and 9 are the book's exercises 8 and 9, with the author's solutions from the
end of handson-mlp-main/12_deep_computer_vision_with_cnns.ipynb, condensed
into standalone scripts (the torchmetrics accuracy is replaced by a few lines
of plain PyTorch, and exercise 8 loads MNIST through Scikit-Learn so it runs
without TorchVision). Book exercise 10 (go through PyTorch's object detection
fine-tuning tutorial) is left out: it is a tutorial to follow, not a problem
with a solution. Problems 7 and 9 need TorchVision, which is not in the
repo's .venv (pip install torchvision).

## 1. A 2D convolutional layer from scratch
Source: ours
Solution: ours

Implement conv2d(X, W, b, stride, padding), the computation that nn.Conv2d
performs, using only tensor indexing, multiplication and sums (no F.conv2d,
no nn.Conv2d, no unfold). X has shape [batch, in_channels, height, width], W
has shape [out_channels, in_channels, kernel_height, kernel_width], and b has
shape [out_channels]. The same padding is added on all four sides.

Use the data in the starter: a batch of 2 random RGB images of 70 × 120
pixels and 32 random 7 × 7 filters. Run your function with stride 2 and
padding 3, print the output shape, then print the largest absolute difference
between your output and F.conv2d's (used only for this check).

### Starter
```python
import torch
import torch.nn.functional as F

torch.manual_seed(42)
X = torch.randn(2, 3, 70, 120)
W = torch.randn(32, 3, 7, 7)
b = torch.randn(32)

def conv2d(X, W, b, stride=1, padding=0):
    ...
```

### Hints
1. Start by zero-padding the height and width of X. F.pad takes the padding
   amounts for the last dimension first: (left, right, top, bottom).
2. Read the padded input's height and width, and the kernel height and width
   from W's shape.
3. Compute the output size along each dimension: (padded size − kernel size)
   floor-divided by the stride, plus 1.
4. Create a tensor of zeros of shape [batch, out_channels, output height,
   output width] to hold the result.
5. Loop over every output row i and output column j.
6. For each (i, j), slice the receptive field out of the padded input: rows
   i × stride to i × stride + kernel height, columns j × stride to
   j × stride + kernel width, all images and all channels. Its shape is
   [batch, in_channels, kernel height, kernel width].
7. Every filter must be multiplied with that patch. Insert a new dimension
   after the batch dimension of the patch so it broadcasts against W:
   [batch, 1, in_channels, kh, kw] times [out_channels, in_channels, kh, kw].
8. Sum the product over the last three dimensions (channels, kernel height,
   kernel width), which leaves [batch, out_channels], add the bias, and store
   the result at position (i, j) of the output.
9. Return the output, call the function with stride 2 and padding 3, and
   print its shape.
10. Compute the reference with F.conv2d using the same stride and padding,
    and print the maximum of the absolute difference.

### Solution
A convolutional layer slides each filter across the input and, at each
position, computes the sum of the elementwise product between the filter and
the patch of the input under it (its receptive field), across all input
channels, plus a bias. Strictly speaking this is a cross-correlation: the
kernel is not flipped. The filters are shared across positions, which is why
no image size appears in the weights' shape.

The output size is ⌊(n + 2p − k) / s⌋ + 1 for input size n, padding p, kernel
size k and stride s: here ⌊(70 + 6 − 7) / 2⌋ + 1 = 35 and
⌊(120 + 6 − 7) / 2⌋ + 1 = 60. The two Python loops make this far slower than
the real layer, but the arithmetic is identical; the tiny difference comes
from summing floats in a different order.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(42)
X = torch.randn(2, 3, 70, 120)
W = torch.randn(32, 3, 7, 7)
b = torch.randn(32)

def conv2d(X, W, b, stride=1, padding=0):
    X = F.pad(X, (padding, padding, padding, padding))
    height, width = X.shape[2:]
    kh, kw = W.shape[2:]
    out_height = (height - kh) // stride + 1
    out_width = (width - kw) // stride + 1
    out = torch.zeros(X.shape[0], W.shape[0], out_height, out_width)
    for i in range(out_height):
        for j in range(out_width):
            top, left = i * stride, j * stride
            patch = X[:, :, top : top + kh, left : left + kw]
            # [batch, 1, c_in, kh, kw] * [c_out, c_in, kh, kw]
            products = patch.unsqueeze(1) * W
            out[:, :, i, j] = products.sum(dim=(2, 3, 4)) + b
    return out

Y = conv2d(X, W, b, stride=2, padding=3)
print("Output shape:", Y.shape)
Y_ref = F.conv2d(X, W, b, stride=2, padding=3)
print("Max abs difference:", (Y - Y_ref).abs().max().item())
```

Expected output: Output shape: torch.Size([2, 32, 35, 60]), and a maximum
absolute difference around 1e-5 (float rounding only).

## 2. Max pooling and global average pooling from scratch
Source: ours
Solution: ours

Implement max_pool2d(X, kernel_size), which does what nn.MaxPool2d(kernel_size)
does (stride equal to the kernel size, no padding), and
global_avg_pool(X), which does what nn.AdaptiveAvgPool2d(output_size=1)
does. Don't use any pooling function or layer in your implementations.

Use the starter's random batch of shape [2, 8, 9, 13]. Print the shape of each
result, and check each against the real PyTorch layer with torch.equal or
torch.allclose.

### Starter
```python
import torch
import torch.nn as nn

torch.manual_seed(42)
X = torch.randn(2, 8, 9, 13)
```

### Hints
1. Pooling works on each channel independently, so the batch and channel
   dimensions are untouched; only the height and width are cut into windows.
2. In max_pool2d, call the tensor's unfold method on dimension 2 (the
   height) with size and step both equal to the kernel size. This cuts the
   height into non-overlapping windows and appends a new last dimension
   holding each window's rows. Rows that don't fill a whole window are
   dropped, which is exactly the rounding down that max pooling does.
3. Call unfold again on dimension 3 (the width) the same way. The result has
   shape [batch, channels, output height, output width, k, k].
4. Take the maximum over the last two dimensions (amax accepts a tuple of
   dimensions) and return it.
5. In global_avg_pool, return the mean over the height and width dimensions,
   keeping them as dimensions of size 1.
6. Run max_pool2d with a kernel size of 2 and print the shape: 9 × 13 should
   become 4 × 6.
7. Compare with nn.MaxPool2d(2) applied to X using torch.equal.
8. Run global_avg_pool, print the shape, and compare with
   nn.AdaptiveAvgPool2d(1) using torch.allclose.

### Solution
Pooling layers have no parameters: they just aggregate small windows of each
feature map, so the number of channels is unchanged. With the default stride
(equal to the kernel size) and no padding, a 2 × 2 max pool halves the height
and width, rounding down, so the last row and column of an odd-sized map are
ignored. Tensor.unfold(dimension, size, step) builds the sliding windows
without any Python loop.

Global average pooling is just the mean of each whole feature map, which is
what nn.AdaptiveAvgPool2d(1) computes. It lets the classification head work
with any input image size and removes the need for large dense layers.

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
X = torch.randn(2, 8, 9, 13)

def max_pool2d(X, kernel_size):
    windows = X.unfold(2, kernel_size, kernel_size)        # cut the height
    windows = windows.unfold(3, kernel_size, kernel_size)  # cut the width
    return windows.amax(dim=(-2, -1))  # [batch, channels, h_out, w_out]

def global_avg_pool(X):
    return X.mean(dim=(2, 3), keepdim=True)

pooled = max_pool2d(X, kernel_size=2)
print("Max pool:", pooled.shape)
print("Same as nn.MaxPool2d:", torch.equal(pooled, nn.MaxPool2d(2)(X)))

averaged = global_avg_pool(X)
print("Global average pool:", averaged.shape)
print("Same as nn.AdaptiveAvgPool2d:",
      torch.allclose(averaged, nn.AdaptiveAvgPool2d(1)(X), atol=1e-6))
```

Expected output: Max pool: torch.Size([2, 8, 4, 6]), then True; Global
average pool: torch.Size([2, 8, 1, 1]), then True.

## 3. Depthwise separable convolution and its parameter count
Source: ours
Solution: ours

Build two layers that map 256 input channels to 256 output channels with
3 × 3 kernels and "same" padding, both without bias terms: a regular
nn.Conv2d, and a depthwise separable convolution (PyTorch has no ready-made
layer for it, so assemble it from two nn.Conv2d layers). Print the number of
parameters of each, check them against the formulas k²·C_in·C_out and
k²·C_in + C_in·C_out, and print the shape each layer outputs for a random
input of shape [1, 256, 32, 32].

### Hints
1. Create the regular layer: an nn.Conv2d with 256 input channels, 256 output
   channels, kernel size 3, padding 1 and no bias.
2. The depthwise part is an nn.Conv2d with as many output channels as input
   channels and the groups argument set to the number of input channels: each
   channel then gets its own single spatial filter. Use kernel size 3,
   padding 1 and no bias.
3. The pointwise part is an nn.Conv2d with kernel size 1 (and no bias) that
   mixes the 256 channels into the 256 output channels.
4. Wrap the depthwise and pointwise layers, in that order, in an
   nn.Sequential.
5. Write a small helper that sums numel() over a module's parameters, and
   print the count for both layers.
6. Compute the two formulas with k = 3 and C_in = C_out = 256 and print
   them next to the counts.
7. Create a random input of shape [1, 256, 32, 32] with a fixed seed, pass
   it through both layers, and print the two output shapes.

### Solution
A regular convolutional filter looks for spatial patterns and cross-channel
patterns at the same time, so every one of the C_out filters has k² weights
for each of the C_in input channels. A depthwise separable convolution
assumes the two kinds of patterns can be modeled separately: a depthwise
convolution applies one k × k spatial filter per input channel (that is what
groups=in_channels does: the channels are split into independent groups of
one), then a pointwise 1 × 1 convolution mixes the channels. That costs
k²·C_in + C_in·C_out weights instead of k²·C_in·C_out, almost 9 times fewer
here, with less memory and computation, and it often performs better
(Xception, MobileNet). Avoid it right after layers with few channels, such
as the RGB input.

```python
import torch
import torch.nn as nn

c_in, c_out, k = 256, 256, 3

regular = nn.Conv2d(c_in, c_out, kernel_size=k, padding=1, bias=False)
separable = nn.Sequential(
    nn.Conv2d(c_in, c_in, kernel_size=k, padding=1, groups=c_in,
              bias=False),                              # depthwise
    nn.Conv2d(c_in, c_out, kernel_size=1, bias=False),  # pointwise
)

def count_parameters(module):
    return sum(param.numel() for param in module.parameters())

print("Regular:  ", count_parameters(regular), "=", k**2 * c_in * c_out)
print("Separable:", count_parameters(separable), "=",
      k**2 * c_in + c_in * c_out)

torch.manual_seed(42)
X = torch.randn(1, c_in, 32, 32)
print("Output shapes:", regular(X).shape, separable(X).shape)
```

Expected output: Regular: 589824 = 589824; Separable: 67840 = 67840; both
output shapes are torch.Size([1, 256, 32, 32]).

## 4. A ResNet-34 from residual units
Source: flashcard a6
Solution: ours

Write a ResidualUnit module (the two-convolution residual unit used by
ResNet-34), then stack these units into a full ResNet34 module with 10 output
classes. Pass a random batch of shape [2, 3, 224, 224] (seed 42) through the
network and print the output shape. Also print the total number of
parameters, and the shape after the first residual unit that downsamples
(apply the network's layers one by one to find it, or test a single unit on
a random tensor of shape [2, 64, 56, 56]).

### Starter
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
```

### Hints
1. ResidualUnit's constructor takes the input channels, output channels and
   a stride (default 1).
2. Its main path is an nn.Sequential: a 3 × 3 convolution (padding 1, the
   given stride, no bias), batch norm, ReLU, then a second 3 × 3 convolution
   (padding 1, stride 1, no bias) and batch norm. No ReLU at the end of the
   main path: it comes after the addition.
3. The convolutions need no bias because a batch norm layer follows each of
   them and has its own shift parameter.
4. The skip path is nn.Identity when the stride is 1. When the stride is
   greater than 1 the main path's output is smaller and has more channels
   than the input, so the skip path must reshape the input too: a 1 × 1
   convolution with the same stride and no bias, followed by batch norm.
5. forward adds the main path's output and the skip path's output, then
   applies ReLU.
6. ResNet34 starts with a stem: a 7 × 7 convolution with 64 filters, stride
   2, padding 3 and no bias, then batch norm, ReLU, and a 3 × 3 max pool
   with stride 2 and padding 1. Together they divide the height and width
   by 4.
7. Then come the residual units: 3 with 64 feature maps, 4 with 128, 6 with
   256, and 3 with 512. Loop over that list of 16 sizes, keeping track of
   the previous number of feature maps.
8. Inside the loop, the stride is 1 when the number of feature maps is
   unchanged and 2 when it changes, so the first unit of each new size
   halves the height and width while doubling the channels.
9. Finish with global average pooling (nn.AdaptiveAvgPool2d with output size
   1), nn.Flatten, and a linear output layer from 512 features to 10 classes.
10. Put all the layers in one nn.Sequential and have forward call it.
11. Seed PyTorch, create the model, run the random batch through it and
    print the output shape and the parameter count.
12. For the downsampling check, create ResidualUnit(64, 128, stride=2) and
    print the shape it outputs for a [2, 64, 56, 56] input.

### Solution
A residual unit adds its input to the output of a small stack of layers, so
those layers only have to learn the residual f(x) = h(x) − x. The main path
is conv, BN, ReLU, conv, BN. The skip path is the identity, unless the unit
downsamples, in which case a strided 1 × 1 convolution plus BN reshapes the
input so the two paths can be added. forward() adds the two paths and then
applies ReLU. The convolutions have no bias because BN follows them.

ResNet-34 starts with a 7 × 7 stride-2 convolution (with BN and ReLU) and a
3 × 3 stride-2 max pool, then stacks 3 units with 64 feature maps, 4 with
128, 6 with 256, and 3 with 512, using stride 2 in the first unit of each new
size. It ends with global average pooling, flattening, and a dense output
layer. That is 1 + 2 × 16 + 1 = 34 layers with weights (not counting the
1 × 1 convolutions on the skip paths).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualUnit(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.main_layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3,
                      stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        if stride > 1:
            self.skip_connection = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip_connection = nn.Identity()

    def forward(self, inputs):
        return F.relu(self.main_layers(inputs) + self.skip_connection(inputs))

class ResNet34(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        layers = [
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        ]
        prev_filters = 64
        for filters in [64] * 3 + [128] * 4 + [256] * 6 + [512] * 3:
            stride = 1 if filters == prev_filters else 2
            layers.append(ResidualUnit(prev_filters, filters, stride=stride))
            prev_filters = filters
        layers += [
            nn.AdaptiveAvgPool2d(output_size=1),
            nn.Flatten(),
            nn.Linear(512, n_classes),
        ]
        self.resnet = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.resnet(inputs)

torch.manual_seed(42)
model = ResNet34()
images = torch.randn(2, 3, 224, 224)
print("Output shape:", model(images).shape)
print("Parameters:", sum(p.numel() for p in model.parameters()))

unit = ResidualUnit(64, 128, stride=2)
print("Downsampling unit:", unit(torch.randn(2, 64, 56, 56)).shape)
```

Expected output: Output shape: torch.Size([2, 10]); Parameters: 21289802;
Downsampling unit: torch.Size([2, 128, 28, 28]).

## 5. Turn a dense layer into a convolutional layer
Source: ours
Solution: ours

The starter defines the top of a small CNN: feature maps of shape
[16, 7, 7] are flattened and fed to a dense layer with 10 outputs. Convert
that dense layer into an equivalent nn.Conv2d by reshaping and copying its
weights, so the network becomes fully convolutional.

Print whether the convolutional layer gives the same outputs as the dense
layer on the 7 × 7 feature maps (after flattening its [4, 10, 1, 1] output),
then feed it the larger feature maps of shape [1, 16, 10, 12], which the
dense layer could not handle, and print the output shape.

### Starter
```python
import torch
import torch.nn as nn

torch.manual_seed(42)
dense = nn.Linear(16 * 7 * 7, 10)
feature_maps = torch.randn(4, 16, 7, 7)
larger_feature_maps = torch.randn(1, 16, 10, 12)
```

### Hints
1. The equivalent convolutional layer has one filter per neuron of the dense
   layer (10), as many input channels as there are feature maps (16), a
   kernel as large as the feature maps (7 × 7), stride 1 and no padding.
2. The dense layer's weight matrix has shape [10, 784]. nn.Flatten lays out
   each instance channel by channel, then row by row, which is exactly the
   order of a [16, 7, 7] kernel, so viewing the matrix as [10, 16, 7, 7]
   gives the convolution's weights.
3. Inside a torch.no_grad() block, copy the reshaped weights into the
   convolutional layer's weight, and copy the bias vector as is.
4. Compute the dense layer's output on the flattened 7 × 7 feature maps
   (flatten from dimension 1).
5. Compute the convolutional layer's output on the unflattened feature maps.
   Since the kernel covers the whole input, the output is [4, 10, 1, 1].
6. Flatten that output and compare the two with torch.allclose (use a small
   tolerance such as 1e-5) and print the result.
7. Pass the larger feature maps to the convolutional layer and print the
   shape: the kernel now fits at several positions, so you get a grid of
   predictions.

### Solution
A fully convolutional network contains only convolutional and pooling
layers, so it can process images of any size. A dense layer on top of a CNN
can be replaced by a convolutional layer whose kernel size equals the size of
the dense layer's input feature maps, with one filter per neuron and "valid"
padding: each filter then computes exactly the same weighted sum as the
corresponding neuron. Any further dense layers become 1 × 1 convolutions. A
trained network can be converted just by reshaping the weight matrices, as
here.

On a larger input the 7 × 7 kernel slides: 10 − 7 + 1 = 4 positions
vertically and 12 − 7 + 1 = 6 horizontally, so the output is a 4 × 6 grid of
10-class predictions, as if the original CNN had been run on 24 different
crops, but in a single pass. This is what makes FCNs efficient for object
detection and semantic segmentation.

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
dense = nn.Linear(16 * 7 * 7, 10)
feature_maps = torch.randn(4, 16, 7, 7)
larger_feature_maps = torch.randn(1, 16, 10, 12)

conv = nn.Conv2d(16, 10, kernel_size=7)  # stride 1, no padding
with torch.no_grad():
    conv.weight.copy_(dense.weight.view(10, 16, 7, 7))
    conv.bias.copy_(dense.bias)

    dense_out = dense(feature_maps.flatten(start_dim=1))  # [4, 10]
    conv_out = conv(feature_maps)                         # [4, 10, 1, 1]
    print("Conv output shape:", conv_out.shape)
    print("Same outputs:", torch.allclose(dense_out,
                                          conv_out.flatten(start_dim=1),
                                          atol=1e-5))
    print("On larger maps:", conv(larger_feature_maps).shape)
```

Expected output: Conv output shape: torch.Size([4, 10, 1, 1]); Same outputs:
True; On larger maps: torch.Size([1, 10, 4, 6]).

## 6. IoU and non-max suppression from scratch
Source: ours
Solution: ours

Implement box_iou(boxes1, boxes2), which returns the matrix of IoUs between
every box in boxes1 and every box in boxes2, and nms(boxes, scores,
iou_threshold), which returns the indices of the boxes kept by non-max
suppression, sorted by decreasing score. Boxes are rows of (x1, y1, x2, y2).
Don't use torchvision.

With the starter's six detections: first drop the boxes whose score is below
0.3, then run NMS with an IoU threshold of 0.5. Print the IoU matrix of the
remaining boxes (rounded to 2 decimals) and the kept boxes with their scores.

### Starter
```python
import torch

boxes = torch.tensor([
    [10., 10., 110., 110.],   # object A
    [20., 15., 115., 105.],   # object A again, shifted a bit
    [200., 50., 300., 200.],  # object B
    [15., 5., 105., 100.],    # object A, third time
    [210., 60., 310., 190.],  # object B again
    [400., 400., 450., 450.], # low-confidence detection
])
scores = torch.tensor([0.9, 0.75, 0.8, 0.6, 0.85, 0.2])

def box_iou(boxes1, boxes2):
    ...

def nms(boxes, scores, iou_threshold):
    ...
```

### Hints
1. In box_iou, compute each box's area: width (x2 − x1) times height
   (y2 − y1), for both sets of boxes.
2. The intersection of two boxes is itself a box. Its top-left corner is the
   elementwise maximum of the two top-left corners, and its bottom-right
   corner is the elementwise minimum of the two bottom-right corners.
3. To get all pairs at once, index boxes1 with an extra dimension in the
   middle (shape [N, 1, 2]) and boxes2 with an extra dimension in front
   (shape [1, M, 2]) so torch.max and torch.min broadcast to [N, M, 2].
4. Subtract the corners to get the intersection's width and height, and
   clamp them at 0: boxes that don't overlap give negative values, which
   must count as an empty intersection.
5. The intersection area is width times height; the union is area1 + area2 −
   intersection (with area1 as a column and area2 as a row). Return
   intersection divided by union.
6. In nms, sort the box indices by decreasing score with argsort.
7. Loop while there are candidate indices left: take the first one (the
   highest-scoring remaining box) and append it to the list of kept indices.
8. Compute the IoU between that box and all the other remaining candidates
   (box_iou with a single-row first argument).
9. Keep as candidates only the boxes whose IoU with the chosen box is at
   most the threshold; the others are duplicates of the same object and are
   discarded. Then loop again.
10. Return the kept indices.
11. In the main script, build a boolean mask of scores of at least 0.3 and
    apply it to both boxes and scores before calling nms.
12. Print the IoU matrix of the filtered boxes with themselves, then loop
    over the kept indices and print each box and score.

### Solution
IoU (intersection over union) is the overlap area of two boxes divided by
the area of their union: 0 when they don't overlap, 1 for a perfect match.
The intersection is found with a max on the top-left corners and a min on
the bottom-right corners, and the clamp handles boxes that don't overlap.

A detector usually finds the same object several times at slightly different
positions. Non-max suppression first drops the boxes with a low objectness
score, then repeatedly keeps the highest-scoring remaining box and discards
every other remaining box that overlaps it heavily, until none are left.
torchvision.ops.box_iou and torchvision.ops.nms do the same thing (nms does
not apply the score threshold for you).

```python
import torch

boxes = torch.tensor([
    [10., 10., 110., 110.],   # object A
    [20., 15., 115., 105.],   # object A again, shifted a bit
    [200., 50., 300., 200.],  # object B
    [15., 5., 105., 100.],    # object A, third time
    [210., 60., 310., 190.],  # object B again
    [400., 400., 450., 450.], # low-confidence detection
])
scores = torch.tensor([0.9, 0.75, 0.8, 0.6, 0.85, 0.2])

def box_iou(boxes1, boxes2):
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    top_left = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (bottom_right - top_left).clamp(min=0)  # [N, M, 2]
    intersection = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - intersection
    return intersection / union

def nms(boxes, scores, iou_threshold):
    candidates = scores.argsort(descending=True)
    keep = []
    while len(candidates) > 0:
        best, rest = candidates[0], candidates[1:]
        keep.append(best.item())
        ious = box_iou(boxes[best].unsqueeze(0), boxes[rest])[0]
        candidates = rest[ious <= iou_threshold]
    return keep

confident = scores >= 0.3
boxes, scores = boxes[confident], scores[confident]
print(box_iou(boxes, boxes).round(decimals=2))
for index in nms(boxes, scores, iou_threshold=0.5):
    print(f"keep box {index}: {boxes[index].tolist()}, "
          f"score {scores[index]:.2f}")
```

Expected output: a 5 × 5 IoU matrix with 1.0 on the diagonal, 0.78 between
boxes 0 and 1, 0.78 between boxes 0 and 3, 0.73 between boxes 1 and 3, 0.72
between boxes 2 and 4, and 0 elsewhere. Then two kept boxes: box 0
([10, 10, 110, 110], score 0.90) and box 4 ([210, 60, 310, 190], score 0.85).

## 7. Classify images with a pretrained TorchVision model
Source: flashcard a8
Solution: ours

Needs: pip install torchvision (not in the repo's .venv). The first run
downloads the ConvNeXt-Base ImageNet weights (about 340 MB) to PyTorch's hub
cache.

Classify Scikit-Learn's two sample images (a Chinese temple and a flower)
with a ConvNeXt-Base model pretrained on ImageNet. Load the pretrained
weights, preprocess the images the way the model expects, run the model, and
print the top 3 class names for each image with their probabilities.

### Starter
```python
import numpy as np
import torch
import torchvision
from sklearn.datasets import load_sample_images

device = "cuda" if torch.cuda.is_available() else "cpu"

# two images, shape [2, 427, 640, 3], pixel values scaled to 0-1
sample_images = np.stack(load_sample_images()["images"])
sample_images = torch.tensor(sample_images, dtype=torch.float32) / 255
```

### Hints
1. The images are channels-last. Permute them to PyTorch's
   [batch, channels, height, width] layout.
2. Pick the weights: torchvision.models has one enum per architecture; here
   it is ConvNeXt_Base_Weights, and its IMAGENET1K_V1 member.
3. Build the model with torchvision.models.convnext_base, passing the
   weights, and move it to the device. The weights are downloaded once, then
   cached.
4. Get the preprocessing function that goes with these weights by calling
   the weights' transforms() method, and apply it to the images. It resizes
   and center-crops them to the size the model expects and standardizes each
   color channel with ImageNet's means and standard deviations.
5. Switch the model to evaluation mode: models start in training mode, which
   would make layers like dropout misbehave.
6. Inside a torch.no_grad() block, pass the preprocessed images (moved to
   the device) through the model to get the logits, of shape [2, 1000].
7. Convert the logits to probabilities with softmax over dimension 1, then
   use topk with k=3 along dimension 1 to get the 3 highest probabilities
   and their class ids for each image.
8. The class names are in the weights' meta dictionary under the
   "categories" key. Loop over the two images and print the names and
   probabilities of their top 3 classes.

### Solution
Pick a weights enum, build the model with it, and preprocess with the
transforms that come with those weights. weights.transforms() is safer than
hand-rolled preprocessing: it resizes and crops images to the size the model
expects and standardizes each color channel with the means and standard
deviations used in training (ImageNet's). Switch to evaluation mode first,
since models start in training mode, and turn off autograd. The weights are
downloaded once, then cached (torch.hub.get_dir() tells you where).
torchvision.models.list_models() lists the available architectures, and
torchvision.models.get_model_weights("convnext_base") lists the weights
available for one of them.

```python
import numpy as np
import torch
import torchvision
from sklearn.datasets import load_sample_images

device = "cuda" if torch.cuda.is_available() else "cpu"

# two images, shape [2, 427, 640, 3], pixel values scaled to 0-1
sample_images = np.stack(load_sample_images()["images"])
sample_images = torch.tensor(sample_images, dtype=torch.float32) / 255
images = sample_images.permute(0, 3, 1, 2)  # [2, 3, 427, 640]

weights = torchvision.models.ConvNeXt_Base_Weights.IMAGENET1K_V1
model = torchvision.models.convnext_base(weights=weights).to(device)
preprocess = weights.transforms()
preprocessed_images = preprocess(images)
print("Preprocessed:", preprocessed_images.shape)

model.eval()
with torch.no_grad():
    logits = model(preprocessed_images.to(device))  # [2, 1000]

top3_probas, top3_ids = logits.softmax(dim=1).topk(k=3, dim=1)
class_names = weights.meta["categories"]
for probas, class_ids in zip(top3_probas, top3_ids):
    print(", ".join(f"{class_names[class_id]} {proba:.1%}"
                    for proba, class_id in zip(probas, class_ids)))
```

Expected output: Preprocessed: torch.Size([2, 3, 224, 224]); the first image's
top 3 are palace 65.0%, monastery 8.9% and lakeside 1.5%, and the second
image's are daisy 38.0%, pot 4.5% and ant 4.4%.

## 8. A high-accuracy CNN for MNIST
Source: book exercise 8
Solution: author

Build your own CNN from scratch and try to achieve the highest possible
accuracy on MNIST.

Scaled-down target: at least 98.5% accuracy on the 10,000 test images after
5 epochs, which takes about a minute on a GPU. The starter loads MNIST with
Scikit-Learn (the first run downloads it to datasets/), puts all 70,000
images on the device as a [70000, 1, 28, 28] float tensor scaled to 0-1,
holds out the last 10,000 as the test set, and splits the rest into 55,000
training and 5,000 validation images. Define the model, train it while
printing the validation accuracy after each epoch, then print the test
accuracy.

### Starter
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_openml
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# load MNIST (70,000 images of 784 pixels) and reshape to [N, 1, 28, 28]
mnist = fetch_openml("mnist_784", as_frame=False, data_home="datasets")
X = torch.tensor(mnist.data, dtype=torch.float32).view(-1, 1, 28, 28) / 255.
y = torch.tensor(mnist.target.astype(int))
X, y = X.to(device), y.to(device)  # the whole dataset fits on the GPU

train_and_valid_data = TensorDataset(X[:60_000], y[:60_000])
test_data = TensorDataset(X[60_000:], y[60_000:])
torch.manual_seed(42)
train_data, valid_data = torch.utils.data.random_split(
    train_and_valid_data, [55_000, 5_000])

torch.manual_seed(42)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_data, batch_size=32)
test_loader = DataLoader(test_data, batch_size=32)
```

### Hints
1. Define an nn.Module. In its constructor create two convolutional layers
   with 3 × 3 kernels and padding 1: the first goes from 1 channel to 32
   feature maps, the second from 32 to 64.
2. Add a 2 × 2 max pooling layer, an nn.Flatten layer, a dropout layer with
   a 25% rate, a dense layer with 128 neurons, a second dropout layer with a
   50% rate, and a dense output layer with 10 neurons.
3. Work out the first dense layer's input size: the padded convolutions keep
   the 28 × 28 size, the pooling layer halves it to 14 × 14, and there are
   64 feature maps, so 64 × 14 × 14 inputs.
4. Still in the constructor, loop over self.modules() and, for every
   convolutional or linear layer, initialize the weights with Kaiming (He)
   normal initialization for ReLU and set the biases to zero.
5. In forward: first convolution then ReLU, second convolution then ReLU,
   max pool, flatten, dropout, first dense layer then ReLU, dropout, and
   finally the output layer (no activation: it returns logits).
6. Write an evaluate function: put the model in eval mode, and inside
   torch.no_grad() loop over the loader, take the argmax of the logits,
   count the correct predictions and return the accuracy.
7. Write a train function that loops over the epochs. At the start of each
   epoch put the model back in training mode (so dropout is active).
8. For each batch: forward pass, compute the loss, add it to a running
   total, backpropagate, take an optimizer step, and zero the gradients. The
   data is already on the device.
9. At the end of each epoch print the mean training loss and the validation
   accuracy.
10. Seed PyTorch, create the model on the device, an AdamW optimizer with
    default settings, and a cross-entropy loss.
11. Train for 5 epochs, then print the accuracy on the test set.

### Solution
This is the author's model: two convolutional layers, one max pooling layer,
25% dropout, a dense layer, 50% dropout, and the output layer, with He
initialization, trained with AdamW. The author trains for 10 epochs and
reaches about 99% accuracy on the test set, which places the model roughly
in the top third of the MNIST Kaggle competition; 5 epochs get almost as
far. To reach 99.5 to 99.7% you would need to add image augmentation and
batch norm, use a learning schedule such as 1cycle, and possibly create an
ensemble.

Two edits were made to the author's notebook code so it runs as a standalone
script without TorchVision or TorchMetrics: MNIST is loaded with
Scikit-Learn's fetch_openml instead of torchvision.datasets.MNIST (same
images, same 60,000/10,000 split), and accuracy is computed by hand in
evaluate().

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_openml
from torch.utils.data import DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# load MNIST (70,000 images of 784 pixels) and reshape to [N, 1, 28, 28]
mnist = fetch_openml("mnist_784", as_frame=False, data_home="datasets")
X = torch.tensor(mnist.data, dtype=torch.float32).view(-1, 1, 28, 28) / 255.
y = torch.tensor(mnist.target.astype(int))
X, y = X.to(device), y.to(device)  # the whole dataset fits on the GPU

train_and_valid_data = TensorDataset(X[:60_000], y[:60_000])
test_data = TensorDataset(X[60_000:], y[60_000:])
torch.manual_seed(42)
train_data, valid_data = torch.utils.data.random_split(
    train_and_valid_data, [55_000, 5_000])

torch.manual_seed(42)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_data, batch_size=32)
test_loader = DataLoader(test_data, batch_size=32)

class MnistModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.dropout1 = nn.Dropout(0.25)
        self.fc1 = nn.Linear(64 * 14 * 14, 128)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)

        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = self.flatten(x)
        x = self.dropout1(x)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        return self.fc2(x)

def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += len(y_batch)
    return n_correct / n_total

def train(model, optimizer, loss_fn, train_loader, valid_loader, n_epochs):
    for epoch in range(n_epochs):
        total_loss = 0.0
        model.train()
        for X_batch, y_batch in train_loader:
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
mnist_model = MnistModel().to(device)
optimizer = torch.optim.AdamW(mnist_model.parameters())
xentropy = nn.CrossEntropyLoss()
train(mnist_model, optimizer, xentropy, train_loader, valid_loader, n_epochs=5)
print(f"Test accuracy: {evaluate(mnist_model, test_loader):.4f}")
```

Expected output: the validation accuracy climbs from about 98.0% after
the first epoch to about 98.8% after the fifth, and the test accuracy is
about 98.9% (0.9893 in our run on a GPU; the exact digits vary a little
across hardware).

## 9. Transfer learning for image classification
Source: book exercise 9
Solution: author

Needs: pip install torchvision (not in the repo's .venv). The first run
downloads the hymenoptera dataset (about 45 MB, to datasets/) and the
ConvNeXt-Base ImageNet weights (about 340 MB, to PyTorch's hub cache).

Use transfer learning for large image classification, going through these
steps: a. Create a training set containing at least 100 images per class.
For example, you could classify your own pictures based on the location
(beach, mountain, city, etc.). Alternatively, you can use an existing
dataset, such as the one used in PyTorch's transfer learning for computer
vision tutorial. b. Split it into a training set, a validation set, and a
test set. c. Build the input pipeline, apply the appropriate preprocessing
operations, and optionally add data augmentation. d. Fine-tune a pretrained
model on this dataset.

Concrete version: use the ants-versus-bees hymenoptera dataset from the
PyTorch tutorial (the starter downloads it; it has a train folder with 244
images and a val folder with 153, each with an ants and a bees subfolder).
Use half of val as the validation set and the other half as the test set.
Scaled-down target: replace the head of a pretrained ConvNeXt-Base, freeze
everything else, train only the head for 5 epochs (a minute or two on a GPU),
and print the test accuracy, which should be above 90%.

### Starter
```python
from pathlib import Path
import urllib.request
import zipfile

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_hymenoptera_dataset():
    data_dir = Path("datasets")
    url = "https://download.pytorch.org/tutorial/hymenoptera_data.zip"
    zip_path = data_dir / "hymenoptera_data.zip"
    data_dir.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        urllib.request.urlretrieve(url, zip_path)
    unzipped_dir = data_dir / "hymenoptera_data"
    if not unzipped_dir.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
    return unzipped_dir

hymenoptera_dir = download_hymenoptera_dataset()
```

### Hints
1. Build the training transforms with T.Compose: a random resized crop to
   224 pixels and a random horizontal flip (the data augmentation), then
   T.ToImage and T.ToDtype to float32 with scaling to turn the PIL image
   into a 0-1 tensor, then T.Normalize with ImageNet's channel means
   [0.485, 0.456, 0.406] and standard deviations [0.229, 0.224, 0.225].
2. Build the validation and test transforms without augmentation: resize to
   232, center crop to 224, then the same conversion and normalization.
3. Create an ImageFolder dataset for the train folder with the training
   transforms, and another for the val folder with the other transforms.
   ImageFolder uses the subfolder names as the classes.
4. Seed PyTorch, then split the val dataset in two halves with
   torch.utils.data.random_split: one is the validation set, the other the
   test set.
5. Create the three data loaders with batch size 32, shuffling only the
   training set.
6. Load the pretrained model: take the IMAGENET1K_V1 member of
   ConvNeXt_Base_Weights, pass it to torchvision.models.convnext_base, and
   move the model to the device.
7. Replace the head's output layer: the ConvNeXt classifier is a small
   Sequential whose item 2 is the final linear layer with 1,024 inputs.
   Replace it with a new linear layer with 2 outputs (2 rather than 1 so
   that cross-entropy can be used and the code works for more classes).
8. Freeze the pretrained part: set requires_grad to False on every
   parameter of the model, then back to True on the classifier's parameters.
9. Write an evaluate function that computes the accuracy over a loader in
   eval mode with autograd off, moving each batch to the device.
10. Write a train function: for each epoch, set training mode, loop over the
    training batches (move to device, forward, loss, backward, optimizer
    step, zero the gradients), then print the mean loss and the validation
    accuracy.
11. Create an AdamW optimizer with learning rate 1e-3 and a cross-entropy
    loss, and train for 5 epochs.
12. Print the accuracy on the test set.

### Solution
This is the author's solution. The dataset comes already split into a
training folder (61%) and a validation folder (39%), so half of the
validation folder is used as the test set. The transforms are the ones from
the PyTorch tutorial: random crops and flips for training, a plain resize and
center crop for evaluation, and in both cases the ImageNet normalization the
pretrained model expects.

The model is a ConvNeXt-Base pretrained on ImageNet. Only its head needs to
change: the last linear layer is replaced by one with two outputs. The
pretrained layers are frozen so that the large early errors of the new,
randomly initialized layer don't wreck them, and with only 244 training
images the head alone already gives a good accuracy. To go further you would
unfreeze the pretrained layers, lower the learning rate by about 10×, and
keep training. The author's torchmetrics accuracy is replaced here by a
hand-written evaluate() function.

```python
from pathlib import Path
import urllib.request
import zipfile

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

device = "cuda" if torch.cuda.is_available() else "cpu"

def download_hymenoptera_dataset():
    data_dir = Path("datasets")
    url = "https://download.pytorch.org/tutorial/hymenoptera_data.zip"
    zip_path = data_dir / "hymenoptera_data.zip"
    data_dir.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        urllib.request.urlretrieve(url, zip_path)
    unzipped_dir = data_dir / "hymenoptera_data"
    if not unzipped_dir.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
    return unzipped_dir

hymenoptera_dir = download_hymenoptera_dataset()

train_transforms = T.Compose([
    T.RandomResizedCrop(224),
    T.RandomHorizontalFlip(),
    T.ToImage(),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
valid_test_transforms = T.Compose([
    T.Resize(232),
    T.CenterCrop(224),
    T.ToImage(),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
train_set = ImageFolder(hymenoptera_dir / "train", train_transforms)
valid_test_set = ImageFolder(hymenoptera_dir / "val", valid_test_transforms)

torch.manual_seed(42)
valid_set, test_set = torch.utils.data.random_split(valid_test_set, [0.5, 0.5])
print("Classes:", train_set.classes)
print("Sizes:", len(train_set), len(valid_set), len(test_set))

batch_size = 32
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=batch_size)
test_loader = DataLoader(test_set, batch_size=batch_size)

weights = torchvision.models.ConvNeXt_Base_Weights.IMAGENET1K_V1
model = torchvision.models.convnext_base(weights=weights).to(device)
model.classifier[2] = nn.Linear(1024, 2).to(device)  # new head

for param in model.parameters():
    param.requires_grad = False
for param in model.classifier.parameters():
    param.requires_grad = True

def evaluate(model, data_loader):
    model.eval()
    n_correct = n_total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch).argmax(dim=1)
            n_correct += (y_pred == y_batch).sum().item()
            n_total += len(y_batch)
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

n_epochs = 5
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
xentropy = nn.CrossEntropyLoss()
train(model, optimizer, xentropy, train_loader, valid_loader, n_epochs)
print(f"Test accuracy: {evaluate(model, test_loader):.4f}")
```

Expected output: Classes: ['ants', 'bees']; Sizes: 244 77 76; the
training loss falls from about 0.48 to about 0.05, the validation accuracy is
1.0 from the first epoch, and the test accuracy is about 98.7% (0.9868 in our
run, the same as the author's).
