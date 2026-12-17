# Chapter 12 — Deep Computer Vision Using Convolutional Neural Networks

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md. Cards 6 and 8 asked for code, so they moved to
coding_problems.md (the remaining cards keep their numbers).

Revision notes: no card was removed from this file as non-technical (none
was about business or process), but cards 7 and 9 lost their code listings
and now explain the idea in words, since code belongs in
coding_problems.md. New cards are numbered from 101 and placed where they
are needed in study order, so the numbers are not in order: cards marked
"Type: foundation" teach a concept that other cards rely on, and cards
marked "Type: scenario" (at the end) describe a situation to diagnose.
Every card now ends with a "### Choices" block for multiple-choice mode,
and some have figures (drawn by figures/make_figures.py) and formula
blocks; all of these were written by Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. What is a convolutional layer? Explain filters, feature maps and weight sharing.
Type: foundation

In a convolutional layer, each neuron is connected only to a small rectangle of the previous layer (its receptive field) instead of to every pixel. The neuron's weights form a small grid the size of that rectangle, called a filter or kernel. The neuron outputs the weighted sum of the values under the filter, plus a bias.

All the neurons that use the same filter and bias form a feature map: it is the result of sliding that one filter across the whole input, and it lights up wherever the input matches the filter's pattern (for example, a vertical line).

Figure: convolution_window.svg | A 3 × 3 vertical-line filter slid over a 5 × 5 input: each output is the sum of the input values under the filter, weighted by the filter

A layer has many filters and outputs one feature map per filter, so its output is 3D: height, width and depth (channels). Each filter extends across all the feature maps (or color channels) of the previous layer:

```math
z(i, j, k) = b(k) + ∑ over u, v, k′ of  x(i·s_h + u, j·s_w + v, k′) × w(u, v, k′, k)
```

z(i, j, k) is the output at row i, column j of feature map k; b(k) is that map's bias; x is the previous layer's output; w is filter k's weight at row u, column v and input channel k′; s_h and s_w are the vertical and horizontal strides.

Weight sharing is the fact that one filter is reused at every position. It slashes the number of parameters, and a pattern learned in one place is recognized anywhere. The filters are not designed by hand: they are learned during training.

Pages: 690-699 (Convolutional Layers; Filters; Stacking Multiple Feature Maps)

### Choices
- A layer whose neurons are each connected to every input pixel with their own weights; a feature map is one neuron's weight vector, and weight sharing means layers reuse each other's weights.
+ A layer whose neurons each see only a small receptive field; a filter is the small grid of weights slid across the input, a feature map is that filter's output, and all positions share the same weights.
- A layer that keeps the largest value in each small window of its input; a filter is the window, a feature map is the shrunken output, and no weights are involved at all.
- A layer whose neurons each see only a small receptive field, each with its own separate weights; a feature map is the set of all filters, and weight sharing happens only across color channels.

## 102. What are zero padding and stride in a convolutional layer, and what do "valid" and "same" padding mean?
Type: foundation

Padding and stride control how the filter is placed on the input, and therefore the size of the output.

- Zero padding: rows and columns of zeros are added around the input before the filter is applied. Without it, the filter cannot be centered on border pixels, so the output shrinks: a 7 × 7 filter loses 3 pixels on each side.
- "Valid" padding means no padding (padding of 0): every receptive field lies entirely inside the real input, and the output is smaller than the input.
- "Same" padding means just enough zeros are added on all sides for the output to have the same height and width as the input (with stride 1).
- Stride: the step, in pixels, from one receptive field to the next. With stride 1 the filter moves one pixel at a time. With stride 2 it skips every other position, so the output is about half as high and half as wide. A larger stride cuts computation and memory a lot.

Figure: padding_stride.svg | One row of a 9-pixel input with a size-3 filter: no padding shrinks the output, padding of 1 preserves the size, and stride 2 roughly halves it

A neuron at row i, column j of the output looks at input rows i × s_h to i × s_h + f_h − 1 and columns j × s_w to j × s_w + f_w − 1, where s is the stride and f the filter size. PyTorch refuses "same" padding with a stride above 1, because keeping the size would drown the image in zeros.

Pages: 691-694, 701-704 (Convolutional Layers; Implementing Convolutional Layers with PyTorch)

### Choices
- Zero padding sets small weights to zero and stride is the filter's width; "valid" keeps only nonzero outputs, and "same" forces all the filters to share the same weights.
- Zero padding adds zeros around the input and stride is the step between receptive fields; "valid" adds enough zeros to keep the output size, and "same" adds none, so the output shrinks.
+ Zero padding adds zeros around the input and stride is the step between receptive fields; "valid" means no padding, so the output shrinks, and "same" pads enough to keep the input's size at stride 1.
- Zero padding inserts zeros between the input's pixels and stride is the gap between the filter's weights; "valid" and "same" choose whether the output keeps the input's number of channels.

## 1. What is a neuron's receptive field in a CNN, and why do architectures prefer stacks of 3×3 convolutions over one larger kernel?

A convolutional neuron is connected only to a small patch of the previous layer, its receptive field. With filters of height f_h and width f_w and strides s_h and s_w, the neuron at row i, column j sees rows i·s_h to i·s_h + f_h − 1 and columns j·s_w to j·s_w + f_w − 1, across all the input feature maps. Stacking layers widens the region of the original image that each neuron depends on, so low-level features (edges) get assembled into larger, more complex patterns higher up.

Figure: receptive_field_stack.svg | One row shown: a neuron after two stacked 3 × 3 layers depends on 5 input pixels, the same reach as a single 5 × 5 layer

Two stacked 3×3 layers (stride 1) see the same 5×5 input patch as one 5×5 layer, with:

- fewer parameters: 2 × 9 × C² = 18C² weights instead of 25C², for C channels in and out;
- fewer computations;
- an extra nonlinearity between the two layers, so they can represent more complex functions.

They usually perform better. The exception is the first layer, where a large kernel (5×5 or 7×7) with a stride of 2 or more shrinks the image cheaply without losing too much information: the input has only about 3 channels, so the large kernel costs little.

Pages: 690-692, 698, 716 (Convolutional Layers; Stacking Multiple Feature Maps; CNN Architectures)

### Choices
+ The patch of the previous layer a neuron is connected to. Two stacked 3×3 layers cover the same 5×5 area as one 5×5 layer with fewer parameters and computations and an extra nonlinearity.
- The patch of the previous layer a neuron is connected to. Two stacked 3×3 layers cover a 9×9 area, far more than one 5×5 layer, at the price of more parameters.
- The set of feature maps a neuron outputs. Two stacked 3×3 layers produce twice as many feature maps as one 5×5 layer, which makes up for their smaller kernels.
- The whole input image, since each neuron is connected to every pixel. Stacked 3×3 layers are preferred because small kernels need no padding and never shrink the feature maps.

## 2. Describe nn.Conv2d's main arguments, the input and weight shapes it uses, and how to compute its output height and width.

nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0) creates a 2D convolutional layer. in_channels is the depth of the input (3 for RGB), out_channels is the number of filters, which is also the number of output feature maps. Inputs are batches shaped [batch, channels, height, width], channels first.

- The weight has shape [out_channels, in_channels, kernel_height, kernel_width] and the bias [out_channels]: one filter per output map, each spanning all input channels. The image size appears nowhere, because the filters are shared across positions, so the layer accepts any image at least as large as the kernel.
- Output size, along each spatial dimension:

```math
output size = ⌊(n + 2p − k) / s⌋ + 1
```

n is the input size, p the padding added on each side, k the kernel size, s the stride (no dilation), and ⌊ ⌋ rounds down.

- Examples: with the default padding of 0 ("valid"), a 7×7 kernel turns 70×120 into 64×114. With padding="same" the size is kept (stride 1 only). A 7×7 kernel with stride 2 and padding 3 turns 70×120 into 35×60.
- To size the first dense layer after flattening, multiply channels × height × width of the last feature maps (256 × 3 × 3 = 2,304 in the book's Fashion MNIST model).

A convolution is a linear operation, so each convolutional layer must be followed by an activation function, or a stack of them would collapse into a single convolution.

Pages: 700-705, 718 (Implementing Convolutional Layers with PyTorch; CNN Architectures)

### Choices
- Weight shape [in_channels, out_channels, image_height, image_width]; output size is ⌊(n − 2p + k) / s⌋ + 1, so padding shrinks the output and a larger kernel enlarges it.
- Weight shape [out_channels, kernel_height, kernel_width], shared by all input channels; output size is n / s whatever the kernel size and padding, rounded up.
+ Weight shape [out_channels, in_channels, kernel_height, kernel_width], independent of the image size; output size is ⌊(n + 2p − k) / s⌋ + 1 for input n, padding p, kernel k and stride s.
- Weight shape [out_channels, in_channels, kernel_height, kernel_width], independent of the image size; output size is ⌊(n + p − k) × s⌋ + 1, so a larger stride gives a larger output.

## 103. What does a pooling layer do, why use max pooling, and what are its downsides? What is the difference between invariance and equivariance?
Type: foundation

A pooling layer subsamples (shrinks) its input to cut computation, memory and, further up, the number of parameters. Like a convolutional layer, it slides a small window over the input with a stride, but it has no weights: it just aggregates the values in the window. Max pooling keeps the largest value; average pooling takes the mean. It works on each channel separately, so the number of channels is unchanged.

Figure: max_pooling.svg | Max pooling with a 2 × 2 window and stride 2: each window is replaced by its largest value, halving the height and the width

With a 2 × 2 window and stride 2, the output has half the height and half the width, so 75% of the values are dropped.

Why max pooling: besides shrinking the maps, it gives some invariance to small translations. If the image shifts by a pixel, the maximum in most windows is unchanged, so the output is (partly) the same. Invariance means the output does not change when the input changes in that way. That suits classification, where the answer should not depend on exactly where the object is.

Downsides: it is very destructive, and invariance is not always wanted. In semantic segmentation (labelling every pixel), shifting the image by one pixel should shift the output by one pixel. That property is equivariance: a small change in the input produces a corresponding change in the output.

Pages: 705-710 (Pooling Layers)

### Choices
- It applies learned filters with a stride of 2 to shrink the feature maps; max pooling is used because it is equivariant to shifts, which classification requires; its downside is its many parameters.
- It normalizes each feature map over the batch; max pooling adds invariance to brightness; its downside is slower inference. Invariance and equivariance both mean the output is unchanged by a shift.
+ It shrinks feature maps by aggregating small windows, with no weights; max pooling keeps each window's largest value and adds some translation invariance; it discards most values, and some tasks need equivariance instead.
- It shrinks feature maps by aggregating small windows, with no weights; max pooling averages each window, which loses no information; its downside is that it reduces the number of channels.

## 3. What do nn.MaxPool2d, nn.AvgPool2d, and nn.AdaptiveAvgPool2d do, and why do modern CNNs use global average pooling before the output layer?

Pooling layers have no parameters: they aggregate small windows of each channel independently, so the number of channels is unchanged.

- nn.MaxPool2d(kernel_size=2) keeps the maximum of each 2×2 window. The stride defaults to the kernel size and the padding to 0, so it halves the height and width (rounding down).
- nn.AvgPool2d takes the mean of each window instead. Max pooling usually works better: it keeps only the strongest activations, so the next layer gets a cleaner signal; it gives stronger translation invariance; and it is slightly cheaper to compute.
- nn.AdaptiveAvgPool2d(output_size) lets you state the output size you want, and it picks the window size and stride needed to get it. With output_size=1 it is global average pooling: the mean of each entire feature map, one number per map.

Why global average pooling before the output layer: by the top of a CNN the feature maps are small (7×7 in GoogLeNet) and, for classification, it does not matter where the object is, so little is lost by averaging away the remaining spatial layout. In return, each feature map becomes a single number, so the head does not need several large dense layers over flattened maps: far fewer parameters and less risk of overfitting. It also makes the head independent of the input image size.

Pages: 706-707, 710, 714, 730 (Pooling Layers; Implementing Pooling Layers with PyTorch; GoogLeNet)

### Choices
- MaxPool2d and AvgPool2d learn one weight per window position; AdaptiveAvgPool2d learns its window size. Global average pooling is used last because it preserves the spatial layout for the dense layers.
- MaxPool2d and AvgPool2d take each window's maximum or mean across channels, reducing depth; AdaptiveAvgPool2d upsamples to a target size. Global average pooling is used last to increase resolution.
- MaxPool2d and AvgPool2d take each window's maximum or mean; AdaptiveAvgPool2d pads the input to a target size. Global average pooling keeps the largest value of each map, which adds parameters to the head.
+ MaxPool2d and AvgPool2d take each window's maximum or mean; AdaptiveAvgPool2d pools down to a requested size. Global average pooling reduces each map to its mean, so the head needs far fewer parameters.

## 104. What does a typical CNN architecture look like from input to output, and why does the number of filters grow as you go up?
Type: foundation

A typical CNN repeats one pattern: a few convolutional layers (each followed by an activation such as ReLU), then a pooling layer; then a few more convolutional layers and another pooling layer; and so on. On top sits a small regular feedforward network: the feature maps are flattened, go through a few fully connected layers, and the final layer outputs the prediction (for example one logit per class).

Figure: cnn_architecture.svg | The image gets smaller (pooling) and deeper (more filters) as it moves through the network, then dense layers produce the prediction

Two trends as the signal moves up:

- The feature maps get smaller, because each pooling layer (or strided convolution) divides the height and width, typically by 2.
- The number of feature maps grows, typically doubling after each pooling layer (64, then 128, then 256 in the book's example).

Why grow the filters: there are only a few distinct low-level features (edges, small circles), but many ways of combining them into higher-level ones, so upper layers need more filters. And it is affordable: once pooling has divided each spatial dimension by 2, there are four times fewer positions, so doubling the number of maps does not blow up the memory, computation or parameters.

The first layer is the usual exception to the small-kernel rule: it often uses a larger kernel (5×5 or 7×7).

Pages: 715-718 (CNN Architectures)

### Choices
- Dense layers first, then alternating convolutional and pooling layers, then a softmax; the feature maps grow in height and width going up, while the number of filters halves at each stage.
+ Groups of convolutional layers with activations, each group followed by pooling, then dense layers on top; the feature maps shrink going up while the filters multiply, since low-level features combine in many ways.
- One pooling layer after every convolutional layer, with no dense layers; the number of filters stays constant going up, so that every stage has the same number of parameters.
- Groups of convolutional layers with activations, each group followed by pooling, then dense layers on top; the filters multiply going up because pooling removes channels that must be replaced.

## 105. What is data augmentation, what makes an augmentation useful, and what is test-time augmentation?
Type: foundation

Data augmentation artificially enlarges the training set by generating many realistic variants of each training instance. It is a regularization technique: the model sees more variety, so it overfits less.

For images, typical transformations are small shifts, rotations and resizes, random crops, horizontal flips, and changes of color, contrast or lighting. Each forces the model to tolerate that kind of variation: position, orientation, size, lighting.

What makes one useful:

- The variants must be realistic. Ideally a human could not tell whether an image was augmented.
- The change must be learnable. Adding white noise does not help: there is no pattern in it for the model to learn to ignore.
- It must not change the label. Horizontal flips are fine for most photos, but not for text or other asymmetrical objects.

Other uses. With an unbalanced dataset, augmentation can generate more samples of the rare classes. And although augmentation is normally applied only during training, test-time augmentation (TTA) applies it at prediction time: predict on several augmented versions of the same image and combine the predictions. If 7 versions out of 10 are classified as a truck and 3 as a bus, answer truck.

When fine-tuning a pretrained model, apply the random transformations before the normalization step the model expects.

Pages: 723-725, 760 (AlexNet; Pretrained Models for Transfer Learning)

### Choices
- Collecting and labelling more real images for the rare classes; it helps most when the new images are as different as possible from the old ones; test-time augmentation labels the test set the same way.
- Randomly silencing neurons during training so that none becomes essential; it helps most at high rates in the upper layers; test-time augmentation keeps it active for predictions and averages them.
+ Generating realistic, label-preserving variants of training instances (shifts, flips, color changes) to reduce overfitting; test-time augmentation predicts on several variants of a test image and combines the predictions.
- Generating variants of training instances by adding white noise to the pixels, which the model learns to ignore; test-time augmentation adds the same noise to each test image before predicting once.

## 106. How is GoogLeNet's inception module built, and why can all its branches be concatenated?
Type: foundation

An inception module is a small subnetwork used as a building block. Its input is fed to four branches in parallel:

1. a 1×1 convolution;
2. a 1×1 convolution followed by a 3×3 convolution;
3. a 1×1 convolution followed by a 5×5 convolution;
4. a 3×3 max pooling followed by a 1×1 convolution.

The outputs of the four branches are concatenated along the depth (channel) dimension: their feature maps are stacked into one output.

Figure: inception_module.svg | Four parallel branches with different kernel sizes, joined by stacking their feature maps

Why this design:

- Different kernel sizes (1×1, 3×3, 5×5) capture patterns at different scales.
- Concatenation only works if all branches output the same height and width. They do, because every layer in the module, even the max pooling layer, uses stride 1 and "same" padding.
- The 1×1 convolutions in front of the 3×3 and 5×5 layers are bottleneck layers: they output fewer feature maps than they receive, which cuts the cost of the expensive layers that follow.

The module behaves like a convolutional layer on steroids, and it uses parameters efficiently: GoogLeNet is much deeper than AlexNet with about 10 times fewer parameters (roughly 6 million instead of 60 million).

Pages: 726-728 (GoogLeNet)

### Choices
- A stack of two 3×3 convolutions whose input is added to their output; the addition works because the layers preserve the spatial size and the number of feature maps.
- Four branches (1×1, 3×3, 5×5 convolutions and max pooling) applied one after another; no concatenation is needed, because each branch feeds the next one.
- A depthwise convolution with one spatial filter per channel, followed by a 1×1 convolution; the two are concatenated because they have the same number of filters.
+ Four parallel branches (1×1, 3×3 and 5×5 convolutions and max pooling, with 1×1 bottlenecks) whose outputs are stacked along the depth; this works because every layer uses stride 1 and "same" padding.

## 4. What are 1×1 convolutional layers good for, given that they can't detect spatial patterns?

A 1×1 convolution looks at one pixel position at a time, but across all the channels at that position. It is the same small dense layer applied to every pixel's vector of channel values. That is useful in several ways:

- It captures patterns along the depth dimension, that is, combinations of features across channels.
- With fewer output channels than input channels, it is a bottleneck layer: it reduces dimensionality before an expensive 3×3 or 5×5 convolution, cutting parameters and computation and improving generalization. GoogLeNet's inception modules do this, and so do the residual units of deep ResNets (1×1 down to 64 maps, 3×3 with 64 maps, then 1×1 back up to 256).
- A 1×1 layer followed by a 3×3 or 5×5 layer acts like a single, more powerful convolutional layer: a two-layer network swept across the image instead of a single linear filter.
- It changes the number of channels cheaply. With stride 2 it reshapes a ResNet skip connection so it can be added to a main path that has halved the size and doubled the depth. In a depthwise separable convolution it is the pointwise step that mixes the channels.

Pages: 727-728, 734, 736-737 (GoogLeNet; ResNet; Xception)

### Choices
- They enlarge each neuron's receptive field at no extra cost by spacing out the filter's weights, which lets a layer see more of the image without more parameters.
- They shrink the height and width of the feature maps without any parameters, by keeping the largest value in each window, which adds some translation invariance.
+ They combine features across channels at each position and, with fewer outputs than inputs, act as cheap bottlenecks that reduce the depth before expensive 3×3 or 5×5 convolutions.
- They combine features across neighboring positions within each channel and, with more outputs than inputs, act as bottlenecks that increase the depth before pooling layers.

## 5. Why do skip connections (residual learning) make very deep networks such as ResNet trainable?

A skip connection (or shortcut connection) adds the signal that enters a block of layers to that block's output. A residual unit is a small stack of layers (two 3×3 convolutions with batch norm in ResNet-34) wrapped in such a connection.

Figure: residual_unit.svg | The input x bypasses the two convolutional layers and is added to their output f(x)

If the goal is to model a target function h(x), and x is added to the layers' output, then the layers themselves only have to learn the difference:

```math
f(x) = h(x) − x
```

f(x) is called the residual, hence residual learning. Why this helps:

- At initialization the weights are close to zero, so a plain stack of layers outputs values close to 0. A residual unit outputs roughly its input instead: the network starts out as the identity function. The target is often fairly close to the identity, so training starts much nearer to the solution and is considerably faster.
- With many skip connections, the signal can travel across the whole network even through layers that have not started learning yet, so the network makes progress early. In the backward direction the additions also give gradients a direct path to the lower layers.

When a unit halves the feature map size and doubles the depth, the input no longer matches the output's shape, so the skip connection passes through a 1×1 convolution with stride 2 and the right number of filters.

Pages: 731-734 (ResNet)

### Choices
+ The input is added to the layers' output, so they only learn the residual h(x) − x; the network starts near the identity function and signals can cross layers that have not started learning.
- The input is concatenated with the layers' output along the depth, so every later layer sees all earlier feature maps; this multiplies the number of channels available to deep layers.
- The feature maps are multiplied by learned scores between 0 and 1, so irrelevant features are scaled down; this recalibration keeps deep layers from amplifying noise.
- The input is subtracted from the layers' output, so they must learn h(x) + x; the network starts near zero output, which keeps the gradients small and stable in deep stacks.

## 7. How does a depthwise separable convolution work, why is it cheaper than a regular one, and how do you build it in PyTorch?

A regular convolutional filter looks for spatial patterns (an oval) and cross-channel patterns (mouth + nose + eyes = face) at the same time: each filter spans a k × k window across all input channels. A depthwise separable convolution assumes the two can be modeled separately and splits the work into two steps:

1. Depthwise convolution: one k × k spatial filter per input channel, applied to that channel alone.
2. Pointwise convolution: a regular 1×1 convolution that mixes the channels and sets the number of output channels.

Figure: separable_conv.svg | A regular convolution learns spatial and cross-channel patterns jointly; the separable version learns them in two cheap steps

Weight counts, for k × k kernels, C_in input channels and C_out output channels (biases aside):

```math
regular:    k² × C_in × C_out
separable:  k² × C_in + C_in × C_out
```

With 3×3 kernels and 256 channels in and out, that is about 68 thousand weights instead of about 590 thousand. It needs less memory and computation and often performs better; Xception and MobileNet are built on it.

PyTorch has no separable layer, but nn.Conv2d has a groups argument that splits the input channels into independent groups, each with its own filters. Setting groups equal to the number of input channels, with as many output channels, gives the depthwise step; a second nn.Conv2d with kernel size 1 is the pointwise step.

Avoid it right after layers with few channels, such as the RGB input: with one spatial filter per channel, three channels give only three filters.

Pages: 736-737, 739-740 (Xception)

### Choices
- A 1×1 convolution that reduces the depth, then a regular k × k convolution on the reduced maps; it is cheaper because the expensive layer sees fewer channels, as in an inception module.
+ One spatial k × k filter per input channel, then a 1×1 convolution that mixes the channels; it is cheaper because it needs k² × C_in + C_in × C_out weights instead of k² × C_in × C_out.
- One spatial k × k filter per input channel, then a 1×1 convolution that mixes the channels; it is cheaper because it needs k² × C_out weights instead of k² × C_in + C_in × C_out.
- A k × 1 convolution followed by a 1 × k convolution on every channel jointly; it is cheaper because two thin filters need 2k weights per channel pair instead of k².

## 107. What does a squeeze-and-excitation (SE) block do, and how is it built?
Type: foundation

An SE block is a small network attached to a unit of an existing architecture (an inception module or a residual unit). It looks at that unit's output only along the depth dimension, ignoring spatial patterns, and learns which features tend to be active together. It then recalibrates the feature maps: maps that look irrelevant given the others are scaled down.

Example: mouths, noses and eyes usually appear together. If the mouth and nose maps are strongly active but the eye map only mildly, the block boosts the eye map relative to the others, which helps resolve ambiguity.

Figure: se_block.svg | Global average pooling summarizes each map, two dense layers turn the summary into one score per map, and each map is multiplied by its score

It has three layers:

1. Global average pooling: one number per feature map, its mean activation (256 maps give 256 numbers).
2. A small dense layer with ReLU, the squeeze: far fewer neurons than maps, typically 16 times fewer (16 for 256 maps). This bottleneck forces the block to learn a compact, general representation of which feature combinations occur.
3. A dense output layer with sigmoid: one score between 0 and 1 per feature map, the recalibration vector.

The unit's feature maps are multiplied by these scores: relevant maps (score near 1) are left alone and irrelevant ones are scaled down. Adding SE blocks to inception networks and ResNets boosted them enough to win ILSVRC 2017 with a 2.25% top-five error.

Pages: 740-744 (SENet)

### Choices
- It adds the unit's input to its output so the layers only learn a residual; it is built from two 3×3 convolutions with batch norm, wrapped in a skip connection.
- It rescales each feature map using the mean and variance of that map over the batch; it is built from a normalization step followed by a learned scale and offset per channel.
+ It rescales each feature map by a learned score between 0 and 1, based on which features are active together; it is built from global average pooling, a small ReLU dense layer and a sigmoid dense layer.
- It rescales each pixel position by a learned score between 0 and 1, based on where objects usually are; it is built from a 1×1 convolution followed by a spatial softmax over positions.

## 108. What is EfficientNet's compound scaling method?

Compound scaling is a principled way to make a CNN bigger when more compute is available. Instead of only adding layers, or only widening them, it scales three things together:

- depth: the number of layers;
- width: the number of filters per layer;
- resolution: the size of the input image.

The compute budget is measured on a logarithmic scale by ϕ: each time the budget doubles, ϕ goes up by 1, so the available floating-point operations are proportional to 2 to the power ϕ.

```math
depth ∝ αᵠ      width ∝ βᵠ      resolution ∝ γᵠ
with α, β, γ > 1  and  α × β² × γ² ≈ 2
```

The constraint comes from cost: doubling the depth doubles the computation, but doubling the width or the resolution multiplies it by four, hence the squares. With the product close to 2, raising ϕ by 1 about doubles the compute.

How the factors were found: the authors used neural architecture search to get a small baseline (EfficientNetB0), fixed ϕ = 1, and ran a grid search, finding α = 1.2, β = 1.1, γ = 1.1. Larger ϕ then gave EfficientNetB1 to B7. The best factors depend on the architecture.

The intuition: a larger image needs more layers to cover it and more filters to capture its finer detail, so the three should grow in balance.

Pages: 745-746 (Other Noteworthy Architectures)

### Choices
- Scaling only the depth of a CNN, adding residual units until the compute budget is used up, since deeper networks are always more accurate than wider ones.
- Scaling a CNN down for mobile devices by replacing regular convolutions with depthwise separable ones and shrinking the input image by a fixed factor.
- Jointly scaling a CNN's learning rate, batch size and weight decay by fixed factors raised to the power ϕ, so that training stays stable as the budget grows.
+ Jointly scaling a CNN's depth, width and input resolution by fixed factors α, β and γ raised to the power ϕ, with α × β² × γ² close to 2, as the compute budget grows.

## 109. Why does a CNN need so much more memory during training than at inference, and what can you do when training runs out of GPU memory?

Most of a CNN's memory goes to the activations (the feature maps), not the parameters. Example: one convolutional layer with 200 filters of size 5×5, stride 1, "same" padding, on a 150×100 RGB image has only (5 × 5 × 3 + 1) × 200 = 15,200 parameters, but its output holds 200 × 150 × 100 values, which is 12 MB as 32-bit floats for a single image and 1.2 GB for a batch of 100.

- Inference: a layer's output can be released as soon as the next layer has been computed, so you need about as much memory as the two largest consecutive layers.
- Training: backpropagation needs every value computed in the forward pass, so everything is kept until the backward pass. Memory is at least the total over all layers, times the batch size.

Remedies when training runs out of memory:

- Reduce the batch size. To keep some benefit of large batches, accumulate gradients over several batches and update the weights only every few batches.
- Reduce dimensionality with a larger stride, remove layers, use 16-bit floats, or spread the model over several devices.
- Trade computation for memory with activation checkpointing (also called gradient checkpointing): save only some activations in the forward pass, and recompute the missing ones during the backward pass from the nearest saved point.
- Use reversible layers (RevNets), whose inputs can be recomputed exactly from their outputs, so nothing needs to be stored.

Pages: 749-752 (GPU RAM Requirements: Inference Versus Training; Reversible Residual Networks (RevNets))

### Choices
- Training stores a separate copy of the parameters for every image in the batch, while inference shares one copy; the remedy is a larger batch so that fewer copies are needed.
+ Training must keep every layer's activations for the backward pass, while inference can release each layer once the next is computed; remedies include smaller batches, larger strides, 16-bit floats and activation checkpointing.
- Training must keep every layer's activations for the backward pass, while inference keeps none at all; the only remedy is a GPU with more memory, since activations cannot be recomputed.
- Training uses larger images than inference because of data augmentation; the remedy is to turn augmentation off or to apply it only at test time.

## 110. How does a reversible residual network (RevNet) avoid storing activations during training?

Normally every activation from the forward pass is kept in memory for backpropagation. A RevNet is built from reversible layers whose inputs can be recomputed exactly from their outputs, so nothing has to be saved.

Each reversible layer takes two inputs of equal size, x₁ and x₂, and produces two outputs:

```math
forward:   y₁ = x₁ + f(x₂)        y₂ = g(y₁) + x₂
backward:  x₂ = y₂ − g(y₁)        x₁ = y₁ − f(x₂)
```

f and g can be any functions (for example a few convolutional layers with batch norm and ReLU) as long as their output has the same size as their input and they always give the same output for the same input. The backward equations are just the forward ones rearranged: knowing y₁ and y₂, compute g(y₁) and subtract it from y₂ to recover x₂, then compute f(x₂) and subtract it from y₁ to recover x₁. So during backpropagation each layer's inputs are rebuilt on the fly from its outputs.

Cost and limits:

- Compute goes up by only about a third, because f and g are run again during the backward pass.
- f and g must preserve the shape, so a reversible layer cannot contain a convolution with stride above 1 or with "valid" padding. A CNN needs only a handful of such layers; their activations are stored as usual.
- The input is typically split in two halves along the channel dimension to feed the first reversible layer.

Pages: 751-752 (Reversible Residual Networks (RevNets))

### Choices
- It saves only every few layers' activations as checkpoints, and recomputes the missing ones with a partial forward pass from the previous checkpoint during backpropagation.
- It adds each layer's input to its output through a skip connection, so gradients reach lower layers directly and the intermediate activations are never needed.
+ Each layer computes y₁ = x₁ + f(x₂) and y₂ = g(y₁) + x₂, which can be inverted exactly, so its inputs are recomputed from its outputs during backpropagation instead of being stored.
- Each layer computes y₁ = x₁ × f(x₂) and y₂ = g(y₁) × x₂, and stores only the products, which take half the memory of the separate activations.

## 9. Walk through adapting a pretrained TorchVision classifier to a new set of classes and fine-tuning it.

The aim is transfer learning: keep the pretrained layers, which already detect useful visual features, and teach the model your classes with little data. The book fine-tunes a ConvNeXt pretrained on ImageNet (1,000 classes) on a flower dataset with 102 classes and only 10 training images per class.

1. Preprocess exactly as the model expects. Use the transforms that come with the pretrained weights: they resize to the expected size (224×224 here) and standardize each color channel with ImageNet's means and standard deviations, as during pretraining.
2. Replace the head. The model's last layer outputs 1,000 logits; find it (the final linear layer of the classifier part) and replace it with a new linear layer that has the same number of inputs and one output per new class.
3. Freeze the pretrained layers. The new layer starts random, so its large early error gradients would wreck the pretrained weights. Make every parameter non-trainable except the new head's.
4. Train the head for a few epochs. This alone reaches about 90% accuracy on the flower dataset.
5. Unfreeze the pretrained layers (all at once, or gradually from the top), lower the learning rate, typically by a factor of 10, and continue training. Optionally give the lower layers smaller learning rates than the upper ones.

Data augmentation on the training images (random flips, small rotations, random resized crops, color changes), applied before the normalization step, usually adds accuracy.

Pages: 755-761 (Using TorchVision's Pretrained Models; Pretrained Models for Transfer Learning)

### Choices
- Replace the first convolutional layer with a new one, freeze the head, train the new layer, then unfreeze the head and raise the learning rate by a factor of 10.
- Use the model's own preprocessing, keep the 1,000-way output layer, and train all layers from the start at a high learning rate, since pretrained weights are robust to large gradients.
- Standardize the images with your own dataset's statistics, replace the output layer, and train only the pretrained layers while keeping the new output layer frozen at its random values.
+ Use the model's own preprocessing, replace the output layer with one sized for your classes, train it with the pretrained layers frozen, then unfreeze them and continue at a lower learning rate.

## 111. How is object localization framed as a learning task, how do you train a model to classify and localize, and what is an objectness score?
Type: foundation

Localizing an object means predicting a bounding box around it. That is a regression task with four numbers: usually the box center's coordinates plus its width and height (or the coordinates of two opposite corners).

To classify and localize a single object, give the network two heads on top of the same base (for example after the global average pooling layer):

- a classification head that outputs one logit per class, trained with the cross-entropy loss;
- a localization head, a dense layer with four outputs, trained with a regression loss such as the mean squared error (MSE).

The total loss is a weighted sum of the two. The training set needs a bounding box label for each image, which is often the costly part.

A weakness of plain MSE: a 10-pixel error counts the same for a huge box as for a tiny one. A common fix is to take the square root of the widths and heights (targets and predictions) before computing the MSE. Losses based on box overlap are another answer.

When images can contain several objects, or none, a detector also predicts an objectness score for each candidate box: the estimated probability that an object really is present there. It is a binary classification output (one unit with a sigmoid, trained with binary cross-entropy), separate from the class probabilities. "Is there an object?" and "which class is it?" are best answered separately; adding a "no object" class instead generally works less well.

Pages: 762-765, 768 (Classification and Localization; Object Detection)

### Choices
+ Localization is regression on four box numbers. Add a four-output head trained with a regression loss next to the classification head, and sum the two losses; objectness is the estimated probability that an object is present.
- Localization is classification of each pixel as object or background. Add a per-pixel softmax head and sum the losses; objectness is the estimated probability of the most likely class.
- Localization is regression on four box numbers. Replace the classification head by the four-output head and train it with cross-entropy; objectness is the overlap between the predicted and the target box.
- Localization is clustering of the feature map into regions. Add an unsupervised head trained without box labels; objectness is the share of the image that the predicted box covers.

## 10. What is the IoU of two bounding boxes, and why train box regression with a GIoU or CIoU loss rather than with IoU itself?

The intersection over union (IoU, also called the Jaccard index) measures how well a predicted box P matches a target box T:

```math
IoU = |P ∩ T| / |P ∪ T|
```

|P ∩ T| is the area where the two boxes overlap and |P ∪ T| is the area covered by either. It ranges from 0 (no overlap) to 1 (perfect match), and it is the usual metric for evaluating predicted boxes.

Figure: iou_giou.svg | Left: IoU is the overlap area divided by the union area. Right: with no overlap, IoU is 0 however far apart the boxes are, but GIoU still changes with the distance

As a training loss, IoU has a flaw: whenever the boxes do not overlap, it is 0 regardless of how far apart they are. The gradient is then 0 too, so gradient descent gets no signal for moving P toward T.

- Generalized IoU: take S, the smallest box that contains both P and T, and subtract the fraction of S covered by neither box.

```math
GIoU = IoU − |S − (P ∪ T)| / |S|
```

The farther apart the boxes, the bigger S and the lower the GIoU, so there is always a gradient pulling P toward T. The loss is 1 − GIoU.

- Complete IoU (CIoU) combines three factors: the IoU, the distance between the two centers (normalized by the length of S's diagonal), and how similar the aspect ratios are. The loss is 1 − CIoU. It generally converges faster and gives more accurate boxes than MSE or GIoU, and is becoming the default localization loss.

Pages: 765-766, 768 (Classification and Localization)

### Choices
- IoU is the overlap area divided by the target box's area; it is avoided as a loss because it is not differentiable, whereas GIoU and CIoU replace the areas with squared coordinate errors.
+ IoU is the overlap area divided by the union area; it is zero, with zero gradient, whenever the boxes do not overlap, whereas GIoU and CIoU also account for how far apart the boxes are.
- IoU is the union area divided by the overlap area; it grows without bound as the boxes separate, so GIoU and CIoU clip it to the range 0 to 1 to keep the gradients stable.
- IoU is the overlap area divided by the union area; it penalizes large boxes as much as small ones, so GIoU and CIoU take the square root of the widths and heights first.

## 112. How does a fully convolutional network detect objects across a large image in a single pass?

The slow way to detect several objects is to take a CNN trained to classify and locate one centered object, slide it across the image, and run it at every position. A fully convolutional network (FCN) gets the same predictions in one pass.

Start with a CNN trained on 224×224 images whose last convolutional layer outputs 7×7 feature maps (overall stride 32), followed by a dense layer giving 107 numbers: 102 class logits, 1 objectness score and 4 box coordinates. Replace that dense layer with a convolutional layer of 107 filters of size 7×7 with "valid" padding. On a 224×224 image, the 7×7 filter fits in exactly one position, so the output is 107 maps of size 1×1: the same numbers as before, computed with the same weights.

Now feed a 448×448 image. Nothing in a convolutional layer depends on the image size, so it runs. The last feature maps are 14×14, and the 7×7 filter fits in several positions:

```math
14 − 7 + 1 = 8 positions per row and per column  →  an 8 × 8 output grid
```

Each of the 64 cells holds the 107 predictions for one region of the image. It is exactly as if the original CNN had been slid across the image in 8 steps per row and 8 per column, but the lower layers' computations are shared instead of being repeated 64 times. Duplicate detections of the same object are then removed with non-max suppression. The same idea underlies You Only Look Once (YOLO).

Pages: 768-773 (Object Detection; Fully Convolutional Networks)

### Choices
- It crops the large image into overlapping 224×224 windows and runs the whole network once per window, then merges the 64 sets of predictions that result.
- It resizes the large image down to 224×224 so that the dense output layer fits, and predicts a single box and class for the most prominent object.
- Its dense layers are replaced by global average pooling, so a larger image still yields one set of predictions, which covers every object in the image at once.
+ Its dense layers are replaced by convolutional ones, so a larger image yields a grid of outputs, each cell holding the predictions for one region, with the lower layers computed only once.

## 113. How does YOLO (You Only Look Once) differ from the basic one-pass FCN detector?

YOLO is a fast, accurate object detection architecture that processes the image once and outputs a grid of predictions, like the FCN detector, with these differences:

- Responsibility by center: a grid cell only handles objects whose bounding box center lies inside that cell. The box's center coordinates are expressed relative to the cell, from (0, 0) at its top-left corner to (1, 1) at its bottom-right. The box's width and height may extend far beyond the cell.
- Two boxes per cell: each cell outputs two bounding boxes, each with its own objectness score, so two close objects whose centers fall in the same cell can both be detected.
- One class distribution per cell, not per box: each cell predicts class probabilities (20 for the PASCAL VOC classes). Together they form a coarse class probability map. Classes are assigned to boxes afterwards, by checking how well each box matches the regions of the map. Example: a person in front of a car, both centered in the same cell. The map has a large car region with a smaller person region inside it; the wide box matches the car region and the tall box the person region.

Later versions added, among other things, anchor priors (some box shapes are more likely than others for a class: people tend to have tall boxes, cars do not), more boxes per cell, and skip connections to recover spatial resolution lost in the CNN.

Pages: 774-776 (You Only Look Once)

### Choices
- A region proposal network first proposes boxes likely to contain an object, then a classifier is run on each proposed box, cropped from the CNN's output.
- Each grid cell handles every object that overlaps it, predicts one box with a class distribution of its own, and expresses the box coordinates relative to the whole image.
+ Each grid cell handles only objects whose box center falls in it, predicts two boxes with their own objectness scores, and predicts one class distribution per cell rather than per box.
- Each grid cell handles only objects that fit entirely inside it, predicts two class distributions and one box, and needs no postprocessing since duplicates cannot occur.

## 11. Explain non-max suppression: why object detectors need it, and how the algorithm works.

A detector that makes predictions at many locations (a CNN slid across the image, or a fully convolutional network that outputs a grid of boxes) typically finds the same object several times, at slightly different positions. Non-max suppression (NMS) is the postprocessing step that keeps only the best box for each object. It relies on two things defined elsewhere: the objectness score (the estimated probability that a box really contains an object) and the IoU (overlap area of two boxes divided by the area of their union).

1. Discard every box whose objectness score is below a threshold: the model believes there is no object there.
2. Take the remaining box with the highest objectness score, keep it, and discard all the other remaining boxes that overlap it a lot (for example, IoU greater than 0.6). Those are assumed to be duplicate detections of the same object.
3. Repeat step 2 with the highest-scoring box that has been neither kept nor discarded, until none are left.

Figure: non_max_suppression.svg | Low-score boxes are dropped first; then, around each object, the highest-scoring box suppresses the boxes that overlap it heavily

The IoU threshold is a trade-off. Too high, and near-duplicates survive. Too low, and a genuine second object that overlaps the first one gets suppressed.

Pages: 770-771, 773 (Object Detection; Fully Convolutional Networks)

### Choices
- Detectors miss small objects, so NMS repeatedly merges overlapping boxes into their average until every object is covered by exactly one enlarged box.
- Detectors output boxes of the wrong class, so NMS keeps, for each grid cell, only the class with the highest probability and discards the cell's other classes.
+ Detectors find the same object several times, so NMS drops low-objectness boxes, then repeatedly keeps the highest-scoring box and discards the others that overlap it heavily.
- Detectors find the same object several times, so NMS drops high-objectness boxes, then repeatedly keeps the lowest-scoring box and discards the others that do not overlap it.

## 114. What are precision and recall, and what is a precision/recall curve?
Type: foundation

Both describe a classifier's positive predictions, counted with true positives (TP: positives correctly detected), false positives (FP: negatives wrongly flagged as positive) and false negatives (FN: positives that were missed).

```math
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
```

- Precision is the accuracy of the positive predictions: of everything the model flagged, what fraction was right?
- Recall (also called sensitivity or the true positive rate) is the fraction of the actual positives that the model detected.

For an object detector, a positive prediction is a detected box. Precision asks how many of the detections are real objects; recall asks how many of the real objects were detected.

They pull against each other. A model usually outputs a score, and you flag everything above a threshold. Raise the threshold and you flag only the surest cases: precision tends to go up, recall goes down. Lower it and you catch more positives but with more false alarms. This is the precision/recall trade-off.

The precision/recall curve plots precision against recall as the threshold sweeps over all its values. It summarizes the whole trade-off, and it is the starting point for the average precision metric used in object detection. The curve is not always monotonic: precision can occasionally go up when recall increases, especially at low recall.

Pages: 202-203, 206, 777 (Confusion Matrices; The Precision/Recall Trade-Off; You Only Look Once)

### Choices
- Precision is TP / (TP + FN), the share of actual positives detected; recall is TP / (TP + FP), the share of positive predictions that are right; the curve plots both against the threshold.
+ Precision is TP / (TP + FP), the share of positive predictions that are right; recall is TP / (TP + FN), the share of actual positives detected; the curve plots one against the other as the threshold varies.
- Precision is the share of all predictions that are right; recall is the share of negatives correctly rejected; the curve plots the true positive rate against the false positive rate.
- Precision is TP / (TP + FP) and recall is TP / (TP + FN); raising the threshold increases both together, so the curve always rises from the bottom left to the top right.

## 12. How is mean average precision (mAP) computed for an object detector, and what do mAP@0.5 and COCO's mAP@[.50:.95] mean?

Start from the precision/recall curve (precision is the share of detections that are correct; recall is the share of real objects that are detected). One number is wanted to summarize it.

Average precision (AP), for one class: for each recall level r = 0, 0.1, 0.2, …, 1.0, take the maximum precision the model reaches at a recall of at least r, then average these 11 values.

Why the maximum at recall ≥ r: the curve sometimes rises. If the model has 90% precision at 10% recall but 96% precision at 20% recall, nobody would operate it at 10% recall: the 20% point is better on both counts. So the 10% level is credited with 96%.

Figure: average_precision.svg | The dashed line is the best precision available at each recall level or beyond; AP is the mean of its 11 values

Mean average precision (mAP): compute the AP for each class and average them.

For detection, what counts as a correct prediction also has to be defined. A detection with the right class but a box in the wrong place should not count. So a prediction is correct only if its class is right and its box overlaps the true box enough, measured by the IoU (overlap area divided by union area):

- mAP@0.5 (also AP50): the IoU must exceed 0.5. Used in the PASCAL VOC challenge.
- mAP@[.50:.95]: the mAP is computed at IoU thresholds 0.50, 0.55, …, 0.95 and the results are averaged. Used in COCO; it rewards tightly fitting boxes.

Pages: 777-778 (You Only Look Once)

### Choices
- AP is the precision at the single threshold where precision equals recall; mAP averages it over images; mAP@0.5 keeps only detections whose objectness score is above 0.5.
- AP is the mean IoU between predicted and true boxes for one class; mAP averages it over classes; mAP@0.5 discards the classes whose AP falls below 0.5.
+ AP averages, over recall levels 0 to 1, the best precision reachable at that recall or higher; mAP averages AP over classes; mAP@0.5 counts a detection as correct only if its IoU exceeds 0.5.
- AP averages, over recall levels 0 to 1, the lowest precision reached at that recall or lower; mAP averages AP over IoU thresholds; mAP@0.5 uses only half of the recall levels.

## 115. What is semantic segmentation, and how does it differ from object detection and from instance segmentation?
Type: foundation

Three tasks go beyond classifying a whole image, and they differ in what they output:

- Object detection: classify and localize multiple objects. The output is a set of bounding boxes, each with a class. A box is coarse: it includes background around the object.
- Semantic segmentation: classify every pixel according to the class of the object it belongs to (road, car, pedestrian, building). The output is a class label per pixel, so objects are outlined exactly. But different objects of the same class are not told apart: several bicycles side by side become one lump of "bicycle" pixels.
- Instance segmentation: like semantic segmentation, but each individual object gets its own mask, so every bicycle is separated from the others. Mask R-CNN does this by extending an object detector (Faster R-CNN) to produce, for each bounding box, a pixel mask of the object inside it.

Why segmentation is hard for a regular CNN: strided and pooling layers steadily reduce the spatial resolution, so by the top the network may know there is a person somewhere in the bottom left of the image, but not which pixels. Per-pixel output requires bringing that resolution back, by upsampling.

It is also a case where invariance is the wrong goal: if the image shifts by one pixel, the output should shift by one pixel too (equivariance).

Pages: 688, 710, 781-782, 787 (Deep Computer Vision Using Convolutional Neural Networks; Pooling Layers; Semantic Segmentation)

### Choices
- Semantic segmentation puts a bounding box and a class on each object; detection gives each pixel a class; instance segmentation gives the whole image a single class.
- Semantic segmentation gives each object of a class its own pixel mask; detection labels every pixel with a class; instance segmentation merges all objects of a class into one region.
+ Semantic segmentation gives every pixel a class without separating objects of the same class; detection outputs bounding boxes with classes; instance segmentation gives each individual object its own mask.
- Semantic segmentation gives every pixel a class and a separate identity per object; detection outputs one box per class; instance segmentation tracks each object across video frames.

## 13. How do transposed convolutions and skip connections help an FCN produce per-pixel predictions for semantic segmentation?

A pretrained CNN converted to a fully convolutional network (FCN) typically has an overall stride of 32 (the product of all its strides), so its final feature maps are 32 times smaller than the image: far too coarse to label individual pixels. The resolution has to be brought back up, which is called upsampling.

- Transposed convolutional layer: a trainable upsampling layer. It is equivalent to stretching the input by inserting empty rows and columns of zeros between its values, then applying a regular convolution.

Figure: transposed_conv.svg | A transposed convolution with stride 2: zeros are inserted between the input values, then a regular convolution fills in the enlarged grid

Here the stride sets how much the input is stretched, not the step of the filter, so a larger stride gives a larger output (the opposite of a regular convolution). Fixed methods such as bilinear interpolation work reasonably only up to ×4 or ×8; a transposed convolution can be initialized close to linear interpolation and then learns to do better.

- Skip connections: upsampling ×32 in one go is still imprecise, because the fine detail was lost in the lower layers' pooling. So the network adds back information from lower layers, which have higher resolution: upsample ×2 and add the output of a lower layer of that same resolution; upsample ×2 again and add the output of an even lower layer; finally upsample ×8. The total is still ×32, but the detail is recovered along the way.

Figure: fcn_upsampling.svg | Upsampling in stages, adding the outputs of lower, higher-resolution layers at each stage

Pages: 784, 786-787 (Semantic Segmentation)

### Choices
- Transposed convolutions shrink the feature maps with learned filters, a larger stride giving a smaller output; skip connections add the input image to the final prediction.
- Transposed convolutions enlarge each filter's receptive field by inserting zeros between its weights; skip connections let the gradient bypass the upsampling layers during training.
- Transposed convolutions swap the height and width of the feature maps; skip connections concatenate every layer's output, so the final layer sees all resolutions at once.
+ Transposed convolutions upsample the coarse feature maps with learned filters, a larger stride giving a larger output; skip connections add back higher-resolution outputs from lower layers.

## 116. What is a dilated (à-trous) convolution, and what is it for?

A dilated convolution, also called an à-trous convolution (French for "with holes"), is a regular convolution whose filter has been spread out by inserting zeros (holes) between its weights. The dilation rate says how far apart the weights are placed.

Example: the 1 × 3 filter [1, 2, 3] with a dilation rate of 4 behaves like the 1 × 9 filter [1, 0, 0, 0, 2, 0, 0, 0, 3]. It still has only three weights, but they now span nine input positions.

What it buys: a larger receptive field at no extra computational cost and with no extra parameters. Each neuron takes in a wider context without the layer having to use a bigger filter, more layers, or pooling and strides that would reduce the resolution. That makes it attractive when the output must keep fine spatial detail, as in semantic segmentation.

Do not confuse it with a transposed convolution. Both involve inserting zeros, but in different places:

- Dilated convolution: zeros are inserted between the filter's weights. The output is not enlarged; each output simply looks at a wider area.
- Transposed convolution: zeros are inserted between the input's values. The output is larger than the input: it is an upsampling layer.

In PyTorch it is not a separate layer: any convolutional layer becomes dilated by setting its dilation hyperparameter to 2 or more.

Pages: 786 (Semantic Segmentation)

### Choices
+ A convolution whose filter is spread out by inserting zeros between its weights, which enlarges the receptive field with no extra parameters or computation.
- A convolution whose input is stretched by inserting zeros between its values, which produces an output larger than the input and so acts as learned upsampling.
- A convolution applied with a stride larger than 1, which skips input positions and so shrinks the output while reducing computation and memory.
- A convolution whose filter is spread out by inserting extra trainable weights between the original ones, which enlarges the receptive field at a higher cost.

## 117. Your CNN makes predictions on single 1,024 × 1,024 images without trouble, but training it on the same GPU with batches of 32 crashes with an out-of-memory error at the first step. Why is training so much hungrier, and what are your options in order of effort?
Type: scenario

Why: memory is dominated by activations, not parameters. At inference, each layer's output can be freed as soon as the next layer is computed, so the peak is roughly two consecutive layers for one image. In training, backpropagation needs every activation from the forward pass, so all layers' outputs are held at once, and for every image in the batch. Moving from one image at inference to 32 in training multiplies the per-layer memory by 32, and holding all the layers instead of two multiplies it again.

A feel for the numbers: a single early layer with 64 feature maps at full resolution holds 64 × 1,024 × 1,024 values, about 268 MB per image in 32-bit floats, so about 8.6 GB for the batch, for that one layer.

Options, cheapest first:

1. Reduce the batch size (say to 8), and accumulate gradients over 4 batches before each weight update to keep some of the benefit of a batch of 32.
2. Use 16-bit floats instead of 32-bit, halving activation memory.
3. Reduce dimensionality early: a stride of 2 in the first layer divides every later feature map's area by 4.
4. Activation checkpointing: store only some activations and recompute the rest during the backward pass. No architecture change; more compute.
5. Remove layers, spread the model over several devices, or redesign with reversible layers (RevNets), which store no activations for about a third more compute.

Pages: 749-752 (GPU RAM Requirements: Inference Versus Training; Reversible Residual Networks (RevNets))

### Choices
- Training stores the gradients of the parameters, which take 32 times more room than the parameters themselves; switch to an optimizer without momentum to avoid storing them.
- Training keeps a copy of the weights per image so that each image can be updated independently; share the weights across the batch by enabling weight sharing in the convolutional layers.
+ Training must keep every layer's activations for all 32 images until the backward pass; reduce the batch size (accumulating gradients), use 16-bit floats, add stride early, or use activation checkpointing.
- Training applies data augmentation, which enlarges each image before the forward pass; turn augmentation off, or move it to the CPU, to bring memory back to the inference level.

## 118. Your flower detector draws three or four nearly identical boxes around every flower. Non-max suppression is on, with an IoU threshold of 0.95. A colleague suggests setting the threshold to 0.05 instead. What is going on, and is the suggestion sound?
Type: scenario

What is going on: non-max suppression (NMS) keeps the highest-scoring box, then discards the other boxes whose IoU with it exceeds the threshold. IoU is the overlap area divided by the union area, and 0.95 demands an almost pixel-perfect match. Duplicate detections of one flower overlap heavily but not that heavily: two boxes shifted by a tenth of their width have an IoU of about 0.8. So almost nothing gets suppressed and the duplicates survive.

Is 0.05 sound? No, it overcorrects. At 0.05, any box that barely touches a kept box is discarded. In a bouquet, neighboring flowers have boxes that overlap a little, so genuine second and third flowers would be thrown away, and recall would drop.

What to do:

1. Set the IoU threshold to a middle value. The book's example is 0.6: duplicates of the same object typically overlap more than that, while boxes of distinct neighboring objects typically overlap less.
2. Check the first step too: boxes with a low objectness score should be discarded before the overlap test. If the score threshold is very low, weak boxes clutter the output.
3. Tune both thresholds on a validation set, watching the mean average precision rather than eyeballing a few images.

The threshold is a trade-off: high values leave duplicates (hurting precision), low values delete real neighbors (hurting recall).

Pages: 770-771 (Object Detection)

### Choices
- At 0.95 NMS suppresses too many boxes, so the survivors are the duplicates; 0.05 is sound, because a low threshold only ever removes boxes that are exact copies of a kept box.
+ At 0.95 only near-identical boxes are suppressed, so duplicates survive; 0.05 would also delete real neighboring flowers whose boxes overlap slightly. Use a middle value such as 0.6.
- The duplicates come from the objectness threshold, not from the IoU threshold; the IoU threshold only affects training, so either value gives the same detections at inference.
- At 0.95 the boxes are compared by score rather than by overlap; 0.05 is sound, because it makes NMS keep only the single highest-scoring box in the whole image.

## 119. You train the localization head of a detector with the loss 1 − IoU. After many epochs the loss is still almost exactly 1 for most images and the predicted boxes have not moved from their starting positions. What is wrong and how do you fix it?
Type: scenario

What is wrong: for most images the predicted box P and the target box T do not overlap at all. Then the intersection is empty, IoU is 0, and the loss is exactly 1. More importantly, it is 1 whether P is one pixel away from T or on the other side of the image, so nudging P in any direction changes nothing. The loss is flat, its gradient is zero, and gradient descent has no signal. At the start of training the boxes are essentially random, so non-overlap is the common case, and the model is stuck from the first step. IoU is a good evaluation metric but a poor training loss.

Fixes:

1. Generalized IoU loss, 1 − GIoU. With S the smallest box enclosing both P and T, GIoU = IoU − |S − (P ∪ T)| / |S|. When the boxes are apart, the enclosing box is large and mostly empty, and it shrinks as P approaches T, so the loss decreases smoothly and provides a gradient.
2. Complete IoU loss, 1 − CIoU, which adds the distance between the box centers (relative to S's diagonal) and the similarity of the aspect ratios. It generally converges faster and gives more accurate boxes; it is becoming the default.
3. Or plain MSE on the box coordinates, ideally with square roots of widths and heights so small boxes are not neglected. Simple, and it always has a gradient.

Keep reporting IoU as the metric.

Pages: 765-766, 768 (Classification and Localization)

### Choices
- The learning rate is too high, so the boxes jump over the targets at every step; lower it by a factor of 10 and keep the 1 − IoU loss, which has a gradient everywhere.
- The IoU loss weights large boxes more than small ones, so the small targets are ignored; take the square root of the IoU before subtracting it from 1.
- The boxes overlap the targets too much, so the IoU saturates at 1 and its gradient vanishes; add an objectness score so that the saturated boxes are skipped.
+ The boxes do not overlap their targets, so the IoU is 0 with zero gradient wherever they move; use a GIoU or CIoU loss, which still changes with the distance between the boxes.

## 120. You fine-tune an ImageNet-pretrained ConvNeXt on 1,020 flower images (102 classes). You replace the output layer, leave every layer trainable from the start at the learning rate you would use to train from scratch, and feed images resized to 224 × 224 with pixels scaled to 0-1. Validation accuracy stalls near 35%. What went wrong?
Type: scenario

Training only a new head on frozen pretrained features should already give about 90% on this kind of dataset, so 35% means the pretrained knowledge is being damaged or bypassed. Two mistakes do that.

1. No freezing, and a high learning rate. The new output layer starts with random weights, so its first predictions are badly wrong and the error gradients are large. With every layer trainable, those gradients flow into the pretrained layers and, at a from-scratch learning rate, overwrite the carefully learned filters within a few steps. With only 10 images per class there is far too little data to relearn them. The fix is the two-phase recipe: freeze everything except the new head and train it for a few epochs; then unfreeze the pretrained layers and continue with the learning rate lowered, typically by a factor of 10. Optionally unfreeze gradually from the top, or give lower layers smaller learning rates.

2. Wrong preprocessing. The model was pretrained on images standardized per color channel with ImageNet's means and standard deviations. Feeding raw 0-1 pixels shifts and rescales every input, so the first layers see values unlike anything they were trained on and their features degrade. Use the transforms that ship with the pretrained weights, which resize and normalize exactly as in pretraining.

Once both are fixed, add training-time augmentation, applied before the normalization step, for a further gain.

Pages: 631-637, 755-760 (Reusing Pretrained Layers; Transfer Learning with PyTorch; Using TorchVision's Pretrained Models; Pretrained Models for Transfer Learning)

### Choices
- The dataset is too small for transfer learning, which needs at least 100 images per class; train a smaller CNN from scratch with heavy dropout instead.
- The output layer should have been kept, since its 1,000 ImageNet classes include flowers; map the 102 flower classes onto ImageNet classes and train only the lowest layers.
+ Training all layers at a high rate lets the random new head's large gradients wreck the pretrained weights, and the inputs lack the normalization used in pretraining; freeze first, lower the rate, use the model's transforms.
- Global average pooling discards the spatial layout that flowers need; replace it with a flatten layer and large dense layers, and raise the learning rate to train them.

## 121. Your semantic segmentation model takes a pretrained classification CNN (overall stride 32) and upsamples its final output ×32 in one step with bilinear interpolation. It finds the right classes in roughly the right places, but the masks are blobs with no fine boundaries. Why, and how do you improve it?
Type: scenario

Why: the classes are right because the top of the CNN holds strong semantic information. The boundaries are wrong because it holds almost no spatial detail. With an overall stride of 32, a 224 × 224 image is reduced to a 7 × 7 grid: each cell summarizes a 32 × 32 patch. The strided and pooling layers discarded where exactly things are; the network knows there is a person in the bottom left, not which pixels. Bilinear interpolation cannot invent the missing detail: it just smooths between the 49 cells, which gives blobs. It is only reasonable up to about ×4 or ×8.

Improvements, in the order the FCN paper adds them:

1. Replace the fixed interpolation with a transposed convolutional layer: it stretches its input by inserting zeros and applies a convolution, so the upsampling is learned. It can start out close to linear interpolation and improve during training. Better, but still too imprecise on its own, since the detail is simply absent from the 7 × 7 maps.
2. Add skip connections from lower layers, which still have high resolution. Upsample ×2 and add the output of the lower layer with that resolution (stride 16); upsample ×2 again and add an even lower layer's output (stride 8); then upsample ×8. The total is still ×32, but edges and fine structure come back from the layers where they were still present.

Also consider dilated convolutions in the upper layers, which widen the receptive field without reducing resolution.

Pages: 782, 784, 786-787 (Semantic Segmentation)

### Choices
- The CNN is too shallow to recognize the classes; add more strided layers on top to enlarge the receptive field, then upsample ×64 with the same bilinear interpolation.
+ The final feature maps are 32 times coarser than the image and interpolation cannot restore lost detail; use learned transposed convolutions in stages, adding skip connections from higher-resolution lower layers.
- Max pooling made the output equivariant to shifts, which blurs boundaries; replace every pooling layer with global average pooling to make the model invariant instead.
- The loss treats each pixel separately; add non-max suppression after the upsampling so that overlapping blobs are merged into one sharp mask per object.

## 122. To regularize a classifier of street-number digit photos, a colleague augments the training set with random horizontal flips, heavy white noise added to the pixels, and a ±3 pixel random shift, and applies the same random transformations to the validation set. Which choices are sound and which are not?
Type: scenario

Data augmentation should produce realistic variants that keep the label, with changes the model can learn to tolerate. Check each choice against that.

- Random horizontal flips: not sound here. A flip is fine for flowers or cars, but digits are asymmetrical: a mirrored 2 or 7 is not a valid digit, and such images will never appear at prediction time. The model wastes capacity on impossible inputs, and its features for real digits get muddled. The book makes the exception explicitly for text and other asymmetrical objects.
- Heavy white noise: not useful. The modifications should be learnable, and white noise is not: it has no structure to model. Real photos do not look like that either, so the variants are not realistic.
- Small random shifts: sound. A digit a few pixels to the side is still the same digit and is a realistic variation, so this teaches tolerance to position. Small rotations, slight resizing and changes of brightness or contrast (different lighting) would be sound for the same reason.
- Random transformations on the validation set: not sound as done. Augmentation is a training-time technique; the validation set should measure performance on real, unmodified images. The exception is test-time augmentation, which is deliberate: predict on several augmented versions of each image and combine the predictions.

If a pretrained model is used, apply the augmentations before its normalization step.

Pages: 723-725, 760 (AlexNet; Pretrained Models for Transfer Learning)

### Choices
- Flips and noise are sound, since any extra variety reduces overfitting; shifts are not, because convolutional layers are already invariant to translation and gain nothing from them.
- All three are sound for training; the only mistake is the validation set, which should receive stronger augmentation than the training set to give a pessimistic estimate.
- Only the white noise is sound, since it cannot change the label; flips and shifts both move the digit and so risk changing which digit the image shows.
+ Only the small shifts are sound: flips turn digits into invalid shapes, white noise is not a learnable or realistic variation, and validation images should not be randomly transformed.
