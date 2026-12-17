# Chapter 12 — Deep Computer Vision Using Convolutional Neural Networks

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. Answers below
are the author's, from the exercise solutions at the end of
`handson-mlp-main/12_deep_computer_vision_with_cnns.ipynb`, converted to
plain text for the flashcard app.

Revision notes: no book question was removed from this chapter (all seven
are technical). The "### Choices" block under each card (the multiple-choice
options) and the "Figure:" lines were written by Claude, not the author; the
figures are drawn by figures/make_figures.py. The answers themselves are
still the author's, unchanged. Foundation and scenario cards, numbered from
101, are in additional_exercises.md.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; see the book for the full text. Exercises 8 and 9 are
coding problems in coding_problems.md, with the author's solutions from the
same notebook. Exercise 10 is not a coding problem.

- 8. Build your own CNN from scratch and get the highest accuracy you can on
  MNIST.
- 9. Transfer learning: gather at least 100 images per class (or use the
  dataset from PyTorch's transfer learning tutorial), split it, build the
  input pipeline with preprocessing and optional augmentation, and fine-tune
  a pretrained model.
- 10. Go through PyTorch's object detection fine-tuning tutorial. No written
  solution; just follow the tutorial.

## 1. What are the advantages of a CNN over a fully connected DNN for image classification?

These are the main advantages of a CNN over a fully connected DNN for image classification:
- Because consecutive layers are only partially connected and because it heavily reuses its weights, a CNN has many fewer parameters than a fully connected DNN, which makes it much faster to train, reduces the risk of overfitting, and requires much less training data.
- When a CNN has learned a kernel that can detect a particular feature, it can detect that feature anywhere in the image. In contrast, when a DNN learns a feature in one location, it can detect it only in that particular location. Since images typically have very repetitive features, CNNs are able to generalize much better than DNNs for image processing tasks such as classification, using fewer training examples.
- Finally, a DNN has no prior knowledge of how pixels are organized; it does not know that nearby pixels are close. A CNN's architecture embeds this prior knowledge. Lower layers typically identify features in small areas of the images, while higher layers combine the lower-level features into larger features. This works well with most natural images, giving CNNs a decisive head start compared to DNNs.

Figure: convolution_window.svg | One small filter is slid over the whole image: few weights, reused at every position, each output looking only at nearby pixels

Pages: 690, 698 (The Architecture of the Visual Cortex; Convolutional Layers; Stacking Multiple Feature Maps)

### Choices
- Every neuron is connected to every pixel, so global patterns are captured from the first layer; this takes more parameters than a DNN but much less training data.
+ Partial connections and weight sharing mean far fewer parameters; a kernel learned in one place detects its feature anywhere in the image; and the architecture builds in the knowledge that nearby pixels are related.
- The convolutional filters are fixed, hand-designed edge detectors, so only the dense layers on top are trained; with so few trainable parameters the network cannot overfit.
- The output is invariant to any rotation or rescaling of the image by construction, so no data augmentation is needed; the parameter count is about the same as a DNN's.

## 2. Consider a CNN composed of three convolutional layers, each with 3 × 3 kernels, a stride of 2, and "same" padding. The lowest layer outputs 100 feature maps, the middle one outputs 200, and the top one outputs 400. The input images are RGB images of 200 × 300 pixels: a. What is the total number of parameters in the CNN? b. If we are using 32-bit floats, at least how much RAM will this network require when making a prediction for a single instance? c. What about when training on a mini-batch of 50 images?

Let's compute how many parameters the CNN has.
- Since its first convolutional layer has 3 × 3 kernels, and the input has three channels (red, green, and blue), each feature map has 3 × 3 × 3 weights, plus a bias term. That's 28 parameters per feature map. Since this first convolutional layer has 100 feature maps, it has a total of 2,800 parameters. The second convolutional layer has 3 × 3 kernels and its input is the set of 100 feature maps of the previous layer, so each feature map has 3 × 3 × 100 = 900 weights, plus a bias term. Since it has 200 feature maps, this layer has 901 × 200 = 180,200 parameters. Finally, the third and last convolutional layer also has 3 × 3 kernels, and its input is the set of 200 feature maps of the previous layers, so each feature map has 3 × 3 × 200 = 1,800 weights, plus a bias term. Since it has 400 feature maps, this layer has a total of 1,801 × 400 = 720,400 parameters. All in all, the CNN has 2,800 + 180,200 + 720,400 = 903,400 parameters.
- Now let's compute how much RAM this neural network will require (at least) when making a prediction for a single instance. First let's compute the feature map size for each layer. Since we are using a stride of 2 and "same" padding, the horizontal and vertical dimensions of the feature maps are divided by 2 at each layer (rounding up if necessary). So, as the input channels are 200 × 300 pixels, the first layer's feature maps are 100 × 150, the second layer's feature maps are 50 × 75, and the third layer's feature maps are 25 × 38. Since 32 bits is 4 bytes and the first convolutional layer has 100 feature maps, this first layer takes up 4 × 100 × 150 × 100 = 6 million bytes (6 MB). The second layer takes up 4 × 50 × 75 × 200 = 3 million bytes (3 MB). Finally, the third layer takes up 4 × 25 × 38 × 400 = 1,520,000 bytes (about 1.5 MB). However, once a layer has been computed, the memory occupied by the previous layer can be released, so if everything is well optimized, only 6 + 3 = 9 million bytes (9 MB) of RAM will be required (when the second layer has just been computed, but the memory occupied by the first layer has not been released yet). But wait, you also need to add the memory occupied by the CNN's parameters! We computed earlier that it has 903,400 parameters, each using up 4 bytes, so this adds 3,613,600 bytes (about 3.6 MB). The total RAM required is therefore (at least) 12,613,600 bytes (about 12.6 MB).
- Lastly, let's compute the minimum amount of RAM required when training the CNN on a mini-batch of 50 images. During training, backpropagation requires keeping all values computed during the forward pass until the reverse pass begins. So we must compute the total RAM required by all layers for a single instance and multiply that by 50. At this point, let's start counting in megabytes rather than bytes. We computed before that the three layers require respectively 6, 3, and 1.5 MB for each instance. That's a total of 10.5 MB per instance, so for 50 instances the total RAM required is 525 MB. Add to that the RAM required by the input images, which is 50 × 4 × 200 × 300 × 3 = 36 million bytes (36 MB), plus the RAM required for the model parameters, which is about 3.6 MB (computed earlier), plus some RAM for the gradients (we will neglect this since it can be released gradually as backpropagation goes down the layers during the reverse pass). We are up to a total of roughly 525 + 36 + 3.6 = 564.6 MB, and that's really an optimistic bare minimum.

Pages: 703-704, 749-750 (Implementing Convolutional Layers with PyTorch; GPU RAM Requirements: Inference Versus Training)

### Choices
- About 903,400 parameters; about 14.1 MB for one prediction (all three layers plus the parameters); about 705 MB to train on 50 images (50 times the single-prediction figure).
- About 7,000 parameters (nine weights and one bias per feature map); about 9 MB for one prediction (two consecutive layers); about 450 MB to train on 50 images (50 times that).
+ About 903,400 parameters; about 12.6 MB for one prediction (two consecutive layers plus the parameters); about 565 MB to train on 50 images (all layers kept, plus the inputs and parameters).
- About 903,400 parameters; about 3.6 MB for one prediction (only the parameters need storing); about 181 MB to train on 50 images (one copy of the parameters per image).

## 3. If your GPU runs out of memory while training a CNN, what are five things you could try to solve the problem?

If your GPU runs out of memory while training a CNN, here are five things you could try to solve the problem (other than purchasing a GPU with more RAM):
- Reduce the mini-batch size.
- Reduce dimensionality using a larger stride in one or more layers.
- Remove one or more layers.
- Use 16-bit floats instead of 32-bit floats.
- Distribute the CNN across multiple devices.

Pages: 750 (GPU RAM Requirements: Inference Versus Training)

### Choices
- Increase the mini-batch size, switch from "valid" to "same" padding, add more filters per layer, use 64-bit floats for precision, or replace the pooling layers with convolutional layers.
- Reduce the learning rate, add dropout after the convolutional layers, add batch norm after each layer, increase the weight decay, or stop training earlier.
- Reduce the mini-batch size, use a smaller stride in one or more layers, add layers, switch from 16-bit floats to 32-bit floats, or move the CNN onto a single device.
+ Reduce the mini-batch size, use a larger stride in one or more layers, remove one or more layers, use 16-bit floats instead of 32-bit floats, or distribute the CNN across multiple devices.

## 4. Why would you want to add a max pooling layer rather than a convolutional layer with the same stride?

A max pooling layer has no parameters at all, whereas a convolutional layer has quite a few (see the previous questions).

Figure: max_pooling.svg | Max pooling just keeps the largest value in each window: there is nothing to learn

Pages: 706 (Pooling Layers)

### Choices
+ A max pooling layer has no parameters at all, whereas a convolutional layer with the same stride has quite a few.
- A max pooling layer can change the number of feature maps cheaply, whereas a convolutional layer always outputs as many maps as it receives.
- A max pooling layer learns which value to keep in each window, whereas a strided convolutional layer applies weights that are fixed in advance.
- A max pooling layer preserves the exact position of every feature, whereas a strided convolutional layer always discards the spatial information.

## 5. Can you name the main innovations in AlexNet, as compared to LeNet-5? What about the main innovations in GoogLeNet, ResNet, SENet, Xception, EfficientNet, and ConvNeXt?

The main innovations in AlexNet compared to LeNet-5 are that it is much larger and deeper, and it stacks convolutional layers directly on top of each other, instead of stacking a pooling layer on top of each convolutional layer. The main innovation in GoogLeNet is the introduction of inception modules, which make it possible to have a much deeper net than previous CNN architectures, with fewer parameters. ResNet's main innovation is the introduction of skip connections, which make it possible to go well beyond 100 layers. Arguably, its simplicity and consistency are also rather innovative. SENet's main innovation was the idea of using an SE block (a two-layer dense network) after every inception module in an inception network or every residual unit in a ResNet to recalibrate the relative importance of feature maps. Xception's main innovation was the use of depthwise separable convolutional layers, which look at spatial patterns and depthwise patterns separately. EfficientNet's main innovation was the compound scaling method, to efficiently scale a model to a larger compute budget. Lastly, ConvNeXt's main innovation was to modernize CNN architectures based on techniques used with Vision Transformers.

Figure: inception_module.svg | GoogLeNet's inception module: parallel convolutions at several scales, with 1 × 1 bottlenecks, concatenated along the depth

Figure: residual_unit.svg | ResNet's residual unit: the input skips over the layers and is added to their output

Pages: 721, 726, 731, 736, 740-741, 745-746 (AlexNet; GoogLeNet; ResNet; Xception; SENet; Other Noteworthy Architectures)

### Choices
- AlexNet: skip connections. GoogLeNet: depthwise separable layers. ResNet: inception modules. SENet: compound scaling. Xception: SE blocks. EfficientNet: stacking convolutions directly. ConvNeXt: much larger and deeper.
- AlexNet: inception modules. GoogLeNet: larger and deeper, convolutions stacked directly. ResNet: SE blocks. SENet: skip connections. Xception: compound scaling. EfficientNet: depthwise separable layers. ConvNeXt: transformer-inspired tweaks.
+ AlexNet: larger and deeper, convolutions stacked directly. GoogLeNet: inception modules. ResNet: skip connections. SENet: SE blocks. Xception: depthwise separable layers. EfficientNet: compound scaling. ConvNeXt: transformer-inspired tweaks.
- AlexNet: larger and deeper, convolutions stacked directly. GoogLeNet: skip connections. ResNet: inception modules. SENet: depthwise separable layers. Xception: SE blocks. EfficientNet: transformer-inspired tweaks. ConvNeXt: compound scaling.

## 6. What is a fully convolutional network? How can you convert a dense layer into a convolutional layer?

Fully convolutional networks are neural networks composed exclusively of convolutional and pooling layers. FCNs can efficiently process images of any width and height (at least above the minimum size). They are most useful for object detection and semantic segmentation because they only need to look at the image once (instead of having to run a CNN multiple times on different parts of the image). If you have a CNN with some dense layers on top, you can convert these dense layers to convolutional layers to create an FCN: just replace the lowest dense layer with a convolutional layer with a kernel size equal to the layer's input size, with one filter per neuron in the dense layer, and using "valid" padding. Generally the stride should be 1, but you can set it to a higher value if you want. The activation function should be the same as the dense layer's. The other dense layers should be converted the same way, but using 1 × 1 filters. It is actually possible to convert a trained CNN this way by appropriately reshaping the dense layers' weight matrices.

Pages: 771-773 (Fully Convolutional Networks)

### Choices
- A network in which each layer receives the outputs of all the layers before it in its block. Convert a dense layer by concatenating its inputs with its outputs along the depth dimension.
- A network made only of convolutional and pooling layers, so it needs one fixed image size. Convert a dense layer into a convolutional layer with 1 × 1 kernels, one filter per input feature map, and "same" padding.
- A network whose convolutional layers are all followed by dense layers. Convert a dense layer into a convolutional layer by adding a global average pooling layer in front of it.
+ A network made only of convolutional and pooling layers, so it handles any image size. Convert a dense layer into a convolutional layer with a kernel the size of its input, one filter per neuron, and "valid" padding.

## 7. What is the main technical difficulty of semantic segmentation?

The main technical difficulty of semantic segmentation is the fact that a lot of the spatial information gets lost in a CNN as the signal flows through each layer, especially in pooling layers and layers with a stride greater than 1. This spatial information needs to be restored somehow to accurately predict the class of each pixel.

Figure: fcn_upsampling.svg | Resolution is lost on the way through the CNN and has to be restored by upsampling, helped by skip connections from higher-resolution layers

Pages: 782, 786 (Semantic Segmentation)

### Choices
- Objects of the same class have to be told apart from one another, so the network must count the instances and produce a separate mask for each one.
+ A lot of spatial information is lost as the signal flows through the CNN, especially in pooling and strided layers, and it must be restored to predict each pixel's class accurately.
- The same object is predicted many times at slightly different positions, so the duplicate predictions have to be found and removed in a postprocessing step.
- A lot of class information is lost as the signal flows through the CNN, especially in the 1 × 1 convolutional layers, and it must be restored to classify each pixel.
