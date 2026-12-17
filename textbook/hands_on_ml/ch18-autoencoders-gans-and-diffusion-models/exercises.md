# Chapter 18 — Autoencoders, GANs, and Diffusion Models

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. The author
hasn't published solutions for this chapter yet (the exercise section of
`handson-mlp-main/18_autoencoders_gans_and_diffusion_models.ipynb` says it's
a work in progress), so the answers below were written by Claude from the
chapter text, not by the author. If the author publishes solutions later,
swap theirs in.

Revision: no card was removed from this file (all nine questions are technical).
Since the answers are ours, several were tightened or extended so they define
their terms. Every card now ends with a `### Choices` block (multiple-choice
mode), and some answers include figures (made by figures/make_figures.py) and
math formula blocks; all of these were written by Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; see the book for the full text. Each one is a coding
problem (or two) in coding_problems.md, scaled down to run in a minute or two.

- 10. Pretrain an image classifier with a denoising autoencoder (MNIST or
  CIFAR10): check the reconstructions and what activates each coding neuron,
  then reuse the encoder's lower layers in a classifier trained on only 500
  labeled images, with and without pretraining.
- 11. Train a variational autoencoder on an image dataset of your choice and
  generate new images.
- 12. Train a DCGAN on an image dataset of your choice and generate images;
  then add experience replay.
- 13. Train a diffusion model (e.g., on torchvision.datasets.Flowers102),
  then add the image class as an extra input so you can control what it
  generates.

## 1. What are the main tasks that autoencoders are used for?

An autoencoder is a neural network trained to reproduce its own inputs under some constraint, so it has to learn a compact or otherwise efficient internal representation (the codings). That one skill is used for several tasks:
- Dimensionality reduction: an undercomplete autoencoder compresses its inputs into compact codings. For visualization, a common strategy is to compress a large dataset this way first, then use another algorithm such as t-SNE to get down to 2D.
- Feature extraction: the codings act as learned feature detectors (sparse autoencoders often produce fairly interpretable ones).
- Unsupervised pretraining: train an autoencoder on plenty of unlabeled data, then reuse its lower layers in a model trained on the few labeled instances.
- Anomaly detection: an input unlike the training data (out of distribution) is poorly reconstructed, so a reconstruction loss above a chosen threshold flags an anomaly.
- Denoising: a denoising autoencoder can remove noise from images.
- Generating new data: generative autoencoders such as variational autoencoders (VAEs) produce new instances that look like the training data, and allow semantic interpolation between instances.
- Compact inputs for other models: discrete VAEs turn images into sequences of codes that a transformer can model (as in DALL·E), and latent diffusion models run the diffusion process in an autoencoder's small latent space.

Pages: 1116, 1129-1130, 1141, 1159 (Autoencoders, GANs, and Diffusion Models; Anomaly Detection Using Autoencoders; Visualizing the Fashion MNIST Dataset; Denoising Autoencoders; Discrete Variational Autoencoders)

### Choices
- Mostly supervised tasks: classifying images, regressing targets and ranking, since an autoencoder needs a labeled training set to learn which features of the input matter.
+ Dimensionality reduction, feature extraction, unsupervised pretraining, anomaly detection, denoising, and (for generative variants such as VAEs) generating new data.
- Telling real data from generated data, so that a second network can be trained to produce more and more convincing fake images.
- Only lossless compression: an autoencoder is useful when its outputs are exactly equal to its inputs, so it can replace algorithms such as ZIP.

## 2. Suppose you want to train a classifier, and you have plenty of unlabeled training data but only a few thousand labeled instances. How can autoencoders help? How would you proceed?

Autoencoders let you learn from all the unlabeled data: an autoencoder trained on it learns useful feature detectors, which the classifier can then reuse instead of having to learn every low-level feature from a few thousand labeled instances. This is called unsupervised pretraining. Here's how to proceed:
1. Train an autoencoder (e.g., a stacked, convolutional, or denoising autoencoder) on the whole training set, labeled and unlabeled instances alike, since it doesn't need labels. Check that it reconstructs held-out images reasonably well.
2. Build the classifier by reusing the autoencoder's encoder (its lower layers) and adding new layers on top, ending with an output layer suited to the classification task. The decoder is thrown away.
3. Train the classifier on the labeled instances. Since the new top layers start out random, freeze the reused layers at first (with very little labeled data, you may want to keep at least the lowest ones frozen), then consider unfreezing some of them and fine-tuning with a lower learning rate.
4. Compare the result with the same classifier trained from scratch on the labeled data only, to check that the pretraining actually helps.

Pages: 1133-1135 (Unsupervised Pretraining Using Stacked Autoencoders)

### Choices
- Train the autoencoder on the labeled instances only, then use its decoder to generate thousands of extra labeled images to enlarge the classifier's training set.
- Train a GAN on the unlabeled data and reuse its generator as the classifier's lower layers, since the generator has seen every real image during training.
+ Train an autoencoder on all the data (no labels needed), reuse its encoder as the classifier's lower layers, then train on the labeled instances, possibly with the reused layers frozen.
- Train the autoencoder on all the data, then reuse its decoder as the classifier's upper layers and train only the lower layers on the labeled instances.

## 3. If an autoencoder perfectly reconstructs the inputs, is it necessarily a good autoencoder? How can you evaluate the performance of an autoencoder?

No. A perfect reconstruction may just mean that the autoencoder found a way to copy its inputs without learning anything useful. An overcomplete autoencoder (coding layer at least as large as the input) with no other constraint can simply learn the identity function. Even with a tiny coding layer, a powerful enough encoder could learn to map each training instance to an arbitrary number, with the decoder learning the reverse mapping: the training data would be reconstructed perfectly, but the codings would be meaningless and the model would likely generalize poorly to new instances. Very poor reconstructions, on the other hand, clearly signal a bad autoencoder.

To evaluate an autoencoder:
- Measure its reconstruction loss (e.g., the mean squared error between the inputs and the outputs) on a validation or test set, and visually compare some inputs with their reconstructions. A high loss shows that the autoencoder is bad, but a low loss doesn't prove that it's good.
- Evaluate it on the task it was built for. For example, if it's used for unsupervised pretraining, measure the performance of the classifier that reuses its encoder; if it's used for anomaly detection, check how well it flags anomalies; and if it's a generative autoencoder, look at the quality and diversity of the instances it generates.

Pages: 1125, 1127-1129 (Stacked Autoencoders; Visualizing the Reconstructions)

### Choices
- Yes: the reconstruction loss is the training objective, so the lower it is on the training set, the better the codings are for any downstream task.
- No, because perfect reconstruction always means overfitting; you evaluate an autoencoder only by checking that its latent loss is close to zero.
- Yes, provided the autoencoder is undercomplete; overcomplete autoencoders are the only ones that can cheat, and they are evaluated with the discriminator's accuracy.
+ No: it may just be copying or memorizing its inputs. Check the reconstruction loss on held-out data, but above all measure performance on the task it's meant for.

## 4. What are undercomplete and overcomplete autoencoders? What is the main risk of an excessively undercomplete autoencoder? What about the main risk of an overcomplete autoencoder?

An undercomplete autoencoder has codings of lower dimensionality than its inputs (e.g., 32 codings for 784-pixel images). Since it can't just copy its inputs to its codings, it must compress the data, which pushes it to keep the most important features and discard the rest. An overcomplete autoencoder has a coding layer as large as its inputs, or even larger.

Figure: autoencoder_sandwich.svg | An undercomplete stacked autoencoder: 784 pixels squeezed through 32 codings

The main risk of an excessively undercomplete autoencoder is that its codings are too small to hold the information needed to reconstruct the inputs: the reconstructions become too lossy, and useful information is thrown away. That's why autoencoders are rarely used on their own to reduce data all the way down to 2 or 3 dimensions.

The main risk of an overcomplete autoencoder is that it just learns to copy its inputs to its outputs (the identity function) without learning any useful features. It therefore needs some other constraint to force it to learn useful representations, such as adding noise to the inputs (denoising autoencoder), penalizing active codings (sparse autoencoder), or the latent loss and sampling noise of a variational autoencoder.

Pages: 1122, 1130, 1139 (Efficient Data Representations; Visualizing the Fashion MNIST Dataset; Convolutional Autoencoders)

### Choices
- Undercomplete means fewer hidden layers than needed, so it underfits; overcomplete means too many hidden layers, so it overfits the training set and needs dropout.
+ Undercomplete: codings smaller than the inputs, at the risk of reconstructions that are too lossy. Overcomplete: codings as large or larger, at the risk of just copying the inputs.
- Undercomplete: codings smaller than the inputs, at the risk of learning the identity function. Overcomplete: codings larger than the inputs, at the risk of losing too much information.
- Undercomplete means trained on too little data, at the risk of memorizing it; overcomplete means trained on more data than needed, at the risk of very slow training.

## 5. How do you tie weights in a stacked autoencoder? What is the point of doing so?

You tie weights by making each decoder layer reuse the transposed weight matrix of the corresponding encoder layer instead of having its own weights. This requires a stacked autoencoder that's symmetrical around its coding layer. If it has N layers (not counting the input layer) and W_L is the weight matrix of layer L, with layer N/2 being the coding layer, then the decoder layers use:

```math
W_L = (W_(N−L+1))ᵀ    for L = N/2 + 1, …, N
```

For example, with N = 4 (784 → 128 → 32 → 128 → 784), layer 3 uses the transpose of layer 2's weights (32 → 128) and layer 4 uses the transpose of layer 1's weights (128 → 784). Only the weights are shared: each decoder layer keeps its own bias vector.

The point is to roughly halve the number of weights in the model, which makes training faster and reduces the risk of overfitting. On Fashion MNIST, the book's tied autoencoder even reached a lower reconstruction error than its untied counterpart, with about half the parameters.

Pages: 1135-1136 (Tying Weights)

### Choices
- Every layer of the encoder and the decoder shares one single weight matrix, which is applied repeatedly, to make the autoencoder behave like a recurrent network.
- Each decoder layer starts as a copy of its mirror encoder layer's weights and biases, then both are trained separately, which gives better initialization.
- Each encoder layer is frozen after pretraining and the decoder is trained alone, which halves the number of gradient computations and prevents the identity function.
+ Each decoder layer uses the transpose of its mirror encoder layer's weights (keeping its own biases), which halves the number of weights, speeding up training and limiting overfitting.

## 6. What is a generative model? Can you name a type of generative autoencoder?

A generative model is one that can produce new, random instances that resemble the training data, as if they had been drawn from the same distribution. For example, a generative model trained on pictures of faces can produce new, realistic faces of people who don't exist. Some can also be guided, for instance by conditioning them on a text description of the desired output.

The main type of generative autoencoder is the variational autoencoder (VAE). Instead of producing a coding directly, its encoder outputs a mean coding and a standard deviation (usually as the log of the variance), and the actual coding is sampled from that Gaussian distribution. Its cost function adds a latent loss to the reconstruction loss, pushing the codings to look like samples from a standard Gaussian distribution. So after training, you can generate a new instance simply by sampling a random coding from that Gaussian distribution and decoding it. Variants include discrete VAEs (whose codes follow a categorical distribution) and hierarchical VAEs. GANs and diffusion models are generative models too, but they aren't autoencoders.

Pages: 1116, 1147-1151 (Autoencoders, GANs, and Diffusion Models; Variational Autoencoders)

### Choices
- A model that learns the boundary between classes in order to label new instances; the sparse autoencoder is the main generative autoencoder.
- A model that can generate the missing labels of an unlabeled dataset; the denoising autoencoder is generative because it uses random noise during training.
+ A model that can produce new random instances resembling the training data; the variational autoencoder is generative: decode a coding sampled from a Gaussian.
- A model that reproduces its training instances exactly on request; the stacked autoencoder is generative because its decoder outputs images.

## 7. What is a GAN? Can you name a few tasks where GANs can shine?

A generative adversarial network (GAN) is composed of two neural networks with opposite goals. The generator turns a random coding (usually drawn from a Gaussian distribution) into data, usually an image, much like a VAE's decoder. The discriminator is a binary classifier: it's shown either a real image from the training set or a fake one from the generator, and it must tell which is which. Each training iteration has two phases:
1. Train the discriminator for one step on a batch of real images (labeled 1) plus as many fake images (labeled 0), with the binary cross-entropy loss. Only the discriminator's weights change.
2. Train the generator for one step: generate another batch of fakes, label them all 1 (real), and backpropagate through the frozen discriminator. Only the generator's weights change, in the direction that makes the discriminator say "real".

Figure: gan_two_phases.svg | One GAN training iteration: the discriminator's step, then the generator's

The generator never gets to see a real image: its only training signal is the gradient that flows back to it through the discriminator.

GANs can shine at increasing image resolution (super-resolution), colorizing images, advanced image editing such as replacing photobombers with a realistic background, turning rough sketches into photorealistic images, predicting the upcoming frames of a video, generating extra training data, and exposing weaknesses in other models. Diffusion models have largely replaced them for high-quality image generation, but GANs remain useful when generation must be very fast.

Pages: 1116-1117, 1160-1162 (Autoencoders, GANs, and Diffusion Models; Generative Adversarial Networks)

### Choices
- A model trained to remove a little noise at a time, so that repeated denoising of pure noise yields an image; it shines when image diversity matters more than speed.
+ A generator that turns random codings into fake data and a discriminator that tries to tell fake from real, trained against each other; good at super-resolution, colorization, image editing, fast generation.
- An encoder that maps images to a Gaussian over codings and a decoder that rebuilds them, trained with a reconstruction loss plus a latent loss; good at semantic interpolation.
- A generator and a discriminator trained jointly to minimize the same reconstruction loss on real images; good at anomaly detection, dimensionality reduction and unsupervised pretraining.

## 8. What are the main difficulties when training GANs?

The generator and the discriminator play a zero-sum game against each other (one's gain is the other's loss), which causes several difficulties:
- No guarantee of convergence: a GAN's only Nash equilibrium (a state where neither player would gain by changing its strategy alone) is reached when the generator's images are perfectly realistic, leaving the discriminator no better than a coin toss (50% real, 50% fake), yet there's no guarantee that training will ever get there.
- Mode collapse, the biggest difficulty: the generator's outputs gradually lose diversity. If it gets slightly better at producing, say, shoes, it produces more and more shoes and forgets everything else, while the discriminator, seeing only fake shoes, forgets how to spot other fakes. When the discriminator catches up, the generator moves to another class, and the GAN may keep cycling across a few classes without mastering any.
- Instability: as the two networks push against each other, their parameters can keep oscillating; training may go well for a while, then diverge for no apparent reason.
- Hyperparameter sensitivity: the dynamics depend on many factors, so getting the hyperparameters right can take a lot of tuning.

Pages: 1166-1169 (The Difficulties of Training GANs)

### Choices
- Generation is very slow because the generator must be run thousands of times per image, and the loss is a KL divergence that needs a carefully tuned variance schedule.
- The sampling step is not differentiable, so gradients cannot reach the generator without a reparameterization trick, and the images come out blurry because of the MSE loss.
+ Training may never reach the Nash equilibrium: mode collapse (outputs lose diversity), oscillating or diverging parameters, and great sensitivity to hyperparameters.
- The discriminator needs labeled images of every class, the generator overfits because it sees the real images too often, and both must share a single optimizer.

## 9. What are diffusion models good at? What is their main limitation?

A diffusion model is trained to denoise images a little at a time, so you can generate a brand-new image by starting from pure random noise and repeatedly denoising it.

Figure: forward_noising.svg | Training images are gradually drowned in noise; the model learns to run this in reverse

Diffusion models are good at generating high-quality, highly realistic images that are also more diverse than those produced by GANs, and they are much easier and more stable to train than GANs, since training is a simple regression task (predicting the noise that was added to an image) rather than an adversarial game. They are also easy to guide by conditioning them on text prompts or input images, which enables text-to-image generation, inpainting (filling holes in an image), and outpainting (extending an image beyond its borders).

Their main limitation is slow generation: the model must be run once per denoising step, so generating a single image with a DDPM (denoising diffusion probabilistic model) takes thousands of steps (e.g., 1,000 or 4,000), whereas a GAN or a VAE generates an image in a single forward pass. DDIM sampling (which skips many steps) and latent diffusion (which runs the process in a much smaller latent space) reduce this cost considerably, but GANs are still preferred when generation must be very fast.

Pages: 1117-1118, 1170, 1177, 1180-1181 (Autoencoders, GANs, and Diffusion Models; Diffusion Models)

### Choices
- They generate images in a single forward pass, much faster than GANs; their main limitation is unstable adversarial training that often ends in mode collapse.
- They generate sharp images from a compact Gaussian latent space; their main limitation is that the latent loss makes the images fuzzy and less diverse than a GAN's.
- They produce interpretable codings for feature extraction and pretraining; their main limitation is that they cannot be conditioned on text or on another image.
+ They generate diverse, high-quality images and train much more stably than GANs; their main limitation is slow generation, since each image takes many denoising steps.
