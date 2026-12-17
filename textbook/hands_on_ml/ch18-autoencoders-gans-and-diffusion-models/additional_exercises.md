# Chapter 18 — Autoencoders, GANs, and Diffusion Models

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's end-of-chapter questions are in
exercises.md, with answers written by Claude, since the author hasn't
published any. The card that asked for code (6) moved to coding_problems.md,
so the numbering has a gap.

Revision: no card was removed from this file (none was non-technical), but the
code snippets were taken out of cards 1, 3 and 11, which now explain the idea
in words (card 11 no longer asks how to call the Diffusers library). New cards
are numbered from 101: foundation cards (marked Type: foundation) teach the
concepts the other cards rely on and sit just before the first card that needs
them, so card numbers are not in file order; scenario cards (Type: scenario)
are at the end. Every card has a Choices block for multiple-choice mode, and
some have figures made by figures/make_figures.py and math formula blocks. All
of it was written by Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. What is an autoencoder? Define encoder, decoder, codings and reconstruction loss.
Type: foundation

An autoencoder is a neural network trained to output a copy of its own input. No labels are needed: the target is the input itself, which is why it counts as unsupervised (or self-supervised) learning. It always has two parts:
- The encoder turns the input into an internal representation called the codings (or latent representation), usually a much shorter vector than the input.
- The decoder turns the codings back into an output of the same size as the input, called the reconstruction.

Figure: autoencoder_sandwich.svg | A stacked autoencoder for 28 × 28 images: encoder, codings, decoder

The reconstruction loss measures how different the reconstruction is from the input, typically with the mean squared error (MSE), and training minimizes it. Copying sounds trivial, so the network is constrained (a small coding layer, noisy inputs, a sparsity penalty), which forces it to find patterns in the data. The codings are the useful byproduct of learning to copy under a constraint.

Pages: 1116-1117, 1119-1122 (Autoencoders, GANs, and Diffusion Models; Efficient Data Representations)

### Choices
- A network trained to map inputs to human-provided labels; the encoder extracts features, the decoder is the classification head, and the loss is the cross-entropy.
- A pair of competing networks; the encoder produces fake inputs, the decoder judges whether they are real, and the reconstruction loss is the judge's error rate.
+ A network trained to reproduce its input: the encoder maps the input to codings, the decoder maps codings back to a reconstruction, and the loss penalizes their difference.
- A network trained to predict the next input from the previous ones; the encoder reads the past, the decoder writes the future, and the loss is the prediction error.

## 102. What does an undercomplete autoencoder learn if all its activations are linear and the loss is the MSE?

It ends up performing principal component analysis (PCA). PCA finds the low-dimensional flat subspace (a line, a plane, a hyperplane) that lies closest to the data, which is also the one that preserves the most variance, and projects the data onto it.

A linear encoder is a projection onto a lower-dimensional space, and a linear decoder maps it back. Minimizing the squared distance between the inputs and the reconstructions means finding the subspace closest to the training data, which is exactly PCA's objective. In the book's example, a 3 → 2 → 3 linear autoencoder trained on a 3D dataset finds the best 2D plane to project the data onto.

The point: an autoencoder is a generalization of PCA. Adding nonlinear activations and more layers lets it learn curved, more complex representations that PCA cannot.

Pages: 1122-1124 (Performing PCA with an Undercomplete Linear Autoencoder)

### Choices
- It performs k-means clustering: each coding unit becomes a cluster centroid and the encoder outputs the distance from the input to each centroid.
+ It performs PCA: gradient descent finds the lower-dimensional plane closest to the training data, preserving as much variance as possible.
- It learns the identity function: without nonlinear activations there is nothing to constrain it, so the codings are an exact copy of the inputs.
- It performs t-SNE: nearby training instances are kept close in the codings, while distant ones are pushed apart, which is ideal for visualization.

## 103. How is a convolutional autoencoder built, and what does the decoder use to grow the image back?

For images, dense autoencoders work poorly unless the images are tiny, so you use convolutional layers on both sides.

- The encoder is a regular convolutional neural network (CNN): convolutional layers and pooling layers that shrink the height and width while increasing the depth (the number of feature maps). For 28 × 28 Fashion MNIST images, the book's encoder goes 1 × 28 × 28 → 16 × 14 × 14 → 32 × 7 × 7 → 64 × 3 × 3, then down to a vector of 32 codings.
- The decoder does the reverse: it upscales the image and reduces the depth back to the original shape. For this it uses transposed convolutional layers, which are convolutions that increase the spatial size (with stride 2, each one roughly doubles the height and width). An alternative is an upsampling layer followed by a regular convolution.

The output layer uses a sigmoid so pixel values stay between 0 and 1.

Pages: 1137-1138 (Convolutional Autoencoders)

### Choices
- The encoder uses transposed convolutions to shrink the image and the decoder uses pooling layers to grow it back, with depth held constant throughout.
- Both encoder and decoder are stacks of dense layers, but the input image is first cut into patches that are embedded like tokens, as in a vision transformer.
- The encoder is a CNN and the decoder is a copy of the same CNN run on the codings, since convolution with padding can grow an image back by itself.
+ The encoder is a CNN that shrinks height and width while adding feature maps; the decoder reverses this with transposed convolutions (or upsampling plus convolutions).

## 1. How does a denoising autoencoder work, and how is the dropout version built?

You corrupt the inputs during training and train the autoencoder to reconstruct the original, clean inputs. The loss compares the output with the clean input, not with the noisy one. Since the network can't simply copy what it sees, it has to learn the structure of the data to fill in what the noise destroyed. That makes the task hard enough on its own, so the coding layer doesn't need to compress as much: it can even be as large as the input (overcomplete).

The corruption is either Gaussian noise added to the inputs or randomly switched-off inputs, as in dropout. The dropout version is a regular stacked autoencoder with one extra dropout layer applied to the encoder's inputs (e.g., zeroing each pixel with probability 0.5). Dropout is only active during training, so at inference time the inputs pass through untouched.

Besides feature learning and unsupervised pretraining, a trained denoising autoencoder can be used directly to clean up noisy images: it even guesses details missing from the input.

Pages: 1139-1141 (Denoising Autoencoders)

### Choices
- Noise is added to the codings rather than the inputs, and a latent loss pushes the codings toward a Gaussian distribution, so new images can be sampled.
+ Noise is added to the inputs (Gaussian noise or dropout on the input pixels) during training, and the network is trained to output the original clean inputs.
- A loss term penalizes active coding units, so each noisy input is represented by a few activations, which filters the noise out of the reconstruction.
- Noise is added to the inputs during training and the network is trained to reproduce those same noisy inputs, which makes its codings robust.

## 104. What is the Kullback–Leibler (KL) divergence?
Type: foundation

The KL divergence measures how different one probability distribution Q is from a reference distribution P. For discrete distributions:

```math
D_KL(P ‖ Q) = ∑ᵢ P(i) · log( P(i) / Q(i) )
```

P(i) and Q(i) are the probabilities the two distributions give to outcome i. Where both agree, the log of the ratio is 0, so nothing is added; where Q gives a low probability to something P considers likely, the term is large. The result is 0 when the distributions are identical and positive otherwise. It is not symmetric: D_KL(P ‖ Q) generally differs from D_KL(Q ‖ P), so it is not a true distance.

Example: P = (0.1, 0.9) and Q = (0.3, 0.7) give 0.1·log(0.1/0.3) + 0.9·log(0.9/0.7) ≈ 0.116 (natural logs).

In this chapter it is used as a loss term whenever a distribution must be pushed toward a target: a sparse autoencoder's activation rates toward a target sparsity, and a VAE's codings toward a standard Gaussian.

Pages: 1143-1144, 1150 (Sparse Autoencoders; Variational Autoencoders)

### Choices
+ A measure of how much a distribution Q differs from a reference P: the sum over outcomes of P(i)·log(P(i)/Q(i)), which is zero only when they are identical, and not symmetric.
- A symmetric distance between two distributions P and Q: the sum over outcomes of (P(i) − Q(i))², which is zero only when they are identical.
- A measure of how unpredictable a single distribution P is: minus the sum over outcomes of P(i)·log P(i), which is zero only when one outcome is certain.
- A measure of how well two variables move together: the average product of their deviations from their means, which is zero when they are unrelated.

## 2. What is a sparse autoencoder, and how does the KL-divergence sparsity loss work?

A sparse autoencoder adds a loss term that keeps most coding units inactive for any given input, so each input is represented by a few active units, which tend to become useful, fairly interpretable features. The coding layer is usually large (e.g., 256 units), with a sigmoid activation so codings lie between 0 and 1.

- Simple option: add the ℓ1 norm of the codings (the sum of their absolute values) to the loss, times a weight. Unlike ℓ2, it drives unneeded codings to 0 rather than shrinking them all a little.
- Often better: compute each coding unit's mean activation q over the batch (so batches can't be too small) and compare it with the target sparsity p (e.g., 0.1) using the KL divergence, summed over the units:

```math
D_KL(p ‖ q) = p · log(p / q) + (1 − p) · log((1 − p) / (1 − q))
```

Figure: sparsity_loss.svg | The KL divergence punishes a unit that is active too often far more steeply than the squared error does

Its gradients are much stronger than those of the squared error (p − q)². The total loss is the reconstruction loss plus the sparsity loss times a weight: too high a weight hurts reconstruction, while too low a weight lets the model ignore sparsity.

Pages: 1142-1144, 1146 (Sparse Autoencoders)

### Choices
- An autoencoder whose coding layer is very small; the KL loss compares the output pixels with the input pixels, with stronger gradients than the MSE.
- An autoencoder whose weights are mostly zero thanks to ℓ1 weight regularization; the KL loss measures how far the weight distribution is from a standard Gaussian.
+ An autoencoder penalized so that few coding units are active per input; the KL loss compares each unit's mean activation over the batch with a target sparsity such as 0.1.
- An autoencoder that randomly zeroes its inputs during training; the KL loss compares the fraction of dropped inputs with the target dropout rate such as 0.5.

## 105. What do N(μ, σ²), N(0, I) and "isotropic Gaussian noise" mean, and what is a latent space?
Type: foundation

N(μ, σ²) is the Gaussian (normal) distribution with mean μ and variance σ² (standard deviation σ): a bell curve centred on μ, with about 95% of samples within 2σ of it. You can get a sample by drawing ε from the standard Gaussian N(0, 1) and computing μ + σ·ε.

N(0, I) is the multidimensional version: every component has mean 0, and the covariance matrix is the identity matrix I, meaning each component has variance 1 and the components are independent. Samples form a round cloud around the origin. Isotropic noise means the same in every direction: each pixel (or coding) gets independent noise with the same mean and variance, written N(0, β·I) for variance β.

The latent space (or coding space) is the space the codings live in: each input becomes one point in it. Generative models are built so that points drawn from a simple distribution in latent space, usually N(0, I), decode into realistic outputs.

Pages: 1147-1148, 1170-1172 (Variational Autoencoders; Diffusion Models)

### Choices
- N(0, I) is a uniform distribution over the unit cube; isotropic noise is noise that shrinks over time; the latent space is the space of the model's weights.
- N(0, I) is a Gaussian whose components are perfectly correlated; isotropic noise is added to one pixel only; the latent space is the space of input images.
- N(0, I) is a Gaussian with mean 1 and zero variance; isotropic noise has a different variance per pixel; the latent space is the space of class labels.
+ N(0, I) is a Gaussian with independent components of mean 0 and variance 1; isotropic noise has the same variance for every component; the latent space is the space of codings.

## 3. How does a variational autoencoder's encoder produce codings, and what is the reparameterization trick?

A variational autoencoder (VAE) is a probabilistic autoencoder: its encoder doesn't output a coding directly. It outputs the parameters of a Gaussian distribution, a mean μ and a standard deviation σ for each coding dimension, and the coding is then sampled from N(μ, σ²). In practice the encoder outputs γ = log σ² (the log-variance) instead of σ, which is more numerically stable; then σ = exp(γ / 2). So a VAE's outputs are partly random even after training.

Problem: sampling is not a differentiable operation, so backpropagation could not reach the encoder. The reparameterization trick samples the noise separately:

```math
z = μ + σ ⊙ ε,    with ε ~ N(0, I)
```

Figure: vae_reparameterization.svg | The noise ε is an outside input, so z is a differentiable function of μ and σ

⊙ is the element-wise product. This is the same as sampling from N(μ, σ²), but the randomness is isolated in ε, and gradients flow back to the encoder through μ and σ. Once the VAE is trained, you generate new instances by sampling z from N(0, I) and passing it to the decoder.

Pages: 1147-1148, 1150-1152 (Variational Autoencoders)

### Choices
- The encoder outputs one fixed coding per input and noise is added to the input image; the trick is to compare the output with the clean image instead of the noisy one.
- The encoder outputs logits over k codes and one code is sampled; the trick is to add Gumbel noise and use a softmax instead of the argmax in the backward pass.
+ The encoder outputs a mean and a (log-)variance and the coding is sampled from that Gaussian; the trick is to compute z = μ + σ·ε with ε from N(0, I), so gradients reach μ and σ.
- The encoder outputs a mean and a variance and the coding is always the mean; the trick is to add ε from N(0, I) to the decoder's output so that generated images differ.

## 4. Write out a VAE's latent loss in terms of μ and γ = log σ², and explain what it does and how it's combined with the reconstruction loss.

```math
ℒ = −½ ∑ᵢ [ 1 + γᵢ − exp(γᵢ) − μᵢ² ]
```

The sum runs over the n coding dimensions; μᵢ and γᵢ are the mean and log-variance the encoder outputs for dimension i (so exp(γᵢ) = σᵢ²).

It's the KL divergence between the encoder's Gaussian N(μ, σ²) and the standard Gaussian N(0, I). Rewritten as ½ ∑ᵢ [μᵢ² + (exp(γᵢ) − γᵢ − 1)], the first part pulls the means toward 0, and the second is 0 only when γᵢ = 0, i.e., σᵢ = 1.

Figure: vae_latent_loss.svg | Both parts of the latent loss are bowls whose minimum is at μ = 0 and σ = 1

So the codings come to look like samples from N(0, I), which is what lets you generate new data by sampling from N(0, I) and decoding.

The total loss is the reconstruction loss (e.g., MSE) plus a weighted latent loss. Mind the scales: if the MSE is averaged over the pixels (784 for Fashion MNIST) while the latent loss is summed over coding dimensions, divide the latent loss by the number of pixels so the two terms are comparable.

Pages: 1150-1151, 1153 (Variational Autoencoders)

### Choices
- ℒ = ½ ∑ᵢ (μᵢ − γᵢ)²: the squared distance between means and log-variances; it replaces the reconstruction loss once the codings have become Gaussian.
- ℒ = ∑ᵢ [p·log(p/qᵢ) + (1 − p)·log((1 − p)/(1 − qᵢ))]: it keeps each coding's mean activation qᵢ near a target p, and is added to the reconstruction loss.
- ℒ = −½ ∑ᵢ [1 + γᵢ − exp(γᵢ) − μᵢ²]: it pushes each mean toward 1 and each variance toward 0 so that codings become deterministic, and is added to the reconstruction loss.
+ ℒ = −½ ∑ᵢ [1 + γᵢ − exp(γᵢ) − μᵢ²]: the KL divergence from N(0, I), pushing means toward 0 and variances toward 1; it is added, with a weight, to the reconstruction loss.

## 106. What is semantic interpolation, and why does it work better in a VAE's latent space than on pixels?

Semantic interpolation means blending two instances at the level of their codings instead of their pixels. Take two codings z₁ and z₂ (sampled, or obtained by encoding two images), compute intermediate points along the straight line between them, and decode each one:

```math
z(w) = (1 − w) · z₁ + w · z₂,    for w going from 0 to 1
```

The decoded sequence morphs gradually from one item into the other (say, a shirt slowly turning into a dress), with each intermediate image looking like a plausible item.

Interpolating pixels directly just overlays the two images, like a double exposure. It works in a VAE's latent space because the latent loss packs the codings into one continuous Gaussian cloud, and the sampling noise trains the decoder to handle whole neighbourhoods of points rather than isolated ones, so points between two codings still decode to something meaningful.

Pages: 1147, 1154-1155 (Variational Autoencoders; Generating Fashion MNIST Images)

### Choices
- Averaging the pixels of two images with weights going from 0 to 1, which works because nearby pixels of natural images are strongly correlated.
- Replacing each coding with the nearest vector of a trainable codebook, which works because the decoder has only ever seen those codebook vectors.
+ Decoding points on the line between two codings, which gives a gradual morph because the VAE's latent space is a continuous cloud the decoder handles everywhere.
- Encoding an image, adding Gaussian noise to its coding and decoding it, which works because the encoder's gradients are unbiased estimates.

## 5. How do discrete VAEs get gradients through the choice of discrete codes? Contrast Gumbel-softmax with VQ-VAE.

A discrete VAE (dVAE) encodes each input as d integer codes, each between 0 and k − 1 (k possible codes), instead of continuous numbers. That makes it a tokenizer for images. Picking a code is not differentiable, so it needs a trick:

- Gumbel-softmax: the encoder outputs logits (unnormalized scores) of shape [d, k], and the latent distribution is categorical. Adding Gumbel noise to the logits and taking the argmax is mathematically equivalent to categorical sampling; the backward pass replaces the argmax with a softmax, which is differentiable. So the forward pass sees one-hot codes and the backward pass sees softmax gradients. The logits are divided by a temperature before the softmax: the lower it is, the closer the softmax is to one-hot. It is usually reduced from 1 to about 0.1 during training.
- VQ-VAE (vector quantization): the encoder outputs d embeddings of size e, and each is replaced by the nearest of the k vectors in a trainable codebook of shape [k, e]; that vector's index is the code. The backward pass pretends this lookup is the identity function, so gradients go straight through it (the straight-through estimator). Training tends to be more stable.

Figure: vq_codebook.svg | VQ-VAE: each encoder embedding snaps to its nearest codebook vector, whose index is the code

Pages: 1155-1159 (Discrete Variational Autoencoders)

### Choices
- Both sample z = μ + σ·ε with Gaussian noise; Gumbel-softmax then rounds z to the nearest integer, while VQ-VAE clips z to the range 0 to k − 1.
+ Gumbel-softmax samples codes from logits (noise plus argmax) and backpropagates through a softmax; VQ-VAE snaps embeddings to the nearest codebook vector and passes gradients straight through.
- Gumbel-softmax snaps embeddings to the nearest codebook vector and passes gradients straight through; VQ-VAE samples codes from logits and backpropagates through a softmax.
- Neither needs gradients through the codes: the encoder is trained first with a sparsity loss, then frozen, and only the decoder learns from the reconstruction loss.

## 107. What does it mean to condition a generative model, and how does the two-stage discrete VAE plus transformer approach use it?
Type: foundation

Conditioning a generative model means giving it an extra input (a text description, a class label, another image) during training and generation, so that its output depends on that input. Without conditioning you get a random sample; with it you can guide what is generated.

The two-stage approach (the one the first DALL·E used):
1. Train a discrete VAE and use it to encode every training image as a sequence of integer codes, e.g., a 32 × 32 grid of codes flattened to 1,024 tokens.
2. Train a transformer on these sequences with next-token prediction, treating codes as tokens. The dVAE learns the vocabulary; the transformer learns the grammar, which fixes the large-scale inconsistencies a dVAE alone produces on big images.

To condition it, feed the image's text description to the transformer, for example as a prefix before the codes. After training, you supply a description, the transformer generates a matching sequence of codes, and the dVAE's decoder turns the codes into an image. Diffusion models are conditioned on text prompts or images in the same spirit.

Pages: 1159-1160, 1181 (Discrete Variational Autoencoders; Diffusion Models)

### Choices
- Conditioning means normalizing the inputs before training. The transformer first compresses each image into tokens, then the dVAE predicts the next token given the text.
- Conditioning means fine-tuning the model on a new dataset. The dVAE and the transformer are trained jointly on pixels, and the text is used only to pick the best sample.
+ Conditioning means feeding an extra input such as text that guides generation. The dVAE turns images into code sequences; a transformer learns to generate codes, given the text as a prefix.
- Conditioning means freezing part of the model during training. The dVAE generates the text description, and the transformer then decodes that description into pixels.

## 108. What are a zero-sum game and a Nash equilibrium, and what is a GAN's Nash equilibrium?
Type: foundation

A zero-sum game is one where the players' interests are exactly opposed: whatever one gains, the other loses. In a GAN, the generator succeeds precisely when the discriminator is fooled.

A Nash equilibrium is a state of a game where no player would be better off changing their own strategy, assuming the others keep theirs. Example: everyone driving on the left side of the road. No single driver gains by switching sides. Everyone driving on the right is another equilibrium, so a game can have several, and where you end up depends on the starting point and the dynamics.

The GAN paper showed that a GAN has a single Nash equilibrium: the generator produces perfectly realistic images, and the discriminator can only guess (it outputs 50% real, 50% fake for everything). Neither can improve alone. That is the state you hope training reaches, but nothing guarantees it will: the two networks can instead keep oscillating or collapse.

Pages: 1166 (The Difficulties of Training GANs)

### Choices
- A state where both players have maximized the same shared reward; for a GAN, it is when the generator and the discriminator both reach zero loss.
- A state where one player wins every round; for a GAN, it is when the discriminator rejects every fake image with total confidence.
- A state where the players stop receiving gradients; for a GAN, it is when the generator outputs the same image whatever its input coding.
+ A state where no player gains by changing strategy alone; for a GAN, it is when fakes are perfectly realistic and the discriminator can only guess 50/50.

## 7. How do experience replay and mini-batch discrimination help prevent mode collapse in GANs?

Mode collapse is when the generator's outputs gradually lose diversity: it finds a few kinds of images that fool the discriminator and produces only those. Part of the cause is that the discriminator only ever sees the current generator's fakes, so it forgets how to spot the others. Both techniques change what the discriminator gets to see:

- Experience replay: store the images the generator produces at each iteration in a replay buffer (gradually dropping the oldest), and train the discriminator on real images plus fakes sampled from that buffer, rather than only on the current generator's output. The discriminator is then less likely to overfit the latest generator's outputs, so the generator can't escape by simply hopping to another class.
- Mini-batch discrimination: measure how similar the images in a batch are to each other and give that statistic to the discriminator. A batch of fakes lacking diversity becomes easy to reject as a whole, so the generator is pushed to produce varied images.

Pages: 1166, 1169 (The Difficulties of Training GANs)

### Choices
- Replay retrains the generator on its own best past images; mini-batch discrimination trains a separate discriminator for each mini-batch, so no single one can be fooled.
+ Replay trains the discriminator on fakes drawn from a buffer of past generator outputs; mini-batch discrimination tells the discriminator how similar the images in a batch are.
- Replay stores real images so the generator can finally see them; mini-batch discrimination normalizes each batch of activations to zero mean and unit variance.
- Replay stores past transitions so the discriminator learns Q-values; mini-batch discrimination shrinks the batch size so the gradients are noisier and more diverse.

## 8. Explain the DDPM forward (noising) process and its closed-form shortcut.

A denoising diffusion probabilistic model (DDPM) is trained on images that have been progressively drowned in noise. Starting from a training image x₀, each step t scales the image by √(1 − βₜ) and adds Gaussian noise of mean 0 and variance βₜ, independently for every pixel (isotropic noise):

```math
q(xₜ | xₜ₋₁) = N( √(1 − βₜ) · xₜ₋₁ ,  βₜ · I )
```

Read: given the previous image, xₜ is Gaussian, centred on the slightly shrunk previous image, with variance βₜ per pixel. The scaling drives the mean to 0, and since each step maps the variance v to (1 − βₜ)·v + βₜ, the variance converges to 1. After the last step T (1,000 to 4,000), x_T is essentially pure N(0, I) noise.

A sum of independent Gaussians is Gaussian, so you can jump straight to any step. With αₜ = 1 − βₜ and ᾱₜ = α₁ × α₂ × … × αₜ:

```math
q(xₜ | x₀) = N( √ᾱₜ · x₀ ,  (1 − ᾱₜ) · I )
xₜ = √ᾱₜ · x₀ + √(1 − ᾱₜ) · ε,    with ε ~ N(0, I)
```

ᾱₜ is the fraction of the variance that still comes from the original image. The variance schedule is the choice of βₜ; the improved DDPM uses a cosine schedule that makes ᾱₜ fall smoothly from 1 to 0.

Figure: diffusion_schedule.svg | Cosine schedule: the image's share ᾱₜ fades from 1 to 0 while the per-step noise βₜ grows

Pages: 1170-1174 (Diffusion Models)

### Choices
- Each step subtracts the noise predicted by the model, and the shortcut jumps from step t to any earlier step p by first estimating the clean image.
- Each step adds Gaussian noise of variance βₜ without rescaling, so the pixel variance grows without bound, and the shortcut is xₜ = x₀ + t·βₜ·ε.
+ Each step shrinks the image by √(1 − βₜ) and adds Gaussian noise of variance βₜ, and the shortcut is xₜ = √ᾱₜ·x₀ + √(1 − ᾱₜ)·ε in one shot.
- Each step blurs the image with a Gaussian filter of width βₜ, and the shortcut applies a single wider blur of width ᾱₜ to the original image.

## 109. What is a U-Net, and why does a diffusion model use one?
Type: foundation

A U-Net is a convolutional neural network whose output is an image of the same size as its input. It has two halves:
- A downsampling half that gradually shrinks the image (while adding feature maps), so deeper layers see large-scale structure.
- An upsampling half that gradually grows it back to full size.
- Skip connections that cross over from each level of the downsampling half to the level of the same resolution in the upsampling half, so fine details lost by shrinking can be put back.

Figure: unet.svg | A U-Net: shrink, grow back, with skip connections between levels of equal resolution

A diffusion model must take a noisy image and output a tensor of the same shape (the noise it predicts for every pixel), using both global context and pixel-level detail, which is exactly what this architecture provides. The DDPM version also receives the time step t, encoded with a fixed sinusoidal encoding (as for positions in the original Transformer) and fed in at every level, and uses multi-head attention layers at some levels. The book stresses that other architectures would work too.

Pages: 1176 (Diffusion Models)

### Choices
- A recurrent network that reads the image one pixel row at a time, used because denoising has to proceed sequentially from the top row to the bottom row.
- A CNN that shrinks the image down to a single vector of class scores, used because the diffusion model must classify each image as noisy or clean.
- A pair of networks, a generator and a discriminator joined by skip connections, used because diffusion training is an adversarial game between them.
+ A CNN that downsamples then upsamples back to the input size, with skip connections between matching levels, used because the model must output per-pixel predicted noise.

## 9. How is a DDPM trained, what exactly does the model predict, and why?

Training pairs are built on the fly:
1. Take a training image x₀ (pixels rescaled to the range −1 to 1).
2. Pick a random time step t between 1 and T.
3. Sample noise ε from N(0, I), one value per pixel.
4. Noise the image in one shot: xₜ = √ᾱₜ·x₀ + √(1 − ᾱₜ)·ε, where ᾱₜ is the fraction of the image's variance left at step t.

The model's input is the pair (xₜ, t), and the target is the unscaled noise ε. The model, written ε_θ(xₜ, t) (θ stands for its parameters), outputs a tensor shaped like the image, and the loss compares predicted and actual noise:

```math
loss = distance( ε ,  ε_θ(xₜ, t) )
```

The distance can be the MSE; the DDPM authors found the MAE (mean absolute error) worked better, and the Huber loss works too. It is plain supervised regression, which is why training is so much more stable than a GAN's.

Why predict the noise rather than the clean image? Empirically it gave more stable training and better results, and since the noise is Gaussian, the theoretical KL-divergence objective reduces to a squared distance between means.

Pages: 1175-1177 (Diffusion Models)

### Choices
- Fully noised images x_T go in and the model is trained to output the original image x₀ in one step, with a discriminator judging whether the result looks real.
- An image noised to step t goes in with t, and the model is trained to predict the next, noisier image xₜ₊₁, since adding noise is easier to learn than removing it.
+ An image noised to a random step t goes in together with t, and the model is trained by regression to predict the noise ε that was added, which proved more stable.
- An image noised to a random step t goes in, and the model is trained to predict the time step t itself, from which the amount of noise to remove is computed.

## 10. How do you generate images with a trained DDPM, and how does DDIM make it faster?

Start from pure noise x_T sampled from N(0, I) and apply the reverse step for t = T, …, 1:

```math
xₜ₋₁ = (1 / √αₜ) · ( xₜ − (βₜ / √(1 − ᾱₜ)) · ε_θ(xₜ, t) ) + √βₜ · z,    with z ~ N(0, I)
```

Here ε_θ is the trained noise predictor, βₜ the noise variance of step t, αₜ = 1 − βₜ, and ᾱₜ = α₁ × α₂ × … × αₜ. Each step removes the scaled predicted noise, rescales, and adds a little fresh noise z, so every run gives a different image. At one model call per step, thousands in total, it's slow.

DDIM (denoising diffusion implicit model) reuses the same trained model but can jump from step t to any earlier step p (e.g., 50 steps at a time). It first estimates the clean image, then re-noises it to level p:

```math
x̂₀ = ( xₜ − √(1 − ᾱₜ) · ε_θ(xₜ, t) ) / √ᾱₜ
xₚ = √ᾱₚ · x̂₀ + √(1 − ᾱₚ − σ²) · ε_θ(xₜ, t) + σ · z
σ² = η · ((1 − ᾱₚ) / (1 − ᾱₜ)) · βₜ
```

The hyperparameter η, from 0 to 1, sets how much fresh noise is used: η = 0 is fully deterministic, η = 1 behaves like DDPM. So 4,000 model calls can become 50 to 500, with no retraining.

Pages: 1177-1178 (Diffusion Models)

### Choices
- Start from a training image, add noise for T steps, then decode with the autoencoder; DDIM is faster because it runs the same steps in a smaller latent space.
- Start from pure noise and call the model once to get the image; DDIM is faster because it distills the model into a smaller network with fewer layers.
- Start from pure noise and remove predicted noise one step at a time; DDIM is faster because it retrains the model with a much smaller number of time steps T.
+ Start from pure noise and remove predicted noise one step at a time; DDIM is faster because it estimates the clean image and jumps many steps at once, with the same model.

## 11. What is a latent diffusion model, and why is it so much cheaper than diffusion on pixels?

A latent diffusion model runs the diffusion process in the compact latent space of a powerful autoencoder instead of in pixel space:
1. The autoencoder's encoder compresses each training image into a much smaller latent representation.
2. The diffusion model is trained to denoise these latents (noise is added to latents, and the model predicts it).
3. To generate, start from random noise in latent space, denoise it step by step, then use the autoencoder's decoder to turn the final latent into an image.

The denoiser works on much smaller tensors at every step, so training time and cost drop dramatically and generation is much faster, while image quality stays outstanding. The process can also be conditioned on a text prompt or an image, enabling text-to-image generation, inpainting (filling holes), and outpainting (extending an image beyond its borders).

Stable Diffusion is an open-source pretrained latent diffusion model; its turbo variant can even produce an image in a single denoising step.

Pages: 1180-1181 (Diffusion Models)

### Choices
- A diffusion model that skips most time steps by first estimating the clean image, which is cheaper because the same pixel-space model is called far fewer times.
+ A diffusion model that denoises the compact latents of an autoencoder rather than pixels, then decodes the result, which is cheaper because every step handles far smaller tensors.
- A diffusion model whose noise is added to the network's weights rather than the image, which is cheaper because the weights are updated only once per epoch.
- A diffusion model that replaces the denoiser with a GAN generator trained on latents, which is cheaper because an image needs just one forward pass.

## 110. You train an autoencoder with a 1,024-unit coding layer on 784-pixel images. The reconstruction loss drops to almost zero within a few epochs, but a classifier built on its codings does no better than one built on raw pixels. What happened, and what do you change?
Type: scenario

The autoencoder is overcomplete: its coding layer (1,024) is larger than its input (784), and nothing else constrains it. The easiest way to minimize the reconstruction loss is then to pass the pixels through unchanged, i.e., to learn the identity function. That gives a near-perfect loss and codings that are just the pixels in disguise, which explains why the classifier gains nothing. A low reconstruction loss never proves the codings are useful.

Fixes, all of which make copying impossible or costly:
1. Make it undercomplete: shrink the coding layer (e.g., to 32 units) so the data must be compressed.
2. Keep the large coding layer but corrupt the inputs (Gaussian noise or dropout) and reconstruct the clean ones: a denoising autoencoder.
3. Keep it large but add a sparsity loss so only a few coding units are active per input: a sparse autoencoder.

Then judge it by the downstream task (the classifier's validation accuracy), not by the reconstruction loss alone.

Pages: 1117, 1122, 1139, 1142 (Autoencoders, GANs, and Diffusion Models; Efficient Data Representations; Convolutional Autoencoders; Sparse Autoencoders)

### Choices
- The autoencoder underfits because the coding layer is too large to train in a few epochs; train much longer with a higher learning rate until the codings become useful.
- The autoencoder suffers from mode collapse, producing the same codings for every image; add experience replay so that it sees its earlier reconstructions again.
+ With codings larger than the inputs and no other constraint, it learned to copy the pixels; shrink the coding layer, or add input noise or a sparsity penalty.
- The codings are fine but the classifier is too weak to use 1,024 features; reduce them to 2 dimensions with t-SNE first, then train the classifier on those.

## 111. An autoencoder trained only on photos of defect-free parts has a reconstruction MSE of about 0.01 on held-out good parts. How do you turn it into a defect detector, and why does that work?
Type: scenario

Use the reconstruction loss as an anomaly score.

Why it works: the autoencoder only learned to compress and rebuild the patterns found in its training data. An image that doesn't look like the training images (it is out of distribution) can't be represented well by the codings, so its reconstruction is poor and its reconstruction loss is high. The book shows this by feeding MNIST digits to an autoencoder trained on Fashion MNIST: the reconstructions look nothing like the inputs.

Procedure:
1. For each new image, run it through the autoencoder and compute the MSE between the image and its reconstruction.
2. Define a threshold. Any image whose reconstruction loss exceeds it is flagged as an anomaly. Here good parts score about 0.01, so the threshold goes somewhat above the range seen on held-out good parts; if you have a few known defective images, check that they score above it and tune the threshold on them.

Note that this needs no labeled defects for training. One thing to watch: an autoencoder that is too powerful may also reconstruct defects well, which shrinks the gap.

Pages: 1129-1130 (Anomaly Detection Using Autoencoders)

### Choices
- Flag any image whose codings have a large ℓ1 norm, since defective parts activate more coding units than the sparsity target allows.
- Flag any image the discriminator scores below 0.5, since the autoencoder's decoder plays the role of a generator of defect-free parts.
- Flag any image whose reconstruction loss is unusually low, since defects are simpler than normal parts and are therefore easier to compress.
+ Flag any image whose reconstruction loss exceeds a threshold, since inputs unlike the training data are reconstructed poorly.

## 112. Your VAE reconstructs validation images sharply, but when you decode codings sampled from N(0, I) you get meaningless blobs. You notice the latent loss weight was set to 0.000001. What is going on?
Type: scenario

The VAE has effectively become a plain autoencoder, and a plain autoencoder is not a generative model.

Step by step:
1. A VAE's loss is the reconstruction loss plus a weighted latent loss. The latent loss is what pushes the encoder's Gaussians toward N(0, I): means near 0, standard deviations near 1.
2. With a weight of 0.000001, that term is negligible. The model is free to minimize reconstruction alone, and the best way is to spread the means far apart and shrink σ toward 0, so each image gets its own precise, almost noise-free spot in latent space. Hence the sharp reconstructions.
3. But now the codings of real images do not look like samples from N(0, I). A random draw from N(0, I) lands in a region the decoder was never trained on, so it decodes to garbage.

Fix: restore a meaningful weight, and check the scales. In the book the reconstruction loss is the MSE averaged over 784 pixels and the latent loss is summed over coding dimensions, then divided by 784, with a weight of 1. Expect slightly fuzzier reconstructions in exchange for a latent space you can sample from. You can verify by checking that the encoded means and variances are near 0 and 1.

Pages: 1147-1148, 1150, 1153-1154 (Variational Autoencoders; Generating Fashion MNIST Images)

### Choices
- The decoder has overfit the training set; the fix is to add dropout to the decoder, because the latent loss only matters for the encoder's training speed.
+ Without a meaningful latent loss, the codings of real images are not distributed like N(0, I), so random samples fall where the decoder was never trained; raise the weight.
- The reparameterization trick is blocking gradients to the encoder; the fix is to sample the codings directly from N(μ, σ²) instead of computing μ + σ·ε.
- The generator has suffered mode collapse; the fix is to train the discriminator on a replay buffer of past samples so that the outputs regain diversity.

## 113. You train a GAN on a clothing dataset with 10 classes. Around epoch 5 nearly every generated image is a sneaker; by epoch 9 they are nearly all shirts; later, bags. What is this, why does it happen, and what can you try?
Type: scenario

This is mode collapse: the generator's outputs lose diversity, and here it cycles across classes without becoming good at any.

Why it happens:
1. The generator happens to get slightly better at fooling the discriminator with sneakers, so the gradients encourage it to produce more sneakers. Gradually it forgets how to produce anything else.
2. The only fakes the discriminator now sees are sneakers, so it also forgets how to recognize fakes of other classes.
3. Eventually the discriminator learns to tell fake sneakers from real ones. The generator is forced to move to another class, say shirts, where the discriminator has become weak, and the cycle repeats.

What to try:
- Experience replay: keep a buffer of past generated images and train the discriminator on real images plus fakes from the buffer, so it doesn't overfit the current generator's output (it still remembers fake sneakers when the generator comes back to them).
- Mini-batch discrimination: give the discriminator a statistic of how similar the images in a batch are, so an all-sneaker batch is rejected outright.
- Expect to tune hyperparameters (GANs are very sensitive to them), or switch to a diffusion model, whose training is far more stable and whose outputs are more diverse.

Pages: 1166-1170 (The Difficulties of Training GANs)

### Choices
- It is the Nash equilibrium: the discriminator outputs 50% for everything, so the generator is free to choose any class; training is finished and can be stopped.
- It is overfitting: the generator has memorized a few training images of each class; add dropout to the generator and reduce the size of the coding vector.
- It is posterior drift: the latent loss weight is too high so all codings decode to one class; lower the weight and anneal the temperature from 1 to 0.1.
+ It is mode collapse: the generator keeps exploiting whichever class currently fools the discriminator; try experience replay or mini-batch discrimination.

## 114. Your trained DDPM (T = 4,000) makes good images, but each one needs 4,000 model calls and takes two minutes. You need it at least 10 times faster and cannot retrain this week. What do you do, and what would you do with more time?
Type: scenario

Without retraining: switch the sampler to DDIM.

1. DDPM generation must walk back one step at a time, from t = 4,000 to 0, with one model call per step. That's where the two minutes go.
2. DDIM uses exactly the same trained noise-prediction model, because its training procedure is identical to DDPM's. At step t it uses the predicted noise to estimate the clean image x̂₀, then re-noises that estimate to the level of any earlier step p, so it can jump, for example, 80 steps at a time.
3. With 50 steps instead of 4,000 you make 80 times fewer model calls; the book generates with 500 steps (8 times fewer) in a few seconds. Fewer steps trade away some quality, so try a few values.
4. Set η: 0 gives fully deterministic generation (the same starting noise always gives the same image), 1 behaves like DDPM. The book's function uses 0.85.

With more time: train a latent diffusion model. An autoencoder compresses images into a much smaller latent space, the diffusion runs there, and the decoder produces the final image, so every single step becomes much cheaper too. If speed matters more than anything, a GAN or a VAE generates in a single forward pass, at some cost in quality or diversity.

Pages: 1177-1181 (Diffusion Models)

### Choices
- Lower T from 4,000 to 400 at generation time with the same DDPM sampler; the variance schedule adapts automatically, so nothing else needs to change.
+ Sample with DDIM, which reuses the same trained model but jumps many time steps at once; later, move to latent diffusion so each step runs on small latents.
- Apply the closed-form forward shortcut xₜ = √ᾱₜ·x₀ + √(1 − ᾱₜ)·ε in reverse, which recovers x₀ from pure noise in a single model call without any loss of quality.
- Add experience replay to the sampler so that previously generated images are reused, and tie the U-Net's weights to halve the cost of every step.

## 115. You train a sparse autoencoder with the KL sparsity loss (target 0.1) and a large sparsity weight. Every coding unit's mean activation is 0.1 as wanted, but the reconstructions are blurry and nearly identical for all inputs. A colleague also suggests a batch size of 4 to save memory. What is wrong on both counts?
Type: scenario

Two separate problems.

The sparsity weight is too high. The total loss is the reconstruction loss plus the weight times the sparsity loss. With a large weight, the cheapest way to lower the total is to satisfy the sparsity target and neglect reconstruction. Note that the KL loss only constrains each unit's mean activation over the batch, so the network can cheat by outputting roughly 0.1 for every unit on every image: the means are perfect, but the codings carry almost no information about the input, hence near-identical blurry outputs. Lower the weight until reconstructions are good again while the mean activations stay near the target (the book uses a weight of 0.001). Go too low, though, and the model ignores sparsity and learns no interesting features.

The batch size of 4 is a bad idea here. The actual sparsity q of each unit is estimated as its mean activation over the training batch. With 4 images that estimate is extremely noisy, so the penalty pushes units around based on noise. The batch must be large enough for the mean to be accurate.

Pages: 1143, 1145-1146 (Sparse Autoencoders)

### Choices
- The weight is too low, so the model ignores sparsity and blurs everything; and a batch of 4 is fine, since sparsity is measured separately on each image.
- The target sparsity of 0.1 is too high and should be 0.9 for sharp images; and a batch of 4 only matters because batch normalization needs more samples.
+ The weight is too high, so sparsity is met at the expense of reconstruction; and the mean activation that defines sparsity can't be estimated reliably from 4 images.
- The coding layer is overcomplete, so it copies its inputs and blurs them; and a batch of 4 is preferable because noisier gradients help escape mode collapse.
