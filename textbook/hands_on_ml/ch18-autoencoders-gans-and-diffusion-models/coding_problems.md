# Chapter 18 — Autoencoders, GANs, and Diffusion Models

Coding problems for *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Problems 7 to 13 are the book's hands-on exercises 10 to 13,
with exercises 10, 12 and 13 split into two parts each; no book exercise was
left out. The author hasn't published solutions for this chapter yet, so every
solution here is ours, written from the chapter's code. Problem 4 used to be a
flashcard (additional card 6). Problems 1, 2, 3, 5 and 6 are ours and rebuild
the chapter's building blocks on small data. The book projects are scaled down
to run in a minute or two on one GPU: they use MNIST and Fashion MNIST, loaded
with Scikit-Learn's fetch_openml into a local datasets folder (about 50 MB,
downloaded on first use), because torchvision is not installed in the repo's
.venv, and they train small models for a few epochs. Exercise 13 suggests
torchvision's Flowers102; Fashion MNIST stands in for it here.

## 1. PCA with an undercomplete linear autoencoder
Source: ours
Solution: ours

The Starter builds 200 points in 3D that lie close to a 2D plane. Build an autoencoder with a single linear layer as the encoder (3 inputs, 2 outputs) and a single linear layer as the decoder (2 inputs, 3 outputs), no activation functions, and train it to reconstruct its inputs with the MSE loss: 2,000 full-batch steps of NAdam with learning rate 0.02. Print its reconstruction MSE next to the reconstruction MSE of Scikit-Learn's PCA with 2 components. Then show that the codings are the PCA projection up to a linear change of coordinates: fit a least-squares linear map (with an intercept) from the codings to the PCA coordinates and print the largest absolute error.

### Starter
```python
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA

rng = np.random.default_rng(42)
plane = rng.standard_normal((200, 2)) @ np.array([[1.0, 0.5, 0.2], [0.0, 0.8, -0.6]])
X_np = (plane + 0.1 * rng.standard_normal((200, 3))).astype(np.float32)
X = torch.from_numpy(X_np)
```

### Hints
1. Seed PyTorch, then create the encoder as a Linear layer from 3 to 2 and the decoder as a Linear layer from 2 to 3. Chain them with nn.Sequential. There is no activation anywhere: that is what makes it equivalent to PCA.
2. Create a NAdam optimizer over the autoencoder's parameters with learning rate 0.02, and an MSE loss.
3. Loop 2,000 times: compute the loss between the autoencoder's output for X and X itself (the inputs are the targets), zero the gradients, backpropagate, step.
4. Fit a PCA with 2 components on the NumPy data, then project the data and map it back with transform followed by inverse_transform to get PCA's reconstruction.
5. Print the autoencoder's MSE on X and the mean squared difference between PCA's reconstruction and the data.
6. Get the codings by running the encoder alone on X, detached and converted to NumPy. Get the PCA coordinates with transform.
7. Build a design matrix by appending a column of ones to the codings, and solve for the best linear map to the PCA coordinates with np.linalg.lstsq.
8. Print the largest absolute difference between the mapped codings and the PCA coordinates.

### Solution
An autoencoder with only linear layers and an MSE loss ends up projecting the data onto the same subspace as PCA: the plane that preserves the most variance. Its reconstruction error therefore converges to PCA's, which is the best any 2D linear projection can do. The codings themselves are not the principal components, though: nothing forces the autoencoder's two coding axes to be orthonormal or sorted by variance, so they are a rotated, stretched and shifted version of the PCA coordinates, which is why a linear map lines them up almost exactly.

```python
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA

rng = np.random.default_rng(42)
plane = rng.standard_normal((200, 2)) @ np.array([[1.0, 0.5, 0.2], [0.0, 0.8, -0.6]])
X_np = (plane + 0.1 * rng.standard_normal((200, 3))).astype(np.float32)
X = torch.from_numpy(X_np)

torch.manual_seed(42)
encoder = nn.Linear(3, 2)
decoder = nn.Linear(2, 3)
autoencoder = nn.Sequential(encoder, decoder)
optimizer = torch.optim.NAdam(autoencoder.parameters(), lr=0.02)
mse = nn.MSELoss()
for step in range(2000):
    loss = mse(autoencoder(X), X)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

pca = PCA(n_components=2).fit(X_np)
X_pca = pca.inverse_transform(pca.transform(X_np))
print(f"autoencoder reconstruction MSE: {mse(autoencoder(X), X).item():.5f}")
print(f"PCA reconstruction MSE:         {np.mean((X_pca - X_np) ** 2):.5f}")
codings = encoder(X).detach().numpy()
Z = pca.transform(X_np)  # the PCA coordinates of the same points
design = np.c_[codings, np.ones(len(codings))]
A, *_ = np.linalg.lstsq(design, Z, rcond=None)  # best linear map codings -> Z
print(f"largest error mapping the codings onto the PCA coordinates: "
      f"{np.abs(design @ A - Z).max():.4f}")
```

Expected output: autoencoder reconstruction MSE about 0.0039-0.0040, PCA reconstruction MSE 0.00393, and a largest mapping error of about 0.0001.

## 2. Sparse autoencoder with a KL-divergence sparsity loss
Source: ours
Solution: ours

Write kl_sparsity_loss(codings, target_sparsity=0.1), which takes a batch of codings in [0, 1] (shape [batch, units]) and returns the sparsity loss: the KL divergence between the target sparsity p and each unit's mean activation q over the batch, summed over the units. Check it on a 5 × 3 tensor full of 0.5 and print the result. Then write train_autoencoder(kl_weight): on Scikit-Learn's 8 × 8 digits (in the Starter, scaled to [0, 1]), train an autoencoder with encoder 64 → 32 (ReLU) → 48 (sigmoid) and decoder 48 → 32 (ReLU) → 64 (sigmoid) for 1,000 full-batch NAdam steps (learning rate 0.01, seed 42) on the loss MSE + kl_weight × sparsity loss, and return the final MSE and codings. Run it with kl_weight 0 and 0.01 and print, for each, the MSE, the mean activation of the codings and the fraction of activations below 0.1.

### Starter
```python
import torch
import torch.nn as nn
from sklearn.datasets import load_digits

X = torch.tensor(load_digits().data, dtype=torch.float32) / 16  # 1797 x 64, in [0, 1]
```

### Hints
1. In kl_sparsity_loss, turn the target sparsity p into a tensor.
2. Compute q, the actual sparsity: the mean of the codings over the batch dimension, one value per coding unit. Clamp it to stay a tiny epsilon away from 0 and 1 so the logs stay finite.
3. Apply the formula per unit: p × log(p / q) + (1 − p) × log((1 − p) / (1 − q)). Return the sum over the units.
4. In train_autoencoder, seed PyTorch, then build the encoder (Linear 64 to 32, ReLU, Linear 32 to 48, Sigmoid) and the decoder (Linear 48 to 32, ReLU, Linear 32 to 64, Sigmoid). The sigmoid on the coding layer keeps the codings in [0, 1], which the KL formula requires.
5. Create one NAdam optimizer over the parameters of both networks.
6. Loop 1,000 times: compute the codings from X, the reconstruction MSE between the decoder's output and X, and the total loss as MSE plus kl_weight times the sparsity loss of the codings. Zero the gradients, backpropagate, step.
7. Return the last MSE as a float and the last codings, detached.
8. Print the sparsity loss of a 5 × 3 tensor of 0.5: each of the 3 units has q = 0.5, far from p = 0.1.
9. Call train_autoencoder with kl_weight 0.0 and 0.01 and print the MSE, the codings' mean, and the fraction of codings below 0.1.

### Solution
A sparse autoencoder adds a loss term that keeps most coding units inactive for any given input, so each input is represented by a few active units. The KL version measures each coding unit's mean activation q over the batch and penalizes its distance from the target p with D_KL(p ‖ q) = p·log(p/q) + (1 − p)·log((1 − p)/(1 − q)), which has much stronger gradients than a squared error when q is far from p. Because q is a batch statistic, the batch must not be too small; here the batch is the whole dataset.

The weight is a trade-off: the sparse model reconstructs slightly worse, but its mean activation lands on the target and most activations are close to 0, whereas without the penalty the codings sit all over the [0, 1] range.

```python
import torch
import torch.nn as nn
from sklearn.datasets import load_digits

X = torch.tensor(load_digits().data, dtype=torch.float32) / 16  # 1797 x 64, in [0, 1]

def kl_sparsity_loss(codings, target_sparsity=0.1, eps=1e-8):
    p = torch.tensor(target_sparsity)
    q = codings.mean(dim=0).clamp(eps, 1 - eps)  # mean activation per unit
    kl_div = p * torch.log(p / q) + (1 - p) * torch.log((1 - p) / (1 - q))
    return kl_div.sum()

def train_autoencoder(kl_weight):
    torch.manual_seed(42)
    encoder = nn.Sequential(nn.Linear(64, 32), nn.ReLU(),
                            nn.Linear(32, 48), nn.Sigmoid())
    decoder = nn.Sequential(nn.Linear(48, 32), nn.ReLU(),
                            nn.Linear(32, 64), nn.Sigmoid())
    params = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.NAdam(params, lr=0.01)
    for step in range(1000):
        codings = encoder(X)
        mse = nn.functional.mse_loss(decoder(codings), X)
        loss = mse + kl_weight * kl_sparsity_loss(codings)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return mse.item(), codings.detach()

half = torch.full((5, 3), 0.5)
print(f"KL loss for codings all 0.5 (3 units): {kl_sparsity_loss(half).item():.4f}")
for kl_weight in (0.0, 0.01):
    mse, codings = train_autoencoder(kl_weight)
    print(f"kl_weight={kl_weight}: MSE={mse:.4f}, "
          f"mean activation={codings.mean().item():.3f}, "
          f"fraction of activations below 0.1: {(codings < 0.1).float().mean().item():.2f}")
```

Expected output: KL loss for the 0.5 tensor: 1.1042 (3 units × 0.368). With kl_weight=0.0: MSE about 0.014, mean activation about 0.38, about 37% of activations below 0.1. With kl_weight=0.01: MSE about 0.015, mean activation about 0.095, about 72% below 0.1.

## 3. VAE sampling and latent loss from scratch
Source: ours
Solution: ours

Write the two pieces that make a variational autoencoder variational. sample_codings(mean, logvar) samples codings from N(μ, σ²) using the reparameterization trick, where logvar is γ = log σ². latent_loss(mean, logvar) returns, for each instance, the KL divergence between the encoder's Gaussian and N(0, I), summed over the coding dimensions.

Check them as follows. With torch.manual_seed(42), create mean = torch.randn(4, 8) and logvar = torch.randn(4, 8), both with requires_grad=True. Print the 4 latent losses, and whether they match torch.distributions.kl_divergence between Normal(mean, std) and Normal(0, 1), summed over the last dimension. Print the latent loss for a mean and logvar of all zeros. Sample codings from mean and logvar, backpropagate their sum, and print whether mean and logvar received gradients. Finally draw 100,000 samples with mean 2 and logvar −2 and print their empirical mean and standard deviation.

### Starter
```python
import torch
```

### Hints
1. sample_codings: convert the log-variance to a standard deviation, σ = exp(γ / 2).
2. Sample noise ε from a standard normal with the same shape as σ (torch.randn_like) and return μ + ε × σ. The randomness lives in ε, so gradients can flow back through μ and σ.
3. latent_loss: apply −½ ∑ [1 + γ − exp(γ) − μ²], summing over the last dimension only so you get one value per instance.
4. Seed PyTorch and create the mean and logvar test tensors with requires_grad=True.
5. Compute the latent loss. For the reference, build a Normal distribution with the mean and exp(logvar / 2), a standard Normal, call torch.distributions.kl_divergence on the pair, and sum over the last dimension. Compare with torch.allclose.
6. Evaluate the latent loss on zero tensors: a Gaussian that already is N(0, I) should cost nothing.
7. Call sample_codings on the test tensors, sum the result, call backward, and check that the grad attributes of mean and logvar are no longer None.
8. For the last check, expand a mean of 2 and a logvar of −2 to 100,000 entries, sample, and print the sample mean and standard deviation.

### Solution
A VAE's encoder outputs the parameters of a Gaussian, a mean μ and (usually) the log-variance γ = log σ², and the coding is sampled from N(μ, σ²). Sampling isn't differentiable, so the reparameterization trick samples ε from N(0, I) instead and computes z = μ + σ ⊙ ε: the randomness is isolated in ε, and gradients flow back through μ and σ.

The latent loss ℒ = −½ ∑ᵢ [1 + γᵢ − exp(γᵢ) − μᵢ²] is the KL divergence between the encoder's Gaussian and the standard normal distribution. Rewritten as ½ ∑ᵢ [μᵢ² + (exp(γᵢ) − γᵢ − 1)], the first part pulls the means toward 0, and the second is 0 only when γᵢ = 0, i.e., σᵢ = 1. That is what makes the codings look like samples from N(0, I), so you can generate new data by sampling from N(0, I) and decoding. Predicting γ rather than σ is numerically more stable and needs no constraint to stay positive.

```python
import torch

def sample_codings(mean, logvar):
    std = torch.exp(0.5 * logvar)
    return mean + torch.randn_like(std) * std

def latent_loss(mean, logvar):
    return -0.5 * torch.sum(1 + logvar - logvar.exp() - mean.square(), dim=-1)

torch.manual_seed(42)
mean = torch.randn(4, 8, requires_grad=True)
logvar = torch.randn(4, 8, requires_grad=True)

ours = latent_loss(mean, logvar)
q = torch.distributions.Normal(mean, torch.exp(0.5 * logvar))
p = torch.distributions.Normal(0.0, 1.0)
reference = torch.distributions.kl_divergence(q, p).sum(dim=-1)
print("latent loss:", ours.detach().numpy().round(4))
print("matches torch.distributions:", torch.allclose(ours, reference, atol=1e-5))
print("loss at mean=0, logvar=0:", abs(latent_loss(torch.zeros(1, 8), torch.zeros(1, 8)).item()))

z = sample_codings(mean, logvar)
z.sum().backward()
print("gradient reaches mean:", mean.grad is not None, "| logvar:", logvar.grad is not None)

m, lv = torch.tensor([2.0]), torch.tensor([-2.0])  # std = exp(-1) ≈ 0.368
samples = sample_codings(m.expand(100_000), lv.expand(100_000))
print(f"sample mean {samples.mean().item():.3f}, sample std {samples.std().item():.3f}")
```

Expected output: latent loss [9.9769 7.8796 5.3503 6.4259], matches torch.distributions: True, loss at mean=0, logvar=0: 0.0, gradients reach both mean and logvar, sample mean about 2.00 and sample std about 0.37 (exp(−1) ≈ 0.368).

## 4. One GAN training iteration, on 2D points
Source: flashcard a6
Solution: ours

Train a tiny GAN whose real data are 2D points near the parabola y = x² for x in [−1, 1]. The Starter provides sample_real(n), a generator (4 random codings in, a 2D point out), a discriminator (a 2D point in, a probability of being real out, ending with a sigmoid), and parabola_error(), which returns the mean distance |y − x²| of 2,000 generated points and the standard deviation of their x coordinate. Write the training loop: 5,000 iterations with batch size 128, binary cross-entropy loss, and one Adam optimizer per network (learning rate 1e-3). Each iteration has two phases: train the discriminator on a real batch and a fake batch, then train the generator through the frozen discriminator. Print parabola_error() before training, and every 1,000 iterations print both losses and parabola_error().

### Starter
```python
import torch
import torch.nn as nn

torch.manual_seed(42)
codings_dim, batch_size = 4, 128

def sample_real(n):  # points near the parabola y = x², x in [-1, 1]
    x = torch.rand(n, 1) * 2 - 1
    return torch.cat([x, x ** 2 + 0.02 * torch.randn(n, 1)], dim=1)

generator = nn.Sequential(nn.Linear(codings_dim, 32), nn.ReLU(),
                          nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
discriminator = nn.Sequential(nn.Linear(2, 32), nn.ReLU(),
                              nn.Linear(32, 32), nn.ReLU(),
                              nn.Linear(32, 1), nn.Sigmoid())

def parabola_error(n=2000):  # mean distance |y - x²| of generated points
    with torch.no_grad():
        fake = generator(torch.randn(n, codings_dim))
    return (fake[:, 1] - fake[:, 0] ** 2).abs().mean().item(), fake[:, 0].std().item()
```

### Hints
1. Create the BCE loss (nn.BCELoss, since the discriminator already ends with a sigmoid), one Adam optimizer for the generator and one for the discriminator, and two label tensors of shape [batch_size, 1]: all ones (real) and all zeros (fake).
2. Print the parabola error before training, then loop over 5,000 iterations.
3. Phase 1: sample a batch of real points and a batch of Gaussian codings of shape [batch_size, codings_dim].
4. Generate fake points from the codings and detach them: in this phase no gradients should flow into the generator.
5. The discriminator loss is the BCE of its predictions on the real batch against the ones, plus the BCE of its predictions on the fake batch against the zeros.
6. Zero the discriminator optimizer's gradients, backpropagate the discriminator loss, and step that optimizer.
7. Phase 2: freeze the discriminator by turning off requires_grad on its parameters (requires_grad_(False) on the module).
8. Sample fresh codings, generate fakes (not detached this time), pass them through the discriminator, and compute the BCE against the ones: the fakes are deliberately labeled real.
9. Zero the generator optimizer's gradients, backpropagate the generator loss, and step the generator optimizer.
10. Unfreeze the discriminator again for the next iteration.
11. Every 1,000 iterations print the two losses and the parabola error.

### Solution
Each GAN training iteration has two phases, each with its own optimizer. In phase 1 the discriminator learns to output 1 for real instances and 0 for fakes; the fakes are detached so the generator gets no gradients. In phase 2 the generator is trained to make the discriminator say "real": the fakes are deliberately labeled 1, the discriminator is frozen, and only the generator's weights change. The generator never sees a real instance: all it learns from is the gradient flowing back through the discriminator.

The losses are not a progress bar: at equilibrium the discriminator can't tell real from fake and outputs about 0.5, giving a discriminator loss near 2·log 2 ≈ 1.39 and a generator loss near log 2 ≈ 0.69. The parabola error is what shows the generated points landing on the curve, and the x spread shows whether they cover it (the real x has a standard deviation of 0.58) or have collapsed onto part of it. The card this problem came from showed the two phases for images; the code is the same apart from the data.

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
codings_dim, batch_size = 4, 128

def sample_real(n):  # points near the parabola y = x², x in [-1, 1]
    x = torch.rand(n, 1) * 2 - 1
    return torch.cat([x, x ** 2 + 0.02 * torch.randn(n, 1)], dim=1)

generator = nn.Sequential(nn.Linear(codings_dim, 32), nn.ReLU(),
                          nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
discriminator = nn.Sequential(nn.Linear(2, 32), nn.ReLU(),
                              nn.Linear(32, 32), nn.ReLU(),
                              nn.Linear(32, 1), nn.Sigmoid())

def parabola_error(n=2000):  # mean distance |y - x²| of generated points
    with torch.no_grad():
        fake = generator(torch.randn(n, codings_dim))
    return (fake[:, 1] - fake[:, 0] ** 2).abs().mean().item(), fake[:, 0].std().item()

bce = nn.BCELoss()
g_opt = torch.optim.Adam(generator.parameters(), lr=1e-3)
d_opt = torch.optim.Adam(discriminator.parameters(), lr=1e-3)
ones = torch.ones(batch_size, 1)
zeros = torch.zeros(batch_size, 1)

print("before training: error %.3f, x std %.3f" % parabola_error())
for iteration in range(1, 5001):
    # Phase 1: train the discriminator (real -> 1, fake -> 0)
    real = sample_real(batch_size)
    z = torch.randn(batch_size, codings_dim)
    fake = generator(z).detach()  # no gradients for the generator
    d_loss = bce(discriminator(real), ones) + bce(discriminator(fake), zeros)
    d_opt.zero_grad()
    d_loss.backward()
    d_opt.step()
    # Phase 2: train the generator to make the discriminator say "real"
    discriminator.requires_grad_(False)  # freeze the discriminator
    z = torch.randn(batch_size, codings_dim)
    g_loss = bce(discriminator(generator(z)), ones)
    g_opt.zero_grad()
    g_loss.backward()
    g_opt.step()
    discriminator.requires_grad_(True)
    if iteration % 1000 == 0:
        err, x_std = parabola_error()
        print(f"iteration {iteration}: d_loss {d_loss.item():.3f}, "
              f"g_loss {g_loss.item():.3f}, error {err:.3f}, x std {x_std:.3f}")
```

Expected output: before training: error about 0.07 with an x std of only 0.04 (all points bunched together). During training the discriminator loss hovers around 1.2-1.4 and the generator loss around 0.65-0.8; the error drops to roughly 0.02-0.1 and the x std rises to roughly 0.4-0.6. The numbers oscillate from one printout to the next rather than converging smoothly, which is typical of GANs.

## 5. The DDPM forward process and its closed-form shortcut
Source: ours
Solution: ours

Write variance_schedule(T, s=0.008, max_beta=0.999), which returns three tensors of length T + 1 indexed by time step (alphas, betas, alpha_bars) for the cosine schedule: with f(t) = cos²(((t / T + s) / (1 + s)) × π / 2), ᾱₜ = f(t) / f(0) and βₜ = 1 − f(t) / f(t − 1), clipped to at most max_beta, with β₀ = 0 as padding so that index t means step t. Write forward_diffusion(x0, t, alpha_bars), which jumps straight to step t and returns (xt, eps), where eps is the noise that was used.

With torch.manual_seed(42) and T = 1000: print ᾱₜ at t = 0, 250, 500, 750 and 1000, and check that alpha_bars equals the cumulative product of alphas (use atol=1e-4). Then take x0 = 100,000 copies of the value 2.0 and t = 500, and print the mean and variance of xt three ways: from the shortcut, from applying the 500 single noising steps one after the other, and from the theory (√ᾱₜ × 2 and 1 − ᾱₜ).

### Starter
```python
import torch
```

### Hints
1. In variance_schedule, build the time grid 0, 1, ..., T as a tensor of T + 1 values with torch.linspace.
2. Compute f on that grid with the cosine formula, squared.
3. alpha_bars is f divided by its first element, so that it starts at exactly 1.
4. The betas for steps 1 to T are 1 minus the ratio of each f value to the previous one (f from index 1 on, divided by f up to the second-to-last). Clamp them to at most max_beta.
5. Prepend a zero to the betas so that the tensor can be indexed directly by the step number, compute alphas as 1 − betas, and return alphas, betas, alpha_bars.
6. In forward_diffusion, sample eps from a standard normal shaped like x0, then return √ᾱₜ × x0 + √(1 − ᾱₜ) × eps, along with eps.
7. Seed, build the schedule for T = 1000, print alpha_bars at the five requested steps, and compare alpha_bars with torch.cumprod of alphas using torch.allclose.
8. Create x0 as 100,000 values of 2.0 and apply the shortcut at t = 500. Print the mean and variance of the result.
9. For the slow way, start from a copy of x0 and loop over steps 1 to 500: each step replaces x with √αₜ × x plus √βₜ times fresh standard normal noise. Print the mean and variance.
10. Print the theoretical mean √ᾱ₅₀₀ × 2 and variance 1 − ᾱ₅₀₀. All three rows should agree to about two decimals.

### Solution
Starting from a training image x₀, each forward step t scales the image by √(1 − βₜ) and adds Gaussian noise of variance βₜ, independently for every pixel: q(xₜ | xₜ₋₁) = N(√(1 − βₜ)·xₜ₋₁, βₜ·I). The scaling drives the mean toward 0 while the variance converges to 1, so after the last step the image is essentially pure N(0, I) noise.

A sum of independent Gaussians is Gaussian, so you can jump straight to any step. With αₜ = 1 − βₜ and ᾱₜ = α₁·α₂·…·αₜ: xₜ = √ᾱₜ·x₀ + √(1 − ᾱₜ)·ε with ε ~ N(0, I). ᾱₜ is the fraction of the original image's variance that remains, and the cosine schedule makes it decay smoothly from 1 to 0. This shortcut is what makes training practical: a training pair for any step costs one line instead of t noising steps, and the experiment confirms both routes give the same distribution.

```python
import torch

def variance_schedule(T, s=0.008, max_beta=0.999):
    t = torch.linspace(0, T, T + 1)
    f = torch.cos((t / T + s) / (1 + s) * torch.pi / 2) ** 2
    alpha_bars = f / f[0]
    betas = (1 - f[1:] / f[:-1]).clamp(max=max_beta)
    betas = torch.cat([torch.zeros(1), betas])  # so that betas[t] is step t's
    return 1 - betas, betas, alpha_bars

def forward_diffusion(x0, t, alpha_bars):
    eps = torch.randn_like(x0)
    xt = alpha_bars[t].sqrt() * x0 + (1 - alpha_bars[t]).sqrt() * eps
    return xt, eps

torch.manual_seed(42)
T = 1000
alphas, betas, alpha_bars = variance_schedule(T)
print("alpha_bar at t = 0, 250, 500, 750, 1000:",
      [round(alpha_bars[t].item(), 4) for t in (0, 250, 500, 750, 1000)])
print("alpha_bars equals the running product of alphas:",
      torch.allclose(alpha_bars, torch.cumprod(alphas, dim=0), atol=1e-4))

x0 = torch.full((100_000,), 2.0)  # 100,000 copies of a "pixel" worth 2.0
t = 500
xt, eps = forward_diffusion(x0, t, alpha_bars)
print(f"shortcut:     mean {xt.mean().item():.3f}, var {xt.var().item():.3f}")
x = x0.clone()
for step in range(1, t + 1):  # the slow way: one noising step at a time
    x = alphas[step].sqrt() * x + betas[step].sqrt() * torch.randn_like(x)
print(f"step by step: mean {x.mean().item():.3f}, var {x.var().item():.3f}")
print(f"theory:       mean {(alpha_bars[t].sqrt() * 2).item():.3f}, "
      f"var {(1 - alpha_bars[t]).item():.3f}")
```

Expected output: alpha_bar at t = 0, 250, 500, 750, 1000: [1.0, 0.847, 0.4938, 0.1443, 0.0]; the cumulative-product check prints True; the shortcut, the step-by-step route and the theory all give a mean of about 1.41 and a variance of about 0.51.

## 6. Train and sample a DDPM on 2D points
Source: ours
Solution: ours

Build a complete diffusion model small enough to train on a CPU in seconds. The data (in the Starter) are 2,000 standardized 2D points from Scikit-Learn's two-moons dataset. Use T = 200 steps with the cosine variance schedule. The noise predictor is an MLP that takes 3 inputs (the 2 coordinates of xₜ and the time as t / T) and outputs the 2 components of the predicted noise, with two hidden layers of 128 ReLU units.

Train for 4,000 steps of Adam (learning rate 2e-3, batch size 256, MSE loss): each step picks random training points and random time steps from 1 to T, noises the points with the closed-form shortcut, and trains the model to predict the noise. Print the loss every 1,000 steps. Then generate 1,000 points with the DDPM reverse process, starting from pure noise. Print the fraction of generated points that lie within 0.1 of some training point, and the mean and standard deviation of the generated points, and draw a scatter plot of the training and generated points.

### Starter
```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.datasets import make_moons

torch.manual_seed(42)
X, _ = make_moons(n_samples=2000, noise=0.05, random_state=42)
X = torch.tensor(X, dtype=torch.float32)
X = (X - X.mean(dim=0)) / X.std(dim=0)  # roughly unit scale, like [-1, 1] pixels
```

### Hints
1. Build the cosine schedule for T = 200 as in the previous problem: a time grid of T + 1 values, f = cos² of the scaled grid, alpha_bars = f / f[0], betas = 1 − f[1:] / f[:-1] clamped at 0.999 with a zero prepended, and alphas = 1 − betas.
2. Create the MLP: Linear 3 to 128, ReLU, Linear 128 to 128, ReLU, Linear 128 to 2.
3. Write a helper predict_noise(xt, t) that concatenates xt with t / T (as a float column) along dim 1 and passes the result through the model.
4. Create an Adam optimizer, then loop over 4,000 training steps.
5. In each step, draw 256 random training points x0 and 256 random integer time steps between 1 and T inclusive.
6. Sample the noise eps from a standard normal shaped like x0, look up alpha_bars at those time steps (as a column so it broadcasts), and compute xt = √ᾱₜ × x0 + √(1 − ᾱₜ) × eps.
7. The loss is the MSE between the model's prediction for (xt, t) and eps. Zero the gradients, backpropagate, step, and print the loss every 1,000 steps.
8. Sampling, inside torch.no_grad(): start from 1,000 points of pure standard normal noise and loop t from T down to 1.
9. At each step draw fresh noise z shaped like the points, except at t = 1 where z is zero (the last step adds no noise).
10. Predict the noise for the current points at step t (a tensor filled with t), then apply the reverse step: subtract βₜ / √(1 − ᾱₜ) times the predicted noise, divide by √αₜ, and add √βₜ × z.
11. Compute each generated point's distance to its nearest training point with torch.cdist and a min over the training points, and print the fraction below 0.1.
12. Print the generated points' mean and standard deviation per coordinate, and scatter-plot the training data and the generated points on the same axes.

### Solution
Training pairs are built on the fly: take a data point x₀, pick a random step t between 1 and T, sample ε ~ N(0, I), and noise the point in one shot with xₜ = √ᾱₜ·x₀ + √(1 − ᾱₜ)·ε. The model sees (xₜ, t) and its target is the unscaled noise ε. For images the model is a U-Net with a sinusoidal time encoding; for 2D points an MLP that gets t / T as a third input is enough.

Generation starts from pure noise x_T ~ N(0, I) and applies the reverse step for t = T, …, 1: xₜ₋₁ = (1/√αₜ)·(xₜ − (βₜ/√(1 − ᾱₜ))·ε_θ(xₜ, t)) + √βₜ·z, with z ~ N(0, I). Each step removes the scaled predicted noise, rescales, and adds a little fresh noise. Note that the training loss stays around 0.4 and never gets small: at high noise levels the noise simply can't be predicted from xₜ. What matters is the quality of the samples.

```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.datasets import make_moons

torch.manual_seed(42)
X, _ = make_moons(n_samples=2000, noise=0.05, random_state=42)
X = torch.tensor(X, dtype=torch.float32)
X = (X - X.mean(dim=0)) / X.std(dim=0)  # roughly unit scale, like [-1, 1] pixels

T = 200
t_grid = torch.linspace(0, T, T + 1)
f = torch.cos((t_grid / T + 0.008) / 1.008 * torch.pi / 2) ** 2
alpha_bars = f / f[0]
betas = torch.cat([torch.zeros(1), (1 - f[1:] / f[:-1]).clamp(max=0.999)])
alphas = 1 - betas

model = nn.Sequential(nn.Linear(3, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                      nn.Linear(128, 2))  # inputs: x_t (2 values) and t / T

def predict_noise(xt, t):
    return model(torch.cat([xt, t.float().unsqueeze(1) / T], dim=1))

optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
for step in range(1, 4001):
    x0 = X[torch.randint(len(X), (256,))]
    t = torch.randint(1, T + 1, (256,))
    eps = torch.randn_like(x0)
    ab = alpha_bars[t].unsqueeze(1)
    xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps  # closed-form forward process
    loss = nn.functional.mse_loss(predict_noise(xt, t), eps)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 1000 == 0:
        print(f"step {step}: loss {loss.item():.3f}")

with torch.no_grad():  # reverse process: start from pure noise, denoise T times
    xt = torch.randn(1000, 2)
    for t in range(T, 0, -1):
        z = torch.randn_like(xt) if t > 1 else torch.zeros_like(xt)
        eps_pred = predict_noise(xt, torch.full((1000,), t))
        xt = (xt - betas[t] / (1 - alpha_bars[t]).sqrt() * eps_pred) / alphas[t].sqrt()
        xt = xt + betas[t].sqrt() * z

dist = torch.cdist(xt, X).min(dim=1).values  # distance to nearest training point
print(f"generated points within 0.1 of a training point: {(dist < 0.1).float().mean().item():.1%}")
print("generated mean:", xt.mean(dim=0).numpy().round(2), "std:", xt.std(dim=0).numpy().round(2))
plt.scatter(X[:, 0], X[:, 1], s=2, label="training data")
plt.scatter(xt[:, 0], xt[:, 1], s=2, label="generated")
plt.legend()
```

Expected output: the loss fluctuates around 0.4 at every printout; about 95% of the generated points lie within 0.1 of a training point; the generated mean is within about 0.15 of [0, 0] and the standard deviations are close to [1, 1]. The scatter plot shows the generated points tracing the two moons.

## 7. Denoising autoencoder on MNIST
Source: book exercise 10 (part 1 of 2)
Solution: ours

Book exercise 10, steps a and b: split the dataset into a training set and a test set, train a deep denoising autoencoder on the full training set, check that the images are fairly well reconstructed, and visualize the images that most activate each neuron in the coding layer. Uses MNIST, loaded with fetch_openml; the first run downloads it to datasets/.

The Starter loads MNIST, scales it to [0, 1], and splits it into the first 60,000 images (training) and the last 10,000 (test). Build a dropout-based denoising autoencoder: the encoder flattens the image, applies dropout with rate 0.5, then two dense ReLU layers of 256 and 64 units; the decoder has a dense ReLU layer of 256 units, a dense sigmoid layer of 784 units, and reshapes to [1, 28, 28]. Train it for 10 epochs (batch size 128, NAdam with learning rate 1e-3, MSE against the clean images) and print the test MSE after each epoch, measured in eval mode. Then plot 8 test images above their reconstructions, and for each of the first 8 coding neurons plot the 8 test images that activate it most.

### Starter
```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X = torch.tensor(X, dtype=torch.float32).view(-1, 1, 28, 28) / 255
X_train, X_test = X[:60_000].to(device), X[60_000:].to(device)
```

### Hints
1. Seed PyTorch, then build the encoder as a Sequential: Flatten, Dropout(0.5), Linear 784 to 256, ReLU, Linear 256 to 64, ReLU. The dropout layer is the corruption: it zeroes each pixel with probability 0.5 during training.
2. Build the decoder: Linear 64 to 256, ReLU, Linear 256 to 784, Sigmoid (pixels are in [0, 1]), and Unflatten back to (1, 28, 28).
3. Chain encoder and decoder into the autoencoder and move it to the device. Create a NAdam optimizer and an MSE loss.
4. For each of 10 epochs, switch to train mode (so dropout is active) and loop over mini-batches: shuffle the indices with torch.randperm and split them into chunks of 128.
5. For each batch, the loss compares the autoencoder's output for the batch with the batch itself: noisy in, clean target. Then zero the gradients, backpropagate, step.
6. At the end of each epoch switch to eval mode, and without gradients compute and print the MSE on the whole test set. In eval mode dropout is off, so this measures plain reconstruction.
7. After training, without gradients, reconstruct the first 8 test images, and compute the codings of the whole test set by running the encoder alone (shape [10000, 64]).
8. Plot a 2 × 8 grid: test images on the top row, reconstructions below, with a binary colormap and the axes turned off.
9. For the coding neurons, make an 8 × 8 grid. For each neuron from 0 to 7, use topk on its column of the codings to get the indices of the 8 test images with the highest activation, and show those images in the neuron's row.

### Solution
A denoising autoencoder is trained on corrupted inputs but asked to reconstruct the clean ones, so it can't simply copy its input and has to learn the structure of the data. Here the corruption is dropout applied to the pixels; Gaussian noise is the other common choice. Dropout is only active in training mode, so after model.eval() the inputs pass through untouched and the test MSE measures ordinary reconstruction.

To see what a coding neuron has learned, look at the inputs that activate it most. Each row of the second figure tends to show a recognizable family: the same digit, or digits sharing a stroke or a slant. That is a sign that the codings capture useful features, which part 2 puts to work.

```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X = torch.tensor(X, dtype=torch.float32).view(-1, 1, 28, 28) / 255
X_train, X_test = X[:60_000].to(device), X[60_000:].to(device)

torch.manual_seed(42)
encoder = nn.Sequential(
    nn.Flatten(),
    nn.Dropout(0.5),  # the corruption: zeroes each pixel with probability 0.5
    nn.Linear(28 * 28, 256), nn.ReLU(),
    nn.Linear(256, 64), nn.ReLU())
decoder = nn.Sequential(
    nn.Linear(64, 256), nn.ReLU(),
    nn.Linear(256, 28 * 28), nn.Sigmoid(),
    nn.Unflatten(dim=1, unflattened_size=(1, 28, 28)))
autoencoder = nn.Sequential(encoder, decoder).to(device)

optimizer = torch.optim.NAdam(autoencoder.parameters(), lr=1e-3)
mse = nn.MSELoss()
for epoch in range(10):
    autoencoder.train()
    for idx in torch.randperm(len(X_train), device=device).split(128):
        batch = X_train[idx]
        loss = mse(autoencoder(batch), batch)  # target = the clean images
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    autoencoder.eval()
    with torch.no_grad():
        test_mse = mse(autoencoder(X_test), X_test).item()
    print(f"epoch {epoch + 1}: test MSE {test_mse:.4f}")

with torch.no_grad():
    reconstructions = autoencoder(X_test[:8]).cpu()
    codings = encoder(X_test).cpu()  # shape [10000, 64]
print("codings shape:", tuple(codings.shape))

fig, axes = plt.subplots(2, 8, figsize=(12, 3))
for col in range(8):
    axes[0, col].imshow(X_test[col, 0].cpu(), cmap="binary")
    axes[1, col].imshow(reconstructions[col, 0], cmap="binary")
for ax in axes.flat:
    ax.axis("off")
fig.suptitle("Test images (top) and their reconstructions (bottom)")

fig, axes = plt.subplots(8, 8, figsize=(8, 8))
for neuron in range(8):  # one row per coding neuron
    top = codings[:, neuron].topk(8).indices
    for col, index in enumerate(top):
        axes[neuron, col].imshow(X_test[index, 0].cpu(), cmap="binary")
        axes[neuron, col].axis("off")
fig.suptitle("Images that most activate coding neurons 0-7 (one row each)")
```

Expected output: the test MSE falls from about 0.022 after the first epoch to about 0.009 after the tenth, and the codings have shape (10000, 64). The first figure shows reconstructions that are slightly blurry but clearly the same digits; in the second, most rows show one digit or a few similar-looking ones. Numbers vary slightly from run to run on a GPU.

## 8. Classify MNIST with 500 labels, with and without pretraining
Source: book exercise 10 (part 2 of 2)
Solution: ours

Book exercise 10, step c: build a classification DNN, reusing the lower layers of the autoencoder. Train it using only 500 images from the training set. Does it perform better with or without pretraining? Uses MNIST, loaded with fetch_openml; the first run downloads it to datasets/.

This part assumes the denoising autoencoder of part 1. The Starter loads the data, defines make_encoder() (the encoder architecture of part 1) and pretrains the autoencoder exactly as in part 1, so that encoder holds trained weights. Write train_and_evaluate(classifier, n_epochs=30), which trains a classifier on the first 500 training images and their labels (batch size 50, NAdam with learning rate 1e-3, cross-entropy) and returns its accuracy on the 10,000 test images. Build two classifiers with the same architecture, an encoder followed by a 10-unit output layer: one whose encoder is a copy of the pretrained encoder, one whose encoder is freshly initialized. Print both test accuracies.

### Starter
```python
import copy
import torch
import torch.nn as nn
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X = torch.tensor(X, dtype=torch.float32).view(-1, 1, 28, 28) / 255
y = torch.tensor(y.astype(int))
X_train, X_test = X[:60_000].to(device), X[60_000:].to(device)
y_train, y_test = y[:60_000].to(device), y[60_000:].to(device)

def make_encoder():
    return nn.Sequential(
        nn.Flatten(), nn.Dropout(0.5),
        nn.Linear(28 * 28, 256), nn.ReLU(),
        nn.Linear(256, 64), nn.ReLU())

# Part 1, condensed: pretrain a denoising autoencoder on all 60,000 images
torch.manual_seed(42)
encoder = make_encoder()
decoder = nn.Sequential(
    nn.Linear(64, 256), nn.ReLU(),
    nn.Linear(256, 28 * 28), nn.Sigmoid(),
    nn.Unflatten(dim=1, unflattened_size=(1, 28, 28)))
autoencoder = nn.Sequential(encoder, decoder).to(device)
optimizer = torch.optim.NAdam(autoencoder.parameters(), lr=1e-3)
for epoch in range(10):
    for idx in torch.randperm(len(X_train), device=device).split(128):
        loss = nn.functional.mse_loss(autoencoder(X_train[idx]), X_train[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
print(f"autoencoder pretrained, final batch MSE {loss.item():.4f}")
```

### Hints
1. Slice out the small labeled set: the first 500 training images and their labels.
2. Start train_and_evaluate by moving the classifier to the device and creating a NAdam optimizer over all its parameters (the reused layers are fine-tuned, not frozen) and a cross-entropy loss.
3. For each epoch, switch to train mode, shuffle the 500 indices with torch.randperm and split them into batches of 50.
4. For each batch compute the cross-entropy between the classifier's logits and the labels, zero the gradients, backpropagate, step.
5. After the last epoch switch to eval mode, and without gradients predict the class of every test image (argmax of the logits), compare with the test labels, and return the mean as a float.
6. Seed PyTorch, then build the pretrained classifier: a Sequential of a deep copy of the trained encoder (copy.deepcopy, so the original stays intact) and a new Linear layer from 64 to 10.
7. Build the baseline the same way but with a fresh, untrained encoder from make_encoder().
8. Train and evaluate each, and print the two accuracies.

### Solution
This is unsupervised pretraining: the autoencoder learned its features from all 60,000 images without using a single label, and the classifier reuses its encoder (the lower layers) and only needs the 500 labels to learn the output layer and fine-tune the rest. The baseline has the same architecture, including the dropout on the pixels (which now acts as a regularizer), but starts from random weights.

With pretraining the classifier does better, but on MNIST the gain is modest: around 1 to 2 points of accuracy in our runs. Even 500 labels go a long way on MNIST. The gap is larger early in training and when labels are scarcer or the task is harder.

```python
import copy
import torch
import torch.nn as nn
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X = torch.tensor(X, dtype=torch.float32).view(-1, 1, 28, 28) / 255
y = torch.tensor(y.astype(int))
X_train, X_test = X[:60_000].to(device), X[60_000:].to(device)
y_train, y_test = y[:60_000].to(device), y[60_000:].to(device)

def make_encoder():
    return nn.Sequential(
        nn.Flatten(), nn.Dropout(0.5),
        nn.Linear(28 * 28, 256), nn.ReLU(),
        nn.Linear(256, 64), nn.ReLU())

# Part 1, condensed: pretrain a denoising autoencoder on all 60,000 images
torch.manual_seed(42)
encoder = make_encoder()
decoder = nn.Sequential(
    nn.Linear(64, 256), nn.ReLU(),
    nn.Linear(256, 28 * 28), nn.Sigmoid(),
    nn.Unflatten(dim=1, unflattened_size=(1, 28, 28)))
autoencoder = nn.Sequential(encoder, decoder).to(device)
optimizer = torch.optim.NAdam(autoencoder.parameters(), lr=1e-3)
for epoch in range(10):
    for idx in torch.randperm(len(X_train), device=device).split(128):
        loss = nn.functional.mse_loss(autoencoder(X_train[idx]), X_train[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
print(f"autoencoder pretrained, final batch MSE {loss.item():.4f}")

# Part 2: classify with only 500 labels
X_small, y_small = X_train[:500], y_train[:500]

def train_and_evaluate(classifier, n_epochs=30):
    classifier.to(device)
    optimizer = torch.optim.NAdam(classifier.parameters(), lr=1e-3)
    xent = nn.CrossEntropyLoss()
    for epoch in range(n_epochs):
        classifier.train()
        for idx in torch.randperm(500, device=device).split(50):
            loss = xent(classifier(X_small[idx]), y_small[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    classifier.eval()
    with torch.no_grad():
        return (classifier(X_test).argmax(dim=1) == y_test).float().mean().item()

torch.manual_seed(42)
pretrained = nn.Sequential(copy.deepcopy(encoder), nn.Linear(64, 10))
scratch = nn.Sequential(make_encoder(), nn.Linear(64, 10))
print(f"test accuracy with pretraining:    {train_and_evaluate(pretrained):.3f}")
print(f"test accuracy without pretraining: {train_and_evaluate(scratch):.3f}")
```

Expected output: about 0.87 with pretraining and about 0.85 without (0.871 and 0.853 in our run). The gap is small, 1 to 2 points, but it was there for every seed we tried.

## 9. Variational autoencoder on Fashion MNIST
Source: book exercise 11
Solution: ours

Book exercise 11: train a variational autoencoder on the image dataset of your choice, and use it to generate images. Uses Fashion MNIST (the exercise says the image dataset of your choice), loaded with fetch_openml; the first run downloads it to datasets/.

The Starter loads the images, scaled to [0, 1], and splits them into 55,000 for training and 5,000 for validation. Write a VAE module with 32 coding dimensions: the encoder flattens the image and has a dense ReLU layer of 128 units, then a dense layer that outputs both the mean and the log-variance of the codings; the decoder has a dense ReLU layer of 128 units, a dense sigmoid layer of 784 units, and reshapes to [1, 28, 28]. Its forward method returns the reconstruction, the mean and the log-variance. Write the loss: the MSE plus the latent loss averaged over the batch and divided by 784. Train for 10 epochs (batch size 64, NAdam with learning rate 1e-3) and print the validation loss and the validation reconstruction MSE after each epoch. Then generate 32 new images by decoding codings sampled from N(0, I), print their shape and plot them in a 4 × 8 grid.

### Starter
```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, _ = fetch_openml("Fashion-MNIST", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X = torch.tensor(X, dtype=torch.float32).view(-1, 1, 28, 28) / 255
X_train, X_valid = X[:55_000].to(device), X[55_000:60_000].to(device)
```

### Hints
1. In the VAE constructor, store codings_dim and build the encoder: Flatten, Linear 784 to 128, ReLU, then a Linear layer with 2 × codings_dim outputs (the mean and the log-variance side by side).
2. Build the decoder: Linear from codings_dim to 128, ReLU, Linear 128 to 784, Sigmoid, Unflatten to (1, 28, 28).
3. Add an encode method that runs the encoder and splits its output into two equal halves along the last dimension with chunk: the mean and the log-variance.
4. Add a sample_codings method implementing the reparameterization trick: σ = exp(logvar / 2), then mean + standard normal noise × σ.
5. The forward method encodes, samples the codings, decodes them, and returns the reconstruction together with the mean and log-variance, which the loss needs.
6. Write vae_loss(output, mean, logvar, target): the latent loss per instance is −½ times the sum over coding dimensions of 1 + logvar − exp(logvar) − mean².
7. Return the MSE between output and target, plus the batch mean of the latent loss divided by 784. The division puts the two terms on the same scale: the MSE is averaged over 784 pixels while the latent loss is summed over the coding dimensions.
8. Seed PyTorch, create the model on the device and a NAdam optimizer.
9. For each of 10 epochs: train mode, loop over shuffled batches of 64, compute the loss between the model's outputs for the batch and the batch itself, zero the gradients, backpropagate, step.
10. After each epoch: eval mode, no gradients, run the model on the validation set and print its loss and its plain reconstruction MSE.
11. To generate, sample 32 codings from a standard normal of size codings_dim on the device, and pass them through the decoder only. Print the shape of the result.
12. Plot the 32 images in a 4 × 8 grid with a binary colormap and the axes off.

### Solution
The encoder doesn't output a coding directly: it outputs a mean and a log-variance per coding dimension, and the coding is sampled with the reparameterization trick so that gradients reach the encoder. The loss adds the latent loss to the reconstruction loss; the latent loss pushes the codings toward a standard normal distribution, which is what makes generation possible: once trained, you sample codings from N(0, I) and decode them, and the encoder is not needed at all.

The model and loss are the chapter's. The generated images are recognizable clothes but blurry, which is the usual weakness of a plain VAE with an MSE loss: when it is unsure, it averages. Raising the weight of the latent loss gives more regular codings and blurrier images; lowering it does the opposite.

```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, _ = fetch_openml("Fashion-MNIST", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X = torch.tensor(X, dtype=torch.float32).view(-1, 1, 28, 28) / 255
X_train, X_valid = X[:55_000].to(device), X[55_000:60_000].to(device)

class VAE(nn.Module):
    def __init__(self, codings_dim=32):
        super().__init__()
        self.codings_dim = codings_dim
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128), nn.ReLU(),
            nn.Linear(128, 2 * codings_dim))  # outputs both the mean and logvar
        self.decoder = nn.Sequential(
            nn.Linear(codings_dim, 128), nn.ReLU(),
            nn.Linear(128, 28 * 28), nn.Sigmoid(),
            nn.Unflatten(dim=1, unflattened_size=(1, 28, 28)))

    def encode(self, X):
        return self.encoder(X).chunk(2, dim=-1)  # (mean, logvar)

    def sample_codings(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        return mean + torch.randn_like(std) * std

    def forward(self, X):
        mean, logvar = self.encode(X)
        return self.decoder(self.sample_codings(mean, logvar)), mean, logvar

def vae_loss(output, mean, logvar, target, kl_weight=1.0):
    kl_div = -0.5 * torch.sum(1 + logvar - logvar.exp() - mean.square(), dim=-1)
    return F.mse_loss(output, target) + kl_weight * kl_div.mean() / 784

torch.manual_seed(42)
vae = VAE().to(device)
optimizer = torch.optim.NAdam(vae.parameters(), lr=1e-3)
for epoch in range(10):
    vae.train()
    for idx in torch.randperm(len(X_train), device=device).split(64):
        batch = X_train[idx]
        loss = vae_loss(*vae(batch), batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    vae.eval()
    with torch.no_grad():
        output, mean, logvar = vae(X_valid)
        print(f"epoch {epoch + 1}: valid loss {vae_loss(output, mean, logvar, X_valid).item():.4f}, "
              f"reconstruction MSE {F.mse_loss(output, X_valid).item():.4f}")

torch.manual_seed(42)
with torch.no_grad():  # generate: sample codings from N(0, I) and decode them
    codings = torch.randn(32, vae.codings_dim, device=device)
    images = vae.decoder(codings).cpu()
print("generated images:", tuple(images.shape))

fig, axes = plt.subplots(4, 8, figsize=(8, 4))
for ax, image in zip(axes.flat, images):
    ax.imshow(image[0], cmap="binary")
    ax.axis("off")
fig.suptitle("Images generated by the VAE")
```

Expected output: the validation loss falls from about 0.042 to about 0.033 and the reconstruction MSE from about 0.032 to about 0.023; the generated tensor has shape (32, 1, 28, 28). The figure shows blurry but recognizable shirts, trousers, shoes and bags.

## 10. DCGAN on Fashion MNIST
Source: book exercise 12 (part 1 of 2)
Solution: ours

Book exercise 12, first half: train a DCGAN to tackle the image dataset of your choice, and use it to generate images. Uses Fashion MNIST (the exercise says the image dataset of your choice), loaded with fetch_openml; the first run downloads it to datasets/.

The Starter loads the 60,000 training images, scaled to [0, 1], onto the device. Build the chapter's DCGAN with 100 coding dimensions. Generator: a dense layer to 128 × 7 × 7 units reshaped to [128, 7, 7], batch norm, a transposed convolution to 64 channels (kernel 3, stride 2, padding 1, output padding 1) with ReLU, batch norm, and a transposed convolution to 1 channel with the same settings and a sigmoid. Discriminator: a convolution to 32 channels (kernel 5, stride 2, padding 2) with ReLU and dropout 0.4, a convolution to 64 channels with the same settings, ReLU and dropout 0.4, then flatten and a dense layer to 1 unit with a sigmoid. Scaled-down target: train for 5 epochs with batch size 64 (about half a minute on a GPU; the book trains for 20), using NAdam with learning rate 1e-3 for the generator and 5e-4 for the discriminator, and print both losses at the end of each epoch. Then generate 1,000 images in eval mode, print the per-pixel standard deviation across them (averaged over the pixels) next to the same statistic for 1,000 real images, as a crude measure of diversity, and plot 32 generated images.

### Starter
```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, _ = fetch_openml("Fashion-MNIST", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X_train = (torch.tensor(X[:60_000], dtype=torch.float32).view(-1, 1, 28, 28) / 255).to(device)
```

### Hints
1. Seed PyTorch and set the codings size (100), batch size (64) and number of epochs (5).
2. Generator, as a Sequential on the device: Linear from 100 to 128 × 7 × 7, Unflatten to (128, 7, 7), BatchNorm2d(128), ConvTranspose2d from 128 to 64 with kernel 3, stride 2, padding 1 and output padding 1 (doubling the size to 14 × 14), ReLU, BatchNorm2d(64), a second ConvTranspose2d from 64 to 1 with the same settings (28 × 28), and Sigmoid.
3. Discriminator: Conv2d from 1 to 32 with kernel 5, stride 2, padding 2 (14 × 14), ReLU, Dropout(0.4), Conv2d from 32 to 64 with the same settings (7 × 7), ReLU, Dropout(0.4), Flatten, Linear from 64 × 7 × 7 to 1, Sigmoid.
4. Create the BCE loss, a NAdam optimizer per network (1e-3 for the generator, 5e-4 for the discriminator), and the label tensors of ones and zeros with shape [batch_size, 1] on the device.
5. For each epoch loop over shuffled index batches (randperm then split). Skip a final batch smaller than batch_size so the label tensors always fit.
6. Phase 1: take the real batch, sample Gaussian codings, generate fakes and detach them. The discriminator loss is BCE(real predictions, ones) + BCE(fake predictions, zeros). Zero the gradients, backpropagate, step the discriminator optimizer.
7. Phase 2: freeze the discriminator's parameters, sample new codings, and compute the BCE between the discriminator's predictions on the new fakes and the ones. Zero the gradients, backpropagate, step the generator optimizer, then unfreeze the discriminator.
8. At the end of each epoch print the last discriminator and generator losses.
9. Switch the generator to eval mode (batch norm then uses its running statistics) and, without gradients, generate 1,000 images from random codings.
10. For the diversity statistic, take the standard deviation over the image dimension (dim 0) to get one value per pixel, then average. Print it for the generated images and for the first 1,000 real images.
11. Plot the first 32 generated images in a 4 × 8 grid.

### Solution
A DCGAN is a GAN whose generator and discriminator are convolutional. The generator starts from a small 7 × 7 feature map and doubles its size twice with transposed convolutions, with batch norm to stabilize training; the discriminator downsamples with strided convolutions instead of pooling and uses dropout. The training loop is the standard two-phase GAN iteration: the discriminator learns to tell real from fake, then the generator learns to fool the frozen discriminator.

As always with GANs, the losses say little about image quality; look at the images. After 5 epochs they are recognizable clothes with some artifacts. The diversity statistic is a rough check against mode collapse: if the generator produced nearly the same image every time, the per-pixel standard deviation across images would fall far below that of real images.

```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, _ = fetch_openml("Fashion-MNIST", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X_train = (torch.tensor(X[:60_000], dtype=torch.float32).view(-1, 1, 28, 28) / 255).to(device)

torch.manual_seed(42)
codings_dim, batch_size, n_epochs = 100, 64, 5
generator = nn.Sequential(
    nn.Linear(codings_dim, 128 * 7 * 7),
    nn.Unflatten(dim=1, unflattened_size=(128, 7, 7)),
    nn.BatchNorm2d(128),
    nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1,
                       output_padding=1), nn.ReLU(),  # 64 x 14 x 14
    nn.BatchNorm2d(64),
    nn.ConvTranspose2d(64, 1, kernel_size=3, stride=2, padding=1,
                       output_padding=1), nn.Sigmoid()).to(device)  # 1 x 28 x 28
discriminator = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),  # 32 x 14 x 14
    nn.Dropout(0.4),
    nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2), nn.ReLU(),  # 64 x 7 x 7
    nn.Dropout(0.4),
    nn.Flatten(),
    nn.Linear(64 * 7 * 7, 1), nn.Sigmoid()).to(device)

bce = nn.BCELoss()
g_opt = torch.optim.NAdam(generator.parameters(), lr=1e-3)
d_opt = torch.optim.NAdam(discriminator.parameters(), lr=5e-4)
ones = torch.ones(batch_size, 1, device=device)
zeros = torch.zeros(batch_size, 1, device=device)

for epoch in range(n_epochs):
    for idx in torch.randperm(len(X_train), device=device).split(batch_size):
        if len(idx) < batch_size:
            continue  # skip the last, smaller batch
        real = X_train[idx]
        # Phase 1: the discriminator learns real -> 1, fake -> 0
        z = torch.randn(batch_size, codings_dim, device=device)
        fake = generator(z).detach()
        d_loss = bce(discriminator(real), ones) + bce(discriminator(fake), zeros)
        d_opt.zero_grad()
        d_loss.backward()
        d_opt.step()
        # Phase 2: the generator learns to make the discriminator say "real"
        discriminator.requires_grad_(False)
        z = torch.randn(batch_size, codings_dim, device=device)
        g_loss = bce(discriminator(generator(z)), ones)
        g_opt.zero_grad()
        g_loss.backward()
        g_opt.step()
        discriminator.requires_grad_(True)
    print(f"epoch {epoch + 1}: discriminator loss {d_loss.item():.3f}, "
          f"generator loss {g_loss.item():.3f}")

generator.eval()
with torch.no_grad():
    images = generator(torch.randn(1000, codings_dim, device=device)).cpu()
print(f"pixel std across 1000 generated images: {images.std(dim=0).mean().item():.3f} "
      f"(real images: {X_train[:1000].std(dim=0).mean().item():.3f})")

fig, axes = plt.subplots(4, 8, figsize=(8, 4))
for ax, image in zip(axes.flat, images):
    ax.imshow(image[0], cmap="binary")
    ax.axis("off")
fig.suptitle("Images generated by the DCGAN")
```

Expected output: discriminator losses of roughly 0.9-1.25 and generator losses of roughly 0.8-1.2 at the end of each epoch, with no trend. The pixel std across generated images is about 0.22-0.26, a little below the real images' 0.275. The figure shows recognizable clothes with some speckle. Numbers vary from run to run.

## 11. DCGAN with experience replay
Source: book exercise 12 (part 2 of 2)
Solution: ours

Book exercise 12, second half: add experience replay and see if this helps. Uses Fashion MNIST (the exercise says the image dataset of your choice), loaded with fetch_openml; the first run downloads it to datasets/.

This part assumes the DCGAN of part 1: the Starter contains the data, the generator and discriminator, the loss, the optimizers and the label tensors, exactly as in part 1. Write the training loop again (5 epochs), this time with a replay buffer holding the 6,400 most recent generated images (100 batches). At each iteration, store the new fake images in the buffer, overwriting the oldest ones once it is full, and train the discriminator on the real batch plus a fake batch made of half fresh fakes and half fakes sampled from the buffer. The generator phase is unchanged. Print both losses per epoch, then the same diversity statistic and image grid as in part 1, and compare with part 1's output.

### Starter
```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, _ = fetch_openml("Fashion-MNIST", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X_train = (torch.tensor(X[:60_000], dtype=torch.float32).view(-1, 1, 28, 28) / 255).to(device)

torch.manual_seed(42)
codings_dim, batch_size, n_epochs = 100, 64, 5
generator = nn.Sequential(
    nn.Linear(codings_dim, 128 * 7 * 7),
    nn.Unflatten(dim=1, unflattened_size=(128, 7, 7)),
    nn.BatchNorm2d(128),
    nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1,
                       output_padding=1), nn.ReLU(),  # 64 x 14 x 14
    nn.BatchNorm2d(64),
    nn.ConvTranspose2d(64, 1, kernel_size=3, stride=2, padding=1,
                       output_padding=1), nn.Sigmoid()).to(device)  # 1 x 28 x 28
discriminator = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),  # 32 x 14 x 14
    nn.Dropout(0.4),
    nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2), nn.ReLU(),  # 64 x 7 x 7
    nn.Dropout(0.4),
    nn.Flatten(),
    nn.Linear(64 * 7 * 7, 1), nn.Sigmoid()).to(device)

bce = nn.BCELoss()
g_opt = torch.optim.NAdam(generator.parameters(), lr=1e-3)
d_opt = torch.optim.NAdam(discriminator.parameters(), lr=5e-4)
ones = torch.ones(batch_size, 1, device=device)
zeros = torch.zeros(batch_size, 1, device=device)
```

### Hints
1. Allocate the buffer as a zero tensor of shape [6400, 1, 28, 28] on the device, and a counter of how many fake images have been written so far.
2. Loop over epochs and shuffled batches as in part 1, skipping a short final batch.
3. Phase 1 starts the same way: sample codings and generate a detached batch of new fakes.
4. Write the new fakes into the buffer as a ring: the slots are the counter, counter + 1, ..., taken modulo the buffer size, so once the buffer is full the oldest images get overwritten. Then advance the counter by the batch size.
5. Sample half a batch of random indices among the filled part of the buffer (the smaller of the counter and the buffer size).
6. Build the discriminator's fake batch by concatenating the first half of the new fakes with the replayed images, so it still has batch_size images.
7. Compute the discriminator loss on the real batch and this mixed fake batch, and update the discriminator as before.
8. Phase 2 is identical to part 1: freeze the discriminator, generate fresh fakes from new codings, label them real, update the generator, unfreeze.
9. Print the losses at the end of each epoch.
10. Finish as in part 1: generator in eval mode, 1,000 generated images, the diversity statistic for generated and real images, and the 4 × 8 grid.

### Solution
Experience replay stores the images the generator produced over time in a replay buffer, gradually dropping the oldest, and trains the discriminator on real images plus fakes drawn from that buffer rather than only on the current generator's output. The discriminator is then less likely to overfit the latest generator's outputs, which reduces the back-and-forth where the generator keeps switching between a few modes. Mixing fresh and replayed fakes half and half keeps the discriminator informed about what the generator is doing right now; when we fed it replayed fakes only, the generator fooled it too easily.

Does it help? In this short run, not visibly: the plain DCGAN of part 1 does not collapse on Fashion MNIST in 5 epochs, so there is nothing to fix, and the images and the diversity statistic are similar or slightly worse with replay. Replay is a remedy for mode collapse over long trainings rather than a general quality boost.

```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, _ = fetch_openml("Fashion-MNIST", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X_train = (torch.tensor(X[:60_000], dtype=torch.float32).view(-1, 1, 28, 28) / 255).to(device)

torch.manual_seed(42)
codings_dim, batch_size, n_epochs = 100, 64, 5
generator = nn.Sequential(
    nn.Linear(codings_dim, 128 * 7 * 7),
    nn.Unflatten(dim=1, unflattened_size=(128, 7, 7)),
    nn.BatchNorm2d(128),
    nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1,
                       output_padding=1), nn.ReLU(),  # 64 x 14 x 14
    nn.BatchNorm2d(64),
    nn.ConvTranspose2d(64, 1, kernel_size=3, stride=2, padding=1,
                       output_padding=1), nn.Sigmoid()).to(device)  # 1 x 28 x 28
discriminator = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),  # 32 x 14 x 14
    nn.Dropout(0.4),
    nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2), nn.ReLU(),  # 64 x 7 x 7
    nn.Dropout(0.4),
    nn.Flatten(),
    nn.Linear(64 * 7 * 7, 1), nn.Sigmoid()).to(device)

bce = nn.BCELoss()
g_opt = torch.optim.NAdam(generator.parameters(), lr=1e-3)
d_opt = torch.optim.NAdam(discriminator.parameters(), lr=5e-4)
ones = torch.ones(batch_size, 1, device=device)
zeros = torch.zeros(batch_size, 1, device=device)

buffer_size = 6400  # the last 100 batches of generated images
replay_buffer = torch.zeros(buffer_size, 1, 28, 28, device=device)
n_stored = 0  # number of fake images written so far

for epoch in range(n_epochs):
    for idx in torch.randperm(len(X_train), device=device).split(batch_size):
        if len(idx) < batch_size:
            continue  # skip the last, smaller batch
        real = X_train[idx]
        # Phase 1: the discriminator trains on real images, fresh fakes
        # and replayed fakes (half and half)
        z = torch.randn(batch_size, codings_dim, device=device)
        new_fake = generator(z).detach()
        slots = torch.arange(n_stored, n_stored + batch_size, device=device) % buffer_size
        replay_buffer[slots] = new_fake  # overwrites the oldest fakes once full
        n_stored += batch_size
        sampled = torch.randint(min(n_stored, buffer_size), (batch_size // 2,), device=device)
        fake = torch.cat([new_fake[:batch_size // 2], replay_buffer[sampled]])
        d_loss = bce(discriminator(real), ones) + bce(discriminator(fake), zeros)
        d_opt.zero_grad()
        d_loss.backward()
        d_opt.step()
        # Phase 2: unchanged, the generator is trained on fresh fakes
        discriminator.requires_grad_(False)
        z = torch.randn(batch_size, codings_dim, device=device)
        g_loss = bce(discriminator(generator(z)), ones)
        g_opt.zero_grad()
        g_loss.backward()
        g_opt.step()
        discriminator.requires_grad_(True)
    print(f"epoch {epoch + 1}: discriminator loss {d_loss.item():.3f}, "
          f"generator loss {g_loss.item():.3f}")

generator.eval()
with torch.no_grad():
    images = generator(torch.randn(1000, codings_dim, device=device)).cpu()
print(f"pixel std across 1000 generated images: {images.std(dim=0).mean().item():.3f} "
      f"(real images: {X_train[:1000].std(dim=0).mean().item():.3f})")

fig, axes = plt.subplots(4, 8, figsize=(8, 4))
for ax, image in zip(axes.flat, images):
    ax.imshow(image[0], cmap="binary")
    ax.axis("off")
fig.suptitle("Images generated by the DCGAN with experience replay")
```

Expected output: losses in the same range as part 1 (discriminator about 0.9-1.15, generator about 0.95-1.2) and a pixel std across generated images of about 0.21-0.23 against 0.275 for real images: no clear gain over part 1 in a run this short.

## 12. Diffusion model on Fashion MNIST
Source: book exercise 13 (part 1 of 2)
Solution: ours

Book exercise 13, first half: train a diffusion model on your preferred image dataset (e.g., torchvision.datasets.Flowers102), and generate nice images. Scaled-down target: Fashion MNIST instead of Flowers102 (28 × 28 grayscale images, loaded with fetch_openml; the first run downloads it to datasets/), a small U-Net, T = 1,000 steps and 5 epochs, which takes a minute or two on a GPU. Expect recognizable but imperfect clothes, not nice flowers.

The Starter loads the 60,000 training images, scales the pixels to [−1, 1], and provides the chapter's TimeEncoding module (a sinusoidal encoding of the time step). Do the rest: (1) the cosine variance schedule, with the betas clipped at 0.02 and alpha_bars computed as the cumulative product of the alphas; (2) a U-Net that takes (xt, t) and predicts the noise, built from a Block module (two 3 × 3 convolutions with group norm and ReLU, with the time encoding added in between through a linear layer), with three downsampling levels (28, 14, 7), a 3 × 3 middle, and skip connections; (3) training with the Huber loss, NAdam at learning rate 1e-3 decayed to 0 with a cosine schedule, batch size 128, printing the mean training loss per epoch; (4) DDPM sampling of 32 images. Print the generated tensor's shape and its mean pixel value next to the training set's, and plot the images.

### Starter
```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, _ = fetch_openml("Fashion-MNIST", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X = torch.tensor(X[:60_000], dtype=torch.float32).view(-1, 1, 28, 28) / 255
X_train = (X * 2 - 1).to(device)  # pixels scaled to [-1, 1]

class TimeEncoding(nn.Module):  # sinusoidal encoding of the time step
    def __init__(self, T, embed_dim):
        super().__init__()
        p = torch.arange(T + 1).unsqueeze(1)
        angle = p / 10_000 ** (torch.arange(0, embed_dim, 2) / embed_dim)
        te = torch.empty(T + 1, embed_dim)
        te[:, 0::2] = torch.sin(angle)
        te[:, 1::2] = torch.cos(angle)
        self.register_buffer("time_encodings", te)

    def forward(self, t):
        return self.time_encodings[t]
```

### Hints
1. Schedule: set T = 1000, build the grid of T + 1 time values, and compute f = cos² of ((t / T + 0.008) / 1.008 × π / 2).
2. The betas are 1 − f[1:] / f[:-1], clamped to at most 0.02, with a zero prepended so index t means step t. Then alphas = 1 − betas and alpha_bars = the cumulative product of alphas. Move them to the device.
3. Block constructor: a 3 × 3 convolution (padding 1) from in_channels to out_channels, a GroupNorm with 8 groups, a Linear layer mapping the time embedding to out_channels, a second 3 × 3 convolution, and a second GroupNorm.
4. Block forward(x, emb): convolution, norm, ReLU; then add the adapted time embedding, reshaped with two trailing singleton dimensions so it broadcasts over height and width; then the second convolution, norm, ReLU.
5. UNet constructor: a TimeEncoding, three down blocks (1 to 32 channels, 32 to 64, 64 to 128), a middle block (128 to 128), three up blocks whose input channels are the sum of what comes from below and the skip connection (128 + 128 to 64, 64 + 64 to 32, 32 + 32 to 32), and a final 1 × 1 convolution to 1 channel.
6. Add a helper for the way up: resize the lower-resolution tensor to the skip tensor's height and width with F.interpolate, concatenate the two along the channel dimension, and apply the block.
7. UNet forward(xt, t): look up the time encoding for t. Going down, apply a block, then max-pool by 2 before the next block: 28 × 28, 14 × 14, 7 × 7, and 3 × 3 for the middle, where each cell sees the whole image.
8. Going up, apply the helper three times, pairing the middle output with the 7 × 7 result, then the 14 × 14 one, then the 28 × 28 one, and finish with the 1 × 1 convolution.
9. Create the model, a NAdam optimizer, a CosineAnnealingLR scheduler whose T_max is the total number of training steps, and a Huber loss.
10. Training step: take a batch x0, draw one random integer time step per image between 1 and T, sample noise eps shaped like x0, look up alpha_bars at those steps (reshaped to broadcast over the image dimensions), and form xt = √ᾱₜ × x0 + √(1 − ᾱₜ) × eps.
11. The loss is the Huber loss between the model's output for (xt, t) and eps. Zero the gradients, backpropagate, step the optimizer and then the scheduler. Accumulate the loss to print its mean per epoch.
12. Sampling function: eval mode, no gradients, start from standard normal noise of shape [n, 1, 28, 28] and loop t from T down to 1.
13. At each step draw fresh noise (zeros at t = 1), predict the noise with the model for a batch filled with t, and update xt to (1 / √αₜ) × (xt − βₜ / √(1 − ᾱₜ) × predicted noise) + √βₜ × fresh noise.
14. After the loop map the pixels from [−1, 1] back to [0, 1] and clamp.
15. Generate 32 images, print the shape and mean pixel value (and the training set's mean pixel value for comparison), and plot a 4 × 8 grid.

### Solution
The recipe is the chapter's DDPM: noise a training image to a random step in one shot, train the model to predict the noise that was added, then generate by starting from pure noise and denoising one step at a time. The model here is a much smaller U-Net than the chapter's: it downsamples three times and upsamples three times, with skip connections between matching resolutions so fine detail doesn't have to squeeze through the bottleneck, and it receives the time encoding in every block so it knows how noisy its input is.

Three choices make this short training hold together, all found by trial and error. First, the betas are clipped at 0.02 instead of 0.999: with the cosine schedule the last steps otherwise have α close to 0, and the reverse step's division by √α amplifies any prediction error enormously, which turned the samples of an undertrained model into noise. Second, the U-Net goes down to 3 × 3 so that some layer sees the whole image; with only two levels the overall brightness of the samples drifted. Third, decaying the learning rate to 0 reduces that same drift. Even so, after 5 epochs the samples tend to come out darker and more solid than real images (compare the two mean pixel values); more epochs fix that.

```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, _ = fetch_openml("Fashion-MNIST", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X = torch.tensor(X[:60_000], dtype=torch.float32).view(-1, 1, 28, 28) / 255
X_train = (X * 2 - 1).to(device)  # pixels scaled to [-1, 1]

class TimeEncoding(nn.Module):  # sinusoidal encoding of the time step
    def __init__(self, T, embed_dim):
        super().__init__()
        p = torch.arange(T + 1).unsqueeze(1)
        angle = p / 10_000 ** (torch.arange(0, embed_dim, 2) / embed_dim)
        te = torch.empty(T + 1, embed_dim)
        te[:, 0::2] = torch.sin(angle)
        te[:, 1::2] = torch.cos(angle)
        self.register_buffer("time_encodings", te)

    def forward(self, t):
        return self.time_encodings[t]

T = 1000
t_grid = torch.linspace(0, T, T + 1)
f = torch.cos((t_grid / T + 0.008) / 1.008 * torch.pi / 2) ** 2
betas = torch.cat([torch.zeros(1), (1 - f[1:] / f[:-1]).clamp(max=0.02)]).to(device)
alphas = 1 - betas
alpha_bars = torch.cumprod(alphas, dim=0)  # fraction of the image's variance left

class Block(nn.Module):  # two 3x3 convolutions, with the time embedding added
    def __init__(self, in_channels, out_channels, embed_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.time_adapter = nn.Linear(embed_dim, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)

    def forward(self, x, emb):
        z = F.relu(self.norm1(self.conv1(x)))
        z = z + self.time_adapter(emb)[:, :, None, None]
        return F.relu(self.norm2(self.conv2(z)))

class UNet(nn.Module):
    def __init__(self, T, embed_dim=64):
        super().__init__()
        self.time_encoding = TimeEncoding(T, embed_dim)
        self.down1 = Block(1, 32, embed_dim)          # 28 x 28
        self.down2 = Block(32, 64, embed_dim)         # 14 x 14
        self.down3 = Block(64, 128, embed_dim)        # 7 x 7
        self.middle = Block(128, 128, embed_dim)      # 3 x 3: sees the whole image
        self.up3 = Block(128 + 128, 64, embed_dim)    # 7 x 7
        self.up2 = Block(64 + 64, 32, embed_dim)      # 14 x 14
        self.up1 = Block(32 + 32, 32, embed_dim)      # 28 x 28
        self.out = nn.Conv2d(32, 1, kernel_size=1)

    def up(self, block, z, skip, emb):  # upsample z, concatenate the skip, convolve
        z = F.interpolate(z, size=skip.shape[-2:])
        return block(torch.cat([z, skip], dim=1), emb)

    def forward(self, xt, t):
        emb = self.time_encoding(t)
        d1 = self.down1(xt, emb)
        d2 = self.down2(F.max_pool2d(d1, 2), emb)
        d3 = self.down3(F.max_pool2d(d2, 2), emb)
        m = self.middle(F.max_pool2d(d3, 2), emb)
        u3 = self.up(self.up3, m, d3, emb)
        u2 = self.up(self.up2, u3, d2, emb)
        u1 = self.up(self.up1, u2, d1, emb)
        return self.out(u1)

torch.manual_seed(42)
model = UNet(T).to(device)
n_epochs = 5
optimizer = torch.optim.NAdam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(  # decay the lr to 0
    optimizer, T_max=n_epochs * (len(X_train) // 128 + 1))
huber = nn.HuberLoss()
for epoch in range(n_epochs):
    model.train()
    total, n_batches = 0.0, 0
    for idx in torch.randperm(len(X_train), device=device).split(128):
        x0 = X_train[idx]
        t = torch.randint(1, T + 1, (len(x0),), device=device)
        eps = torch.randn_like(x0)  # the target: the unscaled noise
        ab = alpha_bars[t][:, None, None, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        loss = huber(model(xt, t), eps)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total, n_batches = total + loss.item(), n_batches + 1
    print(f"epoch {epoch + 1}: mean training loss {total / n_batches:.4f}")

def generate_ddpm(model, n_images):
    model.eval()
    with torch.no_grad():
        xt = torch.randn(n_images, 1, 28, 28, device=device)
        for t in range(T, 0, -1):
            noise = torch.randn_like(xt) if t > 1 else torch.zeros_like(xt)
            eps_pred = model(xt, torch.full((n_images,), t, device=device))
            xt = (1 / alphas[t].sqrt()
                  * (xt - betas[t] / (1 - alpha_bars[t]).sqrt() * eps_pred)
                  + betas[t].sqrt() * noise)
        return ((xt + 1) / 2).clamp(0, 1).cpu()

torch.manual_seed(42)
images = generate_ddpm(model, 32)
print("generated images:", tuple(images.shape),
      f"mean pixel {images.mean().item():.3f} (training set: {X.mean().item():.3f})")

fig, axes = plt.subplots(4, 8, figsize=(8, 4))
for ax, image in zip(axes.flat, images):
    ax.imshow(image[0], cmap="binary")
    ax.axis("off")
fig.suptitle("Images generated by the diffusion model")
```

Expected output: the mean training loss falls from about 0.068 in the first epoch to about 0.038 in the fifth. The generated tensor has shape (32, 1, 28, 28) and a mean pixel value of roughly 0.38-0.41, against 0.286 for the training set: most samples are recognizable garments, but darker and more filled-in than real ones.

## 13. Class-conditional diffusion model
Source: book exercise 13 (part 2 of 2)
Solution: ours

Book exercise 13, second half: next, add the image class as an extra input to the model, and retrain it: you should now be able to control the class of the generated image. Same scaled-down setting as part 1 (Fashion MNIST, a small U-Net, T = 1,000, 5 epochs).

This part assumes part 1: the Starter contains the data (now with the labels, 0 to 9), the TimeEncoding module, the variance schedule, the Block module and the unconditional UNet of part 1. Change the UNet so that it also takes the class label: embed the label in a vector of the same size as the time encoding and add the two. Retrain it exactly as in part 1, feeding the labels. Write a sampler that takes a tensor of labels and generates one image per label, and use it to generate 8 images of each of the 10 classes. As a sanity check, compute the mean training image of each class and print the percentage of generated images that are closest (Euclidean distance) to the mean of their own requested class, next to the same percentage for 2,000 real images. Plot the 80 images, one row per class.

### Starter
```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, y = fetch_openml("Fashion-MNIST", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X = torch.tensor(X[:60_000], dtype=torch.float32).view(-1, 1, 28, 28) / 255
y = torch.tensor(y[:60_000].astype(int))
X_train, y_train = (X * 2 - 1).to(device), y.to(device)  # pixels in [-1, 1]

class TimeEncoding(nn.Module):  # sinusoidal encoding of the time step
    def __init__(self, T, embed_dim):
        super().__init__()
        p = torch.arange(T + 1).unsqueeze(1)
        angle = p / 10_000 ** (torch.arange(0, embed_dim, 2) / embed_dim)
        te = torch.empty(T + 1, embed_dim)
        te[:, 0::2] = torch.sin(angle)
        te[:, 1::2] = torch.cos(angle)
        self.register_buffer("time_encodings", te)

    def forward(self, t):
        return self.time_encodings[t]

T = 1000
t_grid = torch.linspace(0, T, T + 1)
f = torch.cos((t_grid / T + 0.008) / 1.008 * torch.pi / 2) ** 2
betas = torch.cat([torch.zeros(1), (1 - f[1:] / f[:-1]).clamp(max=0.02)]).to(device)
alphas = 1 - betas
alpha_bars = torch.cumprod(alphas, dim=0)  # fraction of the image's variance left

class Block(nn.Module):  # two 3x3 convolutions, with the time embedding added
    def __init__(self, in_channels, out_channels, embed_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.time_adapter = nn.Linear(embed_dim, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)

    def forward(self, x, emb):
        z = F.relu(self.norm1(self.conv1(x)))
        z = z + self.time_adapter(emb)[:, :, None, None]
        return F.relu(self.norm2(self.conv2(z)))

class UNet(nn.Module):
    def __init__(self, T, embed_dim=64):
        super().__init__()
        self.time_encoding = TimeEncoding(T, embed_dim)
        self.down1 = Block(1, 32, embed_dim)          # 28 x 28
        self.down2 = Block(32, 64, embed_dim)         # 14 x 14
        self.down3 = Block(64, 128, embed_dim)        # 7 x 7
        self.middle = Block(128, 128, embed_dim)      # 3 x 3: sees the whole image
        self.up3 = Block(128 + 128, 64, embed_dim)    # 7 x 7
        self.up2 = Block(64 + 64, 32, embed_dim)      # 14 x 14
        self.up1 = Block(32 + 32, 32, embed_dim)      # 28 x 28
        self.out = nn.Conv2d(32, 1, kernel_size=1)

    def up(self, block, z, skip, emb):  # upsample z, concatenate the skip, convolve
        z = F.interpolate(z, size=skip.shape[-2:])
        return block(torch.cat([z, skip], dim=1), emb)

    def forward(self, xt, t):
        emb = self.time_encoding(t)
        d1 = self.down1(xt, emb)
        d2 = self.down2(F.max_pool2d(d1, 2), emb)
        d3 = self.down3(F.max_pool2d(d2, 2), emb)
        m = self.middle(F.max_pool2d(d3, 2), emb)
        u3 = self.up(self.up3, m, d3, emb)
        u2 = self.up(self.up2, u3, d2, emb)
        u1 = self.up(self.up1, u2, d1, emb)
        return self.out(u1)
```

### Hints
1. In the UNet constructor, add an n_classes argument and an nn.Embedding with n_classes rows and embed_dim columns.
2. In the UNet's forward method, add a label argument, and make the embedding passed to every block the sum of the time encoding of t and the class embedding of the label. Nothing else in the network changes.
3. Create the model, the NAdam optimizer, the cosine learning rate scheduler and the Huber loss as in part 1.
4. The training loop is the same as in part 1 (random time steps, closed-form noising, predict the noise), except that each batch also takes the labels of its images and passes them to the model.
5. Write the sampler with a labels argument: the number of images is the number of labels. Start from standard normal noise and loop t from T down to 1 as in part 1.
6. At each step, call the model with the current images, a batch filled with t, and the labels, then apply the same DDPM reverse update. At the end map back to [0, 1] and clamp.
7. Build the labels 0, 0, ..., 1, 1, ..., 9 with 8 copies of each (arange then repeat_interleave) and generate the images.
8. For the check, stack the mean image of each class (computed over the training images with that label) and flatten them to vectors.
9. Use torch.cdist between the flattened generated images and the class means, take the argmin to get the nearest class, and print how often it equals the requested label. Do the same for the first 2,000 real images and their true labels as a reference.
10. Plot a 10 × 8 grid, one row per class, with the class name as the title of the first image of each row.

### Solution
Conditioning a diffusion model takes very little: the denoiser gets one more input. Here the class label goes through an embedding layer and is added to the time encoding, so every block of the U-Net knows both how noisy the image is and what it is supposed to become. During training the model learns to denoise a sneaker differently from a coat; at generation time you choose the label and the same reverse process pulls pure noise toward that class. Text-to-image models work the same way, with a text encoder's output in place of the class embedding.

The nearest-class-mean check is crude: it is right for only about 70% of real images, because shirts, pullovers and coats have similar mean images. The generated images scored 41-43% in our runs: far above the 10% of random guessing, so the labels are being obeyed, but below the real images, mostly because after such a short training some samples come out too dark or nearly blank. The plot is the real test: most images in a row should be the requested kind of garment.

```python
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_openml

device = "cuda" if torch.cuda.is_available() else "cpu"
X, y = fetch_openml("Fashion-MNIST", version=1, as_frame=False, return_X_y=True,
                    data_home="datasets")
X = torch.tensor(X[:60_000], dtype=torch.float32).view(-1, 1, 28, 28) / 255
y = torch.tensor(y[:60_000].astype(int))
X_train, y_train = (X * 2 - 1).to(device), y.to(device)  # pixels in [-1, 1]

class TimeEncoding(nn.Module):  # sinusoidal encoding of the time step
    def __init__(self, T, embed_dim):
        super().__init__()
        p = torch.arange(T + 1).unsqueeze(1)
        angle = p / 10_000 ** (torch.arange(0, embed_dim, 2) / embed_dim)
        te = torch.empty(T + 1, embed_dim)
        te[:, 0::2] = torch.sin(angle)
        te[:, 1::2] = torch.cos(angle)
        self.register_buffer("time_encodings", te)

    def forward(self, t):
        return self.time_encodings[t]

T = 1000
t_grid = torch.linspace(0, T, T + 1)
f = torch.cos((t_grid / T + 0.008) / 1.008 * torch.pi / 2) ** 2
betas = torch.cat([torch.zeros(1), (1 - f[1:] / f[:-1]).clamp(max=0.02)]).to(device)
alphas = 1 - betas
alpha_bars = torch.cumprod(alphas, dim=0)  # fraction of the image's variance left

class Block(nn.Module):  # two 3x3 convolutions, with the time embedding added
    def __init__(self, in_channels, out_channels, embed_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.time_adapter = nn.Linear(embed_dim, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)

    def forward(self, x, emb):
        z = F.relu(self.norm1(self.conv1(x)))
        z = z + self.time_adapter(emb)[:, :, None, None]
        return F.relu(self.norm2(self.conv2(z)))

class UNet(nn.Module):
    def __init__(self, T, n_classes=10, embed_dim=64):
        super().__init__()
        self.time_encoding = TimeEncoding(T, embed_dim)
        self.class_embedding = nn.Embedding(n_classes, embed_dim)
        self.down1 = Block(1, 32, embed_dim)          # 28 x 28
        self.down2 = Block(32, 64, embed_dim)         # 14 x 14
        self.down3 = Block(64, 128, embed_dim)        # 7 x 7
        self.middle = Block(128, 128, embed_dim)      # 3 x 3: sees the whole image
        self.up3 = Block(128 + 128, 64, embed_dim)    # 7 x 7
        self.up2 = Block(64 + 64, 32, embed_dim)      # 14 x 14
        self.up1 = Block(32 + 32, 32, embed_dim)      # 28 x 28
        self.out = nn.Conv2d(32, 1, kernel_size=1)

    def up(self, block, z, skip, emb):  # upsample z, concatenate the skip, convolve
        z = F.interpolate(z, size=skip.shape[-2:])
        return block(torch.cat([z, skip], dim=1), emb)

    def forward(self, xt, t, label):
        emb = self.time_encoding(t) + self.class_embedding(label)
        d1 = self.down1(xt, emb)
        d2 = self.down2(F.max_pool2d(d1, 2), emb)
        d3 = self.down3(F.max_pool2d(d2, 2), emb)
        m = self.middle(F.max_pool2d(d3, 2), emb)
        u3 = self.up(self.up3, m, d3, emb)
        u2 = self.up(self.up2, u3, d2, emb)
        u1 = self.up(self.up1, u2, d1, emb)
        return self.out(u1)

torch.manual_seed(42)
model = UNet(T).to(device)
n_epochs = 5
optimizer = torch.optim.NAdam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(  # decay the lr to 0
    optimizer, T_max=n_epochs * (len(X_train) // 128 + 1))
huber = nn.HuberLoss()
for epoch in range(n_epochs):
    model.train()
    total, n_batches = 0.0, 0
    for idx in torch.randperm(len(X_train), device=device).split(128):
        x0, label = X_train[idx], y_train[idx]
        t = torch.randint(1, T + 1, (len(x0),), device=device)
        eps = torch.randn_like(x0)  # the target: the unscaled noise
        ab = alpha_bars[t][:, None, None, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        loss = huber(model(xt, t, label), eps)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total, n_batches = total + loss.item(), n_batches + 1
    print(f"epoch {epoch + 1}: mean training loss {total / n_batches:.4f}")

def generate_ddpm(model, labels):
    model.eval()
    n_images = len(labels)
    with torch.no_grad():
        xt = torch.randn(n_images, 1, 28, 28, device=device)
        for t in range(T, 0, -1):
            noise = torch.randn_like(xt) if t > 1 else torch.zeros_like(xt)
            t_batch = torch.full((n_images,), t, device=device)
            eps_pred = model(xt, t_batch, labels)
            xt = (1 / alphas[t].sqrt()
                  * (xt - betas[t] / (1 - alpha_bars[t]).sqrt() * eps_pred)
                  + betas[t].sqrt() * noise)
        return ((xt + 1) / 2).clamp(0, 1).cpu()

torch.manual_seed(42)
labels = torch.arange(10, device=device).repeat_interleave(8)  # 8 images per class
images = generate_ddpm(model, labels)

# sanity check: which class's mean training image is each generated image closest to?
class_means = torch.stack([X[y == k].mean(dim=0) for k in range(10)]).flatten(1)
nearest = torch.cdist(images.flatten(1), class_means).argmin(dim=1)
real_nearest = torch.cdist(X[:2000].flatten(1), class_means).argmin(dim=1)
print(f"generated images closest to their own class mean: "
      f"{(nearest == labels.cpu()).float().mean().item():.0%} "
      f"(real images: {(real_nearest == y[:2000]).float().mean().item():.0%})")

names = ["T-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt",
         "sneaker", "bag", "ankle boot"]
fig, axes = plt.subplots(10, 8, figsize=(8, 10))
for row in range(10):
    for col in range(8):
        axes[row, col].imshow(images[row * 8 + col, 0], cmap="binary")
        axes[row, col].axis("off")
    axes[row, 0].set_title(names[row], fontsize=8, loc="left")
fig.suptitle("One row per requested class")
```

Expected output: the same training losses as part 1 (about 0.069 down to about 0.038). In our runs 41-43% of the generated images were closest to their own class mean, against 70% for real images and 10% for random guessing. In the plot most images in each row are the requested garment, with a few too dark or nearly blank.
