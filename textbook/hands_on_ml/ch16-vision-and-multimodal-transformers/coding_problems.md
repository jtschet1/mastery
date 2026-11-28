# Chapter 16 — Vision and Multimodal Transformers

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problems 1 and 6 used to be flashcards in
additional_exercises.md (cards 2 and 7) and were turned into tasks here.
Problems 7 and 8 are the two halves of the book's coding exercise 12
(fine-tune a ViT on Food 101, then compare with zero-shot CLIP), scaled
down to 10 food classes; the author hasn't published solutions for this
chapter, so those solutions are ours. Problems 2 to 5 are ours,
implementing the chapter's main ideas from scratch: a small ViT, MAE's
random masking, the DINO loss with its teacher updates, and CLIP's
contrastive loss. All solutions are ours, not the author's. Two book
exercises were left out because they need your own photo library and so
have no fixed data or checkable output: 13 (a CLIP search engine for your
photos) and 14 (captioning your photos with BLIP-2). Problem 6's by-hand
CLIP code and chapter 15's problem 9 (embedding search) are the pieces
exercise 13 is made of.

## 1. Images to ViT input tokens
Source: flashcard a2
Solution: ours

Turn a batch of images into the token sequence a ViT's encoder receives:
patch embeddings, a class token in front, and positional embeddings added.
Use the random batch of two 224 × 224 RGB images in the starter, a patch
size of 16 and an embedding size of 768, and print the tensor's shape after
each step: after the patch-embedding layer, after rearranging to
[batch, patches, embedding], after prepending the class token, and after
adding the positional embeddings.

Then verify what the patch-embedding layer really does: cut the images
into 16 × 16 patches by hand, flatten each patch into a vector of
3 × 16 × 16 = 768 values, apply the layer's weights as an ordinary linear
layer, and print whether the result matches the layer's output
(torch.allclose with atol=1e-4).

### Starter
```python
import torch
import torch.nn as nn

torch.manual_seed(42)
images = torch.randn(2, 3, 224, 224)
patch_size, embed_dim = 16, 768
```

### Hints
1. The patch embedding is an nn.Conv2d from 3 channels to embed_dim whose
   kernel size and stride both equal the patch size, so the kernel lands
   on each non-overlapping patch exactly once.
2. Create the class token as an nn.Parameter of shape [1, 1, embed_dim]
   and the positional embeddings as an nn.Parameter of shape
   [1, 197, embed_dim] (196 patches plus the class token), both
   initialized with small random values (standard deviation 0.02).
3. Apply the convolution: the output is a feature map of shape
   [B, embed_dim, 14, 14].
4. Flatten the two spatial dimensions into one (start_dim=2) and swap the
   last two dimensions, to get [B, 196, embed_dim].
5. Expand the class token along the batch dimension with expand() (no
   copy), and concatenate it in front of the patch tokens along
   dimension 1: [B, 197, embed_dim].
6. Add the positional embeddings; their leading dimension of 1 broadcasts
   across the batch.
7. For the check, cut the patches by hand: reshape the images to
   [B, 3, 14, 16, 14, 16] (each spatial axis split into 14 patches of 16
   pixels), permute to [B, 14, 14, 3, 16, 16] so the patch-grid axes come
   first, and reshape to [B, 196, 768].
8. The convolution's weight has shape [embed_dim, 3, 16, 16]. Flatten it
   to [embed_dim, 768]; the manual patch embedding is the patches times
   the transpose of that matrix, plus the convolution's bias.
9. Compare with the [B, 196, embed_dim] tensor from step 4.

### Solution
A Conv2d whose kernel_size and stride both equal the patch size is
equivalent to chopping the image into non-overlapping patches, flattening
each one, and applying the same linear layer to all of them. Its output is
a feature map, so flatten the spatial dimensions and move the embedding
dimension last. The manual check does the chopping explicitly; the
flattening order inside a patch must be channel, row, column to match the
layout of the convolution's weights.

cls_token and pos_embed are nn.Parameter tensors initialized with small
random values. The tokens then go through an nn.TransformerEncoder (built
with batch_first=True, in the chapter with activation="gelu"), and only
the class token's output, Z[:, 0], is normalized and passed to the
classification head. Problem 2 builds that full model.

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
images = torch.randn(2, 3, 224, 224)
patch_size, embed_dim = 16, 768

patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
pos_embed = nn.Parameter(torch.randn(1, 197, embed_dim) * 0.02)

Z = patch_embed(images)
print("after Conv2d:", tuple(Z.shape))  # [B, E, 14, 14]
patch_tokens = Z.flatten(start_dim=2).transpose(1, 2)
print("patch tokens:", tuple(patch_tokens.shape))  # [B, 196, E]
cls = cls_token.expand(patch_tokens.shape[0], -1, -1)  # [1, 1, E] -> [B, 1, E]
Z = torch.cat((cls, patch_tokens), dim=1)
print("with class token:", tuple(Z.shape))  # [B, 197, E]
Z = Z + pos_embed  # pos_embed is [1, 197, E], broadcast across the batch
print("with positions:", tuple(Z.shape))

B, C, H, W = images.shape
n = H // patch_size  # 14 patches per side
patches = images.reshape(B, C, n, patch_size, n, patch_size)
patches = patches.permute(0, 2, 4, 1, 3, 5)  # [B, 14, 14, 3, 16, 16]
patches = patches.reshape(B, n * n, C * patch_size * patch_size)  # [B, 196, 768]
weight = patch_embed.weight.flatten(start_dim=1)  # [E, 768]
manual_tokens = patches @ weight.T + patch_embed.bias
print("Conv2d equals patchify + linear:",
      torch.allclose(manual_tokens, patch_tokens, atol=1e-4))
```

Expected output: the shapes (2, 768, 14, 14), (2, 196, 768),
(2, 197, 768) and (2, 197, 768), then True for the equivalence check.

## 2. A small ViT trained on the digits dataset
Source: ours
Solution: ours

Build a vision transformer from PyTorch's basic layers and train it on
scikit-learn's digits dataset (1,797 grayscale 8 × 8 images, 10 classes).
Use 2 × 2 patches (16 patches per image), an embedding size of 64, a
2-layer nn.TransformerEncoder with 4 heads, GELU activations and
pre-normalization, a class token and learnable positional embeddings; the
class token's output goes through a LayerNorm and a linear classification
head.

The starter loads and splits the data. Train for 30 epochs with AdamW
(learning rate 1e-3, batch size 64), printing the test accuracy every 5
epochs. It runs in well under a minute on a CPU; the target is about 95%
test accuracy.

### Starter
```python
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32).reshape(-1, 1, 8, 8)
y = torch.tensor(y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
```

### Hints
1. In the constructor, create the patch embedding: an nn.Conv2d from 1
   channel to the embedding size, with kernel size and stride equal to
   the patch size.
2. Create the class token, an nn.Parameter of shape [1, 1, embed_dim], and
   the positional embeddings, an nn.Parameter of shape
   [1, number of patches + 1, embed_dim], both initialized with normal
   noise of standard deviation 0.02.
3. Create an nn.TransformerEncoderLayer with the embedding size, the
   number of heads, a feedforward size of 4 × the embedding size, GELU
   activation, batch_first=True and norm_first=True, and wrap it in an
   nn.TransformerEncoder with 2 layers (passing
   enable_nested_tensor=False avoids a harmless warning that this
   optimization can't be used with norm_first).
4. Create the final nn.LayerNorm and the nn.Linear head with 10 outputs.
5. In forward(), apply the patch embedding, flatten the spatial dimensions
   and transpose to [B, 16, embed_dim].
6. Expand the class token over the batch, concatenate it in front, and add
   the positional embeddings.
7. Run the encoder, take the output at position 0 (the class token),
   normalize it and apply the head.
8. Training loop: for each epoch, set training mode, shuffle the indices
   with torch.randperm() and split them into batches of 64; compute the
   cross-entropy loss, zero the gradients, backpropagate, step.
9. Every 5 epochs, switch to eval mode (this turns off dropout) and
   compute the test accuracy without gradients: the mean of argmax
   predictions equal to the labels.

### Solution
This is the original ViT at toy scale: chop the image into patches, embed
each patch linearly, prepend a class token, add positional embeddings, run
a standard encoder-only transformer, and classify from the class token's
output. Nothing in the encoder knows the patches form a grid; the
positional embeddings have to learn that, which is why ViTs need more data
than CNNs. On a tiny dataset like this one the model still does well
because the task is easy and the images have only 16 patches.

norm_first=True applies layer normalization before each sublayer
(pre-LN), which trains more stably than the original post-LN arrangement
and is what ViT uses; it's also why a final LayerNorm is applied before
the head.

```python
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32).reshape(-1, 1, 8, 8)
y = torch.tensor(y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)


class ViT(nn.Module):
    def __init__(self, img_size=8, patch_size=2, in_channels=1, embed_dim=64,
                 depth=2, num_heads=4, num_classes=10):
        super().__init__()
        n_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(in_channels, embed_dim,
                                     kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(
            torch.randn(1, n_patches + 1, embed_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            embed_dim, num_heads, dim_feedforward=4 * embed_dim,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, X):
        Z = self.patch_embed(X).flatten(start_dim=2).transpose(1, 2)
        cls = self.cls_token.expand(Z.shape[0], -1, -1)
        Z = torch.cat((cls, Z), dim=1) + self.pos_embed
        Z = self.encoder(Z)
        return self.head(self.norm(Z[:, 0]))


model = ViT()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(1, 31):
    model.train()
    for batch in torch.randperm(len(X_train)).split(64):
        loss = loss_fn(model(X_train[batch]), y_train[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if epoch % 5 == 0:
        model.eval()
        with torch.no_grad():
            accuracy = (model(X_test).argmax(dim=1) == y_test).float().mean()
        print(f"epoch {epoch}: loss {loss.item():.4f}, "
              f"test accuracy {accuracy.item():.4f}")
```

Expected output: the test accuracy climbs from about 0.72 after 5 epochs
to about 0.92 after 10 and 0.95 after 30 (0.9500 in our run on CPU; expect
0.94 to 0.97 on other machines). A small CNN would do a little better
here: with so little data, the ViT's lack of built-in image priors shows.

## 3. MAE-style patchify and random masking
Source: ours
Solution: ours

Implement the data plumbing of a masked autoencoder (MAE). Write three
functions. patchify(images, p) turns [B, C, H, W] images into
[B, N, p × p × C] flattened patches, and unpatchify(patches, p, C) inverts
it. random_masking(tokens, mask_ratio) keeps a random 25% of each
instance's tokens (a different random subset per instance): it returns the
visible tokens [B, N/4, D], a mask [B, N] with 1 for removed and 0 for
kept tokens in the original order, and ids_restore, the indices that put
a shuffled sequence back in the original order.

With the starter's images (seed 42), print: the patch tensor's shape and
whether unpatchify(patchify(x)) equals x; the visible tokens' shape and
the number of masked patches per image; then do what MAE's decoder does:
append zero vectors as mask tokens after the visible tokens, unshuffle
with ids_restore, and print whether the result equals the original patches
at kept positions and is zero at masked positions. Finally print the MSE
between that reconstruction and the original patches, averaged over the
masked patches only.

### Starter
```python
import torch

torch.manual_seed(42)
images = torch.randn(2, 3, 224, 224)
```

### Hints
1. patchify: reshape [B, C, H, W] to [B, C, H/p, p, W/p, p], splitting
   each spatial axis into (patch index, pixel within patch).
2. Permute so the two patch-index axes come right after the batch axis and
   the channel axis comes last: [B, H/p, W/p, p, p, C]. Then reshape to
   [B, N, p × p × C].
3. unpatchify: do the same steps backward. Reshape to
   [B, h, w, p, p, C] (h = w = √N), permute to [B, C, h, p, w, p], and
   reshape to [B, C, h × p, w × p].
4. random_masking: draw uniform noise of shape [B, N] and argsort it along
   dimension 1. This gives a random permutation per instance.
5. Argsort that permutation again to get ids_restore: the position each
   original token ended up at in the shuffled order.
6. The kept tokens are the first N × (1 − mask_ratio) entries of the
   permutation. Pick them out with torch.gather() along dimension 1; the
   index needs a trailing dimension expanded to the token size D.
7. Build the mask in shuffled order (0 for the first kept positions, 1 for
   the rest), then unshuffle it by gathering with ids_restore.
8. Decoder side: concatenate the visible tokens with N − kept zero vectors
   along dimension 1 (this is the shuffled order), then gather with
   ids_restore (expanded over D) to return to the original order.
9. For the masked-only loss, take the squared error averaged over each
   patch's values to get a [B, N] tensor, multiply by the mask, sum, and
   divide by the mask's sum.

### Solution
MAE pretrains a ViT by hiding about 75% of the patches and reconstructing
their pixels. Its encoder only processes the visible patches, a quarter of
the tokens, which is what makes pretraining cheap; a light decoder then
receives the encoded visible tokens plus a shared mask token at every
hidden position, restored to the original order, and predicts the pixels.
The loss is the mean squared error on the masked patches only.

The argsort trick does per-instance random sampling without loops:
sorting random noise yields a random permutation, its first entries are
the kept indices, and sorting the permutation itself gives the inverse
permutation used to unshuffle. Here the mask tokens are zeros and there is
no model, so the reconstruction is exact at kept positions and zero
elsewhere, and the masked-only MSE is just the mean square of the masked
pixels, close to 1 for standard normal images.

```python
import torch

torch.manual_seed(42)
images = torch.randn(2, 3, 224, 224)


def patchify(images, p):
    B, C, H, W = images.shape
    x = images.reshape(B, C, H // p, p, W // p, p)
    x = x.permute(0, 2, 4, 3, 5, 1)  # [B, H/p, W/p, p, p, C]
    return x.reshape(B, (H // p) * (W // p), p * p * C)


def unpatchify(patches, p, C=3):
    B, N, _ = patches.shape
    h = w = int(N ** 0.5)
    x = patches.reshape(B, h, w, p, p, C)
    x = x.permute(0, 5, 1, 3, 2, 4)  # [B, C, h, p, w, p]
    return x.reshape(B, C, h * p, w * p)


def random_masking(tokens, mask_ratio=0.75):
    B, N, D = tokens.shape
    n_keep = int(N * (1 - mask_ratio))
    ids_shuffle = torch.rand(B, N).argsort(dim=1)  # a random permutation per row
    ids_restore = ids_shuffle.argsort(dim=1)  # its inverse
    ids_keep = ids_shuffle[:, :n_keep]
    visible = torch.gather(tokens, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
    mask = torch.ones(B, N)
    mask[:, :n_keep] = 0  # in shuffled order: kept first
    mask = torch.gather(mask, 1, ids_restore)  # back to the original order
    return visible, mask, ids_restore


patches = patchify(images, 16)
print("patches:", tuple(patches.shape))
print("round trip exact:", torch.equal(unpatchify(patches, 16), images))

visible, mask, ids_restore = random_masking(patches)
print("visible:", tuple(visible.shape), "masked per image:", mask.sum(dim=1).tolist())

B, N, D = patches.shape
mask_tokens = torch.zeros(B, N - visible.shape[1], D)
restored = torch.cat((visible, mask_tokens), dim=1)  # still in shuffled order
restored = torch.gather(restored, 1, ids_restore.unsqueeze(-1).expand(-1, -1, D))
kept = mask == 0
print("kept positions match:", torch.equal(restored[kept], patches[kept]))
print("masked positions are zero:", bool((restored[~kept] == 0).all()))

per_patch_error = ((restored - patches) ** 2).mean(dim=-1)  # [B, N]
loss = (per_patch_error * mask).sum() / mask.sum()
print(f"MSE on masked patches: {loss.item():.4f}")
```

Expected output: patches (2, 196, 768); round trip exact: True; visible
(2, 49, 768) with 147 masked patches per image; kept positions match:
True; masked positions are zero: True; MSE on masked patches 1.0024.

## 4. The DINO loss and teacher updates
Source: ours
Solution: ours

Implement the three pieces of DINO's self-distillation and run a short
training loop on toy data. dino_loss(student_logits, teacher_logits,
center) is the cross-entropy between the teacher's distribution (centered
by subtracting the center, then sharpened with a temperature of 0.04, and
treated as a constant) and the student's distribution (temperature 0.1).
ema_update(teacher, student, momentum) moves each teacher parameter toward
the student's: teacher = momentum × teacher + (1 − momentum) × student.
update_center(center, teacher_logits, momentum) does the same kind of
moving average toward the batch mean of the teacher's logits.

The starter creates the student network, the data and a function that
makes two noisy views of a batch. Create the teacher as a frozen copy of
the student and the center as zeros. Run 200 steps of SGD (learning rate
0.1): each step, the student's output for one view is trained to match the
teacher's output for the other view, in both directions (average the two
losses), then the teacher and the center are updated. Print the loss every
50 steps, and at the end the number of different classes the teacher
predicts (argmax) over the 256 points, to confirm it has not collapsed to
a single output.

### Starter
```python
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
student = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 8))
X = torch.randn(256, 16)


def two_views(X, noise=0.1):
    """Stands in for two random augmentations of the same images."""
    return X + noise * torch.randn_like(X), X + noise * torch.randn_like(X)
```

### Hints
1. dino_loss: subtract the center from the teacher's logits, divide by the
   teacher temperature and apply a softmax over the last dimension. Detach
   the result: no gradient flows into the teacher.
2. Divide the student's logits by the student temperature and apply
   F.log_softmax().
3. The cross-entropy is minus the sum over the last dimension of teacher
   probabilities times student log-probabilities; return its batch mean.
4. ema_update: under torch.no_grad(), loop over the paired parameters of
   the teacher and the student; multiply the teacher's parameter by the
   momentum in place and add the student's parameter times
   (1 − momentum).
5. update_center: return momentum × center + (1 − momentum) × the mean of
   the teacher logits over the batch dimension (keep it as a [1, K]
   tensor so it broadcasts).
6. Create the teacher with copy.deepcopy() and turn off its gradients;
   create the center as zeros of shape [1, 8]; create an SGD optimizer on
   the student's parameters only.
7. Each step: get two views; run the student on both; run the teacher on
   both under torch.no_grad().
8. The loss is the average of dino_loss(student on view 1, teacher on
   view 2) and dino_loss(student on view 2, teacher on view 1).
9. Zero the gradients, backpropagate, step the optimizer. Then call
   ema_update with momentum 0.99 and update the center with the teacher's
   logits for both views concatenated.
10. At the end, run the teacher on X, take the argmax over the last
    dimension and count the unique values.

### Solution
DINO trains a student to predict the output of a teacher that sees a
different view of the same image, with no labels. The teacher is not
trained by gradient descent: its weights are an exponential moving average
of the student's, so it is a slowly changing, more stable version of the
student. The cross-view matching makes the representation invariant to the
augmentations.

Nothing in that objective stops both networks from outputting the same
thing for every input, so DINO adds two opposing tricks on the teacher's
side. Centering subtracts a running mean of the teacher's logits, which
stops any one output dimension from dominating; sharpening (a low teacher
temperature) makes the teacher's distribution peaked, which prevents the
opposite collapse to a uniform output. The final check counts how many
different classes the teacher assigns: more than one means it has not
collapsed. The real method also uses multi-crop (two large views for the
teacher, several small ones for the student) and a momentum that rises
toward 1 during training.

```python
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
student = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 8))
X = torch.randn(256, 16)


def two_views(X, noise=0.1):
    """Stands in for two random augmentations of the same images."""
    return X + noise * torch.randn_like(X), X + noise * torch.randn_like(X)


def dino_loss(student_logits, teacher_logits, center,
              student_temp=0.1, teacher_temp=0.04):
    teacher_probas = F.softmax((teacher_logits - center) / teacher_temp, dim=-1)
    teacher_probas = teacher_probas.detach()  # no gradient into the teacher
    student_log_probas = F.log_softmax(student_logits / student_temp, dim=-1)
    return -(teacher_probas * student_log_probas).sum(dim=-1).mean()


@torch.no_grad()
def ema_update(teacher, student, momentum=0.99):
    for teacher_param, student_param in zip(teacher.parameters(),
                                            student.parameters()):
        teacher_param.mul_(momentum).add_(student_param, alpha=1 - momentum)


def update_center(center, teacher_logits, momentum=0.9):
    batch_mean = teacher_logits.mean(dim=0, keepdim=True)
    return momentum * center + (1 - momentum) * batch_mean


teacher = copy.deepcopy(student).requires_grad_(False)
center = torch.zeros(1, 8)
optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
for step in range(1, 201):
    view1, view2 = two_views(X)
    s1, s2 = student(view1), student(view2)
    with torch.no_grad():
        t1, t2 = teacher(view1), teacher(view2)
    loss = (dino_loss(s1, t2, center) + dino_loss(s2, t1, center)) / 2
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    ema_update(teacher, student)
    center = update_center(center, torch.cat((t1, t2)))
    if step % 50 == 0:
        print(f"step {step}: loss {loss.item():.4f}")

with torch.no_grad():
    classes = teacher(X).argmax(dim=-1).unique()
print(f"teacher uses {len(classes)} of 8 classes")
```

Expected output: the loss falls steadily, 0.5297, 0.3814, 0.2873 and
0.2242 at steps 50, 100, 150 and 200 in our run (expect small differences
between machines), and the teacher uses 8 of 8 classes.

## 5. CLIP's contrastive loss
Source: ours
Solution: ours

Write clip_loss(image_embeds, text_embeds, logit_scale) for a batch of m
image-caption pairs, where row i of each tensor belongs to the same pair:
ℓ2-normalize both sets of embeddings, compute the m × m matrix of cosine
similarities, multiply it by logit_scale (the inverse temperature), and
average the cross-entropy over the rows (each image must pick its caption)
and over the columns (each caption must pick its image).

Using the starter's random embeddings (m = 8, 32 dimensions) and a
logit_scale of 1 / 0.07, print the loss in three situations: unrelated
random image and text embeddings; text embeddings equal to the image
embeddings plus a little noise (well aligned); and the aligned text
embeddings shifted by one row, so every caption is paired with the wrong
image.

### Starter
```python
import torch
import torch.nn.functional as F

torch.manual_seed(42)
m, dim = 8, 32
image_embeds = torch.randn(m, dim)
random_text_embeds = torch.randn(m, dim)
aligned_text_embeds = image_embeds + 0.1 * torch.randn(m, dim)
logit_scale = 1 / 0.07
```

### Hints
1. Normalize both embedding matrices along the last dimension with
   F.normalize(), so dot products become cosine similarities.
2. Compute the logits: logit_scale times the matrix product of the image
   embeddings and the transposed text embeddings. Entry (i, j) compares
   image i with caption j.
3. The correct class for row i is i (the diagonal), so the targets are
   torch.arange(m).
4. The image-to-text loss is F.cross_entropy() of the logits against the
   targets: each row is an m-way classification over captions.
5. The text-to-image loss is the same with the logits transposed: each
   column is an m-way classification over images.
6. Return the average of the two.
7. For the mismatched case, shift the aligned text embeddings by one row
   with torch.roll() along dimension 0.

### Solution
CLIP encodes the m images and the m captions, projects both into a shared
space, and treats each row of the similarity matrix as a classification
whose correct answer is on the diagonal; doing the same for the columns
makes the loss symmetric. This pulls matching pairs together and pushes
mismatched pairs apart, with every other caption in the batch serving as a
negative example, which is why the method needs very large batches.

The similarities are divided by a learned temperature (multiplied by
logit_scale, which CLIP stores as a log and caps at 100); without it, the
cosine similarities' range of −1 to 1 would be too narrow for the softmax
to become confident. Random embeddings give a loss well above
ln(8) ≈ 2.08, the value for a uniform guess, because the scaled random
similarities are confidently wrong for most pairs. Aligned embeddings
give a loss near 0, and pairing each caption with the wrong image gives a
large loss.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(42)
m, dim = 8, 32
image_embeds = torch.randn(m, dim)
random_text_embeds = torch.randn(m, dim)
aligned_text_embeds = image_embeds + 0.1 * torch.randn(m, dim)
logit_scale = 1 / 0.07


def clip_loss(image_embeds, text_embeds, logit_scale):
    image_embeds = F.normalize(image_embeds, dim=-1)
    text_embeds = F.normalize(text_embeds, dim=-1)
    logits = logit_scale * image_embeds @ text_embeds.T  # [m, m]
    targets = torch.arange(len(logits))  # pair i is on the diagonal
    loss_images = F.cross_entropy(logits, targets)  # each image picks a caption
    loss_texts = F.cross_entropy(logits.T, targets)  # each caption picks an image
    return (loss_images + loss_texts) / 2


print(f"random pairs:     {clip_loss(image_embeds, random_text_embeds, logit_scale).item():.4f}")
print(f"aligned pairs:    {clip_loss(image_embeds, aligned_text_embeds, logit_scale).item():.4f}")
shifted = torch.roll(aligned_text_embeds, shifts=1, dims=0)
print(f"mismatched pairs: {clip_loss(image_embeds, shifted, logit_scale).item():.4f}")
```

Expected output: random pairs 3.8912, aligned pairs 0.0001, mismatched
pairs 15.3080.

## 6. Zero-shot image classification with CLIP
Source: flashcard a7
Solution: ours

Classify two images with CLIP without any training, first with a pipeline
and then by hand. The starter loads scikit-learn's two sample photos (a
flower and a Chinese palace building) as PIL images and defines four
candidate labels. Use the checkpoint openai/clip-vit-base-patch32 (about
600 MB on first download).

With the zero-shot-image-classification pipeline, print the top label and
its score for each image, using the caption template "This is a photo of
a {}." Then do it by hand with CLIPProcessor and CLIPModel: get the image
and text embeddings, print their shapes and the cosine similarity matrix
(2 images × 4 captions), turn the similarities into probabilities, and
print each image's most likely label and probability. The probabilities
should match the pipeline's scores.

### Starter
```python
import torch
from PIL import Image
from sklearn.datasets import load_sample_image
from transformers import CLIPModel, CLIPProcessor, pipeline

names = ["flower.jpg", "china.jpg"]
images = [Image.fromarray(load_sample_image(name)) for name in names]
labels = ["flower", "building", "dog", "pizza"]
model_id = "openai/clip-vit-base-patch32"
```

### Hints
1. Create the pipeline with the task name zero-shot-image-classification
   and the model ID.
2. Call it on one PIL image with candidate_labels set to the label list
   and hypothesis_template set to the caption template. It returns a list
   of label/score dictionaries sorted by score; print the first.
3. By hand: load a CLIPProcessor and a CLIPModel from the same checkpoint.
4. Build the captions yourself by formatting each label into the template.
5. Call the processor with the captions as text and the list of images,
   asking for PyTorch tensors and padding (captions have different
   lengths). It tokenizes the text and resizes and normalizes the images.
6. Call the model on the processor's output without gradients. The output
   has image_embeds [2, 512] and text_embeds [4, 512], already
   ℓ2-normalized.
7. The cosine similarities are the image embeddings times the transposed
   text embeddings.
8. Multiply the similarities by the exponential of the model's logit_scale
   parameter (the learned inverse temperature, about 100) and apply a
   softmax over the captions to get probabilities.
9. Take the argmax per image and print the label and probability.

### Solution
The pipeline does everything in one call. By hand, a CLIPProcessor
prepares the captions and the images, a CLIPModel encodes both, and
outputs.image_embeds and outputs.text_embeds come back already
ℓ2-normalized, so image_embeds @ text_embeds.T gives the cosine
similarities. Multiplying them by clip_model.logit_scale.exp() and
applying a softmax gives the probabilities. If you encode images and text
separately with get_image_features() and get_text_features(), normalize
the features yourself.

The raw similarities look unimpressive (about 0.30 for the right caption
against 0.2 for the wrong ones); it's the multiplication by about 100 that
turns these small gaps into confident probabilities. Caption-like prompts
such as "This is a photo of a flower" work better than bare labels because
CLIP was trained on web captions; if you don't pass a hypothesis_template,
the pipeline still wraps each label in a similar caption template.

```python
import torch
from PIL import Image
from sklearn.datasets import load_sample_image
from transformers import CLIPModel, CLIPProcessor, pipeline

names = ["flower.jpg", "china.jpg"]
images = [Image.fromarray(load_sample_image(name)) for name in names]
labels = ["flower", "building", "dog", "pizza"]
model_id = "openai/clip-vit-base-patch32"

clip = pipeline(task="zero-shot-image-classification", model=model_id)
for name, image in zip(names, images):
    results = clip(image, candidate_labels=labels,
                   hypothesis_template="This is a photo of a {}.")
    print(f"pipeline, {name}: {results[0]['label']} ({results[0]['score']:.4f})")

clip_processor = CLIPProcessor.from_pretrained(model_id)
clip_model = CLIPModel.from_pretrained(model_id).eval()
captions = [f"This is a photo of a {label}." for label in labels]
inputs = clip_processor(text=captions, images=images, return_tensors="pt",
                        padding=True)
with torch.no_grad():
    outputs = clip_model(**inputs)
print("image_embeds:", tuple(outputs.image_embeds.shape),
      "text_embeds:", tuple(outputs.text_embeds.shape))
similarities = outputs.image_embeds @ outputs.text_embeds.T  # [2, 4]
print("cosine similarities:\n", similarities.round(decimals=3))
probas = (similarities * clip_model.logit_scale.exp()).softmax(dim=-1)
for name, row in zip(names, probas):
    best = row.argmax().item()
    print(f"by hand, {name}: {labels[best]} ({row[best].item():.4f})")
```

Expected output: the pipeline and the by-hand code agree: flower.jpg is
a flower with probability 0.9997 and china.jpg a building with probability
0.9990. The embeddings have shapes (2, 512) and (4, 512), and the cosine
similarities are about [0.303, 0.192, 0.212, 0.216] for the flower photo
and [0.167, 0.240, 0.159, 0.140] for the palace photo.

## 7. Fine-tune a pretrained ViT on Food 101
Source: book exercise 12 (part 1 of 2)
Solution: ours

Fine-tune a pretrained ViT on the Food 101 dataset
(torchvision.datasets.Food101) and report the accuracy you reach. Scaled
down to run in a few minutes on a 12 GB GPU: use only the first 10
classes (alphabetically, apple pie to breakfast burrito), 100 training
images and 50 test images per class, and fine-tune
google/vit-base-patch16-224-in21k for 2 epochs with a plain PyTorch loop
(AdamW, learning rate 5e-5, batch size 32). Print the mean training loss
of each epoch and the test accuracy; the scaled-down target is 90% or
more on these 10 classes.

Needs: pip install torchvision. The first run downloads the whole Food 101
archive (about 5 GB) to datasets/food101, whatever the subset size, and
the ViT checkpoint (about 350 MB).

### Starter
```python
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import Food101
from transformers import AutoImageProcessor, ViTForImageClassification

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
N_CLASSES = 10


def food_subset(split, per_class):
    """The first per_class images of each of the first N_CLASSES classes."""
    dataset = Food101("datasets/food101", split=split, download=True)
    counts, indices = [0] * N_CLASSES, []
    for index, label in enumerate(dataset._labels):
        if label < N_CLASSES and counts[label] < per_class:
            counts[label] += 1
            indices.append(index)
    return Subset(dataset, indices), dataset.classes[:N_CLASSES]


train_set, class_names = food_subset("train", per_class=100)
test_set, _ = food_subset("test", per_class=50)
```

### Hints
1. Load the image processor for the checkpoint with
   AutoImageProcessor.from_pretrained(). It resizes each image to
   224 × 224, rescales and normalizes the pixel values, and puts channels
   first.
2. Load ViTForImageClassification from the same checkpoint with
   num_labels set to the number of classes, which gives the model a new,
   untrained classification head; move it to the device.
3. Write a collate function for the DataLoader: it receives a list of
   (PIL image, label) pairs. Convert each image to RGB, run the processor
   on the list of images asking for PyTorch tensors, and return its
   pixel_values tensor together with a tensor of the labels.
4. Create a shuffling DataLoader for the training subset and a
   non-shuffling one for the test subset, both with batch size 32 and the
   collate function.
5. Create an AdamW optimizer with learning rate 5e-5.
6. For each epoch, put the model in training mode and loop over the
   training loader: move the batch to the device, call the model with
   pixel_values and labels (the output then has a loss attribute), zero
   the gradients, backpropagate, step, and accumulate the loss.
7. To evaluate, switch to eval mode and loop over the test loader without
   gradients: the prediction is the argmax of the output's logits; count
   the matches with the labels.
8. Print the test accuracy.

### Solution
ViTForImageClassification.from_pretrained(..., num_labels=10) loads the
ViT pretrained on ImageNet-21k and gives it a new, untrained classification
head on top of the class token's output. The matching image processor
applies the preprocessing the model was pretrained with (resize to
224 × 224, pixel values scaled to between −1 and 1). Converting to RGB
guards against the occasional grayscale or RGBA image, which would
otherwise crash the batch.

The chapter fine-tunes with the Hugging Face Trainer instead, whose
gotcha is remove_unused_columns=False (otherwise the Trainer drops the
image column before the collate function sees it); the manual loop here
is the same thing spelled out and doesn't need the accelerate package.
With a strong pretrained backbone, 100 images per class is enough for
these 10 classes; the full 101-class problem needs the whole training set
and more epochs.

```python
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import Food101
from transformers import AutoImageProcessor, ViTForImageClassification

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
N_CLASSES = 10


def food_subset(split, per_class):
    """The first per_class images of each of the first N_CLASSES classes."""
    dataset = Food101("datasets/food101", split=split, download=True)
    counts, indices = [0] * N_CLASSES, []
    for index, label in enumerate(dataset._labels):
        if label < N_CLASSES and counts[label] < per_class:
            counts[label] += 1
            indices.append(index)
    return Subset(dataset, indices), dataset.classes[:N_CLASSES]


train_set, class_names = food_subset("train", per_class=100)
test_set, _ = food_subset("test", per_class=50)

model_id = "google/vit-base-patch16-224-in21k"
processor = AutoImageProcessor.from_pretrained(model_id)
model = ViTForImageClassification.from_pretrained(
    model_id, num_labels=N_CLASSES).to(device)


def collate(examples):
    images = [image.convert("RGB") for image, _ in examples]
    labels = torch.tensor([label for _, label in examples])
    return processor(images, return_tensors="pt")["pixel_values"], labels


train_loader = DataLoader(train_set, batch_size=32, shuffle=True,
                          collate_fn=collate)
test_loader = DataLoader(test_set, batch_size=32, collate_fn=collate)

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
for epoch in range(2):
    model.train()
    total_loss = 0.0
    for pixel_values, labels in train_loader:
        pixel_values, labels = pixel_values.to(device), labels.to(device)
        loss = model(pixel_values=pixel_values, labels=labels).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
    print(f"epoch {epoch + 1}: mean training loss {total_loss / len(train_set):.4f}")

model.eval()
n_correct = 0
with torch.no_grad():
    for pixel_values, labels in test_loader:
        logits = model(pixel_values=pixel_values.to(device)).logits
        n_correct += (logits.argmax(dim=-1).cpu() == labels).sum().item()
print(f"ViT test accuracy on {N_CLASSES} classes: {n_correct / len(test_set):.3f}")
```

Expected output: this solution has not been run on Food 101 (torchvision
isn't installed in the repo's environment and the dataset is 5 GB); its
code was only checked on stand-in images. The training loss should fall
well below ln(10) ≈ 2.3 by the second epoch, and the test accuracy should
be around 0.9 or higher.

## 8. Zero-shot CLIP on Food 101
Source: book exercise 12 (part 2 of 2)
Solution: ours

The second half of the book's exercise: how well does a CLIP model do on
Food 101 zero-shot, with no training at all? Evaluate
openai/clip-vit-base-patch32 on the same test subset as part 1 (the first
10 classes, 50 test images each) and print its accuracy, to compare with
the fine-tuned ViT. Build one caption per class from the class name, such
as "a photo of apple pie, a type of food."

This assumes part 1's data setup, which the starter repeats (the dataset
download is shared). Needs: pip install torchvision.

### Starter
```python
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import Food101
from transformers import CLIPModel, CLIPProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
N_CLASSES = 10


def food_subset(split, per_class):
    """The first per_class images of each of the first N_CLASSES classes."""
    dataset = Food101("datasets/food101", split=split, download=True)
    counts, indices = [0] * N_CLASSES, []
    for index, label in enumerate(dataset._labels):
        if label < N_CLASSES and counts[label] < per_class:
            counts[label] += 1
            indices.append(index)
    return Subset(dataset, indices), dataset.classes[:N_CLASSES]


test_set, class_names = food_subset("test", per_class=50)
```

### Hints
1. Load the CLIPProcessor and the CLIPModel for the checkpoint; move the
   model to the device and put it in eval mode.
2. Build the captions: for each class name, replace underscores with
   spaces and insert it into a caption template that mentions food.
3. Write a collate function that returns the list of PIL images
   (converted to RGB) and a tensor of labels, and create a DataLoader
   over the test subset with batch size 32.
4. For each batch, call the processor with the captions as text and the
   batch's images, asking for PyTorch tensors and padding, and move the
   result to the device.
5. Call the model without gradients. Its logits_per_image output has
   shape [batch, 10]: the cosine similarity of each image with each
   caption, already multiplied by the learned logit scale.
6. The predicted class is the argmax over the captions; count how many
   predictions equal the labels.
7. Print the accuracy.

### Solution
Zero-shot classification with CLIP turns each class into a caption,
embeds the captions and the image in the same space, and picks the
caption most similar to the image. Nothing is trained: the class names
alone define the classifier. Adding context to the template ("a type of
food") helps, because CLIP was trained on web captions rather than bare
labels.

For simplicity this re-encodes the 10 captions with every batch; encoding
them once with get_text_features() and reusing the normalized embeddings
would be faster. On the full 101-class test set, this CLIP model's
published zero-shot accuracy is in the mid 80s (percent), below a
fine-tuned ViT but with no training data at all; on a 10-class subset both
numbers are higher, since there are fewer classes to confuse.

```python
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import Food101
from transformers import CLIPModel, CLIPProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
N_CLASSES = 10


def food_subset(split, per_class):
    """The first per_class images of each of the first N_CLASSES classes."""
    dataset = Food101("datasets/food101", split=split, download=True)
    counts, indices = [0] * N_CLASSES, []
    for index, label in enumerate(dataset._labels):
        if label < N_CLASSES and counts[label] < per_class:
            counts[label] += 1
            indices.append(index)
    return Subset(dataset, indices), dataset.classes[:N_CLASSES]


test_set, class_names = food_subset("test", per_class=50)

model_id = "openai/clip-vit-base-patch32"
clip_processor = CLIPProcessor.from_pretrained(model_id)
clip_model = CLIPModel.from_pretrained(model_id).to(device).eval()
captions = [f"a photo of {name.replace('_', ' ')}, a type of food."
            for name in class_names]


def collate(examples):
    images = [image.convert("RGB") for image, _ in examples]
    return images, torch.tensor([label for _, label in examples])


n_correct = 0
for images, labels in DataLoader(test_set, batch_size=32, collate_fn=collate):
    inputs = clip_processor(text=captions, images=images, return_tensors="pt",
                            padding=True).to(device)
    with torch.no_grad():
        logits = clip_model(**inputs).logits_per_image  # [batch, 10]
    n_correct += (logits.argmax(dim=-1).cpu() == labels).sum().item()
print(f"CLIP zero-shot accuracy on {N_CLASSES} classes: "
      f"{n_correct / len(test_set):.3f}")
```

Expected output: this solution has not been run on Food 101 either (same
reason as part 1; its code was only checked on stand-in images). The
accuracy should be high on these 10 classes, probably above 0.9.
