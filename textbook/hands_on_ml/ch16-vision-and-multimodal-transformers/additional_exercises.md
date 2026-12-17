# Chapter 16 — Vision and Multimodal Transformers

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's end-of-chapter questions are in
exercises.md, with answers written by Claude, since the author hasn't
published any. The two files together made 20 cards for this chapter; two
cards that asked for code (2 and 7) moved to coding_problems.md, so the
old numbering has gaps.

What changed in the revision: card 3 (fine-tuning a ViT with the Hugging
Face Trainer, and its gotchas) was removed because it was a library
workflow, not a concept; fine-tuning a ViT is covered by the coding
problems. The other old answers were made more self-contained. New cards
are numbered from 101 upward and come in two types: foundation cards (101
to 113; 114 and 115 are unused), which teach a concept the other cards rely on and are placed
before the first card that needs them, and scenario cards (116 to 121),
which describe a situation from practice to diagnose. So the file order is
the study order, not the numeric order. Every card ends with a
`### Choices` block for multiple-choice mode. All cards, Choices blocks and
figures (made by `figures/make_figures.py`) were written by Claude, not the
author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. Why does the cost of self-attention explode on large images, and what happens to it when you double an image's width and height?
Type: foundation

Self-attention compares every token with every token, so a layer computes one attention score per pair:

```math
scores = L²,  with  L = (H / p) × (W / p)
```

L is the number of tokens, H and W are the image's height and width in pixels, and p is the side of a patch. The cost is quadratic in the number of tokens, and the number of tokens is proportional to the image's area.

Doubling the width and the height quadruples the area, so there are 4 times as many patches and 4² = 16 times as many scores. Halving the patch side has exactly the same effect, which is why small patches are expensive.

Figure: attention_cost_scaling.svg | Attention scores per layer for global attention and for Swin-style windows

Example with 4 × 4 pixel patches on a 112 × 112 image: 28 × 28 = 784 tokens, so 784² = 614,656 scores per layer. At 224 × 224 it is about 9.8 million, and at 448 × 448 about 157 million.

This is the quadratic attention problem, and much of the chapter is ways around it: big patches (ViT, coarse), shrinking the keys and values (PVT), attention inside fixed windows (Swin, linear in the area), or reading the input through a short array of latent tokens (Perceiver). Models that keep global attention must downsample large images first, which hurts tasks that need fine detail.

Pages: 1047-1050 (Pyramid Vision Transformer for Dense Prediction Tasks; The Swin Transformer: A Fast and Versatile ViT)

### Choices
- Each token attends to a fixed number of neighbours, so the cost follows the number of tokens: doubling the width and height multiplies it by 4.
- Each patch is flattened into a longer vector as the image grows, so the cost follows the embedding size: doubling the width and height multiplies it by 2.
+ Every token attends to every token, so the cost is the square of the number of patches: doubling the width and height gives 4 times the patches and 16 times the cost.
- Every token attends to every token, so the cost is the square of the number of patches: doubling the width and height gives 2 times the patches and 4 times the cost.

## 102. What are dense prediction tasks, and why do they call for multiscale feature maps?
Type: foundation

A dense prediction task needs an output for every small region or every pixel of the image, not one label for the whole image. The main ones:
- Object detection: a bounding box and a class for each object.
- Semantic segmentation: a class for every pixel (road, car, sky).
- Instance segmentation: a separate pixel mask for each individual object.

Image classification is the opposite: one answer per image, for which one global representation is enough.

Dense tasks need two things at once. Fine spatial resolution, to place boundaries and find small objects; and rich semantic features, to know what things are. A network gets these at different depths: early feature maps are large and detailed but shallow in meaning, later ones are small and coarse but semantically rich. So architectures for dense prediction take feature maps at several scales from a backbone network and combine them, for example by upscaling the coarse maps and merging them with the fine ones before a final head predicts one class per pixel.

A regular ViT gives a single map at one coarse scale (one token per 16 × 16 patch), which is why it is a poor fit. A hierarchical ViT such as PVT outputs a pyramid, for instance grids of 64 × 48, 32 × 24, 16 × 12 and 8 × 6 for a 256 × 192 image, so it can replace the CNN backbone of an existing segmentation or detection model.

Pages: 1045, 1047-1049 (Pyramid Vision Transformer for Dense Prediction Tasks)

### Choices
- Tasks with very many classes, such as ImageNet-21k; they need multiscale feature maps because each scale is assigned to a different subset of the classes.
- Tasks on tightly packed batches of images; they need multiscale feature maps because the images of a batch have different sizes and must be padded to match.
- Tasks that output one label per image from every layer; they need multiscale feature maps so that the class token can be read at several depths and averaged.
+ Tasks that need an output per region or pixel, such as detection and segmentation; they combine large detailed maps for precise location with small deep maps for meaning.

## 1. What is an inductive bias? Give examples from common architectures, and explain how inductive biases trade off against the amount of training data.

An inductive bias is an assumption about the data that a model makes implicitly, because of its architecture:
- Linear models assume the data is linear.
- Convolutional neural networks (CNNs) assume locality (nearby pixels are strongly related) and translation invariance (a pattern learned in one location is useful everywhere else).
- Recurrent neural networks assume the inputs are ordered and that recent inputs matter more than older ones.
- Even chopping an image into patches injects a bias toward proximity: pixels in the same patch are assumed to be more strongly related than distant ones.

The trade-off: a correct bias is knowledge the model gets for free, so the more correct biases it has, the less training data it needs. A wrong bias hurts however much data you have, because the model can't unlearn its architecture.

A transformer has few biases: attention treats all positions alike and can connect any two tokens. So it must learn regularities such as "neighbouring pixels are related" from the data, and needs far more of it than a CNN; the original ViT needed over 300 million extra images to beat CNNs. Given enough data, though, a low-bias model often wins, because it is flexible enough to discover patterns that a strongly biased one would miss. The Perceiver pushes this furthest, taking raw pixels with almost no built-in assumptions.

Pages: 1034-1035, 1085 (The Original ViT; Perceiver: Bridging High-Resolution Modalities with Latent Spaces)

### Choices
+ An assumption a model makes implicitly through its architecture, such as locality in CNNs; correct biases cut the data needed, while models with few biases need more data but can find patterns others miss.
- An assumption a model makes implicitly through its architecture, such as locality in transformers; models with many biases need more data, which is why CNNs are trained on larger datasets than ViTs.
- A systematic error in the training labels, such as wolves always photographed in snow; it is removed by collecting more data, and it affects CNNs and transformers equally.
- The constant term added to each neuron's weighted sum; larger models have more of these terms, so they need more training data to estimate them reliably.

## 103. What does it mean that a teacher's weights are an exponential moving average of the student's (a momentum teacher)?
Type: foundation

It means the teacher is not trained at all. After each training step, the teacher's weights are nudged a little toward the student's current weights:

```math
θ_teacher ← m · θ_teacher + (1 − m) · θ_student
```

θ_teacher and θ_student are the two networks' weights, and m is a momentum close to 1 (for instance 0.99 or higher). With m = 0.99, each update keeps 99% of the old teacher and blends in 1% of the student, so the teacher is a smoothed average of the student's recent past: it changes slowly and steadily, even when the student's weights jump around from batch to batch.

Why do this? In self-distillation, the student is trained to match the teacher's output, yet no labels exist to train a real teacher. Using the student itself as the target would be a moving target that changes at every step; using a slowly moving average gives a stable target, and an average of many recent models tends to be a slightly better model than any one of them. Gradient descent only ever updates the student.

The trick appears in DINO (student and teacher see different views of an image) and in JEPA (the teacher encoder sees the full input, the student only part of it).

Pages: 1053, 1060 (DINO: Self-Supervised Visual Representation Learning; Other Major Vision Models and Techniques)

### Choices
- The teacher is trained by gradient descent with a momentum optimizer, and the student copies the teacher's weights exactly at the end of every epoch.
+ The teacher gets no gradient updates; after each step its weights move slightly toward the student's, so it is a slowly changing average of recent students and a stable target.
- The teacher is a frozen pretrained CNN, and the student's weights are averaged over the batch so that it follows the teacher's predictions smoothly.
- The teacher's logits are averaged over time and that average is subtracted from its outputs, so that no output dimension dominates its predictions.

## 104. In self-distillation, what is mode collapse, and how do centering and sharpening prevent it?
Type: foundation

When a student is trained only to match a teacher that is itself derived from the student, there is a trivial way to get a perfect score: both networks output the same thing for every image and ignore the input. That is mode collapse. The loss is minimal and the representation is useless. It has two forms, and DINO blocks each with one trick applied to the teacher's outputs.

Figure: dino_collapse.svg | The two ways to collapse, and the healthy case

- One dimension always wins. Centering fights this: DINO keeps a moving average of the teacher's logits and subtracts it from the logits. An output that is always high gets its advantage subtracted away, which forces the teacher to spread its predictions evenly across all outputs on average over time.
- The output is always uniform. Centering alone would push toward this: equal probabilities everywhere, still ignoring the image. Sharpening fights it: the teacher's logits are divided by a temperature smaller than 1, which exaggerates the differences and makes the teacher confident in its top predictions.

The two pull in opposite directions, and together they leave no shortcut: the outputs must be confident for each image yet varied across images, which is only possible if they depend on the image's content.

Note the direction of the temperature: below 1 to sharpen here, above 1 to soften the teacher's outputs in ordinary distillation.

Pages: 1054 (DINO: Self-Supervised Visual Representation Learning)

### Choices
- Collapse is the student memorizing the training images; centering crops each image around its centre and sharpening removes blur, so the student sees cleaner inputs.
- Collapse is the gradients vanishing in deep layers; centering normalizes each token's features and sharpening raises the learning rate, which keeps the updates large enough.
+ Collapse is both networks giving the same output for every image; centering subtracts the running mean of the teacher's logits so no output dominates, and sharpening uses a low temperature so outputs aren't uniform.
- Collapse is both networks giving the same output for every image; centering uses a high temperature to flatten the teacher's outputs, and sharpening adds the running mean of its logits.

## 4. Compare BEiT and MAE, two ways to pretrain ViTs with masked image modeling.

Masked image modeling borrows the idea of BERT's masked language modeling: hide some image patches and train the model to reconstruct them from the visible ones. No labels are needed, and the pretrained model does better on downstream tasks. The two methods differ in what is predicted.
- BEiT predicts token IDs, not pixels. A separately trained discrete variational autoencoder (dVAE) first turns each patch of the original image into a visual token ID, an integer from a fixed vocabulary. BEiT must predict the IDs of the masked patches, exactly like predicting masked words. The point is to avoid wasting capacity on unimportant pixel detail; the price is the extra tokenizer.
- MAE (masked autoencoder) drops the tokenizer and predicts raw pixel values directly. Its encoder-decoder is asymmetric: a large encoder processes only the visible patches, and a lightweight decoder reconstructs the whole image.

Figure: masked_autoencoder.svg | MAE: the expensive encoder never sees the masked patches

MAE masks 75% of the patches, so its encoder handles only a quarter of the tokens. Since attention cost is quadratic in the number of tokens, that makes pretraining dramatically cheaper and lets it scale to very large datasets. Afterward the decoder is thrown away and the encoder is kept for downstream tasks.

The much higher masking ratio than BERT's 15% works because images are highly redundant: a hidden patch is easy to guess from its neighbours unless most of them are hidden too.

Pages: 1058-1059 (Other Major Vision Models and Techniques)

### Choices
- BEiT predicts the raw pixels of masked patches with a large decoder, while MAE predicts token IDs from a dVAE; both encode the full image, masked patches included.
+ BEiT predicts the discrete token IDs that a dVAE assigns to masked patches, while MAE predicts their raw pixels with a large encoder that sees only the visible 25% and a light decoder.
- BEiT matches a moving-average teacher on augmented views, while MAE predicts a teacher's embeddings of the hidden region; neither one reconstructs anything about the masked patches.
- BEiT predicts the discrete token IDs that a dVAE assigns to masked patches, while MAE masks only 15% of them and reconstructs every patch with a decoder larger than its encoder.

## 105. What is a visual token ID, and how can continuous image or video features be turned into a fixed vocabulary?
Type: foundation

Text arrives as discrete tokens from a fixed vocabulary, so a language model can treat prediction as classification: choose one of, say, 30,000 token IDs. Image patches and video clips are continuous vectors with no vocabulary. To reuse language-model objectives (predict the masked token, predict the next token), the visual input is first quantized: each patch or clip is replaced by an integer ID from a fixed visual vocabulary. Two ways appear in the chapter:
- Clustering (VideoBERT). Each 1.5-second clip goes through a 3D CNN that gives a 1,024-dimensional feature vector. All the vectors from the training set are clustered with k-means, and each vector is replaced by the ID of its cluster. VideoBERT uses hierarchical k-means: 12 clusters, then 12 inside each, four levels deep, for 12⁴ = 20,736 clusters, which is much faster than a single k-means with 20,736 clusters and typically gives better ones.
- A discrete variational autoencoder (dVAE). A separate network is trained to encode an image as a grid of token IDs from a fixed vocabulary and to decode the IDs back into an image. BEiT uses the IDs as targets for masked patches; DALL·E generates them one by one and decodes the result.

The cost is information loss: a 1,024-dimensional continuous vector becomes one of 20,736 values. The gain is that vision becomes a classification problem over a vocabulary, like text. Not every model quantizes: ViT and CLIP feed continuous patch embeddings straight in, and MAE predicts raw pixels.

Pages: 1059, 1066-1067, 1083 (Other Major Vision Models and Techniques; VideoBERT: A BERT Variant for Text plus Video; DALL·E: Generating Images from Text Prompts)

### Choices
- It is the position index of a patch in the image grid; a fixed vocabulary is obtained by giving each row and column its own learnable positional embedding.
- It is the class label predicted for a patch by an object detector; a fixed vocabulary is obtained by keeping only regions whose detection confidence is high enough.
- It is the continuous embedding of a patch after the linear projection; a fixed vocabulary is obtained by normalizing every embedding to unit length before attention.
+ It is an integer standing for a patch or clip, taken from a fixed vocabulary; it is obtained by clustering feature vectors with k-means or by training a discrete autoencoder.

## 5. What's the difference between single-stream and dual-stream multimodal transformers, and how does ViLBERT's co-attention connect its two streams?

A single-stream model, such as VideoBERT, fuses the modalities early: the text tokens and the visual tokens are concatenated into one sequence and processed by one encoder, whose self-attention mixes them from the first layer. It is simple, but it treats both modalities identically.

A dual-stream model, such as ViLBERT, gives each modality its own encoder, connected in their upper layers. The reasons:
- Modalities may need different amounts of processing. ViLBERT's visual inputs come from a frozen, pretrained object detector (Faster R-CNN, one feature vector per detected region), so they are already high level, whereas raw text needs many layers before it is.
- A model pretrained on text alone, like BERT, may be damaged by being forced to digest a foreign kind of input.

So ViLBERT's text stream starts with BERT's layers, with co-attention layers on top, and its visual stream consists only of co-attention layers.

Figure: co_attention.svg | Co-attention: each stream keeps its own queries and borrows the other stream's keys and values

Co-attention is two-way cross-attention. In each pair of connected layers, the text stream's attention uses the text tokens as queries and the image regions as keys and values, while the visual stream's attention does the reverse. Each modality thus refines its own representations by looking at the other, and neither sequence is ever merged into the other.

Pages: 1070-1073 (VideoBERT: A BERT Variant for Text plus Video; ViLBERT: A Dual-Stream Transformer for Text plus Image)

### Choices
+ Single-stream models concatenate both modalities into one sequence for one encoder; dual-stream models give each its own encoder, linked by co-attention, where each stream's queries attend to the other stream's keys and values.
- Single-stream models give each modality its own encoder; dual-stream models concatenate both into one sequence, where co-attention is ordinary self-attention applied twice in each layer.
- Single-stream models process text only and dual-stream models add images; co-attention means that the two encoders share all their weights so that both modalities are treated identically.
- Single-stream models concatenate both modalities into one sequence for one encoder; dual-stream models keep two encoders that never interact, and co-attention compares their final class tokens with a cosine similarity.

## 106. What is contrastive learning?
Type: foundation

Contrastive learning trains a model by comparing examples rather than by predicting labels: the model learns representations (embeddings) in which things that belong together end up close, and things that don't end up far apart.

The ingredients:
- Positive pairs: two items that should match. In CLIP, an image and its own caption.
- Negative pairs: items that should not match. In CLIP, an image and any other caption in the batch.
- A similarity measure between embeddings, usually cosine similarity.
- A loss that pulls positive pairs together and pushes negative pairs apart.

Where the pairs come from is what makes it cheap: 400 million image-caption pairs scraped from the internet supply positives for free, and every other item in the batch serves as a negative. No class labels are involved.

Negatives are essential. With positives alone, the model could map everything to the same point and satisfy the loss perfectly. And the more negatives it sees, the finer the distinctions it must draw; with too few, it can separate the pairs using incidental details of the positives, which is why contrastive methods like very large batches.

Compare with masked or next-token prediction, which learn by reconstructing part of the input, and with self-distillation as in DINO, which uses no negatives at all and needs other tricks to avoid collapse. Direct preference optimization in Chapter 15 is another instance: a chosen answer against a rejected one.

Pages: 1001, 1075-1076, 1079-1080 (Direct Preference Optimization (DPO); CLIP: A Dual-Encoder Text plus Image Model Trained with Contrastive Pretraining)

### Choices
- Training a model to rebuild hidden parts of its input from the visible parts, so that it learns useful features without any labels or pairs of examples.
- Training a small student to reproduce the softened output probabilities of a large teacher, so that it keeps most of the teacher's accuracy at lower cost.
+ Training a model so that embeddings of matching pairs are pulled together and those of mismatched pairs are pushed apart, learning from comparisons instead of class labels.
- Training two networks against each other, one producing fake examples and the other telling real from fake, until the fakes can no longer be distinguished.

## 107. In CLIP, why are the embeddings ℓ2-normalized, and why should the similarity of a mismatched image-caption pair be near 0 rather than −1?
Type: foundation

ℓ2 normalization rescales a vector to length 1 by dividing it by its norm. After it, only the vector's direction is left, and the dot product of two normalized vectors is exactly their cosine similarity:

```math
u · v = ‖u‖ ‖v‖ cos(angle) = cos(angle)   when ‖u‖ = ‖v‖ = 1
```

u and v are two embeddings, ‖u‖ is the length of u, and the angle is the one between them. So one matrix product between m normalized image embeddings and m normalized caption embeddings gives all m × m cosine similarities at once, each between −1 (opposite) and +1 (same direction). Normalizing also means the model can't make a pair look similar just by making the vectors long.

Why aim for 0 on mismatched pairs? A similarity of −1 would mean that the image and the caption are opposites, which is a strong and specific relationship. A photo of a ladybug and the caption "a red sports car" are not opposites; they are simply unrelated. Unrelated things behave like random vectors, and two random vectors in a high-dimensional space are almost certainly close to perpendicular, so their cosine similarity is close to 0. Besides, one image cannot be opposite to thousands of different captions at once: a vector has only one opposite direction, but a high-dimensional space has room for a huge number of nearly perpendicular ones.

So the target pattern in the similarity matrix is values near +1 on the diagonal (true pairs) and near 0 everywhere else.

Pages: 1079, 1082 (CLIP: A Dual-Encoder Text plus Image Model Trained with Contrastive Pretraining)

### Choices
- Normalizing makes each embedding sum to 1 like a probability distribution; mismatched pairs should score 0 because probabilities cannot be negative.
+ Normalizing to unit length makes the dot product equal the cosine similarity; unrelated pairs act like random high-dimensional vectors, which are nearly perpendicular, so their similarity is about 0.
- Normalizing to unit length makes the dot product equal the cosine similarity; mismatched pairs should score 0 because the softmax cannot handle negative logits.
- Normalizing subtracts the batch mean from each embedding; mismatched pairs should score 0 because centred vectors always have a cosine similarity of 0 with one another.

## 6. Walk through CLIP's contrastive training loss for a batch of m image-caption pairs.

CLIP has an image encoder and a text encoder, and learns to give an image and its caption similar vectors. For a batch of m pairs:
1. Encode the m images and the m captions, and project both with a linear layer into a shared space with the same number of dimensions. ℓ2-normalize every vector (rescale it to length 1).
2. Compute the m × m matrix of cosine similarities: entry (i, j) compares image i with caption j. The true pairs sit on the main diagonal.
3. Divide all the similarities by a learned temperature (a trainable scalar), because values between −1 and +1 are too narrow a range to act as logits.
4. Treat row i as an m-way classification problem, "which caption goes with image i?", whose correct class is i, and compute its cross-entropy. Do the same for each column: "which image goes with caption i?".
5. The loss is the mean over all rows and columns.

Figure: clip_similarity_matrix.svg | CLIP's loss is a classification loss along every row and every column

Minimizing it pulls matching pairs together and pushes mismatched pairs apart. Ideally the diagonal is near +1 and the rest near 0, not −1, since unrelated high-dimensional vectors are nearly perpendicular.

Every other caption in the batch serves as a negative example, so the method needs very large batches: CLIP used 32,768 pairs. With too few negatives the model can overfit details of the positive pairs.

Pages: 1078-1080 (CLIP: A Dual-Encoder Text plus Image Model Trained with Contrastive Pretraining)

### Choices
- Concatenate each image with each caption, pass the pair through one encoder, and train a binary head on the class token to say whether the two match, using hard negatives.
- Normalize the embeddings, compute the m × m cosine similarities, and minimize the mean squared error between this matrix and a matrix of +1 on the diagonal and −1 elsewhere.
+ Normalize the embeddings, compute the m × m cosine similarities, divide by a learned temperature, and average the cross-entropy of every row and column with the diagonal entry as the correct class.
- Mask some caption tokens and some image patches, and train both encoders to predict the missing pieces from the other modality, averaging the two reconstruction losses.

## 108. How does CLIP classify images zero-shot, and what is a linear probe?
Type: foundation

Zero-shot classification means classifying into classes the model was never trained to predict, with no additional training. CLIP can do it because it embeds images and text in the same space:
1. Write each class name as a short caption, for example "This is a photo of a ladybug.", and encode all of them with CLIP's text encoder: one vector per class.
2. Encode the image with CLIP's image encoder.
3. Compute the cosine similarity between the image vector and each class vector, and pick the most similar class. For probabilities, scale the similarities by the learned temperature and apply a softmax.

To classify flowers instead of insects, you only change the list of names. Wording matters: captions that resemble those found on the web, which is what CLIP was trained on, work better than bare class names, so it is worth trying a few prompt templates.

A linear probe is the standard way to measure how good a model's features are: freeze the pretrained model, compute its features for a labeled dataset, and train only a linear classifier on top of them. It needs labels, unlike zero-shot classification, but far less training than fine-tuning.

On roughly 60% of the datasets tested, zero-shot CLIP beat a linear probe on the features of a ResNet-50, including on ImageNet. CLIP is strongest on everyday web-like pictures and with few examples per class, and weaker on domain-specific images such as satellite or medical ones.

Pages: 1076-1077, 1080-1081, 1083 (CLIP: A Dual-Encoder Text plus Image Model Trained with Contrastive Pretraining)

### Choices
- CLIP generates a caption for the image token by token and matches its words against the class names; a linear probe is a single attention head used to inspect what the model looks at.
- CLIP is fine-tuned for one epoch on a few labeled images per class; a linear probe is a classifier trained on raw pixels, used as the weakest possible baseline.
- CLIP embeds the image and one caption per class name and picks the most similar caption; a linear probe is a learned temperature that rescales those similarities before the softmax.
+ CLIP embeds the image and one caption per class name and picks the most similar caption; a linear probe is a linear classifier trained on a frozen model's features to gauge their quality.

## 109. How does DALL·E generate an image from a text prompt, and how does DALL·E 2 differ?
Type: foundation

DALL·E treats image generation as text generation with a longer vocabulary.
- Tokens: a discrete variational autoencoder (dVAE) converts any image into a sequence of visual token IDs from a fixed vocabulary, and can convert such a sequence back into an image.
- Model: a GPT-like decoder-only transformer.
- Training: on millions of image-caption pairs, each example is one sequence, the caption's text tokens followed by the image's visual tokens, and the model learns next token prediction over the whole sequence.
- Inference: feed only the text tokens. The model continues the sequence with visual tokens, one at a time, until the image is complete, and the dVAE decodes them into pixels.

So the image is produced autoregressively, exactly like a sentence, and the prompt conditions it simply by coming first in the sequence.

DALL·E 2 works very differently. The text goes through a CLIP model, which outputs a text embedding; that embedding is fed to a diffusion model, which uses it to guide its image generation process. (Diffusion models, covered in Chapter 18, start from noise and refine it step by step.) There are no visual tokens and no next token prediction. The result is higher-quality images.

The contrast worth remembering: DALL·E is an autoregressive transformer over discrete image tokens, while DALL·E 2 is a diffusion model conditioned on a CLIP embedding. CLIP by itself generates nothing; it only embeds and compares.

Pages: 1083-1084 (DALL·E: Generating Images from Text Prompts)

### Choices
+ DALL·E is a GPT-like model that continues the text tokens with discrete image tokens, one at a time, decoded by a dVAE; DALL·E 2 feeds a CLIP text embedding to a diffusion model.
- DALL·E feeds a CLIP text embedding to a diffusion model that refines noise step by step; DALL·E 2 is a GPT-like model that continues the text tokens with discrete image tokens.
- DALL·E searches a database for the image whose CLIP embedding is most similar to the prompt's; DALL·E 2 blends the closest matches with a lightweight decoder.
- DALL·E masks all the image patches and predicts their raw pixels from the text in a single pass; DALL·E 2 repeats that process at several resolutions, from coarse to fine.

## 110. What is the Perceiver's latent bottleneck, and why does it make the cost linear in the input size?
Type: foundation

The Perceiver's main input is not the data: it is a fairly short sequence of latent tokens (512, for instance), whose initial values are learned during training. The data, chopped into its smallest pieces such as individual pixels, enters only through cross-attention layers, where the latent tokens are the queries and the input tokens are the keys and values. Between those cross-attention layers, ordinary transformer encoder layers process the latent tokens alone.

The latent tokens act like the hidden state of a recurrent network: a small working memory that is updated each time the model looks at the input again. (When the processing blocks share their weights, the Perceiver really is a recurrent network.)

Why it is cheap. Cross-attention computes one score per query-key pair:

```math
direct self-attention:  50,176² ≈ 2.5 billion scores
Perceiver cross-attention:  50,176 × 512 ≈ 25.7 million scores
```

50,176 is the number of pixels in a 224 × 224 image and 512 the number of latent tokens. That is about 100 times less, and the cost grows linearly with the number of input tokens, since each new input token adds only 512 scores. The self-attention among the latents costs 512², which doesn't depend on the input at all.

Because no patching is needed, the same architecture handles any modality with few built-in assumptions. Perceiver IO applies the same trick on the way out: output query tokens attend to the latents, so the cost is linear in the output size too.

Pages: 1086-1089, 1093 (Perceiver: Bridging High-Resolution Modalities with Latent Spaces; Perceiver IO: A Flexible Output Mechanism for the Perceiver)

### Choices
- The inputs are grouped into windows of 49 tokens that attend only among themselves, so each input token has a fixed cost and the total grows linearly.
+ A short learned sequence of latent tokens reads the inputs through cross-attention and is then processed by itself, so the cost is inputs × latents rather than inputs squared.
- The keys and values are downsampled by a strided convolution before attention while the queries stay at full size, which divides the number of scores by a constant.
- The inputs are compressed into discrete token IDs by an autoencoder before entering the model, so the transformer handles a short sequence from a small vocabulary.

## 111. How do the Perceiver's Fourier positional encodings work, and how many dimensions does a pixel token have?
Type: foundation

The Perceiver feeds raw pixels, and attention has no idea where each one came from, so every pixel's position is described by a vector of sines and cosines of its coordinates at several frequencies, much like the sinusoidal encodings of the original Transformer but covering all of the input's dimensions. This vector is concatenated to the pixel's features (not added).

For a pixel at coordinates x and y, each normalized to between −1 and 1, the encoding contains:

```math
x, y,  then for each of K frequencies f:  sin(π f x), sin(π f y), cos(π f x), cos(π f y)
size = d (2K + 1)
```

d is the number of input dimensions (1 for audio, 2 for images, 3 for video), and K is the number of frequencies, typically 6. The frequencies f are equally spaced from 1 up to μ / 2, where μ is the target resolution (224 for a 224 × 224 image). Low frequencies say roughly where a pixel is; high frequencies distinguish close neighbours. The top frequency is μ / 2 because of the sampling theorem: with samples spaced Δ apart, nothing above 1 / (2Δ) can be measured, so going higher adds no information.

Counting for an image with K = 6: the encoding has 2 × (2 × 6 + 1) = 26 dimensions. With the 3 colour values, a pixel token has 3 + 26 = 29 dimensions, which a linear layer then projects to the model's size (512, for instance).

Compare ViT, which adds a learned positional embedding per patch: that cannot be transferred to another image size without adjustment, whereas a Fourier encoding is a fixed function of the coordinates.

Pages: 1087, 1113 (Perceiver: Bridging High-Resolution Modalities with Latent Spaces)

### Choices
- A learned embedding per pixel position is added to the pixel's colour values, so the token keeps 3 dimensions before it is projected to the model's size.
- The pixel's row and column indices are one-hot encoded and concatenated to its colour values, giving 3 + 224 + 224 = 451 dimensions for a 224 × 224 image.
- Sines and cosines of the coordinates at K frequencies are added to the colour values, giving d × K = 12 dimensions for an image with K = 6.
+ Each coordinate, plus its sines and cosines at K frequencies, is concatenated to the colour values: d(2K + 1) = 26 position dimensions for an image with K = 6, so 29 in total.

## 112. Why do models such as Flamingo and BLIP-2 freeze a pretrained vision model and a pretrained language model, and train only a small bridge between them?
Type: foundation

Freezing a model means not updating its weights during training. A model that takes images and text and generates free-form text could be trained from scratch, but that needs enormous data and compute, and excellent single-modality models already exist. So these models reuse two of them, one that turns an image into feature tokens and a large language model that reads and writes text, and train only a small set of new components that connect them.

What the bridge must do:
- Translate: the vision model's outputs live in a different space from the language model's token embeddings, so they have to be mapped into something the language model can use.
- Compress: an image yields many feature tokens. Both models reduce them to a short, fixed number of tokens with Perceiver-style latent tokens that attend to the image features (Flamingo's Resampler, BLIP-2's query tokens), which avoids the quadratic attention problem.

Why freeze rather than fine-tune everything:
- Cost: far fewer trainable weights, so much less computation and paired data. BLIP-2 even outperformed Flamingo with a much smaller model.
- Preservation: training a text-only model on a foreign kind of input can damage what it already knows. Frozen weights can't be damaged.

The two bridges differ in where they connect. Flamingo inserts new gated cross-attention layers between the language model's blocks. BLIP-2 leaves the language model untouched and feeds the bridge's outputs in at the input, like a prefix of soft visual tokens placed before the text.

Pages: 1071, 1094-1095, 1099, 1103 (ViLBERT: A Dual-Stream Transformer for Text plus Image; Flamingo: Open-Ended Visual Dialogue; BLIP and BLIP-2)

### Choices
- Because frozen models run faster at inference than trainable ones; the bridge is a small distilled copy of the language model that takes its place once training on image-text pairs is finished.
- Because gradients cannot flow through pretrained models of different modalities; the bridge is therefore trained separately on text alone and is attached to the vision model only at inference time.
+ Because it reuses what both models already know at a fraction of the training cost without damaging them; the bridge only learns to compress image features into a form the language model can use.
- Because large pretrained models already share one embedding space across modalities; the bridge only has to reorder the image tokens so that they follow the reading order of the text.

## 8. How does Flamingo add visual inputs to a frozen pretrained LLM without disrupting it at the start of training?

Flamingo inserts new gated xattn-dense modules before every block of the frozen large language model (LLM). Each module contains a cross-attention layer followed by a feedforward module, each with a skip connection. In the cross-attention, the queries are the text tokens and the keys and values are visual tokens: a short sequence produced for each image by a Perceiver-style Resampler from the frozen vision encoder's outputs.

The danger is that new, randomly initialized layers placed inside a working language model would inject noise into every block and wreck its outputs from the first step. The fix is tanh gating: the output of the cross-attention layer and the output of the feedforward module are each multiplied by tanh(α), where α is a learnable scalar, one per gate, initialized to 0.

```math
output = input + tanh(α) × new_layer(input)
```

Figure: tanh_gate.svg | The gate starts closed and opens as α is learned

Since tanh(0) = 0, at the start everything flows through the skip connections and the model behaves exactly like the original LLM. During training the model gradually learns to open the gates, and visual information starts to influence the text.

One more detail: the cross-attention is masked so that each text token sees only the visual tokens of the closest image located before it. Earlier images remain reachable indirectly, because earlier text tokens absorbed them and the LLM's own self-attention looks back at those text tokens.

Pages: 1095-1096 (Flamingo: Open-Ended Visual Dialogue)

### Choices
- It concatenates the visual tokens with the text tokens at the input and fine-tunes the whole language model with a very small learning rate, so its weights change only slightly.
- It adds cross-attention layers whose weights are copied from the language model's own self-attention layers, so their outputs resemble what the model already computes.
+ It inserts cross-attention layers whose outputs are multiplied by tanh(α) with α initialized to 0, so at first only the skip connections carry signal and the model is unchanged.
- It inserts cross-attention layers whose outputs are multiplied by tanh(α) with α initialized to 1, so the visual signal is strongest at first and is gradually reduced.

## 113. What is hard negative mining?
Type: foundation

In tasks that teach a model to tell matches from non-matches, a negative example is a non-matching pair, such as an image with a caption that describes something else. Hard negative mining means deliberately choosing negatives that are difficult to tell apart from the positive, instead of picking them at random.

Why random negatives are not enough: they are mostly too easy. Given a photo of a chimpanzee, a random caption from the batch might be "A spacecraft". The model can reject it by noticing the crudest differences, so the example produces almost no learning signal, and the model never has to learn fine distinctions.

A hard negative for the same photo is "A gorilla": wrong, but close. To reject it, the model must actually look at what separates a chimpanzee from a gorilla. Training on such cases is what sharpens the representation.

How to find them: use the model's own similarity scores. In BLIP-2's image-text matching task, the negatives for an image are sampled so that captions with a higher similarity to it, according to the image-text contrastive scores computed on the same batch, are more likely to be drawn. The model's current confusions become its next exercises.

Compare with CLIP's answer to the same problem: no selection at all, just a huge batch (32,768 pairs), so that some difficult negatives are bound to be present.

Pages: 1080, 1103 (CLIP: A Dual-Encoder Text plus Image Model Trained with Contrastive Pretraining; BLIP and BLIP-2)

### Choices
+ Choosing non-matching examples that closely resemble the true match, such as "a gorilla" for a chimpanzee photo, because easy random negatives teach the model very little.
- Choosing matching examples that the model already scores highly and repeating them more often, because confident positives stabilize the training of the matching head.
- Removing from the dataset the web-scraped captions that describe their image poorly, because noisy pairs act as false positives during pretraining.
- Enlarging the batch until it holds tens of thousands of pairs, because every additional random caption is an equally informative negative example.

## 9. BLIP-2 bridges a frozen image encoder and a frozen LLM with a Q-Former. How is it trained?

The Q-Former (querying transformer) has BERT-base's architecture and starts from BERT-base's weights, plus new, randomly initialized cross-attention layers in every other layer that attend to the frozen image encoder's visual tokens. It processes text tokens together with a set of trainable query tokens (Perceiver-style latent tokens). Training has two stages.

Stage 1 trains the Q-Former on image-caption pairs with three objectives at once, each using its own attention mask between queries and text:
- Image-text matching: queries and text attend to each other, and a binary head on the query outputs predicts whether the caption matches the image. Negatives are hard ones.
- Image-text contrastive: queries and text cannot see each other, and a CLIP-like loss aligns the query outputs with the text's class token output.
- Captioning: text tokens attend causally to earlier text and to all the queries, the queries see no text, and the model is trained with next token prediction.

Figure: qformer_masks.svg | The three masks of stage 1 (rows attend to columns)

After stage 1 the query outputs carry the visual information most useful for describing the image in words.

Stage 2 connects the large language model (LLM). A new linear layer projects the query outputs into the frozen LLM's input embedding space; they are placed before the text token embeddings as a visual prompt, and the system is trained to predict the caption's next tokens. Only the Q-Former and the linear layer learn.

Pages: 1100-1103 (BLIP and BLIP-2)

### Choices
- In one stage: gated cross-attention layers are inserted between the frozen language model's blocks and opened gradually while the model learns to caption images.
- In two stages: the image encoder is first fine-tuned with a contrastive loss against the language model's embeddings, then the language model is fine-tuned on captions with the encoder frozen.
- In two stages: the Q-Former first learns to reconstruct masked image patches from the visible ones, then its decoder is replaced by the frozen language model.
+ In two stages: the Q-Former first learns matching, contrastive and captioning objectives with different masks, then a linear layer maps its query outputs into the frozen language model's input space, trained on next token prediction.

## 116. You train a ViT from scratch on your 20,000 labeled product photos, and it ends up well below a ResNet trained on the same data. Why, and what do you do?
Type: scenario

Why: a transformer has far fewer inductive biases than a CNN. A ResNet assumes from the start that nearby pixels are related and that a pattern useful in one place is useful everywhere. A ViT has to learn those facts from data: attention treats all patches alike, and even the positions of the patches are learned embeddings. With 20,000 images it does not see enough to learn them and overfits instead. This is the expected outcome, not a bug: the original ViT beat CNNs on ImageNet only after training on over 300 million additional images.

What to do, best options first:
1. Don't start from scratch. Take a ViT pretrained on a large dataset (such as ImageNet-21k, about 14 million images), replace its classification head with a new one for your classes, and fine-tune. On a pets dataset of about 7,000 images, this reaches about 92% accuracy in 3 epochs.
2. Use a model pretrained without labels (DINOv2, or a masked autoencoder) as the backbone; these give strong features when labels are scarce.
3. If you must train from scratch, borrow the CNN's knowledge through distillation, as DeiT does: add a distillation token trained on a strong CNN teacher's predictions. DeiT matched CNNs on ImageNet with no extra data.
4. Add data augmentation in every case.

What would not help: making the ViT bigger or training it longer. More capacity with the same data means more overfitting.

Pages: 1034-1035, 1039-1040, 1042-1043 (The Original ViT; Implementing a ViT from scratch using PyTorch; Fine-tuning a pretrained ViT using the Transformers library; Data-Efficient Image Transformer)

### Choices
- The ViT's attention is quadratic in the number of patches, so it cannot finish training on 20,000 images; switch to window-based attention so that it converges.
+ A ViT lacks the CNN's built-in assumptions and needs far more data to learn them; fine-tune a pretrained ViT instead, or distill from a CNN teacher if training from scratch.
- A ViT lacks the CNN's built-in assumptions and needs far more data to learn them; increase its depth and embedding size so that it has the capacity to learn them from 20,000 images.
- The ViT's class token cannot summarize product photos; remove it and train a linear classifier on the raw 16 × 16 patches, which removes the need for pretraining.

## 117. You must segment 1,024 × 1,024 aerial photos, and plan to reuse the ViT with 16 × 16 patches that works well for you on 224 × 224 classification. What problems will you hit, and what should you use instead?
Type: scenario

Two problems, both from the plain ViT's design.

1. Cost. Global attention is quadratic in the number of patches.

```math
224 × 224:    14 × 14 = 196 patches    →  196² ≈ 38 thousand scores
1,024 × 1,024:  64 × 64 = 4,096 patches  →  4,096² ≈ 16.8 million scores
```

That is about 437 times more attention scores in every head of every layer, for an image whose area is only about 21 times larger. Memory and time blow up. The obvious escape, shrinking the photos to 224 × 224, throws away the detail that segmentation needs.

2. Resolution. Segmentation needs a class per pixel, but the ViT produces one token per 16 × 16 block at a single scale. Small objects and thin boundaries disappear inside a patch. Smaller patches would fix that and make the cost far worse: 4 × 4 patches give 65,536 tokens.

What to use: a hierarchical vision transformer as the backbone of a segmentation architecture.
- Swin: 4 × 4 patches at the first level, attention only inside 7 × 7 windows (shifted every other layer), so the cost is linear in the image area, about 21 times more for these photos rather than 437. It outputs feature maps at several scales, which a segmentation head upscales and combines.
- PVT also gives multiscale maps and cuts the cost by shrinking the keys and values, but it remains quadratic in the area, so it copes less well with large images.

Start from a pretrained backbone, as always.

Pages: 1045, 1047-1050 (Pyramid Vision Transformer for Dense Prediction Tasks; The Swin Transformer: A Fast and Versatile ViT)

### Choices
- Attention cost grows only about 21 times, in line with the area, so cost is fine; the one problem is the class token, which should be replaced by a distillation token for segmentation.
- The ViT's positional embeddings cannot represent 4,096 positions; the remedy is to keep the model and switch to 32 × 32 patches, which also sharpens the object boundaries.
+ Attention cost grows about 437 times and one token per 16 × 16 block is too coarse for per-pixel output; use a hierarchical model such as Swin, with small patches, windowed attention and multiscale feature maps.
- Attention cost grows about 437 times and one token per 16 × 16 block is too coarse; use a Perceiver IO with a single output query token, since its cost is linear in the input size.

## 118. You implement DINO-style self-distillation. The loss drops quickly to its minimum, but the class-token embeddings of very different images are nearly identical. What happened, and what do you check?
Type: scenario

This is mode collapse. The student is rewarded only for matching the teacher, and the teacher is a moving average of the student, so the easiest solution is for both to produce the same output for every image and ignore the input. The loss is perfect and the embeddings carry no information, which is exactly the symptom: identical embeddings for a cat and a truck.

Look at the teacher's output distribution over a batch to see which kind of collapse it is, then check the matching safeguard:
1. The same output dimension is high for every image. Centering is missing or broken. DINO keeps a moving average of the teacher's logits and subtracts it from the teacher's logits before the softmax. Check that the average is really updated at each step and really subtracted.
2. The output is flat, with about the same probability everywhere, for every image. Sharpening is missing or too weak. The teacher's logits must be divided by a temperature smaller than 1 so that the teacher is confident. Check the temperature's value and that it divides rather than multiplies.

Both are needed together: centering alone drifts toward the uniform output, sharpening alone toward one dominant output.

Then the rest of the recipe:
3. The teacher must receive no gradients; its weights are only an exponential moving average of the student's.
4. Student and teacher must see different augmentations of the image: the teacher a full view lightly augmented, the student often a zoomed-in crop with stronger augmentation.

Lowering the learning rate would only slow the collapse down.

Pages: 1053-1054 (DINO: Self-Supervised Visual Representation Learning)

### Choices
+ It is mode collapse: both networks output the same thing for every image. Check that the teacher's logits are centered with a running mean and sharpened with a temperature below 1, and that the teacher gets no gradients.
- It is mode collapse: both networks output the same thing for every image. Add more negative pairs to each batch and a learned temperature, so that mismatched images are pushed apart.
- It is overfitting: the student has memorized the training images. Add dropout and weight decay, and stop training once the validation loss starts to rise.
- It is the quadratic attention problem: with too many patches the class token's attention is spread thin. Use larger patches so that the class token attends to fewer tokens.

## 119. You use CLIP zero-shot to sort chest X-rays into "normal", "pneumonia" and "effusion" by passing those three words as labels. Accuracy is barely above chance. Why, and what are your options?
Type: scenario

Two separate causes, one cheap to fix and one fundamental.

1. Prompt wording. Zero-shot CLIP compares the image's embedding with the embedding of each label's text. CLIP was trained on web images paired with their captions, so text that looks like a caption works better than a bare word. "normal" alone could describe anything. Use a template, such as "This is a chest X-ray showing pneumonia.", and try a few variants. This usually helps and costs nothing.

2. Domain mismatch. CLIP is strong on the kind of everyday pictures found on the web, including classes with few examples, and weak on domain-specific images such as medical or satellite ones. Chest X-rays with radiological captions were rare in its 400 million training pairs, and the visual differences between these three classes are subtle. No prompt will supply knowledge the encoders never learned.

So the real options involve labeled data:
- Linear probe: freeze CLIP, compute image features for your labeled X-rays, train a linear classifier on them. Cheap, and a quick test of whether the features hold any signal.
- Fine-tune a pretrained vision model (a ViT, or a self-supervised backbone such as DINOv2) on your labeled X-rays.
- Use a model pretrained on medical image-text data, if one fits your task.

Zero-shot is a baseline, not a guarantee. Also check the basics: whether the X-rays are being converted to the three-channel format and resolution the preprocessor expects.

Pages: 1076-1077, 1080-1081 (CLIP: A Dual-Encoder Text plus Image Model Trained with Contrastive Pretraining)

### Choices
- CLIP needs at least a few thousand candidate labels for its contrastive softmax to work; add many unrelated labels to the list so the three real classes stand out.
- CLIP's image encoder outputs one vector per patch, which cannot be compared with text; average the patch vectors with a pooling layer first and the zero-shot accuracy will recover.
- CLIP's similarities were not divided by the learned temperature; rescale them before the softmax, which changes which of the three labels has the highest score.
+ Bare words are unlike the web captions CLIP was trained on, and medical images are far from its training data; try caption-like prompts, then train a linear probe or fine-tune on labeled X-rays.

## 120. To give a pretrained language model vision, you insert new cross-attention layers between its frozen blocks. From the first step, even text-only prompts produce garbage. What went wrong, and how do you fix it?
Type: scenario

The new layers are randomly initialized, and you put them in the middle of a network whose every block expects the exact activations the previous block used to produce. A random cross-attention layer adds essentially random vectors to each token's representation; a dozen of them, one before each block, compound into noise that the frozen blocks cannot interpret. The language model's knowledge is intact, since its weights are frozen, but its inputs at every level are corrupted.

It also makes training harder than it looks: the new layers would have to learn to stop doing harm before they could learn to help, receiving gradients through a network that is currently producing nonsense.

The fix is Flamingo's tanh gate. Multiply the output of each new cross-attention layer, and of the feedforward module that follows it, by tanh(α), where α is a learnable scalar initialized to 0, one per gate, and keep the skip connections:

```math
output = input + tanh(α) × new_layer(input)
```

With α = 0 the gate is closed: the new layers contribute nothing, the signal flows through the skip connections only, and the model's outputs are exactly those of the original language model. Text-only prompts work as before. Training then moves each α away from 0 at the rate at which the corresponding layer becomes useful.

The alternative design avoids the problem by construction: leave the language model untouched and feed the visual information in as extra input tokens, as BLIP-2 does with its Q-Former and a linear projection.

Pages: 1095-1096, 1103 (Flamingo: Open-Ended Visual Dialogue; BLIP and BLIP-2)

### Choices
- The frozen blocks cannot pass gradients back to the new layers; unfreeze the whole language model so that the cross-attention layers start receiving a training signal.
+ Randomly initialized layers inject noise into every frozen block; gate each new layer's output with tanh(α), α starting at 0, so the model initially behaves exactly like the original.
- The visual tokens are too many for cross-attention; compress each image into a few latent tokens with a Resampler, which restores the quality of text-only prompts.
- Randomly initialized layers inject noise into every frozen block; initialize them with large weights instead, so that their output dominates the skip connection from the first step.

## 121. A colleague proposes Perceiver IO for image captioning, since it handles images and text and scales linearly. What is wrong with the idea, and what would you suggest?
Type: scenario

Captioning is a text generation task, and text is generated autoregressively: one token at a time, each predicted from the tokens so far. Perceiver IO is the wrong shape for that.

1. It is bidirectional. It has no causal masking, so it is not trained for next token prediction; its natural tasks are ones where all the outputs are produced at once from the whole input, such as classification, masked language modeling or optical flow.
2. You could force it: feed the image and the caption so far with a mask token at the end, predict the masked token, append it, and start over. But nothing can be reused between steps. In a causal model, earlier tokens never look at later ones, so their computed state stays valid and is cached; here, every new token changes the input that the latent tokens read, so the whole model runs again for each word of the caption. That is horribly inefficient.

The linear scaling is real, but it is about the length of the inputs and outputs within one forward pass, not about the number of passes.

Suggestions:
- A model built for visual text generation from frozen parts: BLIP-2 (Q-Former feeding a language model) or a Flamingo-style model (gated cross-attention into a language model). Both generate with a causal decoder.
- If the Perceiver's handling of very long inputs is the attraction, Perceiver AR: it uses the last tokens of the input as the latents, is causal over them, and is trained with next token prediction.

Pages: 1093-1094, 1099 (Perceiver IO: A Flexible Output Mechanism for the Perceiver; Flamingo: Open-Ended Visual Dialogue; BLIP and BLIP-2)

### Choices
- Perceiver IO cannot take images and text together because its latent tokens accept a single modality; suggest training one Perceiver per modality and averaging their outputs.
- Perceiver IO's cost is quadratic in the caption length because the output queries attend to one another; suggest shortening the captions or using windowed attention on the outputs.
+ Perceiver IO is bidirectional with no causal mask, so generating a caption means a full rerun per token with nothing cached; suggest a causal generator such as BLIP-2, a Flamingo-style model or Perceiver AR.
- Perceiver IO is bidirectional with no causal mask, so it cannot be trained on captions at all; suggest CLIP, which generates a caption by decoding its text embedding.
