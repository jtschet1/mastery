# Chapter 16 — Vision and Multimodal Transformers

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. The author
hasn't published solutions for this chapter yet (the exercise section of
`handson-mlp-main/16_vision_and_multimodal_transformers.ipynb` says it's a
work in progress), so the answers below were written by Claude from the
chapter text, not by the author. If the author publishes solutions later,
swap theirs in.

What changed in the revision: exercise 8 ("What is a multimodal model? Can
you give five examples of multimodal tasks?") was removed because it mostly
asks for a list of applications; the definition of a multimodal model now
opens the answer to exercise 9. So the numbering has a gap at 8. Since the
answers here are ours, several were tightened and made more self-contained,
and figures were added. Every card now ends with a `### Choices` block for
multiple-choice mode. The Choices blocks and the figures (made by
`figures/make_figures.py`) were written by Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; see the book for the full text. Exercise 12 is problems 7
and 8 in coding_problems.md, with solutions written by Claude. Exercises 13
and 14 need your own photo library, so they aren't coding problems; do
them in a notebook.

- 12. Fine-tune a pretrained ViT on Food 101 (torchvision.datasets.Food101);
  compare with zero-shot CLIP.
- 13. Build a search engine for your own photos with CLIP embeddings (text
  or image queries; hand-rolled similarity search, FAISS, or a vector
  database).
- 14. Use BLIP-2 to caption all of your photos.

## 1. Can you describe the original ViT’s architecture? Why does it matter?

The original vision transformer (ViT) treats an image like a sentence, with patches playing the role of words (the paper is titled "An Image Is Worth 16 × 16 Words"):
1. Chop the image into 16 × 16 pixel patches: a 224 × 224 image gives a 14 × 14 grid, so 196 patches.
2. Flatten each patch into a vector of 16 × 16 × 3 = 768 values (3 for the red, green and blue channels) and project it with a linear layer to the model's embedding size. A convolutional layer whose kernel size and stride both equal 16 does exactly the same thing.
3. Put a trainable class token at the start of the sequence, and add a learnable positional embedding to every token, since a transformer otherwise has no idea where each patch came from.
4. Run the sequence through a regular encoder-only transformer. A classification head on the class token's output makes the prediction, as in BERT-style classification.

Figure: vit_pipeline.svg | The ViT pipeline: patches become tokens, and the class token's output is classified

It matters because it was the first vision transformer with no convolutional neural network (CNN) at all, and it beat the state of the art on ImageNet classification, provided it was trained on enough data: the authors used over 300 million additional images, because transformers lack the built-in assumptions of CNNs and have to learn them. It showed that images can be tokenized and processed just like text, which started a wave of vision transformers (DeiT, PVT, Swin, DINO) and paved the way for multimodal transformers.

Pages: 1034, 1036-1037 (The Original ViT; Implementing a ViT from scratch using PyTorch)

### Choices
- A CNN turns the image into feature maps, which become visual tokens for an encoder-decoder transformer that outputs bounding boxes; it matters as the first transformer used for object detection.
- The image is cut into 4 × 4 patches processed by four stages of shrinking, deepening feature maps with windowed attention; it matters because its cost grows linearly with image area.
+ The image is cut into 16 × 16 patches, each linearly embedded, with a class token and positional embeddings, fed to a plain encoder; it matters as the first CNN-free vision transformer to reach the state of the art.
- Every pixel is a token read through cross-attention by a short sequence of latent tokens; it matters because it removes the need for patches and works on any modality.

## 2. What tasks are regular ViTs (meaning nonhierarchical) best used for? What are their limitations?

Regular ViTs, such as the original ViT and DeiT, are best used for image classification, and more generally for producing one global representation of an image from the class token's output (for instance as the image encoder of CLIP).

Their main limitations:
- One coarse scale. They output a single sequence of patch tokens, one per 16 × 16 patch, rather than feature maps at several resolutions. That is too coarse for dense prediction tasks such as object detection or semantic segmentation, which need an answer for every small region or pixel.
- Quadratic cost. Every patch attends to every other patch, so the number of attention scores is the square of the number of patches. Doubling the image's width and height quadruples the patches and multiplies the computation by 16. High-resolution images must therefore be downsampled first, which can hurt accuracy, again mostly for dense prediction.
- Data hunger. They have fewer inductive biases than CNNs (no built-in locality or translation invariance), so they need much more training data, such as the 300 million extra images used for the original ViT, unless you use distillation (DeiT), self-supervised pretraining, or start from a pretrained model.

Hierarchical ViTs such as PVT and Swin were designed to remove the first two limitations.

Pages: 1034, 1045, 1049-1050 (The Original ViT; Pyramid Vision Transformer for Dense Prediction Tasks; The Swin Transformer: A Fast and Versatile ViT)

### Choices
- Best for dense prediction such as segmentation, since every patch keeps its own output; their limits are a cost linear in image area and a need for labeled teacher models.
+ Best for image classification and global image embeddings; their limits are a single coarse scale that suits dense prediction poorly, attention cost quadratic in the number of patches, and a need for lots of training data.
- Best for generating images token by token; their limits are a fixed visual vocabulary, the lack of a causal mask, and poor results when the training set is very large.
- Best for image classification and global image embeddings; their limits are that they cannot be pretrained without labels and that positional embeddings prevent them from using a class token.

## 3. What is the main innovation in DeiT? Is this idea generalizable to other architectures?

DeiT (data-efficient image transformer) keeps the architecture of the original ViT but trains it with knowledge distillation: a student model learns to imitate a teacher, here a frozen state-of-the-art CNN. Its main innovation is the distillation token, a trainable token added to the input sequence alongside the class token, whose output goes through its own classification head.

Figure: deit_distillation.svg | DeiT trains two heads at once: one on the true label, one on the teacher's prediction

- The class token's head is trained with the cross-entropy on the true labels: hard targets, meaning one-hot vectors.
- The distillation token's head is trained with the cross-entropy on the teacher's output: soft targets.
- The final loss is a weighted sum of the two, typically with equal weights. At inference time the distillation token and its head are dropped.

The teacher passes on what a CNN knows about images, including its inductive biases, so DeiT reached competitive results on ImageNet with no extra training data, whereas the original ViT needed hundreds of millions of extra images.

Yes, the idea generalizes. Distillation works for all kinds of models and tasks (DistilBERT in language), and the teacher need not share the student's architecture: here a CNN teaches a transformer. The distillation token itself can be added to any transformer that uses a class token, since it only costs one token and one head.

Pages: 959, 1042-1043 (DistilBERT by Hugging Face, October 2019 (66M); Data-Efficient Image Transformer)

### Choices
- It masks 75% of the patches and trains a large encoder with a light decoder to rebuild the pixels; the idea carries over to any model that can be given a mask token.
- It replaces global attention with attention inside small windows that shift between layers; the idea carries over to any transformer whose tokens lie on a grid.
- It trains a student to match a moving average of its own weights without labels, using centering and sharpening; the idea carries over to any model that outputs a probability distribution.
+ It adds a distillation token whose head is trained on a frozen CNN teacher's predictions while the class head learns the true labels; distillation carries over to other models, and the token to any transformer with a class token.

## 4. What are some examples of hierarchical ViTs? What kind of tasks are they good for?

Examples: the Pyramid Vision Transformer (PVT), the Swin Transformer and Swin v2, and also Twins-SVT, FocalNet, MaxViT and InternImage.

Like a CNN, a hierarchical ViT turns the image into a pyramid of feature maps that get gradually smaller but deeper (more channels, semantically richer). It starts with small patches, such as 4 × 4 pixels, to keep a high spatial resolution; after each level's encoder, the output tokens are reshaped back into a grid, which is treated as an image with many channels and fed to the next level.

Figure: pvt_pyramid.svg | PVT's four levels for a 256 × 192 image

Since small patches mean many tokens, these models replace full attention with cheaper variants: PVT's spatial reduction attention, Swin's window-based attention.

They are good for dense prediction tasks, where an output is needed for every small region or pixel: object detection, semantic segmentation, instance segmentation. Existing architectures for these tasks expect a backbone that produces multiscale feature maps, so a hierarchical ViT simply takes the place of the CNN backbone, for example in a fully convolutional segmentation model or a Mask R-CNN. They also do well at classification, and Swin's linear scaling suits large, high-resolution images.

Pages: 1045, 1047-1050, 1061 (Pyramid Vision Transformer for Dense Prediction Tasks; The Swin Transformer: A Fast and Versatile ViT; Other Major Vision Models and Techniques)

### Choices
+ PVT and Swin, for example: they produce a pyramid of feature maps that shrink in size and grow in channels, which suits dense prediction tasks such as object detection and segmentation.
- ViT and DeiT, for example: they produce one sequence of 16 × 16 patch tokens with a class token, which suits dense prediction tasks such as object detection and segmentation.
- CLIP and BLIP-2, for example: they stack an image encoder under a text encoder, which suits tasks that pair images with captions, such as retrieval and zero-shot classification.
- DINO and MAE, for example: they stack a student under a teacher of growing size, which suits tasks with no labels, such as self-supervised representation learning.

## 5. How do PVTs and Swin Transformers reduce the computational cost of processing high-resolution images?

Both use small patches to keep a fine spatial resolution, which means many tokens. Regular attention compares every token with every token, so its cost is quadratic in the number of tokens and would be far too high. Each model cuts the number of comparisons differently.
- PVT uses spatial reduction attention (SRA): the queries keep their full resolution, but the keys and values are first shrunk by a factor R along each side (usually with a strided convolutional layer followed by layer normalization), which divides the number of attention scores by R². At the first level, the 3,072 tokens of a 64 × 48 grid attend to keys and values reduced 8 times each way, to an 8 × 6 grid of 48 tokens: 3,072 × 48 = 147,456 scores instead of over 9 million, 64 times fewer. The output resolution is intact, since the queries were not reduced. The cost is still quadratic in the image area, though.
- Swin uses window-based multi-head self-attention (W-MSA): each patch attends only to the patches in its own small, non-overlapping window, such as 7 × 7 = 49 patches. The cost per token is fixed, so the total grows linearly with the image area: doubling the width and height multiplies it by 4 instead of 16.

Figure: swin_windows.svg | Swin alternates regular and shifted windows so that information can cross window borders

To let information travel between windows, every other layer uses shifted windows (SW-MSA), offset by half a window; this is implemented efficiently by cyclically shifting the image and masking the attention. In both models, the pyramid structure also reduces the number of tokens at each deeper level.

Pages: 1047-1050, 1052 (Pyramid Vision Transformer for Dense Prediction Tasks; The Swin Transformer: A Fast and Versatile ViT)

### Choices
- PVT restricts each patch to attend within a small window, and Swin shrinks the keys and values before attention; both end up with a cost linear in the image area.
- PVT merges similar tokens on the fly, and Swin drops the tokens with low attention scores; both therefore process fewer and fewer tokens within each layer.
+ PVT shrinks the keys and values spatially before attention (queries stay full size), and Swin lets each patch attend only within its window, shifting the windows every other layer.
- PVT reads the pixels through cross-attention from a few latent tokens, and Swin uses larger 32 × 32 patches; both thereby avoid any attention between image tokens.

## 6. How does DINO work? What changed in DINOv2? When would you want to use DINOv2?

DINO (self-distillation with no labels) is a self-supervised way to learn image representations.

Figure: dino_self_distillation.svg | DINO: a student learns to match a slowly moving copy of itself on a different view of the image

- Two copies of the model: a student and a teacher. Only the student is trained by gradient descent; the teacher's weights are an exponential moving average of the student's (a momentum teacher).
- Two views of each image. The teacher sees the full image with mild augmentations; the student often sees just a zoomed-in part with stronger augmentations (color jitter, grayscale, blur, flips).
- The student is trained to match the teacher's predictions. Since they saw different views, agreeing forces both to capture what the image is about rather than surface detail.
- Avoiding mode collapse, where both output the same thing whatever the input: DINO centers the teacher's logits (subtracts their moving average, so no output dominates) and sharpens them (divides them by a temperature below 1, so the teacher is confident).

After training, one network is kept. Its class token output is an excellent image representation: classifying an image by the nearest class-mean representation reaches 78.3% top-1 accuracy on ImageNet. Its attention maps often outline the main object, though it never saw a label.

DINOv2 was trained on a much larger, curated dataset and tweaked to output per-patch features, not just a global representation. Use it as a general-purpose pretrained vision backbone or feature extractor, for classification and for dense prediction tasks such as segmentation, especially when you have few labels.

Pages: 1053-1056, 1058 (DINO: Self-Supervised Visual Representation Learning)

### Choices
- A student ViT is trained on true labels while an extra token learns from a frozen CNN teacher; DINOv2 swapped the CNN for a larger ViT; use it when you have many labels.
- A model learns to rebuild masked patches from visible ones with an asymmetric encoder-decoder; DINOv2 raised the masking ratio; use it to generate images from partial inputs.
- An image encoder and a text encoder are trained so that matching pairs get similar embeddings; DINOv2 used a larger batch; use it for zero-shot classification from class names.
+ A student learns to match a moving-average teacher on differently augmented views, with centering and sharpening against collapse; DINOv2 used far more curated data and outputs per-patch features; use it as a pretrained backbone, especially with few labels.

## 7. What is the objective of the JEPA architecture? How does it work?

The joint-embedding predictive architecture (JEPA), proposed by Yann LeCun as part of his world-model framework, learns representations by predicting the missing parts of an input in embedding space rather than in pixel space. The aim is a model that understands the content of its input instead of spending capacity on reproducing every pixel.

During training there are two encoders and a predictor:
1. The teacher encoder sees the full input, such as a photo of a cat.
2. The student encoder sees only part of it, such as the same photo without the cat's ears.
3. Both turn what they see into embeddings.
4. The predictor takes the student's embeddings of the visible part and must predict the teacher's embeddings of the missing part (the ears).

The student encoder and the predictor are trained jointly. The teacher encoder is not trained by gradient descent: it is a moving average of the student encoder, much as in DINO.

Because the target is an abstract embedding and not raw pixels, JEPA is fast, parameter-efficient and learns more semantic features. Compare the masked autoencoder, which also hides part of the image but must reconstruct the pixels themselves.

After training, the teacher encoder and the predictor are discarded, and the student encoder produces the representations used for downstream tasks. I-JEPA applies the idea to images; V-JEPA and V-JEPA 2 apply it to videos.

Pages: 1060-1061 (Other Major Vision Models and Techniques)

### Choices
- To reconstruct hidden patches pixel by pixel: a large encoder reads the visible patches and a light decoder rebuilds the image, after which only the decoder is kept.
+ To predict the missing part of an input in embedding space: a predictor maps the student encoder's embeddings of the visible part to a moving-average teacher's embeddings of the hidden part.
- To predict the discrete token IDs of hidden patches: a separately trained autoencoder turns each patch into an ID from a fixed vocabulary, as in masked language modeling.
- To align two modalities in one embedding space: an image encoder and a text encoder are trained so that matching image-caption pairs get similar embeddings and mismatched pairs do not.

## 9. Explain what the fusion and alignment problems are in multimodal learning. Why are transformers well suited to tackle them?

A modality is a kind of data: text, images, audio, video, sensor readings. A multimodal model handles several at once and captures how they interact. That is hard because modalities are heterogeneous: one may be discrete and another continuous, one temporal and another spatial, one high-resolution (48 kHz audio) and another not (text). The two main challenges:
- Fusion: finding a way to combine different modalities so the model can use them jointly, for example by encoding them into the same representation space.
- Alignment: discovering the relationships between modalities, such as finding the timestamp of each word of a transcript in a speech recording, or finding the object in an image that a text query like "the dog next to the tree" refers to (visual grounding).

Why transformers suit both:
1. They accept almost any modality, as long as it can be chopped into a sequence of meaningful tokens (words, image patches, short audio or video clips) and each token embedded as a vector. Once everything is a sequence of embeddings, fusing is easy: embeddings can be summed, concatenated into one sequence, passed through a fusion encoder, or handled by separate encoders that exchange information through cross-attention.
2. Multi-head attention is a powerful tool for detecting patterns both within and across modalities, which is exactly what alignment needs: a text token can attend directly to the image patches it is about.

Pages: 1063-1064, 1070-1071 (Multimodal Transformers; VideoBERT: A BERT Variant for Text plus Video; ViLBERT: A Dual-Stream Transformer for Text plus Image)

### Choices
- Fusion is finding which parts of one modality correspond to parts of another, and alignment is combining modalities into one representation; transformers help because recurrence keeps the modalities in step over time.
- Fusion is merging the weights of several trained models into one, and alignment is making their output scales comparable; transformers help because layer normalization standardizes the features of each token.
+ Fusion is combining modalities into a joint representation, and alignment is finding how their parts relate; transformers help because any modality can become a token sequence, and attention links tokens within and across modalities.
- Fusion is combining modalities into a joint representation, and alignment is resizing all inputs to one resolution; transformers help because convolutional patch embeddings give every modality the same inductive biases.

## 10. Can you write a one-line summary of the main ideas in VideoBERT, ViLBERT, CLIP, DALL·E, Perceiver IO, Flamingo, and BLIP-2?

- VideoBERT: a pretrained BERT extended to video. Short clips become discrete visual tokens (features from a 3D CNN, clustered with hierarchical k-means), and the model is trained with masked token prediction on text or video, and with text-video alignment on the two concatenated into a single stream.
- ViLBERT: a dual-stream text-plus-image model. A BERT-based text encoder and a visual encoder over region features from an object detector exchange information through co-attention (two-way cross-attention) layers.
- CLIP: an image encoder and a text encoder trained with a contrastive loss on 400 million image-caption pairs so that matching pairs get similar embeddings, which enables zero-shot image classification and image search.
- DALL·E: a GPT-like model trained with next token prediction on text tokens followed by discrete image tokens, so it generates an image token by token from a text prompt.
- Perceiver IO: a modality-agnostic model in which a short array of learned latent tokens reads arbitrarily long raw inputs through cross-attention, and output query tokens read the latents the same way, so the cost is linear in the input and output sizes.
- Flamingo: connects a frozen vision encoder to a frozen language model through a Perceiver Resampler and tanh-gated cross-attention layers, giving open-ended visual dialogue with excellent few-shot performance on interleaved images and text.
- BLIP-2: bridges a frozen image encoder and a frozen language model with a lightweight querying transformer (Q-Former), trained first with matching, contrastive and captioning objectives, then to feed its query outputs into the language model.

Pages: 1064, 1070-1071, 1075-1076, 1083, 1091, 1094-1095, 1099-1100 (VideoBERT: A BERT Variant for Text plus Video; ViLBERT: A Dual-Stream Transformer for Text plus Image; CLIP: A Dual-Encoder Text plus Image Model Trained with Contrastive Pretraining; DALL·E: Generating Images from Text Prompts; Perceiver IO: A Flexible Output Mechanism for the Perceiver; Flamingo: Open-Ended Visual Dialogue; BLIP and BLIP-2)

### Choices
- VideoBERT: two streams joined by co-attention; ViLBERT: BERT on text plus clustered video tokens; CLIP: next-token image generation; DALL·E: contrastive image-text encoders; Perceiver IO: a Q-Former bridge; Flamingo and BLIP-2: latent bottlenecks with output queries.
+ VideoBERT: BERT on text plus clustered video tokens; ViLBERT: two streams joined by co-attention; CLIP: contrastive image-text encoders; DALL·E: next-token image generation; Perceiver IO: latent bottleneck with output queries; Flamingo: gated cross-attention into a frozen language model; BLIP-2: a Q-Former bridge.
- VideoBERT: BERT on text plus clustered video tokens; ViLBERT: contrastive image-text encoders; CLIP: two streams joined by co-attention; DALL·E: a diffusion model guided by text; Perceiver IO: windowed attention on patches; Flamingo: a Q-Former bridge; BLIP-2: gated cross-attention into a frozen language model.
- VideoBERT: a causal decoder that captions video; ViLBERT: one stream of concatenated text and regions; CLIP: masked image modeling; DALL·E: next-token image generation; Perceiver IO: a pyramid of feature maps; Flamingo and BLIP-2: language models fine-tuned end to end on images.

## 11. If you are using a Perceiver IO model and you double the length of the inputs and the outputs, approximately how much more computation will be required?

Roughly twice as much, at most.

Figure: perceiver_latent_bottleneck.svg | Perceiver IO: inputs and outputs only ever meet the short latent array

Call M the number of input tokens, N the number of latent tokens (fixed, a few hundred) and O the number of output query tokens. The three parts of the model cost:
- Reading the inputs: the latent tokens attend to the inputs through cross-attention, about M × N attention scores. Linear in M.
- Processing: the transformer blocks work on the N latent tokens only, about N × N scores per layer. This does not depend on M or O at all.
- Writing the outputs: the output query tokens attend to the latent tokens, about O × N scores. Linear in O.

```math
cost ≈ a · M · N + b · N² + c · O · N
```

a, b and c are constants that depend on the number of layers. Doubling M and O doubles the first and third terms and leaves the middle one unchanged, so the total is multiplied by 2 or a little less.

For comparison, a regular transformer running self-attention over the same sequences computes about M² scores, so doubling the length would multiply its attention cost by about 4. The saving comes from the latent bottleneck: inputs never attend to inputs, and outputs never attend to outputs.

Pages: 1088-1089, 1091, 1093 (Perceiver: Bridging High-Resolution Modalities with Latent Spaces; Perceiver IO: A Flexible Output Mechanism for the Perceiver)

### Choices
- About four times as much, because the cross-attention between the inputs and the output queries involves every input-output pair, and both of those lengths have doubled.
- About four times as much, because attention is quadratic in the sequence length and the inputs must attend to one another before the latent tokens can read them.
- About the same, because all of the computation happens on the fixed-size array of latent tokens, and neither the inputs nor the outputs are involved in any attention layer.
+ About twice as much at most, because inputs and outputs are only reached through cross-attention with a fixed number of latent tokens, which is linear in their lengths.
