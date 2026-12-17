# Chapter 15 — Transformers for Natural Language Processing and Chatbots

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's end-of-chapter questions are in
exercises.md, with answers written by Claude, since the author hasn't
published any. The two files together made 20 cards for this chapter; two
cards that asked for code (5 and 7) moved to coding_problems.md, so the
old numbering has gaps.

What changed in the revision: no old card was deleted here, but cards 1, 2,
4 and 8 were rewritten to explain the mechanism rather than recite library
calls (the code block in card 4 is gone), and all old answers were made
more self-contained. New cards are numbered from 101 upward and come in two
types: foundation cards (101 to 116), which teach a concept the other cards
rely on and are placed before the first card that needs them, and scenario
cards (117 to 122), which describe a situation from practice to diagnose.
So the file order is the study order, not the numeric order. Every card
ends with a `### Choices` block for multiple-choice mode. All cards,
Choices blocks and figures (made by `figures/make_figures.py`) were written
by Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. In an attention layer, what are the queries, keys and values, and how does scaled dot-product attention combine them?
Type: foundation

Attention is a soft dictionary lookup. Imagine the sentence "I like soccer" stored as a dictionary: each token offers a key (a vector describing what it is, such as "I am the noun") and a value (the content to hand over). A token that needs information sends a query (a vector describing what it is looking for). Since queries and keys are learned vectors, a query never matches one key exactly, so instead of returning a single value, attention returns a blend of all the values, weighted by how well each key matches the query.

```math
Attention(Q, K, V) = softmax(Q Kᵀ / √dₖ) V
```

1. Q Kᵀ computes the dot product of every query with every key: a matrix of similarity scores with one row per query token and one column per key token.
2. The scores are divided by √dₖ, where dₖ is the number of dimensions of the keys.
3. The softmax turns each row into positive weights that sum to 1.
4. Multiplying by V gives, for each query token, the weighted sum of the value vectors.

Figure: attention_weights.svg | Each row holds one query token's weights over the tokens it attends to (made-up numbers)

So the output has one row per query token: its new representation, built mostly from the tokens whose keys aligned best with its query. The shape of Q Kᵀ, [number of queries, number of keys], is also why attention cost grows quadratically with the sequence length.

Pages: 908, 927-928 (Attention Mechanisms; Multi-Head Attention)

### Choices
- The query is the token being looked up, the keys are the attention weights, and the values are the similarity scores; the output is the single value whose key has the highest score.
+ Each query is compared with every key by a dot product, the scaled scores go through a softmax over the keys, and the output for each query is the weighted sum of the values.
- Each key is compared with every value by a dot product, the scores go through a softmax over the queries, and the output for each key is the weighted sum of the queries.
- The query, key and value of a token are concatenated and passed through a dense layer that outputs one score per token; a softmax then picks the most relevant token.

## 102. Why does scaled dot-product attention divide the similarity scores by √dₖ?
Type: foundation

To keep the softmax out of its saturated region. A dot product adds up dₖ products, one per dimension of the keys, so the larger dₖ is, the larger the scores tend to be in magnitude. When the softmax receives scores that are far apart, it puts almost all of the weight on the single largest one: the output is nearly a one-hot vector.

Figure: sqrt_dk_scaling.svg | The same four scores before and after dividing by √dₖ = 8

That is a problem for training, because a saturated softmax is almost flat: nudging the scores barely changes the output, so the gradients that flow back through it are tiny and the layer learns very slowly. It also means each token listens to just one other token instead of blending several.

Dividing by √dₖ brings the scores back to a moderate range whatever the dimension, so the weights are spread over several keys and the gradients stay useful. The factor was shown empirically to speed up and stabilize training. This is the only difference between scaled dot-product attention and plain dot-product (Luong) attention.

Pages: 908, 928 (Attention Mechanisms; Multi-Head Attention)

### Choices
- To make each row of attention weights sum to 1, so that the output for a query is a proper weighted average of the values rather than an unbounded sum.
- To compensate for the number of attention heads: with more heads each head has fewer dimensions, so its scores must be scaled up to match a single large head.
- To make the scores of padding tokens small enough that the softmax gives them a weight of zero, which removes the need for a separate padding mask.
+ To shrink the scores so that the softmax does not saturate on one key, which would make its gradients tiny and slow down or destabilize training.

## 103. What is the difference between self-attention, masked (causal) self-attention and cross-attention?
Type: foundation

All three are the same multi-head attention layer; they differ in where the queries, keys and values come from and in what is hidden.
- Self-attention: queries, keys and values are all the same sequence, the token representations output by the previous layer. Each token attends to every token of its own sentence, including itself. This is the encoder's attention: it is bidirectional, since a token sees what comes before and after it.
- Masked self-attention: still one sequence attending to itself, but a causal mask stops each token from attending to the tokens located after it. When the decoder processes "gusta" in "[start] me gusta el fútbol", where [start] is the start-of-sequence token, it sees only "[start]", "me" and "gusta". This is needed because the decoder is trained to predict the next token at every position: without the mask it could just read the answer.
- Cross-attention: the queries come from one sequence and the keys and values from another. In the decoder's upper attention layer, the queries are the decoder's token representations and the keys and values are the encoder's final outputs. This is how the translation consults the source sentence: when the decoder is about to produce "fútbol", it attends strongly to "soccer".

Figure: encoder_decoder_blocks.svg | Where each kind of attention sits in the original Transformer

Pages: 924-925 (Attention Is All You Need: The Original Transformer Architecture)

### Choices
- Self-attention uses a single head, masked self-attention hides padding tokens from every head, and cross-attention is the name for running several heads on different projections in parallel.
+ Self-attention takes queries, keys and values from one sequence; the masked version also hides later tokens from each token; cross-attention takes queries from one sequence and keys and values from another.
- Self-attention takes queries from the decoder and keys from the encoder; masked self-attention hides earlier tokens from each token; cross-attention takes queries, keys and values from the same sequence.
- Self-attention is used only in decoders, masked self-attention only in encoders such as BERT, where 15% of tokens are hidden, and cross-attention connects two sentences inside one encoder input.

## 1. Walk through the forward pass of a from-scratch multi-head attention module, giving the tensor shape at each step.

Notation: B is the batch size, L the sequence length (Lq for the queries, Lk for the keys and values), E the embedding size, h the number of heads and d = E / h the size of each head (E must be divisible by h).

1. Project: the query, key and value tensors, each of shape [B, L, E], go through three separate linear layers. These projections let the model choose what each head will look at.
2. Split into heads: each [B, L, h·d] tensor is viewed as [B, L, h, d], then the head axis is moved forward to give [B, h, L, d]. Matrix multiplication acts on the last two axes only, so B and h now behave as batch axes and all heads are computed at once.
3. Scores: multiply the queries by the transposed keys and divide by √d, giving [B, h, Lq, Lk], one score per head, query token and key token. Masked positions are set to −∞ here.
4. Weights: a softmax over the last axis makes each row sum to 1 (−∞ becomes 0). A little dropout is applied to the weights.
5. Outputs per head: multiply the weights by the values, giving [B, h, Lq, d].
6. Concatenate: move the head axis back, [B, Lq, h, d], and reshape to [B, Lq, h·d], which glues the heads' outputs side by side.
7. Final linear layer, output [B, Lq, E]: it lets the model recombine what the heads found.

Figure: multi_head_attention.svg | The same steps as a block diagram

Pages: 927-928, 931-934 (Multi-Head Attention)

### Choices
- Each head receives the full E-dimensional vectors; the heads' [B, Lq, E] outputs are averaged, so the scores have shape [B, Lq, Lq] and no final linear layer is needed.
- The inputs are split into h heads before any projection, the scores of shape [B, h, Lk, d] are normalized by a softmax over the heads, and the head outputs are summed into [B, Lq, d].
+ Project queries, keys and values, split each into h heads of size d, compute [B, h, Lq, Lk] scores divided by √d, softmax over the keys, multiply by the values, concatenate the heads, project.
- Project queries, keys and values, concatenate them into one [B, L, 3E] tensor, apply a softmax over the embedding axis to get the weights, then split the result into h heads.

## 104. How does an attention layer ignore some tokens, and what are the padding mask and the causal mask?
Type: foundation

To make a query ignore a key, the similarity score for that pair is replaced with −∞ just before the softmax. The softmax of −∞ is 0, so the token gets zero weight, and the remaining weights still sum to 1. Zeroing the weights after the softmax would be wrong: the weights that are left would no longer add up to 1.

Two kinds of mask are used:
- The padding mask, one entry per key token in each sentence. Sentences in a batch are padded to the same length with a padding token that carries no meaning, so every query must ignore those positions. Without it, a sentence's output would depend on how much padding its batch happens to need.
- The causal mask, one entry per (query, key) pair, shared by the whole batch. It hides every key located after the query, so each token attends only to itself and earlier tokens. As a matrix, it blocks everything above the main diagonal.

Figure: attention_masks.svg | Padding mask (left) and causal mask (right); a real decoder batch applies both

The causal mask is what lets a decoder train on all positions of a sentence in one pass: the prediction at position i can't see the tokens it is supposed to predict.

Pages: 928, 933-935 (Multi-Head Attention)

### Choices
+ Masked scores are set to −∞ before the softmax, giving zero weight; the padding mask hides padding keys from all queries, and the causal mask hides the keys located after each query.
- Masked weights are set to 0 after the softmax, which keeps the rows normalized; the padding mask hides padding keys, and the causal mask hides the keys located before each query.
- Masked tokens are replaced by a [MASK] embedding at the input; the padding mask marks 15% of the tokens for prediction, and the causal mask marks the tokens that were left unchanged.
- Masked scores are set to −∞ before the softmax, giving zero weight; the padding mask hides the keys located after each query, and the causal mask hides the tokens added to equalize lengths.

## 2. Which attention masks does an encoder-decoder transformer need when you train a translation model, and what does each one hide?

Four masks. In all of them, a marked position is one that the queries must not attend to.
- Source padding mask, shape [B, Ls] (batch size by source length): hides the source sentence's padding tokens from the encoder's self-attention.
- Memory padding mask, shape [B, Ls]: the very same mask, used a second time to hide the source padding from the decoder's cross-attention, whose keys and values are the encoder outputs (called the memory).
- Target padding mask, shape [B, Lt]: hides the target sentence's padding tokens from the decoder's self-attention.
- Target causal mask, shape [Lt, Lt]: marked above the main diagonal, so each target position sees only itself and earlier tokens. Without it the decoder could read the token it is supposed to predict.

The encoder gets no causal mask: it is allowed to look at the whole source sentence in both directions.

Two practical traps: tokenizers return attention masks where 1 means a real token, the opposite convention, so they must be inverted; and PyTorch's transformer modules expect the sequence axis first unless told that the batch axis comes first.

A decoder-only model such as GPT needs just the causal mask and the padding mask. In PyTorch it is built from the encoder module called with a causal mask, because the decoder module contains cross-attention layers that can't easily be removed.

Pages: 933-935, 938-940, 972 (Multi-Head Attention; Building an English-to-Spanish Transformer; GPT-1 Architecture and Generative Pretraining)

### Choices
- Two masks: a causal mask on the encoder's self-attention so the source is read left to right, and a padding mask on the decoder's outputs so the loss skips padding.
- Three masks: a causal mask for the encoder, a causal mask for the decoder, and one padding mask applied to the cross-attention queries so target padding never attends to the source.
- Four masks: causal masks for the encoder's and the decoder's self-attention, plus source and target padding masks, both applied only inside the cross-attention layers.
+ Four masks: source padding for the encoder's self-attention, the same source padding for the decoder's cross-attention, target padding, and a causal mask for the decoder's self-attention.

## 105. Besides attention, what is inside a Transformer block, and what is the difference between post-LN and pre-LN?
Type: foundation

Each block has an attention sublayer and a feedforward sublayer, and each sublayer is wrapped in two helpers.
- Feedforward module: two dense layers applied to every token independently. The first expands the representation (from 512 to 2,048 dimensions in the original model) and applies a nonlinearity (ReLU originally, often GELU now); the second projects back down to the model size. This reverse bottleneck gives the nonlinearity more room to work, so the model can learn richer combinations of features.
- Skip connection: the sublayer's input is added to its output, so the sublayer only has to learn a correction, and gradients have a direct path through the stack.
- Layer normalization: for each token separately, its features are standardized, then rescaled by a learned scale and offset. Unlike batch normalization it uses no statistics from other instances, so it behaves the same in training and at inference.

```math
post-LN:  x ← LayerNorm(x + Sublayer(x))
pre-LN:   x ← x + Sublayer(LayerNorm(x))
```

Here x is a token's representation and Sublayer is attention or the feedforward module. The original Transformer is post-LN: normalize after each skip connection. Pre-LN normalizes just before each sublayer instead, which guarantees that every sublayer receives normalized inputs; this stabilizes training and makes it less sensitive to weight initialization. Every layer in a block returns a tensor of the same shape as its input, which is why blocks can be stacked.

Pages: 629, 923, 936, 942-943 (Layer Normalization; Attention Is All You Need: The Original Transformer Architecture; Building the Rest of the Transformer; BERT's Architecture)

### Choices
- A convolutional layer that mixes neighbouring tokens, with batch normalization; post-LN normalizes across the batch after each block, and pre-LN normalizes the token embeddings once at the input.
+ A two-layer feedforward module that expands then shrinks each token's representation, with skip connections and layer normalization; post-LN normalizes after each skip connection, pre-LN just before each sublayer.
- A two-layer feedforward module that shrinks then expands each token's representation, with skip connections and layer normalization; post-LN normalizes just before each sublayer, pre-LN after each skip connection.
- A recurrent layer that carries a hidden state from token to token, with dropout; post-LN and pre-LN say whether the positional encodings are added after or before the first block.

## 106. What does it mean that a decoder is autoregressive, and why can a decoder generate text efficiently while an encoder cannot?
Type: foundation

Autoregressive means that the model generates a sequence one token at a time, each new token being predicted from the tokens generated so far. For translation: feed the encoder the source text, give the decoder a start-of-sequence token, read the predicted next token, append it to the decoder's input, and run again, until the model produces an end-of-sequence token. Generation therefore needs one run of the decoder per new token, whereas an encoder-only model looks at its input once.

What makes this affordable is causality. In a causal model, a token attends only to itself and earlier tokens, so appending a new token at the end cannot change the representation of any earlier token. A good implementation caches that earlier state and only computes the new token's row at each step.

An encoder has no such luck. Its attention is unmasked (bidirectional: every token sees every other), so when one token is added, the representation of every token changes and everything must be recomputed. That is why encoder-only models such as BERT are generally not used for auto-completion, translation, summarization or chatbots, even though nothing forbids predicting a masked token at the end over and over.

Pages: 942, 969-970 (Encoder-Only Transformers for Natural Language Understanding; Decoder-Only Transformers)

### Choices
- It predicts all output tokens in one pass; decoders are efficient because their attention is bidirectional, whereas an encoder must be run once for every token of its input.
- It predicts tokens one at a time from the previous ones; encoders are just as efficient at this, but they are avoided because masked language modeling gives less fluent text.
+ It predicts tokens one at a time from the previous ones; causal attention means earlier tokens' states never change and can be cached, whereas a bidirectional encoder must recompute everything.
- It feeds its own outputs back as inputs; decoders are efficient because beam search prunes most continuations, whereas an encoder has to score every possible sequence in the vocabulary.

## 107. What is self-supervised pretraining followed by fine-tuning, and why does it work so well for language models?
Type: foundation

Self-supervised learning builds the labels out of the raw data itself, so no human annotation is needed. Two examples from this chapter: hide some tokens and ask the model to recover them (masked language modeling), or ask it to predict the next token of a text (next token prediction). To do either well on billions of sentences, the model has to pick up grammar, word meanings and a good deal of world knowledge.

Pretraining means running such a task on a huge unlabeled corpus. Fine-tuning then adapts the pretrained model to the task you care about, such as sentiment analysis, using a much smaller labeled dataset: you typically add a small task-specific head on top and continue training, optionally with a lower learning rate for the lower layers, or with the pretrained part frozen for the first few epochs.

This is transfer learning: the general knowledge learned during pretraining is reused, so the downstream task needs little data and little compute. It matters because pretraining is the expensive part (BERT took about 4 days on 16 TPU devices), so most people download a model pretrained on text as close as possible to theirs and fine-tune it, rather than start from scratch.

Pages: 941-942, 949, 951 (Encoder-Only Transformers for Natural Language Understanding; BERT Pretraining; BERT Fine-Tuning)

### Choices
+ The model first learns from unlabeled text with labels made from the text itself, then is adapted to a task on a small labeled dataset, reusing the general knowledge it acquired.
- The model first learns the target task on a small labeled dataset, then is trained on unlabeled text to enlarge its vocabulary, which is cheaper than labeling more task examples.
- A small student model learns to reproduce the output probabilities of a large teacher model, then replaces the teacher, keeping most of its accuracy at a fraction of the cost.
- The model's weights are frozen and only small added components are trained on human preference rankings, so that it keeps the answers that raters chose over rejected ones.

## 108. What do the [CLS] token, the [SEP] token and segment embeddings do in BERT's input?
Type: foundation

They let one encoder handle single sentences and sentence pairs with the same input format.
- [CLS], the class token, is inserted at the very start of every input. It stands for no word; through self-attention its output can gather information from the whole sequence, so a classification head placed on that single output can make a prediction about the entire input. During pretraining, the head on [CLS] did next sentence prediction: are these two sentences consecutive or not?
- [SEP], the separation token, is appended to each sentence, so two sentences can be concatenated into one sequence with a visible boundary.
- Segment embeddings tell the model which sentence a token belongs to: trainable embedding 0 is added to every token of the first segment and embedding 1 to every token of the second.

So each token's input representation is the sum of three vectors: its token embedding, a positional embedding (positions count across the full sequence, not within each segment) and its segment embedding.

One caveat: the [CLS] output was meant to be a sentence embedding, but simply averaging all the output embeddings (mean pooling) turned out to give better ones.

Pages: 943-945 (BERT's Architecture; BERT Pretraining)

### Choices
- [CLS] marks the tokens selected for masked prediction, [SEP] replaces padding at the end of short sentences, and segment embeddings encode each token's position within its sentence.
- [CLS] ends the sequence and is where the next token is predicted, [SEP] marks the start of generation, and segment embeddings replace positional embeddings for inputs made of two sentences.
- [CLS] separates the two sentences of a pair, [SEP] starts the input and feeds the classification head, and segment embeddings tell real tokens apart from padding tokens.
+ [CLS] starts the input and its output feeds classification heads, [SEP] ends each sentence, and segment embeddings added to the tokens say whether a token belongs to the first or second sentence.

## 3. How do you adapt a pretrained BERT model to sentence classification, token classification, multiple-choice questions and extractive question answering?

In every case, keep the pretrained encoder, add a small head on its outputs, and fine-tune the whole model on the task.
- Sentence classification (e.g., sentiment analysis): ignore all outputs except the class token's ([CLS], the first token), and put a new classification head on it. Sentence-pair tasks such as natural language inference (does sentence A entail sentence B?) work the same way, with the two sentences separated by [SEP] and told apart by segment embeddings.
- Token classification (e.g., named entity recognition, tagging names, dates and places): apply the classification head to every token's output, giving one prediction per token.
- Multiple choice: run BERT once per candidate answer, with the question in segment 0 and that answer in segment 1. A one-unit linear layer turns each [CLS] output into a score, and the cross-entropy over the candidates' scores trains it.
- Extractive question answering (the answer is a span of a given text): with the question in segment 0 and the text, called the context, in segment 1, a two-unit linear layer outputs a start score and an end score for every token. The predicted answer is the span from token i to token j, with i ≤ j, that maximizes start score of i plus end score of j, up to a maximum answer length.

Pages: 951-953, 955 (BERT Fine-Tuning)

### Choices
- Sentence classification averages all token outputs through a decoder; token classification uses the class token; multiple choice concatenates all the answers in one input; extractive question answering generates the answer token by token.
+ Sentence classification puts a head on the class token; token classification puts one on every token; multiple choice scores one run per candidate; extractive question answering predicts a start and an end score per token.
- Sentence classification puts a head on the last token; token classification puts one on the class token; multiple choice predicts start and end scores; extractive question answering scores one run per candidate answer.
- Sentence classification puts a head on the class token; token classification masks each token in turn; multiple choice trains one model per candidate; extractive question answering classifies the whole context as answerable or not.

## 109. What is cosine similarity, and why is it used to compare embeddings?
Type: foundation

The cosine similarity of two vectors is the cosine of the angle between them:

```math
cos(u, v) = (u · v) / (‖u‖ ‖v‖)
```

u · v is the dot product of the two vectors, and ‖u‖ and ‖v‖ are their lengths (norms). The result ranges from −1 (the vectors point in opposite directions) through 0 (perpendicular, meaning unrelated) to +1 (same direction).

Figure: cosine_similarity.svg | Cosine similarity looks only at the angle between two vectors

It is the standard way to compare embeddings because a good embedding model places texts with similar meanings in similar directions, and the measure ignores vector length, which often reflects incidental things. It is also cheap: one dot product and two norms. If the vectors are first rescaled to length 1, the cosine similarity is simply their dot product, so comparing one query against a million stored embeddings is a single matrix product.

Example from the chapter: with a sentence-embedding model, "She's shopping" scores 0.63 against "She bought some shoes" but 0.58 against "She's working", and exactly 1 against itself.

Pages: 956-958 (BERT Fine-Tuning)

### Choices
- It is the straight-line distance between the tips of two vectors, ranging from 0 for identical vectors upward; it is used because it grows with the length of the texts compared.
- It is the dot product of two vectors, ranging over all real numbers; it is used because longer embeddings, which come from more important texts, automatically receive higher scores.
+ It is the cosine of the angle between two vectors, from −1 (opposite) to +1 (aligned); it compares the directions of embeddings while ignoring their lengths, and is cheap to compute.
- It is the probability that two texts have the same meaning, from 0 to 1, obtained by passing both texts together through the model and applying a sigmoid to the class token's output.

## 4. Why is a sentence-embedding model like SBERT better than plain BERT for finding similar sentences, and how do you use one?

Plain BERT can be fine-tuned to score how similar two sentences are, but it must read each pair together in one input. Finding the most similar pair among N sentences therefore takes on the order of N² forward passes (about N²/2 pairs), which can take hours on a large dataset.

Sentence-BERT (SBERT) is a BERT variant fine-tuned to produce good sentence embeddings: one vector per sentence, such that sentences with similar meanings get similar vectors. You run each sentence through the model once (N forward passes, on short inputs), then compare the embeddings with a cheap measure such as cosine similarity. The comparisons are still N² in number, but each is just a dot product, so the whole job takes seconds rather than hours.

The same embeddings power:
- Semantic search: embed the documents (or chunks of them) once and store the vectors, often in a vector database; embed each query and return the documents whose embeddings are nearest, matching on meaning rather than keywords.
- Text clustering: run a clustering algorithm such as k-means or HDBSCAN on the embeddings, often after reducing their dimensionality.
- Reranking: reorder an existing search engine's results by semantic similarity with the query.

Pages: 955-957 (BERT Fine-Tuning)

### Choices
- SBERT is a decoder, so it can cache its state between sentences; plain BERT must recompute everything for each new token, which makes comparing N sentences take N² decoding steps.
- SBERT reads both sentences of a pair in a single input and outputs a similarity score from its class token, which is more accurate than comparing the embeddings of sentences encoded separately.
- SBERT is a distilled model that is 40% smaller and 60% faster than BERT, so scoring all N² sentence pairs with it takes seconds instead of the hours BERT needs.
+ SBERT encodes each sentence once into an embedding, and embeddings are compared with a cheap cosine similarity; plain BERT must run a full forward pass on every one of the roughly N² pairs.

## 110. What is knowledge distillation, and what are soft targets and the temperature for?
Type: foundation

Distillation trains a small student model to imitate a large teacher model, giving a compact model that keeps most of the teacher's accuracy (DistilBERT: 40% smaller, 60% faster, about 97% of BERT's performance).

The student is trained on soft targets: the teacher's full estimated probability distribution, instead of the usual hard targets (one-hot vectors with a 1 on the correct answer). A soft target says how plausible every option is, so the student can aim straight for the right distribution rather than piece it together from many one-hot examples. That makes training faster and more data efficient, often better than training the student from scratch on the teacher's data.

Figure: distillation_temperature.svg | Dividing the logits by a temperature of 2 raises the unlikely options

During distillation, both models' final logits are divided by a temperature greater than 1 (typically 2) before the softmax. This smooths the probabilities, so the small ones become visible: for "It's sunny and I feel [MASK]", a teacher giving 72% to "great", 27% to "good" and 0.5% to "bad" gives about 60%, 36% and 5% at temperature 2. Knowing that "bad" is plausible though unlikely is useful information, which Hinton called dark knowledge.

DistilBERT's loss adds two more terms to this distillation loss: the usual masked language modeling loss, and a term that pulls the student's final hidden states toward the teacher's, so that it thinks like the teacher and not just predicts like it.

Pages: 959-961 (DistilBERT by Hugging Face, October 2019 (66M))

### Choices
- A large model is compressed by storing its weights with fewer bits; soft targets are the rounded weights, and the temperature controls how many bits are kept for each layer.
+ A small student learns to match a large teacher's output probabilities (soft targets) instead of one-hot labels; a temperature above 1 smooths those probabilities so unlikely options still carry signal.
- A small student learns from one-hot labels produced by a large teacher's top prediction (soft targets); a temperature below 1 sharpens the teacher's outputs so the student sees confident labels.
- A model is duplicated and all its encoder layers share one set of weights; soft targets are the shared weights, and the temperature sets how quickly the copies are averaged together.

## 111. What are logits, how does the temperature change the next-token distribution, and what is the difference between greedy decoding and sampling?
Type: foundation

For each position, a language model outputs one raw score per vocabulary token, called a logit. The softmax turns the logits into probabilities; the temperature T rescales the logits first:

```math
pᵢ = exp(zᵢ / T) / Σⱼ exp(zⱼ / T)
```

zᵢ is the logit of token i, pᵢ its probability, and the sum runs over the whole vocabulary. With T = 1 this is the plain softmax. A temperature below 1 stretches the gaps between logits, so the likeliest tokens gain probability; a temperature above 1 shrinks the gaps, so the distribution flattens toward uniform.

Figure: temperature.svg | The same logits at three temperatures

Then a token must be picked:
- Greedy decoding always takes the most likely token. It is deterministic, which suits structured output and question answering, but for free text it tends to get stuck repeating the same phrases.
- Sampling draws the token at random according to the probabilities: a token with probability p is picked with probability p. The text is more varied and interesting, at the risk of occasionally drawing a poor token.

The temperature tunes sampling between the two extremes: near 0 it behaves like greedy decoding (good for rigid, precise text), and high values give diverse, eventually incoherent text. It has no effect on greedy decoding, since dividing by T doesn't change which logit is largest.

Pages: 878, 979-980 (Generating Fake Shakespearean Text; Using GPT-2 to Generate Text)

### Choices
+ Logits are the raw scores before the softmax; dividing them by a temperature below 1 sharpens the distribution and above 1 flattens it; greedy decoding takes the top token, sampling draws one at random by probability.
- Logits are the probabilities after the softmax; multiplying them by a temperature below 1 flattens the distribution and above 1 sharpens it; greedy decoding takes the top token, sampling draws one uniformly at random.
- Logits are the raw scores before the softmax; dividing them by a temperature above 1 sharpens the distribution and below 1 flattens it; greedy decoding keeps several candidate sequences, sampling keeps only one.
- Logits are the log probabilities of whole sequences; the temperature sets how many sequences are kept at each step; greedy decoding draws a token at random, sampling always takes the top token.

## 112. How does beam search work, and what problem with greedy decoding does it address?
Type: foundation

With greedy decoding the model commits to the most likely token at each step and can never take it back, so one early mistake can cause a chain of errors. Translating "I like soccer", it may start "Me gustan" (plural, common after "Me"), then be forced to continue with "los" and end up with "I like the players".

Beam search keeps a short list of the k most promising partial sequences instead of just one; k is the beam width. At each step:
1. Extend every sequence on the list by every possible next token.
2. Score each extended sequence by its probability: the probability of the sequence so far times the conditional probability of the new token.
3. Keep only the k most likely sequences and repeat.

Example with k = 3: after "Me" (75%), the model gives "gustan" 36% and "gusta" 32%, so "Me gustan" scores 75% × 36% = 27% and "Me gusta" 24%. Both stay on the list. At the next step "Me gusta el" scores far higher than any continuation of "Me gustan", so the mistake is dropped.

Beam search costs about k times more computation than greedy decoding and returns likely, safe text, which suits translation. A beam width of 1 is greedy decoding. It is a different idea from sampling, which adds randomness rather than a wider search.

Pages: 904 (Beam Search)

### Choices
- It samples k tokens at random at every step and keeps the one with the highest probability, which adds diversity and stops greedy decoding from repeating the same phrase.
- It restricts each step to the k most likely next tokens and samples one of them, which stops greedy decoding from occasionally picking a very unlikely token.
+ It keeps the k most probable partial sequences, extends each by one token and keeps the best k again, so an early choice that looked best can still be abandoned later.
- It runs greedy decoding k times with different temperatures and returns the answer that comes out most often, so a single unlucky run cannot decide the final output.

## 113. What are zero-shot learning, few-shot learning and in-context learning?
Type: foundation

They describe how much task-specific help a pretrained model gets.
- Zero-shot learning: the model performs a task it was never explicitly trained on, with no examples at all. GPT-2 could answer a question if you appended "A:" to it, or summarize a document if you appended "TL;DR:", without any fine-tuning.
- Few-shot learning: the model generalizes from just a few examples of the task. With a single example it is called one-shot learning.
- In-context learning: one way to do few-shot or one-shot learning, by writing the examples directly in the prompt. The weights are never updated; the model infers the task and the expected format from the examples it reads. For translation: "Bonjour papa = Hello dad", "Le chien dort = The dog is sleeping", then "Elle aime le chocolat =", and the model completes with the English translation.

The GPT-2 paper found that zero-shot performance rose steadily with model size (each doubling brought a roughly constant gain), and the GPT-3 paper showed that a large model is remarkably good at in-context learning.

A side effect to remember: the examples bias the model. Given the single example "Capital city of France = Paris", a small model tends to answer "Paris" whenever the input isn't a country.

Pages: 975-977, 982-983 (GPT-2 and Zero-Shot Learning; GPT-3, In-Context Learning, One-Shot Learning, and Few-Shot Learning; Using GPT-2 for Question Answering)

### Choices
- Zero-shot means training from random weights; few-shot means fine-tuning for a few epochs; in-context learning means fine-tuning only on the examples that appear in the user's prompt.
+ Zero-shot means doing a task with no examples; few-shot means generalizing from a handful; in-context learning supplies those examples in the prompt itself, with no change to the weights.
- Zero-shot means doing a task with no examples; few-shot means a few gradient steps on a handful of examples; in-context learning stores those examples in a database queried at inference time.
- Zero-shot means the prompt is empty; few-shot means the prompt is under a few tokens long; in-context learning means the model was pretrained on text from the same domain as the prompt.

## 114. What is the difference between a base model and an instruct or conversational model, and what are role tags?
Type: foundation

A base model has only been pretrained, typically with next token prediction, and not fine-tuned. It has learned to continue text, so it treats a question as the beginning of a document: asked "List some places I should visit in Paris.", a base model carries on with "I'm going to Paris in a few weeks and I'm looking for some places to visit...".

A conversational (dialogue) model has been fine-tuned to have a nicer tone and hold a conversation, and an instruct model has been fine-tuned to follow instructions. A chatbot model is usually both. A foundation model is any model that can be adapted to a wide range of tasks by prompting or fine-tuning; it is often a base model, and the terms are often used interchangeably.

Role tags are markers in the text that say who is speaking, such as "User:" and "Assistant:". A conversation is one long text made of tagged turns, and the model produces the next assistant turn by continuing it; to carry on, the new user turn is appended to the whole conversation so far and the model runs again. With a prompt that describes a helpful assistant and ends with the assistant's tag, even a base model will answer, but it then keeps going and invents the user's next turn, so the output must be cut where the user tag reappears. Fine-tuned chat models learn the tags and when to stop.

Pages: 990-992, 998, 1007 (Turning a Large Language Model into a Chatbot; Fine-Tuning a Model for Chatting and Following Instructions Using SFT and RLHF; Fine-Tuning a Model Using the TRL Library)

### Choices
- A base model is the smallest size of a model family and an instruct model the largest; role tags are special tokens that mark where padding starts in a batch.
- A base model is encoder-only and an instruct model is decoder-only; role tags are the segment embeddings that tell the first sentence of an input pair from the second.
- A base model has been fine-tuned on many tasks and an instruct model on a single one; role tags are labels that human raters attach to the answers they prefer.
+ A base model is only pretrained and merely continues text, while an instruct or conversational model is fine-tuned to answer; role tags mark which speaker each turn of the conversation belongs to.

## 115. How does reinforcement learning from human feedback (RLHF) work, and what goes wrong if the model is allowed to drift?
Type: foundation

RLHF is the classic second step of chatbot fine-tuning, after supervised fine-tuning. Human evaluators rank or compare the model's responses, and the aim is to make the model output the kind of responses that rank higher.

It works in two parts:
1. Train a reward model: a separate model that learns to predict human preferences, so it can score any answer without a human in the loop.
2. Fine-tune the language model with a reinforcement learning algorithm, proximal policy optimization (PPO), to favour answers that the reward model scores higher.

During step 2, the algorithm stops the language model from drifting too far from the original model. Without this constraint, the model could overfit the human preferences dataset while forgetting useful behaviour it learned during pretraining; the book calls this reward hacking.

RLHF works well and is still widely used, but like many reinforcement learning techniques its training can be unstable and tricky to get right, and it needs the extra reward model. Direct preference optimization (DPO) was designed to reach about the same result with an ordinary loss function: no reward model and no reinforcement learning. Don't confuse PPO (the reinforcement learning algorithm inside RLHF) with DPO (the alternative to RLHF).

Pages: 1000-1001 (Fine-Tuning a Model for Chatting and Following Instructions Using SFT and RLHF; Direct Preference Optimization (DPO))

### Choices
- Humans write ideal answers and the model is trained on them with next token prediction, the loss counted only on answer tokens; without a constraint it would copy the user's prompts.
- A frozen reference model scores a chosen and a rejected answer, and a sigmoid loss widens the gap between them; without a constraint the loss would become numerically unstable.
+ A reward model is trained to predict human preferences, then the language model is tuned with PPO toward high-reward answers while kept near the original; otherwise it overfits the preferences and forgets useful behaviour.
- A reward model is trained to predict the next token, then human raters are tuned with PPO to agree with it; otherwise the raters' preferences drift away from the pretraining data.

## 6. State the DPO loss and explain its terms. Why is DPO often preferred to RLHF?

Direct preference optimization (DPO) fine-tunes a model on human preferences. Each training sample is a prompt x with two answers: a chosen one y_c that human raters preferred and a rejected one y_r.

```math
J(θ) = −log σ( β · [δ(y_c) − δ(y_r)] )
δ(y) = log p_θ(y | x) − log p_ref(y | x)
```

- p_θ is the model being fine-tuned, with parameters θ; p_ref is a frozen reference model, usually the model you started from (just after supervised fine-tuning).
- log p(y | x) is the log probability that a model assigns to the whole answer y after the prompt x: the sum of the log probabilities of the answer's tokens.
- δ(y) measures how much more likely the model makes answer y than the reference does.
- σ is the sigmoid function, σ(t) = 1 / (1 + exp(−t)). The loss falls as δ(y_c) − δ(y_r) grows, that is, as the chosen answer gains probability relative to the rejected one, compared with the reference.
- β, typically 0.1 to 0.5, sets how steep the sigmoid is: a high β keeps the model close to the reference, a low β lets it follow the preferences more.

Figure: dpo_loss.svg | The loss as a function of the margin δ(y_c) − δ(y_r)

It is a form of contrastive learning (learning by comparing a positive with a negative example) and is roughly equivalent to RLHF, but needs no separate reward model and no reinforcement learning algorithm, so it is simpler, more stable and more data efficient. Because everything is measured relative to the reference, the model is rewarded for changing its preferences, not for drifting freely.

Pages: 1001-1002, 1005 (Direct Preference Optimization (DPO))

### Choices
- The loss is the cross-entropy of the chosen answer's tokens given the prompt, ignoring the rejected answer; it is preferred because it needs no human preference data at all.
- The loss is −log σ(β[δ(y_r) − δ(y_c)]), where δ(y) compares the model's log probability of y with a reward model's score; it is preferred because the reward model can be reused across tasks.
- The loss is the squared difference between the model's and a reference model's log probabilities of the chosen answer; it is preferred because it keeps the model identical to the reference.
+ The loss is −log σ(β[δ(y_c) − δ(y_r)]), where δ(y) is the model's log probability of y minus a frozen reference model's; it is preferred because it needs no reward model and no reinforcement learning.

## 116. What is a hallucination, and how does retrieval augmented generation (RAG) reduce hallucinations?
Type: foundation

A hallucination is a convincing but factually false statement made up by a language model. The model was trained to produce plausible continuations, not to check facts, and everything it knows is frozen in its weights at training time, so it can be wrong, out of date, or unaware of private information.

Retrieval augmented generation tackles this by adding relevant context to the prompt on the fly, so the model can answer from the text in front of it instead of from memory:
1. Offline, split the documents (a knowledge base, PDF files, database records) into chunks, such as a section or a few paragraphs each, embed every chunk with a text-embedding model, and store the vectors, typically in a vector database.
2. When a question arrives, embed it and retrieve the chunks whose embeddings are most similar to it.
3. Inject those chunks into the prompt along with the question, and let the model generate the answer.

Example: asked about aspirin, a medical chatbot retrieves the entry from a reliable drug database and includes it in the prompt. The answer is then reliable, up to date and can cite its source.

RAG changes the prompt, not the weights, so it counts as a prompt engineering technique. Web search works the same way with a search engine as the retriever. If a retrieved page is too long, it is summarized first or only its most relevant chunks are kept.

Pages: 996-997, 1012-1013 (Turning a Large Language Model into a Chatbot; From a Chatbot Model to a Full Chatbot System)

### Choices
- A hallucination is a repeated phrase caused by greedy decoding; RAG avoids it by sampling the next token from the smallest set of tokens whose total probability reaches a threshold.
+ A hallucination is a plausible but false statement; RAG retrieves relevant chunks from a trusted source by embedding similarity and injects them into the prompt, so the model answers from that text.
- A hallucination is a plausible but false statement; RAG fine-tunes the model's weights on the trusted documents before each question, so that the facts are stored in the model itself.
- A hallucination is an output that breaks the required format; RAG sets the logits of all invalid tokens to −∞ at each step, so that only tokens allowed by the grammar are generated.

## 8. How can you guarantee that an LLM's output is valid JSON, or follows any other grammar?

Use structured generation: constrain the choice of each token so that the output cannot leave the grammar.

A large language model (LLM) asked for JSON sometimes makes syntax errors (an extra bracket) or schema errors (a missing required field, a string where an integer is expected). Repairing the text afterwards with a post-processing function catches common problems but isn't fully reliable.

Structured generation acts inside the generation loop instead. At each step:
1. Given the text generated so far, work out which tokens could legally come next.
2. Set the logits of all the other tokens to −∞, so that their probability is zero.
3. Pick among the legal tokens the one the model prefers, even if the model would rather have produced an illegal one.

For example, if the schema says the name field is a string, then right after {"name": the only legal continuations are a space or an opening double quote.

Because every single token is legal, the finished output is guaranteed to parse and to match the schema. In practice this is done with a logits processor, a hook that edits the logits just before each token is chosen, and libraries exist to handle the grammar bookkeeping. Note what it does not guarantee: the content can still be wrong, only the form is safe.

Pages: 1017 (Model Context Protocol)

### Choices
- Add a few examples of correct JSON to the prompt and lower the temperature to 0, so the model deterministically copies the format of the examples it was shown.
- Generate several candidate outputs with beam search, parse each of them, and return the most probable candidate among those that happen to be valid JSON.
+ At each generation step, determine which next tokens are legal under the grammar and set every other token's logit to −∞, so the model can only pick a valid token.
- Fine-tune the model on JSON documents with the loss computed only on brackets and quotes, so that it learns never to open a structure without closing it.

## 9. What does it mean that T5 frames every NLP task as text-to-text, and how was it pretrained?

T5 is an encoder-decoder model whose input and output are always plain text, with a prefix in the input naming the task. "translate English to Spanish: I like soccer" should produce "me gusta el fútbol"; "summarize:" followed by a paragraph should produce its summary; and for classification the model writes the class name as text. Listing the candidate classes in the input even allows zero-shot classification.

The benefit is uniformity: one architecture, one training objective (generate the output text) and one decoding procedure cover every task, with no task-specific heads. That makes the model easy to pretrain on many language tasks at once and just as easy to use. Compare BERT, which needs a different head for each kind of task.

T5 was pretrained with masked span corruption: like BERT's masked language modeling, except that one or more contiguous spans of tokens are masked rather than isolated tokens, and the decoder must generate the missing text.

BART, another encoder-decoder model, uses a broader denoising objective: it receives a corrupted text (masked, modified, deleted or inserted tokens, shuffled sentences) and must output the clean one. It is particularly effective for text generation and summarization.

Pages: 1021-1022 (Encoder-Decoder Models)

### Choices
- Every task is cast as predicting a class from the class token's output, with one head per task; T5 was pretrained with masked language modeling and next sentence prediction.
- Every task is cast as continuing a prompt with a decoder-only model, using a few in-context examples; T5 was pretrained with next token prediction on a large corpus of books.
+ Every task takes text in and gives text out, with a prefix naming the task, so one encoder-decoder and one objective serve all; T5 was pretrained by generating masked contiguous spans.
- Every task takes text in and gives text out, with a prefix naming the task; T5 was pretrained by detecting which tokens of the input had been replaced by a small generator.

## 117. You ask GPT-2 to continue a story and it writes the same sentence over and over. What is happening, and what do you change?
Type: scenario

The prompt was "Scientists found a talking unicorn today. Here's the full story:" and the output repeats "The unicorn was found in a field in the northern part of the state of New Mexico." until the token limit.

Diagnosis: generation is using its default, greedy decoding, which always picks the single most likely next token. Once the model has written a sentence, the most likely continuation of that context can be the same sentence again, and since nothing is random, it loops forever. Greedy decoding is fine for structured output or factual question answering; for creative writing it gives repetitive, dull text.

What to change, in order:
1. Turn sampling on, so each token is drawn according to its probability. The loop breaks because the top token is no longer always chosen.
2. Plain sampling sometimes draws a very unlikely token and derails. Restrict it with nucleus (top-p) sampling, for example top_p = 0.6: sample only from the smallest set of tokens whose probabilities add up to at least 0.6.
3. Adjust the temperature if needed: lower for safer text, higher for more variety.

What would not help: raising the number of new tokens, or switching to beam search, which looks even harder for the most probable sequence and so tends to stay just as repetitive. Temperature, top-k and top-p do nothing unless sampling is on.

Pages: 979-981 (Using GPT-2 to Generate Text)

### Choices
- The model has overfit its training corpus; fine-tune it with a higher dropout rate, since repeated sentences at inference are a sign that it memorized its training data.
+ Greedy decoding always takes the likeliest token, so it loops; enable sampling and restrict it with top-p (and tune the temperature) so tokens are drawn from the plausible ones.
- The causal mask is missing at inference, so each token copies the tokens after it; rebuild the mask so that every position attends only to itself and earlier positions.
- Greedy decoding always takes the likeliest token, so it loops; increase the number of beams, because beam search explores several sequences and therefore returns more varied text.

## 118. You train a decoder-only language model from scratch. Within a few hundred steps the training loss falls almost to zero, but the text it generates is gibberish. What is wrong?
Type: scenario

The model is almost certainly cheating: the causal mask is missing or wrong in the self-attention layers.

Reasoning step by step:
1. In next token prediction, the target at position i is the input token at position i + 1. All positions are trained in one pass, with the whole sequence as input.
2. Without a causal mask, attention is bidirectional, so position i can attend to position i + 1 and simply copy it to the output. The loss collapses to near zero without the model learning anything about language. A real language model can't get there: text is not that predictable.
3. At generation time the future tokens don't exist yet, so there is nothing to copy, and the model has no other skill. Hence gibberish.

Fix: pass a causal mask to every self-attention layer, one that blocks each position from attending to later positions (everything above the main diagonal). Things to check: the mask's convention (in PyTorch, a marked entry means "ignore", the opposite of a tokenizer's attention mask), and that it is actually passed during training, not only at inference.

The same symptom, training loss too good to be true with poor generation, also appears if inputs and targets are not shifted by one token, since the model then learns to copy its input.

Pages: 924, 933, 935, 971 (Attention Is All You Need: The Original Transformer Architecture; Multi-Head Attention; GPT-1 Architecture and Generative Pretraining)

### Choices
- The learning rate is too high, so the model converged to a sharp minimum; lower it and add warmup so that the low training loss carries over to generation.
- The positional encodings are missing, so the model treats the text as a bag of tokens; this makes the training loss tiny but leaves the generated word order random.
+ The causal mask is missing, so each position reads the next token it is meant to predict; at generation time there is no future to copy, so the output is gibberish.
- The padding mask is missing, so the model attends to padding tokens; it learns to predict padding perfectly, which gives a tiny loss and empty text at generation time.

## 119. Your sentiment classifier gives different scores for the same sentence depending on which other sentences are in the batch. What is the likely bug?
Type: scenario

A given review gets a score of 0.91 when classified alone, 0.84 in a batch with a long review, and 0.88 in another batch. The model is in evaluation mode, so dropout is off.

Diagnosis: the padding mask is not being applied in the attention layers.

1. Sentences in a batch are padded to the length of the longest one, so the same review receives 0 padding tokens alone, and perhaps 40 next to a long review.
2. Without a padding mask, every real token attends to those padding tokens as if they were words. Padding embeddings carry no meaning, but they still receive attention weight and get mixed into each token's representation, including the class token's.
3. The amount of padding depends on the batch, so the output does too.

Fix: pass the key padding mask, which marks the padding positions of each sequence, to every attention layer. The masked scores are set to −∞ before the softmax, so padding gets exactly zero weight and the real tokens' weights still sum to 1. Check the convention: a tokenizer's attention mask has 1 for real tokens, while PyTorch's attention expects the padding positions to be the marked ones, so the mask must be inverted.

How to confirm: classify the sentence alone, then with padding appended by hand; with a correct mask the two outputs match up to floating-point noise.

Pages: 928, 933-934, 939 (Multi-Head Attention; Building an English-to-Spanish Transformer)

### Choices
- The causal mask is missing, so tokens attend to later tokens; since later positions hold different content in each batch, the class token's output varies from batch to batch.
- Layer normalization computes its statistics across the batch, so each sentence's features are normalized with the other sentences' values; switch to batch normalization to remove the dependence.
- The positional encodings are computed relative to the batch's longest sentence, so the same word receives a different position vector in each batch; use fixed sine and cosine encodings.
+ The padding mask is missing, so real tokens attend to padding tokens; the amount of padding depends on the longest sentence in the batch, so the output changes with the batch.

## 120. A colleague wants to find near-duplicate tickets among 100,000 support tickets by fine-tuning BERT to score the similarity of two texts and running it on every pair. What is wrong with the plan, and what would you do instead?
Type: scenario

The model would work; the cost is the problem. A similarity-scoring BERT reads both texts in one input, so each pair needs its own forward pass.

```math
pairs = N (N − 1) / 2 = 100,000 × 99,999 / 2 ≈ 5 × 10⁹
```

N is the number of tickets. Even at 1,000 pairs per second, five billion forward passes take about 58 days. The cost is quadratic: doubling the number of tickets quadruples it.

Instead, use a sentence-embedding model such as SBERT:
1. Encode each ticket once: 100,000 forward passes, on single texts, which are also shorter inputs than pairs.
2. Compare the embeddings with cosine similarity. That is still about five billion comparisons, but each is a dot product of two small vectors rather than a run of a 12-layer network, so it is done as a few matrix products.
3. Flag pairs above a similarity threshold. For a larger collection, store the embeddings in a vector database that returns each ticket's nearest neighbours without scanning everything.

If accuracy matters, combine both: use the embeddings to shortlist the few most similar candidates for each ticket, then run the pair-scoring BERT on that shortlist only, about 100,000 × 10 pairs. That is the reranking pattern.

Pages: 955-957 (BERT Fine-Tuning)

### Choices
+ Scoring pairs jointly needs about five billion forward passes; instead embed each ticket once with a sentence-embedding model, compare embeddings by cosine similarity, and rerank only the shortlisted pairs.
- BERT cannot compare two texts because it accepts a single segment; instead use a decoder-only model, which can cache the first ticket and generate a similarity score for the second.
- Scoring pairs jointly needs about five billion forward passes; instead distill BERT into a model that is 60% faster, which brings the quadratic cost down to a linear one.
- BERT's class token gives poor similarity scores for pairs; instead average BERT's token outputs for each pair, which removes the need to run the model more than 100,000 times.

## 121. You pretrain a small BERT with masked language modeling, replacing every selected token with [MASK]. The pretraining loss looks fine, but the fine-tuned classifier is disappointing. What did the shortcut cost you?
Type: scenario

You dropped the 80/10/10 rule, and it creates a mismatch between pretraining and fine-tuning.

BERT's recipe: each token is selected with 15% probability; of the selected tokens, most are replaced with [MASK], 10% are replaced with a random token, and 10% are left as they are. The model must predict the original token at every selected position. Each part has a job:
1. Always [MASK] (your version): the model learns that it only has work to do where it sees [MASK]. Downstream inputs, such as the reviews you classify, contain no [MASK] at all, so the model meets a kind of input it never had to represent carefully.
2. Random tokens: now any token might be wrong, with no marker saying so, so the model has to build a good contextual representation at every position. That is what forces it to perform well when mask tokens are absent.
3. Unchanged tokens: the right answer is sitting at the input, which teaches the model to pay attention to the token at the position being predicted. Without them it learns to ignore that token and rely only on the neighbours, which is the wrong habit for fine-tuning, where the token at each position is the real one.

Fix: restore the 80/10/10 split. While you are at it, use dynamic masking (a fresh mask each epoch, as in RoBERTa) rather than masking the corpus once, which gives more variety and reduces overfitting.

Pages: 944, 958 (BERT Pretraining; RoBERTa by Facebook AI, July 2019 (125M to 355M parameters))

### Choices
- Masking only 15% of the tokens wastes most of each sentence; the model would have learned more if every token had been masked and predicted at each training step.
- Without next sentence prediction the class token is never trained, so a classification head placed on it receives random features however long the model is pretrained.
- Replacing tokens with [MASK] leaks the answer through the positional encoding; the fix is to delete the selected tokens from the input instead of substituting a special token.
+ The model only ever had to work at [MASK] positions, which never occur downstream; the random and unchanged tokens are what force good representations of ordinary, unmasked tokens.

## 122. You load a 7-billion-parameter pretrained language model and ask it "List some places I should visit in Paris." It replies by continuing your sentence as if it were a forum post. Why, and what are your options?
Type: scenario

Nothing is broken: this is a base model. It was pretrained with next token prediction only, so the one thing it does is extend text plausibly. A line like yours most often appears online at the top of a post, so the likeliest continuation is the rest of the post ("I'm going to Paris in a few weeks and I'm looking for..."), not an answer.

Options, from cheapest to most thorough:
1. Prompt engineering. Shape the text so that an answer is the natural continuation: an introduction describing a helpful assistant, then your message and the assistant's turn marked with role tags, ending right after the assistant's tag. The model now answers, but it keeps going and writes your next question too, so cut the output where your tag reappears. To continue the conversation, append each new turn to the full context. Limits: it falls into loops, gives thin answers, will happily explain how to rob a bank, and can be talked into ignoring its introduction (a jailbreak).
2. Use the instruct version of the model, which was fine-tuned from the same base model to converse and follow instructions. Its answers are detailed, it stops when done, and it declines harmful requests.
3. Fine-tune it yourself: supervised fine-tuning on instruction and response data, with the loss on the answer tokens only, then preference tuning (RLHF or DPO).

Sampling settings such as the temperature don't address this: they change how a continuation is drawn, not what kind of text the model thinks it is continuing.

Pages: 990-994, 997-998, 1000, 1010 (Turning a Large Language Model into a Chatbot; Fine-Tuning a Model for Chatting and Following Instructions Using SFT and RLHF; Fine-Tuning a Model Using the TRL Library)

### Choices
- The temperature is too high, so the model drifts off topic; set it close to 0 so that greedy-like decoding returns the direct answer the model already prefers.
- The model is too small to understand questions; only models with hundreds of billions of parameters can answer, so the remedy is to pretrain a much larger one.
+ It is a base model trained only to continue text; frame the prompt as a dialogue with role tags, or use a version fine-tuned to follow instructions, or fine-tune it yourself.
- It is an encoder-only model, which cannot generate answers; add a classification head on its class token and fine-tune it on question and answer pairs.
