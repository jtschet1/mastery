# Chapter 14 — Natural Language Processing with RNNs and Attention

Supplementary flashcards for *Hands-On Machine Learning with Scikit-Learn
and PyTorch* (Aurélien Géron), written by Claude from the book's text. They
are not the author's. The author's own end-of-chapter exercises are in
exercises.md. Four cards that asked for code (6, 10, 12 and 14) moved to
coding_problems.md earlier, so the numbering has gaps.

What changed in the flashcard revision: no card was removed from this file,
but the code listings were taken out of cards 3, 4, 8, 9 and 11 (cards are
theory only; the code lives in coding_problems.md), library call details were
trimmed in favour of how things work, and the older answers were made more
self-contained, with formulas in display blocks. New cards are numbered from
101 upward so they can never collide with an old number, and they sit where
they belong in study order, so numbers are not in order. Cards marked
`Type: foundation` (101, 102, 104-109, 112) teach a concept the other cards
rely on; cards marked `Type: scenario` (113-118) are situations to diagnose.
Cards 103, 110 and 111 are ordinary new cards. Every card ends with a
`### Choices` block for multiple-choice mode, and several have figures (made
by figures/make_figures.py); all of these were written by Claude, not the
author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

## 101. What are tokens, a vocabulary, token IDs and a tokenizer?
Type: foundation

Neural networks work with numbers, not text, so text must first be encoded as numbers:

- A token is a small piece of text: a word, a subword (smartest = smart + est), a single character, or even a byte.
- The vocabulary is the fixed list of all the tokens the model knows. The chapter's Shakespeare model uses characters: lowercasing the text leaves 39 distinct characters, so the vocabulary has 39 tokens. Word or subword vocabularies have thousands to tens of thousands.
- A token ID is a token's index in the vocabulary, an integer. Encoding text means splitting it into tokens and replacing each token with its ID; decoding maps IDs back to text.
- A tokenizer is the tool that does the splitting and the mapping in both directions.

The choice of token is a trade-off. Characters give a tiny vocabulary and no unknown words, but long sequences in which each token carries little meaning. Whole words carry meaning, but the vocabulary is huge and any word not in it is unknown. Subwords sit in between, which is why they are the usual choice.

Pages: 869-871 (Natural Language Processing with RNNs and Attention; Creating the Training Dataset)

### Choices
- A token is a dense vector that represents a word; the vocabulary is the matrix holding all these vectors; a token ID is a row of that matrix; a tokenizer learns the vectors during training.
+ A token is a small piece of text (word, subword, character); the vocabulary is the fixed list of known tokens; a token ID is a token's index in it; a tokenizer converts text to IDs and back.
- A token is always a whole word; the vocabulary is the list of every word in the language; a token ID is a word's frequency rank in the corpus; a tokenizer removes the rare words from a text.
- A token is a small piece of text (word, subword, character); the vocabulary is the set of tokens in one batch; a token ID is the token's position in its sentence; a tokenizer pads the batches.

## 102. What is a language model, and how is a character RNN trained to be one?
Type: foundation

A language model is a model trained to predict the next token given the tokens before it. A char-RNN does this at the character level. No labels are needed: the text supplies its own targets, since the right answer at each position is simply the character that comes next.

Training setup:

- Cut the long text into windows of a fixed length (50 characters in the chapter).
- The target for each window is the same window shifted one character into the future. For the input "to be or not to b", the target is "o be or not to be".
- It is a sequence-to-sequence model: at every position it outputs a prediction for the next character, so every position contributes to the loss.

Figure: shifted_targets.svg | The target sequence is the input sequence shifted by one character, so the model predicts the next character at every position

Once trained, the model generates text one character at a time: predict the next character, append it to the text, and feed the extended text back in. Predicting the next character forces it to learn spelling, grammar and punctuation, and even some higher-level notions such as sentiment. It cannot learn any pattern longer than its window.

Pages: 870-872, 879 (Generating Shakespearean Text Using a Character RNN; Creating the Training Dataset; Generating Fake Shakespearean Text)

### Choices
- A model that classifies a whole text as positive or negative; a char-RNN is trained on labelled windows, with one sentiment label per window as the target for its last time step.
- A model that predicts the next token from the tokens before it; a char-RNN is trained on windows of text whose target is the single character that follows the end of the window.
- A model that translates a sequence into another language; a char-RNN is trained on pairs of windows, with the encoder reading one and the decoder producing the other.
+ A model that predicts the next token from the tokens before it; a char-RNN is trained on windows of text whose target is the same window shifted one character ahead.

## 1. Walk through how the chapter builds its Shakespeare char-RNN, from raw text to a prediction for the next character.

1. Vocabulary. Lowercase the text and take its sorted set of characters: 39 tokens. Each character's ID is its index in that list.
2. Dataset. Encode the whole text as one long sequence of IDs, then cut it into 50-character windows; each target is the same window shifted one character ahead. About 90% of the text is used for training, and the training windows are shuffled.
3. Model. An embedding layer turns each character ID into a 10-dimensional vector. A two-layer GRU with 128 units per layer (and a little dropout) reads the sequence. A linear layer with 39 outputs produces one logit per vocabulary character at every time step.
4. Training. Cross-entropy loss between the logits and the true next character, at every position. (PyTorch's cross-entropy loss wants the class dimension second, so the logits are rearranged from [batch, time, vocabulary] to [batch, vocabulary, time].)
5. Prediction. Feed some text, take the logits at the last time step only, and pick the character with the highest logit. Given "To be or not to b", the model answers "e".

The window length caps the patterns it can learn at 50 characters.

Pages: 871-872, 876-877 (Creating the Training Dataset; Building and Training the Char-RNN Model)

### Choices
- One-hot characters go straight into a linear layer with one sigmoid output; it is trained with binary cross-entropy against the last character, and the next character is the sum of the outputs.
+ Character IDs go through an embedding layer, a two-layer GRU, then a linear layer giving one logit per vocabulary character at every step; it is trained with cross-entropy against the shifted window.
- Character IDs go through an embedding layer, a two-layer GRU, then a linear layer giving a single logit for the whole window; it is trained with cross-entropy against the first character.
- Subword tokens go through a pretrained BERT model, then a GRU and a linear layer giving one logit per review; it is trained with binary cross-entropy against the review's label.

## 2. Why feed a network embeddings rather than raw token IDs or one-hot vectors, and what does an embedding layer compute?

Raw IDs mislead the model. Most models assume that numerically close inputs mean similar things, yet tokens 12 and 13 may be unrelated while tokens 12 and 900 may be near-synonyms. One-hot vectors (all zeros except a single 1) avoid that, since they are all equally far apart, but each is as long as the vocabulary: impractical with tens of thousands of words.

An embedding is a small dense vector that represents a category: say 300 numbers instead of a 50,000-dimensional one-hot vector. Embeddings start out random and are trained by gradient descent with the rest of the model, so they become useful representations, with similar tokens ending up close together. This is called representation learning.

An embedding layer is just a lookup table: a matrix with one row per category and one column per embedding dimension. Given an ID, it returns that row. Integer IDs of shape [batch, length] become vectors of shape [batch, length, embedding size].

Figure: embedding_lookup.svg | An embedding layer looks up one row of its matrix for each token ID

Mathematically this equals one-hot encoding followed by a linear layer with no bias (multiplying a one-hot vector by a matrix selects one row), without the wasted multiplications by zero. A rule of thumb for the embedding size is about the square root of the number of categories.

Pages: 872-873, 875-876 (Creating the Training Dataset; Embeddings)

### Choices
- Raw IDs are too large to fit in memory and one-hot vectors are too small to be learned; an embedding layer multiplies each ID by a learned scalar to bring it into the 0 to 1 range.
- Raw IDs suggest a false similarity between nearby numbers and one-hot vectors are huge and sparse; an embedding layer computes a fixed vector for each ID with a hash function that is never trained.
+ Raw IDs suggest a false similarity between nearby numbers and one-hot vectors are huge and sparse; an embedding layer looks up a small trainable dense vector, one matrix row per ID.
- Raw IDs suggest a false similarity between nearby numbers and one-hot vectors are huge and sparse; an embedding layer averages the one-hot vectors of a window into one dense vector per sentence.

## 103. What structure do trained word embeddings tend to have, and what are its limits?

Word embeddings (one vector per word) trained on a very large corpus, for example by training a network to predict the words near any given word, end up organized in meaningful ways:

- Proximity. Synonyms get very close vectors, and related words such as France, Spain and Italy cluster together.
- Directions. Some differences between vectors encode a concept. The famous example: King − Man + Woman gives a vector very close to Queen, so the offset from Man to Woman behaves like a gender direction. Likewise Madrid − Spain + France lands close to Paris, a capital-city direction.

Figure: word_analogy.svg | A 2D sketch of the idea: the offset from man to woman is about the same as the offset from king to queen

Because such embeddings capture general word meaning, they can be reused across tasks: reusing pretrained word embeddings often beats training your own.

Limits:

- They are noisy and often hard to interpret; the neat examples are selected.
- They can capture biases present in the training text (the Man is to Doctor as Woman is to Nurse kind of association).
- Each word has a single vector whatever its context, so the word right is encoded identically in left and right and in right and wrong.

Pages: 874-875, 890 (Embeddings; Reusing Pretrained Embeddings and Language Models)

### Choices
- Each word gets a different vector in each sentence it appears in, computed from the surrounding words; the limit is that these vectors cannot be reused for another task.
- Words are spread out so that all vectors are equally distant from one another, as with one-hot encoding; the limit is that the vectors grow as long as the vocabulary.
- Words with similar spelling end up close together, and vector differences encode the number of letters changed; the limit is that rare words are mapped to an unknown token.
+ Similar words end up close together and some vector differences encode concepts (King − Man + Woman ≈ Queen); the limits are noise, learned biases, and one vector per word whatever the context.

## 104. In next-token prediction, what are logits, how does the softmax turn them into probabilities, and what loss trains the model?
Type: foundation

At each position, the model's last linear layer outputs one raw score per token in the vocabulary. These scores are called logits: they can be any real number, and a higher logit means a more likely token.

The softmax function turns the vector of logits z into a probability distribution, with every value between 0 and 1 and all of them summing to 1:

```math
pᵢ = exp(zᵢ) / ∑ⱼ exp(zⱼ)
```

Here zᵢ is the logit of token i, and the sum runs over the whole vocabulary. Exponentiating makes everything positive and exaggerates the gaps between logits; dividing by the total normalizes.

Predicting the next token is therefore an ordinary classification problem with one class per vocabulary token, and it is trained with the cross-entropy loss: at each position the loss is the negative log of the probability the model gave to the correct token,

```math
loss = −log( p_correct )
```

averaged over all positions and all sequences in the batch. It is 0 when the model gives the correct token probability 1, and grows without bound as that probability goes to 0. The same recipe trains the char-RNN and the translation model's decoder.

Pages: 876-877, 898-899 (Building and Training the Char-RNN Model; An Encoder-Decoder Network for Neural Machine Translation)

### Choices
+ Logits are the raw per-token scores; softmax exponentiates them and divides by the total to get probabilities summing to 1; cross-entropy penalizes a low probability for the correct token.
- Logits are probabilities between 0 and 1; softmax picks the largest and sets the others to zero; the mean squared error between that one-hot result and the target trains the model.
- Logits are the raw per-token scores; a sigmoid squashes each one independently, so the results need not sum to 1; binary cross-entropy on the top-scoring token trains the model.
- Logits are the raw per-token scores; softmax divides each by the sum of the logits to get probabilities summing to 1; cross-entropy rewards a low probability for the correct token.

## 3. How does the chapter generate text with its char-RNN, and what do temperature, top-k and top-p sampling control?

Generation is a loop: feed the text so far, get a probability for every possible next character, choose one, append it, repeat. What matters is how the next character is chosen.

- Greedy decoding always takes the most likely character. In practice it tends to repeat the same words over and over.
- Sampling draws the next character at random according to the model's probabilities: a character with probability p is picked with probability p. The text is more diverse and interesting.

Temperature controls how adventurous the sampling is. The logits zᵢ are divided by a number T before the softmax:

```math
pᵢ = exp(zᵢ / T) / ∑ⱼ exp(zⱼ / T)
```

Figure: temperature.svg | The same logits at three temperatures: a low temperature concentrates the probability on the top token, a high one flattens it toward uniform

- T close to 0 approaches greedy decoding: precise but repetitive. Good for rigid text such as equations.
- T = 1 uses the model's own probabilities.
- A high T makes all characters nearly equally likely, eventually producing gibberish. Moderately higher values suit creative text.

Two ways to cut off the unlikely tail before sampling: top-k sampling draws only among the k most likely tokens, and top-p (nucleus) sampling draws only among the smallest set of top tokens whose total probability exceeds p.

Pages: 877-878 (Generating Fake Shakespearean Text)

### Choices
- It always appends the most likely character; temperature multiplies the logits, so higher values sharpen the distribution; top-k and top-p keep the k or p least likely tokens to add variety.
- It keeps the k most probable partial texts and extends each of them; temperature sets how many are kept; top-k and top-p decide how many characters are generated per step.
+ It samples each next character from the model's distribution; dividing the logits by a temperature sharpens (low) or flattens (high) it; top-k and top-p restrict sampling to the most likely tokens.
- It samples each next character from the model's distribution; dividing the logits by a temperature sharpens (high) or flattens (low) it; top-k and top-p restrict sampling to the least likely tokens.

## 105. What is the difference between a stateless RNN and a stateful RNN?
Type: foundation

The difference is what happens to the hidden state between training batches.

- Stateless RNN (everything in the chapter's main text). For every batch, the hidden state starts at zeros, is updated at each time step of the window, and is thrown away after the last step. Every window is processed independently, so windows can be shuffled freely, but the model cannot learn any pattern longer than a window.
- Stateful RNN. The final hidden state of one batch is kept and used as the initial state for the next batch. Gradients still flow back only through the current window, but the state carries information forward from earlier text, so the model can pick up longer-term patterns while backpropagating through short sequences.

The price is the data preparation. A stateful RNN only makes sense if each sequence in a batch starts exactly where the sequence in the same position of the previous batch stopped. So the batches must be built from consecutive, non-overlapping windows and presented in order, with no shuffling. That makes consecutive batches strongly related rather than independent and identically distributed, which gradient descent handles less well. The book covers stateful RNNs only in the chapter's notebook, and notes they are more complex and not used as much.

Pages: 879, 912 (Generating Fake Shakespearean Text)

### Choices
- A stateless RNN has no hidden state at all and treats each time step independently; a stateful RNN is any recurrent layer, since it carries a hidden state from one time step to the next.
+ A stateless RNN resets its hidden state to zeros for each batch; a stateful RNN starts each batch from the previous batch's final state, which requires consecutive, unshuffled windows.
- A stateless RNN resets its hidden state to zeros for each batch; a stateful RNN keeps a separate long-term state protected by gates, which is what lets it be trained on shuffled windows.
- A stateless RNN reads each window left to right only; a stateful RNN also reads it right to left and concatenates the two states, which requires seeing the whole window first.

## 4. Why tokenize into subwords, and how does byte pair encoding (BPE) build its vocabulary?

Subword tokens let a model cope with rare or unseen words by composing familiar pieces. Even if it never saw smartest in training, knowing smart and the suffix est (meaning the most) lets it guess the meaning. Frequent words still get a token of their own.

BPE learns the vocabulary from a training corpus:

1. Start with the corpus split into individual characters; the vocabulary is the set of characters.
2. Count every pair of adjacent tokens, find the most frequent pair, and add it to the vocabulary as a new token (merging it everywhere it occurs).
3. Repeat until the vocabulary reaches the desired size.

A tiny example with the words hug, hugs and bug: the pair u + g occurs 3 times, more than any other, so ug becomes a token. Next, h + ug occurs twice, so hug becomes a token, and so on.

In practice the text is first split into words and punctuation (a pre-tokenization step), and merges happen only inside those chunks, which speeds up training and gives cleaner tokens. After training on movie reviews with a 1,000-token vocabulary, frequent words such as what and movie are single tokens, while awesome is split into aw + es + ome. Anything that cannot be built from the vocabulary, such as an emoji never seen in training, becomes a special unknown token. Another special token is reserved for padding.

Pages: 880-882 (Tokenization Using the Hugging Face Tokenizers Library)

### Choices
- It starts from a very large vocabulary of words and subwords, then repeatedly removes the tokens whose removal reduces the corpus likelihood the least, until the vocabulary is small enough.
- It starts from individual characters, then repeatedly merges the adjacent pair with the highest frequency divided by the product of its parts' frequencies, until the vocabulary is large enough.
- It starts from whole words, then repeatedly splits the least frequent word into its two most frequent halves, until every token in the vocabulary occurs often enough.
+ It starts from individual characters, then repeatedly adds the most frequent pair of adjacent tokens to the vocabulary as a new token, until the vocabulary reaches the desired size.

## 5. Compare byte-level BPE, WordPiece and Unigram LM tokenizers.

- Byte-level BPE (BBPE): BPE run over bytes (UTF-8) rather than characters. With all 256 possible bytes in the vocabulary, any text can be broken down into known tokens, so it never produces an unknown token, even for emojis. Spaces are replaced by a special character so that decoding can restore them. Fast, simple and great for multilingual text, but its splits can be awkward. Used by GPT models, Llama and RoBERTa.
- WordPiece: like BPE, but at each step it merges the pair with the highest score rather than the highest count:

```math
score(AB) = freq(AB) / ( freq(A) × freq(B) ) × len(vocab)
```

The numerator rewards pairs that are frequent; the denominator penalizes pairs whose parts are frequent on their own, which favours more meaningful tokens and often gives shorter sequences than BPE. Tokens that continue a word carry a ## prefix. Used by BERT.

- Unigram LM: works in the opposite direction. It starts with a very large vocabulary (every frequent word, subword and character) and repeatedly removes the least useful tokens. Usefulness is judged by assuming tokens are sampled independently, so the probability of a pair is the product of the two tokens' probabilities, and removing tokens that reduce the corpus's overall probability the least. It gives the most meaningful tokens and the shortest sequences, but is slower. It suits languages that do not separate words with spaces. Used by T5 and ALBERT.

Pages: 882-884 (Tokenization Using the Hugging Face Tokenizers Library)

### Choices
- BBPE prunes a large vocabulary using a likelihood criterion; WordPiece merges the most frequent pairs of bytes; Unigram LM merges pairs scored by frequency normalized by the parts' frequencies.
- BBPE merges the most frequent pairs of whole words and needs an unknown token for emojis; WordPiece and Unigram LM are two names for the same pruning algorithm used by GPT models.
+ BBPE merges the most frequent pairs over bytes and never needs an unknown token; WordPiece merges pairs scored by frequency normalized by the parts' frequencies; Unigram LM prunes a large vocabulary.
- BBPE merges the most frequent pairs over bytes and never needs an unknown token; WordPiece prunes a large vocabulary by likelihood; Unigram LM merges the pairs that have the lowest frequency.

## 106. What are padding, truncation, an attention mask and a packed sequence, and why are they needed?
Type: foundation

A batch must be one rectangular tensor, but texts have different lengths.

- Padding: the shorter sequences are extended with a special padding token until they are as long as the longest sequence in the batch.
- Truncation: sequences longer than some maximum length are cut off, since RNNs do not handle very long sequences well anyway.
- Attention mask: a tensor of the same shape as the batch, with 1 for every real token and 0 for every padding token. It tells the model which positions to ignore. Summing a row gives that sequence's true length.

Figure: padding_mask.svg | A padded batch, its attention mask, and the sequence lengths obtained by summing each mask row

Padding creates a problem for a recurrent layer: it reads left to right, so for a short text it keeps running over padding tokens after the real text has ended, and its final state may have forgotten the text. Two fixes:

- Tell the embedding layer which ID is padding, so that padding is embedded as a fixed zero vector. This reduces the damage but the layer still steps through the padding.
- Use a packed sequence: a data structure built from the padded tensor plus the true lengths, representing a batch of variable-length sequences. A recurrent layer given a packed sequence stops at the real end of each sequence, so the final state is the state after the last real token.

For losses computed at every position, the loss can instead be told to ignore positions whose target is the padding token.

Pages: 882, 887-888, 902 (Tokenization Using the Hugging Face Tokenizers Library; Building and Training a Sentiment Analysis Model; An Encoder-Decoder Network for Neural Machine Translation)

### Choices
- Padding removes tokens from long sequences; truncation adds a special token to short ones; the mask marks the unknown tokens; a packed sequence sorts the batch from the shortest text to the longest.
- Padding extends short sequences with a special token; truncation cuts long ones; the mask holds each token's weight in the weighted sum; a packed sequence stores the tokens as bytes to save memory.
- Padding extends short sequences with a special token; truncation cuts long ones; the mask marks padding with 1 and real tokens with 0; a packed sequence makes the recurrent layer read the padding first.
+ Padding extends short sequences with a special token; truncation cuts long ones; the mask marks real tokens with 1 and padding with 0; a packed sequence lets a recurrent layer stop at each real end.

## 7. Walk through the chapter's GRU sentiment classifier for movie reviews, from a batch of raw reviews to the loss.

The task is binary classification: is a review positive (1) or negative (0)?

1. Tokenize per batch. Each batch of raw reviews is tokenized with a pretrained WordPiece tokenizer (BERT's), truncated to 200 tokens and padded to the longest review in the batch. The result holds the token IDs and the attention mask.
2. Embed. An embedding layer turns each token ID into a 128-dimensional vector. The padding ID is embedded as a fixed zero vector.
3. Read. A two-layer GRU with 64 units reads the sequence. This is a sequence-to-vector model: only the top layer's final state is kept, as a summary of the whole review.
4. Classify. A linear layer with a single output turns that state into one logit per review, positive for a positive review and negative for a negative one. The loss is binary cross-entropy computed from the logit.

It reaches close to 85% validation accuracy; the best models reach about 90%, roughly human level.

One flaw: for a short review in a padded batch, the GRU keeps running through the trailing padding and may forget the review by the end. Feeding it a packed sequence (lengths taken from the attention mask) makes it stop at each review's real end.

Pages: 886-888 (Building and Training a Sentiment Analysis Model)

### Choices
- Reviews are split into characters and embedded; a GRU outputs one logit per vocabulary token at every step, and cross-entropy against the review shifted by one token is the loss.
- Reviews are tokenized, padded and embedded; a GRU reads them and the outputs of every time step are averaged into two logits, with the mean squared error against the label as the loss.
+ Reviews are tokenized, padded and embedded; a GRU reads them and its top layer's final state goes through a linear layer giving one logit per review, with binary cross-entropy as the loss.
- Reviews are tokenized, padded and embedded; an encoder GRU passes its final state to a decoder GRU, which generates the label one token at a time with teacher forcing.

## 107. For binary classification, how do a one-logit output and a two-logit output differ in activation and loss?
Type: foundation

Both are valid ways to build a binary classifier, and the chapter uses each once.

One output (the chapter's own GRU classifier):

- The model outputs a single logit z per instance: positive means the positive class, negative means the negative class.
- The sigmoid function turns it into the probability of the positive class:

```math
p = σ(z) = 1 / (1 + exp(−z))
```

- It is trained with the binary cross-entropy loss, computed directly from the logit for numerical stability.

Two outputs (the ready-made BERT sequence classification model, asked for two labels):

- The model outputs two logits, one per class, exactly as for a multiclass problem.
- The softmax function turns them into two probabilities that sum to 1.
- It is trained with the ordinary (multiclass) cross-entropy loss.

Mixing the two is a bug: applying a sigmoid to each of two logits gives two numbers that need not sum to 1, and a binary cross-entropy loss does not fit a two-logit output. The two designs are equivalent in what they can express; a library may prefer the second simply so that binary and multiclass problems are handled the same way. With a single label requested, the same ready-made class switches to the mean squared error, which is for regression.

Pages: 887, 892-893 (Building and Training a Sentiment Analysis Model; Task-Specific Classes)

### Choices
- One logit goes through a softmax and is trained with multiclass cross-entropy; two logits each go through a sigmoid and are trained with binary cross-entropy.
- One logit goes through a sigmoid and is trained with the mean squared error; two logits go through a softmax and are trained with binary cross-entropy on the larger one.
- One logit goes through a tanh, giving a score from −1 to +1, and is trained with binary cross-entropy; two logits are averaged and then treated like a single logit.
+ One logit goes through a sigmoid and is trained with binary cross-entropy; two logits go through a softmax and are trained with the ordinary multiclass cross-entropy.

## 8. What does a bidirectional recurrent layer do, when should you use one, and what changes about its outputs?

A regular recurrent layer is causal: at each time step it has only seen the past and present inputs. For many text tasks that is a handicap. To encode the word right properly you need to see what follows: the right arm, the right person, the right to speak.

A bidirectional recurrent layer runs two recurrent layers over the same inputs, one reading left to right and the other right to left, and combines their outputs at each time step, typically by concatenating them. Every position's representation then reflects both what came before and what comes after.

Figure: bidirectional.svg | Two recurrent layers read the same sequence in opposite directions, and their outputs are concatenated at each time step

When to use it:

- Good for text classification and for the encoder of a translation model, where the whole input is available.
- Not for a decoder or for forecasting: these must stay causal. A bidirectional decoder would see the full translation it is supposed to produce.

What changes:

- The output at each time step has twice the hidden size (forward and backward halves).
- There are twice as many final states: for each layer, one from the forward direction (after the last token) and one from the backward direction (after the first token). A classifier must concatenate the top layer's two final states, so the next layer's input size doubles.

In the chapter, making the sentiment model bidirectional did not help, because the model was already overfitting.

Pages: 888-890 (Bidirectional RNNs)

### Choices
+ It runs one recurrent layer left to right and another right to left and concatenates their outputs, doubling the output size; it suits classifiers and encoders, but not decoders, which must stay causal.
- It runs one recurrent layer left to right and another right to left and averages their outputs, keeping the output size; it suits decoders and forecasting, but not encoders or classifiers.
- It runs the same recurrent layer twice over the sequence, the second pass starting from the first pass's final state; it suits any model, since each output still depends only on past inputs.
- It lets the decoder look at all the encoder's outputs at each step through a weighted sum, doubling the output size; it suits translation models, but not text classifiers.

## 108. What do pretraining, self-supervised learning, fine-tuning and freezing mean?
Type: foundation

- Pretraining: training a model on a very large, general dataset before you have any particular task in mind, so that what it learns (word meanings, grammar) can be reused.
- Self-supervised learning: training in which the labels are generated automatically from the data itself. A language model is the standard example: the target is the next token of the text, so any raw text is training data and no human labelling is needed. This is what makes pretraining on huge corpora possible.
- Fine-tuning: continuing to train a pretrained model, usually briefly and on a much smaller labelled dataset, on your actual task. A pretrained language model fine-tuned on just 100 labelled examples was shown to match a model trained from scratch on 10,000.
- Freezing: making some parameters nontrainable, so that gradient descent leaves them unchanged. When new, randomly initialized layers are added on top of pretrained ones, the first gradients are large and would damage the pretrained weights. So the pretrained part is frozen at first, only the new layers are trained for a few epochs, and then the pretrained part can be unfrozen to fine-tune everything.

The idea transfers because general knowledge is shared: the word amazing means much the same in a movie review as anywhere else.

Pages: 890-891 (Reusing Pretrained Embeddings and Language Models)

### Choices
- Pretraining trains on your small labelled dataset first; fine-tuning then trains on a huge unlabelled corpus; freezing stops training early once the validation error starts to rise.
- Pretraining trains on a large general corpus, which must be labelled by hand; fine-tuning retrains from random weights on your task; freezing sets the pretrained weights to zero.
+ Pretraining trains on a large general corpus, often with labels generated from the data itself; fine-tuning continues training on your task; freezing keeps chosen weights from being updated.
- Pretraining trains on a large general corpus, often with labels generated from the data itself; fine-tuning shrinks the model for deployment; freezing turns dropout off during evaluation.

## 9. Walk through the chapter's options for reusing pretrained parts in the sentiment classifier, from word embeddings up to BERT's contextualized outputs.

Each step reuses more of a pretrained model (BERT, a large pretrained language model).

1. Pretrained tokenizer only. Use BERT's subword vocabulary; train everything else from scratch.
2. Pretrained word embeddings. Initialize the embedding layer with a copy of BERT's embedding matrix and freeze it at first, so that large early gradients do not wreck it; unfreeze later to fine-tune. The limit: these are static embeddings. Each token has one vector whatever its context, so right is encoded the same in left and right and in right and wrong.
3. Contextualized embeddings. Run the whole pretrained model and use its last layer's outputs, one vector per token, each computed from the entire sentence, so the same word gets different vectors in different contexts. Feed these to the GRU. The GRU need not be bidirectional, since these vectors already looked ahead. With BERT frozen, accuracy rises above 88%.
4. Drop the GRU. During pretraining BERT learned to summarize the text in the output for its first token, a special class token. Feed that single vector (optionally passed through BERT's small extra layer, the pooler) to a linear layer.
5. Use a ready-made classification model (BERT plus a classification head) and fine-tune it: about 90% after two epochs.

Pages: 890-894 (Reusing Pretrained Embeddings and Language Models; Task-Specific Classes; The Trainer API)

### Choices
- Reuse only BERT's output layer; then also its tokenizer; then train a new embedding matrix that gives each word a different vector in each context, which makes the GRU bidirectional.
- Reuse only BERT's static embedding matrix, which already gives each word a different vector in each context; no further step helps, since the rest of BERT is specific to its pretraining task.
- Reuse the tokenizer; then the contextualized outputs, where each token has one fixed vector; then the static embeddings, which depend on the whole sentence and are summarized in the last token.
+ Reuse the tokenizer; then the static embedding matrix, frozen at first; then the whole model's contextualized per-token outputs; then only the first (class) token's output with a linear layer on top.

## 109. How is an encoder-decoder model for translation laid out, and how does it produce a translation?
Type: foundation

The model has two recurrent networks and translates in two phases.

- Encoder. The source sentence (English) is tokenized, embedded, and read by the encoder. Its final hidden state is a fixed-size summary of the whole sentence.
- Decoder. A second recurrent network starts from that state and produces the target sentence (Spanish) one token at a time. At each step it receives the previous target token as input and outputs, through a linear layer, one logit per token of the target vocabulary. A softmax over the logits gives a probability for every possible next token.

Figure: encoder_decoder.svg | The encoder's final state initializes the decoder, which predicts each target token from the tokens before it

Two special tokens frame the target: a start-of-sequence token is the decoder's very first input, and the model is trained to output an end-of-sequence token when the translation is complete.

- Training. It is a classification problem at every decoder step, trained with cross-entropy, ignoring padded positions. The decoder's inputs are the correct target tokens shifted by one step.
- Inference. There is no target, so the decoder is fed its own previous output: start with the start token, pick the most likely next token, append it to the decoder's inputs, and repeat until it outputs the end token.

In the chapter the two networks are two-layer GRUs that share one embedding layer and one subword vocabulary for both languages.

Pages: 897-899, 901-902 (An Encoder-Decoder Network for Neural Machine Translation)

### Choices
- One recurrent network reads the source and emits one target token for each source token as it goes; it stops when the source runs out, so the two sentences always have the same length.
+ An encoder reads the source into its final state; a decoder starts from that state and predicts the target one token at a time, from a start token until it outputs an end-of-sequence token.
- An encoder reads the source into its final state; a decoder turns that state into the whole target sentence in a single step, with one output neuron for each position of the translation.
- A decoder first generates candidate translations at random; an encoder then reads each candidate together with the source and outputs the probability that the pair matches.

## 11. What is teacher forcing in an encoder-decoder model, how are the decoder's inputs and targets built, and how does inference differ?

Teacher forcing: during training, the decoder's input at each step is the token it should have output at the previous step, whatever it actually output.

Why it helps: it significantly speeds up training and improves performance. Early in training the decoder's own outputs are nonsense; if they were fed back in, every later step would be learning from a garbage context. With the correct previous tokens as input, every step gets a useful lesson, and the whole target sequence can be processed in one pass.

Building the data, for the target Me gusta el fútbol:

- Wrap it in the special tokens: start, Me, gusta, el, fútbol, end.
- Decoder inputs: drop the last token, giving start, Me, gusta, el, fútbol.
- Decoder targets: drop the first token, giving Me, gusta, el, fútbol, end.

So at every position the decoder reads the correct tokens so far and must predict the next one.

Inference is different: there is no target text, so the decoder is fed its own previous output. That creates a mismatch, since in training it never had to continue from its own mistakes. One remedy is to switch gradually, during training, from feeding the previous target token to feeding the previous output token.

Pages: 898-901 (An Encoder-Decoder Network for Neural Machine Translation)

### Choices
- During training the decoder is fed its own previous output, so it learns to recover from mistakes; its targets are the source sentence shifted by one, and at inference it is fed the target.
- During training the encoder is fed the correct translation alongside the source; the decoder's inputs and targets are identical, and at inference the translation is replaced by padding.
- During training the decoder is fed the correct previous target token; its inputs drop the start token and its targets drop the end token, and at inference it is fed the source tokens.
+ During training the decoder is fed the correct previous target token; its inputs drop the end token and its targets drop the start token, and at inference it is fed its own previous output.

## 110. What does the BLEU score measure?

BLEU (bilingual evaluation understudy) is the most common metric for machine translation. Token accuracy against a single reference is a poor measure of a translation, since many different wordings can be correct. BLEU instead compares each translation produced by the model with several good translations written by humans.

How it works, in outline:

- It looks at n-grams, meaning sequences of n consecutive words (single words, pairs, triples, and so on).
- It counts how many of the n-grams in the model's translation also appear in any of the reference translations.
- It adjusts the count for frequency: an n-gram the model produces more often than it occurs in the references is not credited every time, so repeating a correct word does not inflate the score.

A higher score means the output shares more word sequences with the human translations. It measures overlap in wording, not meaning as such, which is why several references are used.

Pages: 902 (An Encoder-Decoder Network for Neural Machine Translation)

### Choices
- The negative log of the probability the model assigns to the correct next token, averaged over all the positions of the reference translation, so that lower values are better.
- The fraction of output tokens that are exactly equal to the token at the same position in a single reference translation, with padded positions left out of the count.
+ The overlap between the n-grams of the model's translation and those of several human reference translations, adjusted for how often each n-gram occurs in the references.
- The number of candidate translations kept at each decoding step, where a larger value explores more alternatives at the cost of more computation and memory.

## 111. Besides sampled softmax, how do adaptive softmax and weight tying make a large-vocabulary model cheaper?

With a large output vocabulary (10,000 tokens or more), the output layer and its loss dominate the cost: one logit per token at every position, and a softmax over all of them.

- Adaptive softmax splits the vocabulary into clusters by frequency. Frequent tokens are handled normally, while rarer tokens are placed in progressively larger clusters that are only evaluated when needed. Because most tokens that actually occur are frequent ones, most of the work is skipped. It speeds up both training and inference. (Sampled softmax, by contrast, needs the target, so it only helps during training.)
- Weight tying uses the embedding matrix as the weights of the output layer, instead of learning a second matrix of the same shape. The embedding matrix maps a token (in effect a one-hot vector) to the embedding space; the output layer does the reverse, mapping a vector back to one score per token. If the model can find an embedding matrix whose transpose acts as its inverse (an orthogonal matrix), no separate output weights are needed. This significantly reduces the number of parameters, which speeds up training and saves memory, and it may improve accuracy, especially with little training data.

Pages: 903 (An Encoder-Decoder Network for Neural Machine Translation)

### Choices
- Adaptive softmax estimates the loss from the correct class and a random sample of the other classes; weight tying shares one set of weights between the encoder and the decoder GRUs.
+ Adaptive softmax groups rarer tokens into frequency-based clusters evaluated only when needed; weight tying reuses the embedding matrix as the output layer's weights, removing many parameters.
- Adaptive softmax lowers the temperature as training goes on to sharpen the outputs; weight tying forces every row of the embedding matrix to be identical, removing many parameters.
- Adaptive softmax groups rarer tokens into frequency-based clusters evaluated only when needed; weight tying copies the output layer's bias vector into the embedding layer after every epoch.

## 112. How does an attention mechanism compute its output, and how is it like a dictionary lookup with queries, keys and values?
Type: foundation

Problem: in a plain encoder-decoder, everything about the source sentence must pass through the encoder's final state, so information about an early word travels a long path before it is used. Attention shortens the path by letting the decoder look directly at all the encoder's outputs at every step.

At decoder step t, with decoder state h(t) and encoder outputs ŷ(i), one per source token:

```math
e(t,i) = score( h(t), ŷ(i) )              for example the dot product h(t)ᵀ ŷ(i)
α(t,i) = exp( e(t,i) ) / ∑ₖ exp( e(t,k) )
attention output at step t = ∑ᵢ α(t,i) ŷ(i)
```

- e(t,i) is a score saying how well source position i matches what the decoder needs now. A dot product is a similarity measure: large when the two vectors point the same way.
- α(t,i) are the attention weights: a softmax over the scores, so they are positive and sum to 1.
- The output is the weighted sum of the encoder outputs, dominated by the positions with large weights.

Figure: attention.svg | The decoder's state is scored against each encoder output; a softmax turns the scores into weights, and the weighted sum is what the decoder receives

Dictionary view: the decoder's state is a query, the encoder outputs act as keys (compared with the query to get the weights) and also as values (what gets averaged). An ordinary dictionary returns the one value whose key matches exactly; attention returns a blend of all the values, weighted by how similar each key is to the query. Because every step is differentiable, the lookup is learned by gradient descent. With n input tokens and about n output tokens, about n² weights are computed.

Pages: 906-909 (Attention Mechanisms)

### Choices
- It scores each encoder output against the decoder's state, keeps only the single highest-scoring output and discards the rest; the kept output is the value and its index is the key.
- It scores each encoder output against the decoder's state, turns the scores into weights with a sigmoid so that each is independent, and returns the product of the weighted outputs.
+ It scores each encoder output (key) against the decoder's state (query), turns the scores into weights with a softmax, and returns the weighted sum of the encoder outputs (values).
- It scores each decoder output (key) against the encoder's final state (query), turns the scores into weights with a softmax, and returns the weighted sum of the target tokens' embeddings.

## 13. Compare Bahdanau and Luong attention: how does each score an encoder output, and which decoder state does each use?

Both follow the same outline at each decoder step t: compute a score e(t,i) for every encoder output ŷ(i), turn the scores into weights α(t,i) with a softmax, and return the weighted sum of the encoder outputs. They differ in the scoring function and in where attention sits. The book's three scoring functions:

```math
dot:      e(t,i) = h(t)ᵀ ŷ(i)
general:  e(t,i) = h(t)ᵀ W ŷ(i)
concat:   e(t,i) = vᵀ tanh( W [h(t); ŷ(i)] )
```

Here h is the decoder's hidden state, W a learned weight matrix, v a learned vector, and [a; b] means the two vectors concatenated.

- Bahdanau attention (concatenative, or additive): concatenates the decoder's previous hidden state with each encoder output and scores the pair with a small dense layer (the concat form). The attention output is fed into the decoder's memory cell, so attention is woven into the decoder's recurrence.
- Luong attention (multiplicative): uses a dot product, which requires both vectors to have the same size, or the general variant, where the encoder outputs first go through a linear layer with no bias. It uses the decoder's current hidden state h(t). The attention output is concatenated with h(t) to predict the next token, so the encoder and decoder run independently before attention is applied, which is simpler and faster.

In Luong's experiments the dot-product variants beat concatenative attention, which is now much less used.

Pages: 907-909 (Attention Mechanisms)

### Choices
- Bahdanau attention scores with a dot product using the decoder's current state; Luong attention concatenates the decoder's previous state with each encoder output and scores the pair with a small dense layer.
- Both score with a dot product; Bahdanau attention applies a softmax to the scores while Luong attention applies a sigmoid, so only Bahdanau's weights add up to 1 at each decoder step.
- Bahdanau attention scores each encoder output on its own, ignoring the decoder's state; Luong attention adds the decoder's current state to each encoder output before a softmax.
+ Bahdanau attention concatenates the decoder's previous state with each encoder output and scores the pair with a small dense layer; Luong attention uses a dot product with the decoder's current state.

## 113. Your character-level language model generates "the state and the state and the state" over and over. A colleague raises the temperature to 100 and now gets random symbols. What is going on in each case, and what do you do?
Type: scenario

Both outputs come from the decoding strategy, not from a bad model.

Case 1, repetition. The text is being generated greedily, or with a temperature close to 0, which amounts to the same thing: dividing the logits by a tiny number makes the largest one overwhelm the rest, so the most likely character is chosen every time. After "the state and " the most likely continuation is again "the state", and nothing ever breaks the loop.

Case 2, gibberish. A very high temperature divides the logits by a large number, so they all become nearly equal and the softmax returns a nearly uniform distribution. Every character, including rare punctuation, is about equally likely, and the model's knowledge is ignored.

What to do:

1. Sample from the model's distribution with a moderate temperature. In the chapter, 0.4 gave the most convincing text, against 0.01 (repetitive) and 100 (noise).
2. Cut off the unlikely tail: sample only among the top k characters, or only among the smallest set of top characters whose total probability exceeds a threshold p (nucleus sampling). This allows variety without the occasional absurd pick.
3. If the text is still weak at sensible settings, then improve the model: more layers or units, longer training, more regularization if needed. Beam search is another option.

Pages: 877-878 (Generating Fake Shakespearean Text)

### Choices
- The repetition means the model overfit and the gibberish means it underfit; retrain with more dropout for the first case and more layers for the second, keeping the decoding unchanged.
- The repetition comes from a temperature that is too high and the gibberish from one that is too low; set the temperature to exactly 0 so that the model's own probabilities are used.
+ Near-greedy decoding always picks the top character and loops; a huge temperature flattens the distribution to near uniform; sample at a moderate temperature, with top-k or top-p.
- The window is too short in the first case and too long in the second; shorten the window to stop the repetition and lengthen it again to bring back real words.

## 114. Your GRU sentiment classifier is accurate on long reviews, but 15-token reviews are often misclassified when they are batched with 200-token reviews, yet classified correctly when sent alone. What is the cause, and what is the fix?
Type: scenario

The cause is padding. The clue is that the same review gets a different prediction depending on what it is batched with: the only thing that changes is how much padding follows it.

Step by step:

1. In a batch, every review is padded to the longest one, so a 15-token review is followed by 185 padding tokens.
2. The classifier is a sequence-to-vector model: it uses the GRU's final state, the state after the last position of the padded sequence.
3. To get there, the GRU has to step through the 185 padding positions. Even though padding is embedded as a zero vector, the state keeps being transformed at every step, and a recurrent layer gradually forgets. By the end, little of the 15 real tokens is left.
4. Sent alone, the review has no padding, so the final state is the state right after its last real token.

The fix is a packed sequence. Compute each review's true length by summing its attention mask, pack the padded embeddings together with these lengths, and pass the packed sequence to the GRU. It then stops at the real end of each sequence, and the final state returned for each review is the one after its last real token.

Secondary measures: batching reviews of similar lengths reduces the padding in the first place, and truncating long reviews limits it.

Pages: 887-888 (Building and Training a Sentiment Analysis Model)

### Choices
- The short reviews contain too few tokens for the embedding layer to be trained on them; raise the embedding size so that each of the 15 tokens carries more information.
- The padding tokens receive gradient updates and learn to look negative; set the padding ID on the embedding layer so that padding becomes a zero vector, which fully removes its effect.
- The model is causal and cannot see the end of a short review; make the GRU bidirectional so that the backward direction starts from the padding and the two final states are averaged.
+ The GRU runs through 185 padding positions after the real tokens and forgets the review; pass a packed sequence built from the true lengths so that it stops at each review's real end.

## 115. To improve your translation model, a colleague proposes making both the encoder and the decoder bidirectional. Training accuracy jumps to nearly 100%, but the translations produced at inference are useless. What happened?
Type: scenario

The bidirectional decoder cheated during training, and the cheat is not available at inference.

Reasoning:

1. With teacher forcing, the decoder is fed the correct target sentence, shifted by one, and at each position must predict the next target token.
2. A normal decoder is causal: its output at position t depends only on the target tokens up to t, so predicting token t + 1 is a real prediction.
3. A bidirectional decoder also runs a recurrent layer from right to left over the same inputs. At position t, that backward layer has already read the tokens after t, including the very token the model is asked to predict. The model only has to copy it, hence the near-perfect training accuracy.
4. At inference the future tokens do not exist yet: the decoder generates one token at a time from its own previous outputs. The backward direction has nothing to read, and a model that learned to copy has learned nothing about translating.

The right version of the idea: make only the encoder bidirectional. The whole source sentence is available before translation starts, so letting each source word's encoding reflect the words after it is legitimate and generally helps. Suspiciously high training accuracy on a sequence task is itself a warning sign of leakage from the future.

Pages: 888, 903 (Bidirectional RNNs; An Encoder-Decoder Network for Neural Machine Translation)

### Choices
- The bidirectional encoder doubled its output size, so the decoder's initial state no longer fits; the model memorized the training pairs instead, and more dropout would fix it.
+ The bidirectional decoder is no longer causal: its backward layer sees the target tokens it must predict, so it learns to copy them; only the encoder should be bidirectional.
- The model has twice as many parameters and overfit the training set; keep both parts bidirectional and add more training data until the validation accuracy catches up.
- Teacher forcing cannot be combined with any bidirectional layer; feed the decoder its own outputs during training instead, and keep both parts bidirectional.

## 116. You load a pretrained BERT sequence classification model with two labels and try it on "This was a great movie!" before any training. It says negative with 65% confidence. Is the pretrained model broken?
Type: scenario

No. Only part of the model is pretrained, and the part that makes the decision is not.

Reasoning:

1. The ready-made classification model is a pretrained BERT body plus a classification head on top. The body's weights come from pretraining on a huge text corpus; the head is new and randomly initialized, because pretraining knew nothing about your labels.
2. So the body produces a good representation of the sentence, and then a random linear layer maps it to two logits. The output is essentially arbitrary: here logits of about −0.01 and 0.63.
3. Which index means positive is also arbitrary until training attaches meaning to the two outputs.

Reading the output correctly matters too. With two labels the model outputs two logits, so they must be converted with a softmax (giving about 0.34 and 0.66), not a sigmoid, and the matching loss is the multiclass cross-entropy.

What to do: fine-tune the model on labelled data for your task. In the chapter, two epochs on the movie reviews bring it to about 90% validation accuracy. If you have no labelled data, use a model that someone has already fine-tuned for sentiment analysis; the one the chapter uses reaches 88.2% on the same validation set with no training at all.

Pages: 892-895 (Task-Specific Classes; The Trainer API; Hugging Face Pipelines)

### Choices
+ No: the BERT body is pretrained but the classification head is randomly initialized, so its two logits are arbitrary until the model is fine-tuned on labelled examples.
- Yes: a pretrained model should classify obvious sentences correctly out of the box, so the downloaded weights must be corrupted and the checkpoint should be fetched again.
- No: the model is still in training mode, so dropout randomizes its output; switching it to evaluation mode gives the correct positive prediction with no training.
- No: the two logits were passed through a softmax when a sigmoid was needed; with a sigmoid the second logit gives the correct positive prediction with no training.

## 117. Your GRU encoder-decoder translates "I like soccer." correctly, turns "I like to play soccer with my friends." into a sentence that drops soccer, and garbles a longer sentence even with beam search. What is the underlying problem, and what fixes it?
Type: scenario

The underlying problem is the limited short-term memory of recurrent networks, made worse by the architecture: the decoder's only view of the source is the encoder's final state.

Diagnosis:

1. The pattern is tied to length. Short sentences are fine, medium ones lose a word, long ones fall apart. That points to information being lost on the way, not to a vocabulary or training bug.
2. In a plain encoder-decoder, the representation of each source word must be carried through all the remaining encoder steps and then through the decoder steps before it is used. For soccer in a long sentence that path is long, and the state has been overwritten many times.

What each remedy does:

- Beam search keeps the k most probable partial translations instead of committing to one token at a time, so one early mistake no longer ruins the sentence. In the chapter, a beam width of 3 recovers soccer in the medium sentence. But it only chooses better among what the decoder proposes; it cannot restore information the decoder never received, so the longer sentence is still wrong.
- More training data, more layers and a bidirectional encoder all help somewhat.
- Attention is the real fix. At every step the decoder computes a weighted sum of all the encoder outputs, focusing on the source words relevant to the token it is about to produce. The path from soccer to fútbol becomes short whatever the sentence length. In the chapter, the attention model translates the longest sentence correctly without beam search.

Pages: 903-906, 911 (An Encoder-Decoder Network for Neural Machine Translation; Beam Search; Attention Mechanisms)

### Choices
- The decoder is trained with teacher forcing, so it never learned to end a sentence; removing the end-of-sequence token from the targets lets it produce longer translations.
- The vocabulary is too small, so long sentences contain unknown tokens; training a byte-level tokenizer removes the unknown tokens and restores the missing words.
+ All the source information must squeeze through the encoder's final state and fades over long paths; attention lets the decoder look at every encoder output directly, at each step.
- Greedy decoding commits to early mistakes, which is the only cause; widening the beam enough will fix sentences of any length without changing or retraining the model.

## 118. You train a BPE tokenizer on English movie reviews, then use it on social media posts full of emojis and words in other alphabets. Many tokens come out as the unknown token, and decoded text loses its spacing. What is happening, and what would you change?
Type: scenario

Two separate limitations of the tokenizer are showing.

Unknown tokens. Character-level BPE starts from the characters found in its training corpus and builds every token by merging them. A character that never appeared in training, such as an emoji or a letter from another alphabet, cannot be assembled from anything in the vocabulary, so it is replaced by the unknown token. The model then receives no information at all about that part of the text, and decoding cannot bring it back.

Lost spacing. If the pre-tokenization step splits the text at spaces and drops them, the tokenizer no longer knows where spaces were. Decoding just puts a space between all tokens, so a word that was split into pieces comes back with spaces inside it.

What to change:

1. Switch to byte-level BPE. It works on the bytes of the text rather than its characters. If the vocabulary contains all 256 possible byte values, any text at all can be broken down into known tokens (an emoji becomes four bytes), so the unknown token never appears. This is why it suits corpora with rare characters and multilingual text.
2. The byte-level pre-tokenizer also replaces each space with a special visible character instead of dropping it, so decoding can restore the original spacing.
3. Retrain on text that resembles what the tokenizer will see, or reuse a pretrained byte-level tokenizer.

Pages: 881-884 (Tokenization Using the Hugging Face Tokenizers Library)

### Choices
- The vocabulary of 1,000 tokens is too large, so rare tokens were never trained; shrinking the vocabulary forces emojis to be merged into the existing subword tokens.
- BPE merges the most frequent pairs, so rare characters are merged last; switching to WordPiece, which adds a ## prefix inside words, guarantees that no unknown token is produced.
- The posts are longer than the truncation length, so their endings are cut off; raising the maximum length restores the emojis and the spacing.
+ Characters never seen in training cannot be built from the vocabulary, and the dropped spaces cannot be restored; byte-level BPE covers all 256 bytes and keeps track of spaces.
