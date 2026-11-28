# Chapter 14 — Natural Language Processing with RNNs and Attention

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problems 3, 5, 7 and 8 used to be flashcards in
additional_exercises.md (cards 6, 14, 12 and 10) and were turned into tasks
here. Problems 9 and 10 are the book's two coding exercises (7 and 8); the
author's notebook has no solutions for them yet, so those solutions are ours.
Problems 1, 2, 4 and 6 are ours, covering parts of the chapter the others
don't: sampling strategies, byte pair encoding, packed sequences with a
bidirectional GRU, and beam search. All solutions are ours, not the author's.
No book coding exercise was left out.

## 1. Temperature, top-k and top-p sampling
Source: ours
Solution: ours

Write a function next_token_probas(logits, temperature=1.0, top_k=None,
top_p=None) that turns a 1D tensor of logits into the probability
distribution the next token is sampled from. It divides the logits by the
temperature before the softmax; if top_k is set, it keeps only the k most
likely tokens; if top_p is set, it keeps the smallest set of most likely
tokens whose total probability reaches p; then it renormalizes so the
result sums to 1.

Use the 8-token vocabulary and logits in the starter. Print the
distribution (3 decimals) for: the defaults, temperature 0.5, temperature
2, top_k=3, and top_p=0.8. Finally, seed PyTorch with 42 and print 20
characters sampled with torch.multinomial() at temperature 1 and at
temperature 0.2.

### Starter
```python
import torch

vocab = list("abcdefgh")
logits = torch.tensor([2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0])


def next_token_probas(logits, temperature=1.0, top_k=None, top_p=None):
    ...
```

### Hints
1. Divide the logits by the temperature and apply a softmax over the last
   dimension. A temperature below 1 sharpens the distribution, above 1
   flattens it.
2. For top-k: use torch.topk() to get the k largest probabilities; the
   smallest of them is the cutoff. Zero out every probability below it
   (torch.where() does this without modifying the tensor in place).
3. For top-p: sort the probabilities in descending order with torch.sort(),
   which also returns the original indices.
4. Take the cumulative sum of the sorted probabilities. A token is kept if
   the cumulative mass before it (cumulative sum minus its own probability)
   is still below p. That keeps the token that crosses the threshold, so
   the kept set's total reaches p.
5. Build a boolean mask over the original positions that is True at the
   kept tokens' original indices, and zero out the rest.
6. Divide by the sum so the filtered distribution sums to 1 again, and
   return it.
7. To sample, call torch.multinomial() on the distribution with
   num_samples=20 and replacement=True, then map the IDs to characters.

### Solution
Greedy decoding always takes the most likely token, which makes generated
text repeat itself, so the chapter samples from the model's distribution
instead. Temperature reshapes that distribution: near 0 it approaches
greedy decoding, 1 keeps the model's own probabilities, high values flatten
it toward uniform. Top-k and top-p (nucleus) sampling both cut off the
unlikely tail before sampling; top-k keeps a fixed number of tokens, top-p
keeps however many it takes to reach a total probability of p, so it
adapts to how confident the model is.

The only subtle line is the top-p cutoff: comparing the cumulative mass
before each token (not including it) with p keeps the token that crosses
the threshold.

```python
import torch

vocab = list("abcdefgh")
logits = torch.tensor([2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0])


def next_token_probas(logits, temperature=1.0, top_k=None, top_p=None):
    probas = torch.softmax(logits / temperature, dim=-1)
    if top_k is not None:
        cutoff = torch.topk(probas, top_k).values[-1]
        probas = torch.where(probas >= cutoff, probas, 0.0)
    if top_p is not None:
        sorted_probas, order = torch.sort(probas, descending=True)
        mass_before = sorted_probas.cumsum(dim=0) - sorted_probas
        keep = torch.zeros_like(probas, dtype=torch.bool)
        keep[order[mass_before < top_p]] = True
        probas = torch.where(keep, probas, 0.0)
    return probas / probas.sum()


def show(label, probas):
    print(f"{label:16}", " ".join(f"{p:.3f}" for p in probas.tolist()))


show("default", next_token_probas(logits))
show("temperature=0.5", next_token_probas(logits, temperature=0.5))
show("temperature=2", next_token_probas(logits, temperature=2))
show("top_k=3", next_token_probas(logits, top_k=3))
show("top_p=0.8", next_token_probas(logits, top_p=0.8))

torch.manual_seed(42)
for temperature in (1.0, 0.2):
    probas = next_token_probas(logits, temperature=temperature)
    ids = torch.multinomial(probas, num_samples=20, replacement=True)
    print(f"T={temperature}:", "".join(vocab[i] for i in ids))
```

Expected output: the default row is 0.403 0.244 0.148 0.090 0.055 0.033
0.020 0.007; temperature 0.5 sharpens it to 0.633 0.233 0.086 0.031 ...;
temperature 2 flattens it to 0.258 0.201 0.157 0.122 ...; top_k=3 leaves
0.506 0.307 0.186 and zeros; top_p=0.8 leaves 0.455 0.276 0.167 0.102 and
zeros (four tokens, because the first three only total 0.795). The samples
are aaaabbfeaaaaddabacbb at temperature 1 and aaaaaabaaaaaaaaaaaaa at
temperature 0.2.

## 2. Byte pair encoding from scratch
Source: ours
Solution: ours

Train a tiny BPE tokenizer in plain Python, without the Tokenizers library.
Use the corpus in the starter. Start with every word split into characters,
then 8 times: count every pair of adjacent tokens across the corpus
(weighted by word frequency), merge the most frequent pair into a new token
everywhere, and record the merge. If several pairs tie, take the one that
was counted first.

Print the 8 merges in order and the final vocabulary (the single
characters, sorted, followed by the merged tokens). Then write
tokenize(word), which splits a word into characters and applies the learned
merges in the order they were learned, and print the tokens for "lowest",
"newer" and "wide".

### Starter
```python
from collections import Counter

corpus = ("low low low low low lower lower newest newest newest newest "
          "newest newest widest widest widest")
word_counts = Counter(corpus.split())
```

### Hints
1. Keep a dictionary that maps each distinct word to its current list of
   tokens; initially that's the list of its characters. Splitting on
   whitespace first, so merges never cross word boundaries, is what the
   Whitespace pre-tokenizer does.
2. Write a helper that merges one pair inside one token list: walk through
   the list, and whenever the current token and the next one equal the
   pair, append their concatenation and skip two positions; otherwise
   append the current token and skip one.
3. For each of the 8 rounds, create a Counter of pairs: for every word,
   zip its token list with itself shifted by one, and add the word's
   frequency to each pair's count.
4. Pick the best pair with the Counter's most_common(1), which returns the
   first-counted pair among ties.
5. Append that pair to the list of merges, and apply the helper to every
   word's token list.
6. The vocabulary is the sorted set of characters in the corpus plus the
   concatenation of each merged pair, in merge order.
7. tokenize(word) starts from list(word) and applies every recorded merge,
   in order, with the same helper.

### Solution
Subword tokens let a model handle rare or unseen words by composing
familiar pieces. BPE starts from individual characters and repeatedly adds
the most frequent pair of adjacent tokens to the vocabulary, until the
vocabulary reaches the desired size (here we just do 8 merges). Tokenizing
new text replays the merges in the order they were learned, so "lowest",
which never appears in the corpus, comes out as low + est.

```python
from collections import Counter

corpus = ("low low low low low lower lower newest newest newest newest "
          "newest newest widest widest widest")
word_counts = Counter(corpus.split())


def merge_pair(tokens, pair):
    merged, i = [], 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            merged.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return merged


splits = {word: list(word) for word in word_counts}
merges = []
for _ in range(8):
    pair_counts = Counter()
    for word, count in word_counts.items():
        tokens = splits[word]
        for pair in zip(tokens, tokens[1:]):
            pair_counts[pair] += count
    best_pair, best_count = pair_counts.most_common(1)[0]
    merges.append(best_pair)
    splits = {word: merge_pair(tokens, best_pair)
              for word, tokens in splits.items()}
    print(f"merge {len(merges)}: {best_pair} (count {best_count})")

vocab = sorted(set("".join(word_counts))) + [a + b for a, b in merges]
print("vocabulary:", vocab)


def tokenize(word):
    tokens = list(word)
    for pair in merges:
        tokens = merge_pair(tokens, pair)
    return tokens


for word in ("lowest", "newer", "wide"):
    print(word, "->", tokenize(word))
```

Expected output: the merges are (e, s), (es, t), (l, o), (lo, w), (n, e),
(ne, w), (new, est), (w, i), with counts 9, 9, 7, 7, 6, 6, 6, 3. The
vocabulary is d e i l n o r s t w es est lo low ne new newest wi. Then
lowest -> low, est; newer -> new, e, r; wide -> wi, d, e.

## 3. Load and call a pretrained tokenizer
Source: flashcard a6
Solution: ours

Load the pretrained bert-base-uncased tokenizer from the Hugging Face hub
(a small download: only the tokenizer files) and tokenize the three reviews
in the starter as one batch of PyTorch tensors, padded to the longest
review and truncated to at most 12 tokens.

Print: the shape of the input IDs; the first review's IDs and its tokens;
the attention mask of the shortest review; the first review decoded back to
text; and the first review's IDs when you ask for no special tokens. Then
load the gpt2 tokenizer and print its padding token.

### Starter
```python
import transformers

reviews = ["This movie was great!",
           "Terrible. I want my two hours back, and so does my popcorn.",
           "Meh."]
```

### Hints
1. Load the tokenizer by checkpoint name with
   AutoTokenizer.from_pretrained().
2. Call the tokenizer like a function on the list of strings, asking for
   padding, truncation, a maximum length of 12, and PyTorch tensors as the
   return type.
3. The result is dictionary-like: the token IDs are under input_ids and the
   mask under attention_mask, both of shape [batch, longest].
4. Turn the first row of IDs back into token strings with the tokenizer's
   convert_ids_to_tokens() method. Notice the [CLS] and [SEP] tokens that
   BERT's tokenizer added.
5. The third review is the shortest; print its row of the attention mask
   (1 for real tokens, 0 for padding).
6. Decode the first row with decode(), skipping special tokens.
7. Call the tokenizer again on just the first review with
   add_special_tokens set to False and print the IDs: 101 and 102 are gone.
8. Load the gpt2 tokenizer the same way and print its pad_token attribute.

### Solution
transformers.AutoTokenizer.from_pretrained() loads a tokenizer by
checkpoint name, and you call it like a function on a list of strings. The
result is a dictionary-like BatchEncoding. padding=True pads every text to
the longest one in the batch, truncation=True with max_length cuts long
texts, and return_tensors="pt" returns PyTorch tensors instead of lists of
lists (which needs equal lengths, hence the padding). The attention mask
holds 1 for real tokens and 0 for padding.

Gotchas: BERT's tokenizer adds [CLS] (ID 101) at the start and [SEP] (ID
102) at the end unless you pass add_special_tokens=False, and GPT-2's
tokenizer has no padding token, so it can't pad until you give it one
(usually by reusing the end-of-sequence token). decode() maps IDs back to
text, and transformers.PreTrainedTokenizerFast(tokenizer_object=...) gives
a tokenizer you trained with the Tokenizers library this same API.

```python
import transformers

reviews = ["This movie was great!",
           "Terrible. I want my two hours back, and so does my popcorn.",
           "Meh."]

bert_tokenizer = transformers.AutoTokenizer.from_pretrained("bert-base-uncased")
encoding = bert_tokenizer(reviews, padding=True, truncation=True,
                          max_length=12, return_tensors="pt")
ids, mask = encoding["input_ids"], encoding["attention_mask"]
print("input_ids shape:", tuple(ids.shape))
print("first review IDs:", ids[0].tolist())
print("first review tokens:", bert_tokenizer.convert_ids_to_tokens(ids[0]))
print("shortest review mask:", mask[2].tolist())
print("decoded:", bert_tokenizer.decode(ids[0], skip_special_tokens=True))

no_special = bert_tokenizer(reviews[0], add_special_tokens=False)
print("without special tokens:", no_special["input_ids"])

gpt2_tokenizer = transformers.AutoTokenizer.from_pretrained("gpt2")
print("GPT-2 pad token:", gpt2_tokenizer.pad_token)
```

Expected output: input_ids shape (3, 12); the first review's IDs are
101, 2023, 3185, 2001, 2307, 999, 102 followed by five 0s, i.e. [CLS] this
movie was great ! [SEP] and five [PAD] tokens; the shortest review's mask
is five 1s then seven 0s; the decoded text is "this movie was great!";
without special tokens the IDs are 2023, 3185, 2001, 2307, 999; and GPT-2's
pad token is None.

## 4. Packed sequences and a bidirectional GRU classifier
Source: ours
Solution: ours

Build the forward pass of the chapter's sentiment classifier in its
bidirectional, packed-sequence form, and show why packing matters. Write a
module with an nn.Embedding (vocabulary 100, 16 dimensions, padding ID 0),
a 2-layer bidirectional nn.GRU with 32 hidden units, and a linear layer
that outputs one logit per sequence from the top layer's two final states
(forward and backward) concatenated. Its forward(token_ids, mask, pack)
packs the embeddings when pack is True, using the lengths from the
attention mask.

The starter builds the same three sequences twice: padded to length 5 and
padded to length 9. With PyTorch seeded with 42 and the model in eval mode,
print the three logits for both paddings with pack=True (they must match)
and with pack=False (they won't).

### Starter
```python
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

torch.manual_seed(42)
sequences = [torch.tensor([5, 8, 13, 21, 34]), torch.tensor([7, 7, 42]),
             torch.tensor([99, 3])]
ids_short = pad_sequence(sequences, batch_first=True)  # [3, 5], padded with 0
ids_long = torch.cat([ids_short, torch.zeros(3, 4, dtype=torch.long)], dim=1)
```

### Hints
1. In the constructor, create the embedding layer with padding_idx=0, so
   padding tokens map to a zero vector that is never updated.
2. Create the GRU with batch_first=True, num_layers=2 and
   bidirectional=True.
3. A bidirectional layer concatenates two directions, so the output layer
   takes 2 × hidden_dim inputs and produces 1 logit.
4. In forward(), embed the token IDs.
5. If packing, get each sequence's true length by summing the mask along
   the time dimension (move it to the CPU, which pack_padded_sequence()
   requires), then call pack_padded_sequence() with batch_first=True and
   enforce_sorted=False, since the batch isn't sorted by length.
6. Run the GRU and keep only its second output, the final hidden states,
   of shape [2 × num_layers, batch, hidden_dim], ordered layer 1 forward,
   layer 1 backward, layer 2 forward, layer 2 backward.
7. The top layer's two directions are the last two entries. Permute them
   to [batch, 2, hidden_dim] and reshape to [batch, 2 × hidden_dim], so
   each row is one sequence's forward and backward states concatenated.
8. Pass that through the output layer and return it.
9. Build the mask as token_ids != 0, call the model in eval mode under
   torch.no_grad() for both paddings and both values of pack, and print
   the logits.

### Solution
A bidirectional recurrent layer runs one pass left to right and one right
to left, so each position's representation reflects what comes before and
after it. In the code, the outputs' last dimension doubles, and the final
hidden states have shape [2 × num_layers, batch, hidden_size], so the top
layer's two directions are hidden_states[-2:], which must be concatenated
per sequence.

Without packing, the forward GRU keeps running through the trailing
padding (its bias terms still update the state even though the padding
embedding is zero), and the backward GRU starts on padding, so the logits
depend on how much padding the batch happens to have. A packed sequence
makes the GRU stop at each sequence's real end, so the logits are the same
whatever the padding.

```python
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

torch.manual_seed(42)
sequences = [torch.tensor([5, 8, 13, 21, 34]), torch.tensor([7, 7, 42]),
             torch.tensor([99, 3])]
ids_short = pad_sequence(sequences, batch_first=True)  # [3, 5], padded with 0
ids_long = torch.cat([ids_short, torch.zeros(3, 4, dtype=torch.long)], dim=1)


class BidirectionalClassifier(nn.Module):
    def __init__(self, vocab_size=100, embed_dim=16, hidden_dim=32, n_layers=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=n_layers,
                          batch_first=True, bidirectional=True)
        self.output = nn.Linear(2 * hidden_dim, 1)

    def forward(self, token_ids, mask, pack=True):
        embeddings = self.embed(token_ids)
        if pack:
            lengths = mask.sum(dim=1).cpu()
            embeddings = pack_padded_sequence(
                embeddings, lengths=lengths, batch_first=True,
                enforce_sorted=False)
        _, hidden_states = self.gru(embeddings)
        top_states = hidden_states[-2:].permute(1, 0, 2)  # [batch, 2, hidden]
        top_states = top_states.reshape(-1, 2 * self.hidden_dim)
        return self.output(top_states)


model = BidirectionalClassifier().eval()
with torch.no_grad():
    for pack in (True, False):
        for name, ids in (("padded to 5", ids_short), ("padded to 9", ids_long)):
            logits = model(ids, ids != 0, pack=pack).squeeze(dim=1)
            print(f"pack={pack!s:5} {name}:",
                  [round(v, 4) for v in logits.tolist()])
```

Expected output: with pack=True both paddings give the same logits,
[0.0697, 0.0582, -0.0236]. With pack=False they differ: [0.0697, -0.0183,
-0.0356] when padded to 5 and [0.06, -0.0513, -0.06] when padded to 9. Only
the first sequence padded to 5 (it has no padding at all) matches the
packed result.

## 5. Dot-product attention function
Source: flashcard a14
Solution: ours

Write the chapter's dot-product (Luong) attention as a function
attention(query, key, value) for batched 3D tensors, and use it the way the
translation model does. With PyTorch seeded with 42, create random encoder
outputs of shape [2, 5, 8] (batch 2, source length 5, hidden size 8) and
decoder outputs of shape [2, 3, 8]. The queries are the decoder outputs;
the keys and values are both the encoder outputs.

Make the function return both the attention output and the weights. Print
the shapes of both, the sums of the weights along the last dimension, and
the shape of the decoder outputs concatenated with the attention output
(what the model's output layer receives). Then check the lookup behaviour:
scale every encoder output to unit length with F.normalize(), use these
unit vectors as the keys and values and 10 × the first three of them as
the queries, and print which source position each query attends to most
(it should be 0, 1, 2 for both instances).

### Starter
```python
import torch
import torch.nn.functional as F

torch.manual_seed(42)
encoder_outputs = torch.randn(2, 5, 8)  # [B, Lk, d]
decoder_outputs = torch.randn(2, 3, 8)  # [B, Lq, d]


def attention(query, key, value):
    ...
```

### Hints
1. The score of query i against key j is their dot product. Get all of
   them at once with a batched matrix product of the queries and the keys
   with their last two dimensions swapped: [B, Lq, d] times [B, d, Lk]
   gives [B, Lq, Lk].
2. Apply a softmax over the last dimension, so each query's weights over
   the keys sum to 1.
3. The output is the batched matrix product of the weights and the values:
   [B, Lq, Lk] times [B, Lk, dv] gives [B, Lq, dv], a weighted sum of the
   values for each query.
4. Return the output and the weights.
5. Call it with the decoder outputs as the query and the encoder outputs
   as both key and value; print the shapes and the weights summed over the
   last dimension.
6. Concatenate the decoder outputs and the attention output along the last
   dimension with torch.cat(); the result has 2 × d features.
7. For the lookup check, normalize the encoder outputs along the last
   dimension with F.normalize() to get unit-length keys. The queries are
   10 × the first three keys of each instance. Print the argmax of the
   weights over the last dimension.

### Solution
Attention works like a soft dictionary lookup: compare each query with
every key, softmax the similarity scores into weights, and return the
weighted sum of the values. torch.bmm() computes the same batched matrix
products for 3D tensors, a bit faster than the @ operator.

In the translation model, the queries are the decoder's outputs (equal to
its top layer's hidden states), and the keys and values are both the
encoder's outputs. Because the encoder read a packed sequence, its outputs
are packed too, so they first go through pad_packed_sequence(). The
attention output is concatenated with the decoder outputs along the last
dimension, so the output layer's input size doubles to 2 × hidden_dim. Two
limitations: this version doesn't mask the padding tokens in the source,
and it computes Lq × Lk weights, which grows quadratically with sentence
length.

In the lookup check the keys have unit length, so a query that is a
scaled-up copy of one key has a larger dot product with that key (10) than
with any other (10 × the cosine similarity, which is below 1). Each query
therefore attends mostly to the position it was copied from. Without the
normalization this can fail: a longer key pointing in a similar direction
can score higher than the key the query was copied from.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(42)
encoder_outputs = torch.randn(2, 5, 8)  # [B, Lk, d]
decoder_outputs = torch.randn(2, 3, 8)  # [B, Lq, d]


def attention(query, key, value):  # [B, Lq, d], [B, Lk, d], [B, Lk, dv]
    scores = query @ key.transpose(1, 2)     # [B, Lq, Lk]
    weights = torch.softmax(scores, dim=-1)  # each row sums to 1
    return weights @ value, weights          # [B, Lq, dv]


attn_output, weights = attention(decoder_outputs, encoder_outputs,
                                 encoder_outputs)
print("output:", tuple(attn_output.shape), "weights:", tuple(weights.shape))
print("weight sums:", weights.sum(dim=-1))
combined = torch.cat((decoder_outputs, attn_output), dim=-1)
print("output layer input:", tuple(combined.shape))

keys = F.normalize(encoder_outputs, dim=-1)  # unit-length keys
_, lookup_weights = attention(10 * keys[:, :3], keys, keys)
print("most attended positions:", lookup_weights.argmax(dim=-1).tolist())
```

Expected output: output shape (2, 3, 8), weights shape (2, 3, 5), all
weight sums 1.0000, output layer input shape (2, 3, 16), and most attended
positions [[0, 1, 2], [0, 1, 2]].

## 6. Beam search over a toy language model
Source: ours
Solution: ours

Implement beam search and compare it with greedy decoding. The starter
defines a toy language model as a table: next_log_probas(tokens) returns
the log-probability of every possible next token given the tokens so far
(it only looks at the last one). Sequences start with <s> and are finished
once they end with </s>.

Write greedy_decode(max_length) and beam_search(beam_width, max_length).
Beam search keeps the beam_width most probable sequences; at each step it
extends every unfinished one with each of its beam_width most likely next
tokens, keeps finished ones as they are, and keeps the best beam_width
candidates by total log-probability. Print the greedy sequence and its
probability, then the best sequence and probability found with beam widths
1, 2 and 3.

### Starter
```python
import math

vocab = ["<s>", "</s>", "a", "b", "c"]
table = {  # P(next token | last token)
    "<s>": {"a": 0.5, "b": 0.4, "c": 0.1},
    "a": {"a": 0.3, "b": 0.35, "c": 0.25, "</s>": 0.1},
    "b": {"c": 0.9, "</s>": 0.1},
    "c": {"a": 0.1, "</s>": 0.9},
}


def next_log_probas(tokens):
    """Log-probability of each possible next token, as a dict."""
    return {token: math.log(p) for token, p in table[tokens[-1]].items()}
```

### Hints
1. Greedy decoding: start from the list containing only <s>, and keep a
   running log-probability of 0.
2. Loop up to max_length times: get the next-token log-probabilities, take
   the token with the highest one, append it and add its log-probability
   to the running total. Stop when the token is </s>.
3. Beam search: the beam is a list of (log-probability, tokens) pairs,
   initially just (0, [<s>]).
4. At each step, build a new list of candidates. A sequence in the beam
   that already ends with </s> goes into the candidates unchanged.
5. For any other sequence, get its next-token log-probabilities, sort them
   in descending order and keep the top beam_width. For each, add a
   candidate whose log-probability is the sequence's plus the token's, and
   whose tokens are the sequence's plus that token.
6. Sort the candidates by log-probability, highest first, and keep the
   first beam_width as the new beam.
7. Stop early when every sequence in the beam is finished; return the
   first (best) pair.
8. Convert a total log-probability back to a probability with math.exp()
   when printing.

### Solution
Greedy decoding commits to the most likely token at each step, so it can
walk into a path whose continuation is poor: here it starts with "a"
(probability 0.5), after which no continuation is likely. Beam search
keeps several partial sequences alive, so the path that starts with the
slightly less likely "b" survives and wins, since everything after it is
nearly certain. A beam width of 1 is exactly greedy decoding.

Summing log-probabilities favours short sequences, since every extra token
makes the total smaller. The chapter's beam_search() function therefore
divides each candidate's log-probability by a length penalty before
ranking; this toy version ranks by the raw sum. In practice you'd use the
Transformers library's generate() method with num_beams set to the beam
width.

```python
import math

vocab = ["<s>", "</s>", "a", "b", "c"]
table = {  # P(next token | last token)
    "<s>": {"a": 0.5, "b": 0.4, "c": 0.1},
    "a": {"a": 0.3, "b": 0.35, "c": 0.25, "</s>": 0.1},
    "b": {"c": 0.9, "</s>": 0.1},
    "c": {"a": 0.1, "</s>": 0.9},
}


def next_log_probas(tokens):
    """Log-probability of each possible next token, as a dict."""
    return {token: math.log(p) for token, p in table[tokens[-1]].items()}


def greedy_decode(max_length=10):
    tokens, total = ["<s>"], 0.0
    for _ in range(max_length):
        log_probas = next_log_probas(tokens)
        best = max(log_probas, key=log_probas.get)
        tokens, total = tokens + [best], total + log_probas[best]
        if best == "</s>":
            break
    return total, tokens


def beam_search(beam_width=3, max_length=10):
    beam = [(0.0, ["<s>"])]
    for _ in range(max_length):
        candidates = []
        for total, tokens in beam:
            if tokens[-1] == "</s>":
                candidates.append((total, tokens))
                continue  # finished: don't add tokens after </s>
            log_probas = next_log_probas(tokens)
            top = sorted(log_probas.items(), key=lambda item: item[1],
                         reverse=True)[:beam_width]
            for token, log_proba in top:
                candidates.append((total + log_proba, tokens + [token]))
        beam = sorted(candidates, key=lambda c: c[0], reverse=True)[:beam_width]
        if all(tokens[-1] == "</s>" for _, tokens in beam):
            break
    return beam[0]


total, tokens = greedy_decode()
print(f"greedy:       {' '.join(tokens)}  p={math.exp(total):.4f}")
for width in (1, 2, 3):
    total, tokens = beam_search(beam_width=width)
    print(f"beam width {width}: {' '.join(tokens)}  p={math.exp(total):.4f}")
```

Expected output: greedy decoding and beam width 1 both give <s> a b c </s>
with probability 0.1417; beam widths 2 and 3 give <s> b c </s> with
probability 0.3240.

## 7. GRU encoder-decoder with teacher forcing and greedy decoding
Source: flashcard a12
Solution: ours

Build the chapter's GRU encoder-decoder (the translation model without
attention) and train it on a toy translation task: reversing a sequence of
digits. The starter defines the token IDs (0 = padding, 1 = start of
sequence, 2 = end of sequence, 3 to 12 = the digits 0 to 9) and a
make_batch() function that returns padded source sequences of 3 to 8 digits
and their targets: SoS, the digits reversed, EoS, then padding.

Write the model: one shared nn.Embedding (32 dimensions), a 2-layer
nn.GRU encoder and a separate 2-layer nn.GRU decoder (128 hidden units),
and a linear output layer over the vocabulary. The encoder reads the source
as a packed sequence, and its final hidden states initialize the decoder.
Train it with teacher forcing for 1,500 batches of 64 (Adam, learning rate
0.003), printing the loss every 300 batches. Then write
translate(digits), which decodes greedily one token at a time, and print
the translations of [1, 2, 3], [9, 0, 2, 1, 0] and [3, 1, 4, 1, 5, 9, 2, 6],
followed by the exact-match accuracy on a fresh batch of 500 sequences.

### Starter
```python
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
PAD, SOS, EOS, VOCAB_SIZE = 0, 1, 2, 13  # digit d has token ID d + 3


def make_batch(batch_size=64, min_len=3, max_len=8):
    src = torch.zeros(batch_size, max_len, dtype=torch.long)
    tgt = torch.zeros(batch_size, max_len + 2, dtype=torch.long)
    for i in range(batch_size):
        n = torch.randint(min_len, max_len + 1, ()).item()
        digits = torch.randint(3, VOCAB_SIZE, (n,))
        src[i, :n] = digits
        tgt[i, 0], tgt[i, 1:n + 1], tgt[i, n + 1] = SOS, digits.flip(0), EOS
    return src.to(device), tgt.to(device)
```

### Hints
1. In the constructor, create one nn.Embedding shared by the source and the
   target (with padding_idx set to the padding ID), two separate nn.GRU
   modules with batch_first=True and 2 layers each, and an nn.Linear from
   the hidden size to the vocabulary size.
2. forward(src, tgt_in) embeds both the source IDs and the decoder input
   IDs with the shared embedding.
3. Compute each source's true length by counting its non-padding tokens,
   and pack the source embeddings with pack_padded_sequence()
   (batch_first=True, enforce_sorted=False, lengths on the CPU).
4. Run the encoder on the packed sequence and keep only the final hidden
   states (one per layer). They are the decoder's only information about
   the source.
5. Run the decoder on the target embeddings, passing the encoder's hidden
   states as its initial state. The decoder inputs aren't packed.
6. Apply the output layer to the decoder's outputs and permute the result
   from [batch, time, vocab] to [batch, vocab, time], because
   nn.CrossEntropyLoss expects the class dimension second.
7. Teacher forcing: the decoder's input is the target without its last
   position, and the labels are the target without its first position (the
   SoS token). So at each step the decoder sees the correct previous token
   and must predict the next one.
8. Create the loss with ignore_index set to the padding ID so padded
   target positions don't count, then write the usual loop: make a batch,
   compute the logits and loss, zero the gradients, backpropagate, step.
9. translate(): build the source tensor (digits + 3) with a batch
   dimension, and start the decoder input as a tensor holding just SoS.
10. Loop up to a maximum length: run the model without gradients, take the
    argmax of the logits at the last time step, and stop if it is EoS;
    otherwise append it to the decoder input and continue. Return the
    generated IDs minus 3.
11. For the accuracy, translate each source of a fresh batch of 500 and
    compare with its digits reversed.

### Solution
The encoder and decoder are separate GRUs, but they share one embedding
layer (in the chapter, English and Spanish share one BPE tokenizer and one
nn.Embedding, since the languages share many words and subwords). The
encoder's final hidden states initialize the decoder, and they're its only
information about the source sentence. The decoder inputs aren't packed;
instead, nn.CrossEntropyLoss(ignore_index=0) ignores the positions whose
target is padding.

During training, teacher forcing feeds the decoder the correct previous
token at each step, so the whole target is processed in one call. To
translate, decode greedily: feed the source plus just the SoS token,
append the most likely next token to the decoder input, and repeat until
the model outputs EoS or a maximum length is reached. This simple loop
reruns the whole model at each step, as the chapter's translate() function
does.

```python
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
PAD, SOS, EOS, VOCAB_SIZE = 0, 1, 2, 13  # digit d has token ID d + 3


def make_batch(batch_size=64, min_len=3, max_len=8):
    src = torch.zeros(batch_size, max_len, dtype=torch.long)
    tgt = torch.zeros(batch_size, max_len + 2, dtype=torch.long)
    for i in range(batch_size):
        n = torch.randint(min_len, max_len + 1, ()).item()
        digits = torch.randint(3, VOCAB_SIZE, (n,))
        src[i, :n] = digits
        tgt[i, 0], tgt[i, 1:n + 1], tgt[i, n + 1] = SOS, digits.flip(0), EOS
    return src.to(device), tgt.to(device)


class EncoderDecoder(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=32, hidden_dim=128,
                 n_layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.encoder = nn.GRU(embed_dim, hidden_dim, num_layers=n_layers,
                              batch_first=True)
        self.decoder = nn.GRU(embed_dim, hidden_dim, num_layers=n_layers,
                              batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, src, tgt_in):
        src_emb = self.embed(src)
        tgt_emb = self.embed(tgt_in)
        lengths = (src != PAD).sum(dim=1).cpu()
        src_packed = pack_padded_sequence(src_emb, lengths=lengths,
                                          batch_first=True, enforce_sorted=False)
        _, hidden_states = self.encoder(src_packed)  # final state of each layer
        outputs, _ = self.decoder(tgt_emb, hidden_states)  # used as initial state
        return self.output(outputs).permute(0, 2, 1)  # [batch, vocab, time]


model = EncoderDecoder().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
for step in range(1, 1501):
    src, tgt = make_batch()
    logits = model(src, tgt[:, :-1])  # decoder input: drop the last position
    loss = loss_fn(logits, tgt[:, 1:])  # labels: drop the SoS token
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 300 == 0:
        print(f"step {step}: loss {loss.item():.4f}")


def translate(digits, max_length=12):
    model.eval()
    src = (torch.tensor(digits, device=device) + 3).unsqueeze(0)
    tgt_in = torch.tensor([[SOS]], device=device)
    for _ in range(max_length):
        with torch.no_grad():
            logits = model(src, tgt_in)
        next_id = logits[0, :, -1].argmax().item()
        if next_id == EOS:
            break
        tgt_in = torch.cat((tgt_in, torch.tensor([[next_id]], device=device)),
                           dim=1)
    return [token_id - 3 for token_id in tgt_in[0, 1:].tolist()]


for digits in ([1, 2, 3], [9, 0, 2, 1, 0], [3, 1, 4, 1, 5, 9, 2, 6]):
    print(digits, "->", translate(digits))

src, _ = make_batch(batch_size=500)
n_correct = 0
for row in src.cpu():
    digits = (row[row != PAD] - 3).tolist()
    n_correct += translate(digits) == digits[::-1]
print(f"exact-match accuracy: {n_correct / 500:.3f}")
```

Expected output: the loss drops to roughly 0.03 by the end, the three
examples come out reversed ([3, 2, 1], [0, 1, 2, 0, 9] and [6, 2, 9, 5, 1,
4, 1, 3]), and the exact-match accuracy is roughly 0.92 to 0.97 (0.942 on
GPU and 0.966 on CPU in our runs; the remaining mistakes are mostly in the
longest sequences).

## 8. Fine-tune BERT for sentiment analysis with the Trainer API
Source: flashcard a10
Solution: ours

Fine-tune bert-base-uncased on IMDb with BertForSequenceClassification and
the Hugging Face Trainer. Scaled down to finish in a few minutes on one
GPU: train on 2,000 random training reviews for 1 epoch, evaluate on 500
random test reviews, and truncate reviews to 256 tokens. Print the
evaluation accuracy; the target is about 85-90%.

Needs: pip install datasets accelerate (the Trainer requires accelerate,
and load_dataset() comes from datasets). The first run downloads IMDb
(about 80 MB) and BERT (about 440 MB).

### Starter
```python
import tempfile

from datasets import load_dataset
from transformers import (AutoTokenizer, BertForSequenceClassification,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

imdb = load_dataset("imdb")
train_set = imdb["train"].shuffle(seed=42).select(range(2000))
valid_set = imdb["test"].shuffle(seed=42).select(range(500))
```

### Hints
1. Load the bert-base-uncased tokenizer with AutoTokenizer.
2. Write tokenize_batch(batch): it receives a dictionary of lists and
   returns the tokenizer applied to the list under the text key, with
   truncation and a maximum length of 256. Don't pad here.
3. Apply it to both datasets with their map() method and batched=True.
   This adds the input_ids and attention_mask fields to every example.
4. Load BertForSequenceClassification from the same checkpoint with
   num_labels=2. It is BERT plus a new, untrained classification head (a
   warning about newly initialized weights is expected).
5. Write compute_accuracy(pred): pred.predictions holds the logits of
   shape [n, 2] and pred.label_ids the labels; take the argmax over the
   last axis, compare with the labels, and return a dictionary with the
   mean under the key accuracy.
6. Create TrainingArguments: an output directory (a temporary one keeps
   checkpoints out of the chapter folder), 1 epoch, batch sizes,
   eval_strategy and save_strategy both set to epoch,
   load_best_model_at_end=True, metric_for_best_model set to accuracy, and
   report_to set to none.
7. Create the Trainer with the model, the arguments, the two tokenized
   datasets, compute_metrics, and a DataCollatorWithPadding built from the
   tokenizer, which pads each batch to its longest review.
8. Call train(), then evaluate(), and print the eval_accuracy entry of the
   metrics it returns.

### Solution
BertForSequenceClassification.from_pretrained("bert-base-uncased",
num_labels=2) is BERT plus a new, untrained classification head. Hugging
Face treats binary classification as 2-class classification: the model
outputs two logits, so use cross-entropy and torch.softmax(), not BCE and
sigmoid. If you also pass integer class labels, the output includes the
loss: cross-entropy here (with num_labels=1 it would be MSE, for
regression). The Trainer takes tokenized datasets, not data loaders.

map() runs the tokenizer (inside tokenize_batch) over batches of examples
and adds fields such as input_ids and attention_mask;
DataCollatorWithPadding pads each batch; compute_metrics receives an object
with predictions and label_ids. The Trainer handles batching, shuffling,
evaluation, checkpoints, logging and multi-GPU training. It drops the
dataset columns that the model's forward() method doesn't accept (here the
raw text) and renames label to labels.

```python
import tempfile

from datasets import load_dataset
from transformers import (AutoTokenizer, BertForSequenceClassification,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

imdb = load_dataset("imdb")
train_set = imdb["train"].shuffle(seed=42).select(range(2000))
valid_set = imdb["test"].shuffle(seed=42).select(range(500))

bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")


def tokenize_batch(batch):
    return bert_tokenizer(batch["text"], truncation=True, max_length=256)


tok_train = train_set.map(tokenize_batch, batched=True)
tok_valid = valid_set.map(tokenize_batch, batched=True)

model = BertForSequenceClassification.from_pretrained("bert-base-uncased",
                                                      num_labels=2)


def compute_accuracy(pred):
    return {"accuracy": (pred.predictions.argmax(-1) == pred.label_ids).mean()}


with tempfile.TemporaryDirectory() as output_dir:
    args = TrainingArguments(output_dir=output_dir, num_train_epochs=1,
                             per_device_train_batch_size=16,
                             per_device_eval_batch_size=64,
                             eval_strategy="epoch", save_strategy="epoch",
                             load_best_model_at_end=True,
                             metric_for_best_model="accuracy",
                             report_to="none", seed=42)
    trainer = Trainer(model, args, train_dataset=tok_train,
                      eval_dataset=tok_valid,
                      compute_metrics=compute_accuracy,
                      data_collator=DataCollatorWithPadding(bert_tokenizer))
    trainer.train()
    metrics = trainer.evaluate()

print(f"validation accuracy: {metrics['eval_accuracy']:.3f}")
```

Expected output: a validation accuracy of roughly 0.85 to 0.90 (it varies
with the GPU and library versions).

## 9. Embedded Reber grammar classifier
Source: book exercise 7
Solution: ours

Train an RNN to tell whether a string respects the embedded Reber grammar.
The starter gives the grammar as transition tables: each state lists its
possible (symbol, next state) moves, picked uniformly at random, and in the
embedded grammar two of the "symbols" are the whole inner Reber grammar.

Write a function that generates a valid string, and one that generates an
invalid string by taking a valid one and replacing one randomly chosen
character with a different symbol. Build a dataset that is 50% valid, 50%
invalid: 10,000 strings for training, 2,000 for validation (seed Python's
random module and PyTorch with 42). Train a GRU classifier for 10 epochs and
print the validation accuracy after each. Finally print the model's
probability for the string BPBTSSSSSSSXXTTVPXVPXTTTTTVVETE and for
the same string with its second-to-last character changed from T to P (only the second one is valid: the
string starts with BP, so it must end with PE). The target is 98%
validation accuracy or more.

### Starter
```python
import random

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

random.seed(42)
torch.manual_seed(42)

reber_grammar = [
    [("B", 1)],            # state 0 =B=> state 1
    [("T", 2), ("P", 3)],  # state 1 =T=> state 2, or =P=> state 3
    [("S", 2), ("X", 4)],
    [("T", 3), ("V", 5)],
    [("X", 3), ("S", 6)],
    [("P", 4), ("V", 6)],
    [("E", None)]]         # state 6 =E=> terminal state
embedded_reber_grammar = [
    [("B", 1)],
    [("T", 2), ("P", 3)],
    [(reber_grammar, 4)],  # a whole Reber string, then state 4
    [(reber_grammar, 5)],
    [("T", 6)],
    [("P", 6)],
    [("E", None)]]
SYMBOLS = "BEPSTVX"
```

### Hints
1. generate_string(grammar): start in state 0 with an empty string. While
   the state is not None, pick one of the state's (production, next state)
   pairs at random. If the production is itself a grammar (a list), replace
   it with a string generated recursively from it. Append the production to
   the output and move to the next state.
2. generate_corrupted_string(grammar): generate a valid string, pick a
   random index, and replace that character with a random choice among the
   symbols other than the one already there.
3. Encode a string as a tensor of IDs: each symbol's index in the symbol
   list plus 1, so that 0 stays free for padding.
4. make_dataset(n): generate n // 2 valid strings (label 1) and n // 2
   corrupted ones (label 0). Return the encoded strings padded into one
   tensor with pad_sequence(), their lengths, and the labels as floats.
5. The model: an embedding layer (8 IDs, 5 dimensions, padding ID 0), a
   GRU with 30 hidden units and batch_first=True, and a linear layer giving
   one logit.
6. In forward(), embed the IDs, pack them with the true lengths
   (enforce_sorted=False) so the GRU stops at each string's last character,
   run the GRU, and apply the linear layer to the final hidden state. The
   strings must be read to the end: the last symbols have to match the
   second one.
7. Train with nn.BCEWithLogitsLoss and Adam (learning rate 0.01): each
   epoch, shuffle the indices with torch.randperm() and loop over
   mini-batches of 32.
8. After each epoch, compute the validation accuracy without gradients: a
   positive logit means the model predicts valid.
9. For the two test strings, encode them, run the model, and apply a
   sigmoid to get probabilities.

### Solution
A Reber grammar is a small state machine; the embedded version wraps a
whole Reber string between a matching pair of symbols (T...T or P...P),
which forces the network to remember the second symbol across the whole
inner string. That long-range dependency is why Hochreiter and Schmidhuber
used it to test LSTMs. Corrupting one character of a valid string gives
hard negative examples (very rarely the corrupted string happens to be
valid too, which puts a small cap on the achievable accuracy).

The strings have different lengths, so they are padded and then packed,
and the classifier reads the GRU's final hidden state. The two test strings
differ only in the second-to-last symbol, which must match the second
character (P here), so telling them apart shows the network learned the
long-range rule.

```python
import random

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

random.seed(42)
torch.manual_seed(42)

reber_grammar = [
    [("B", 1)],            # state 0 =B=> state 1
    [("T", 2), ("P", 3)],  # state 1 =T=> state 2, or =P=> state 3
    [("S", 2), ("X", 4)],
    [("T", 3), ("V", 5)],
    [("X", 3), ("S", 6)],
    [("P", 4), ("V", 6)],
    [("E", None)]]         # state 6 =E=> terminal state
embedded_reber_grammar = [
    [("B", 1)],
    [("T", 2), ("P", 3)],
    [(reber_grammar, 4)],  # a whole Reber string, then state 4
    [(reber_grammar, 5)],
    [("T", 6)],
    [("P", 6)],
    [("E", None)]]
SYMBOLS = "BEPSTVX"


def generate_string(grammar):
    state, output = 0, []
    while state is not None:
        production, state = random.choice(grammar[state])
        if isinstance(production, list):
            production = generate_string(production)
        output.append(production)
    return "".join(output)


def generate_corrupted_string(grammar):
    good = generate_string(grammar)
    index = random.randrange(len(good))
    bad_char = random.choice(sorted(set(SYMBOLS) - set(good[index])))
    return good[:index] + bad_char + good[index + 1:]


def encode(string):
    return torch.tensor([SYMBOLS.index(char) + 1 for char in string])


def make_dataset(n):
    good = [generate_string(embedded_reber_grammar) for _ in range(n // 2)]
    bad = [generate_corrupted_string(embedded_reber_grammar)
           for _ in range(n // 2)]
    X = pad_sequence([encode(s) for s in good + bad], batch_first=True)
    lengths = torch.tensor([len(s) for s in good + bad])
    y = torch.cat((torch.ones(len(good)), torch.zeros(len(bad))))
    return X, lengths, y


class ReberClassifier(nn.Module):
    def __init__(self, embed_dim=5, hidden_dim=30):
        super().__init__()
        self.embed = nn.Embedding(len(SYMBOLS) + 1, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, X, lengths):
        packed = pack_padded_sequence(self.embed(X), lengths, batch_first=True,
                                      enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.output(hidden[-1]).squeeze(dim=1)


X_train, len_train, y_train = make_dataset(10_000)
X_valid, len_valid, y_valid = make_dataset(2_000)
model = ReberClassifier()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.BCEWithLogitsLoss()
for epoch in range(10):
    for batch in torch.randperm(len(X_train)).split(32):
        loss = loss_fn(model(X_train[batch], len_train[batch]), y_train[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        predictions = model(X_valid, len_valid) > 0
        accuracy = (predictions == y_valid.bool()).float().mean().item()
    print(f"epoch {epoch + 1}: validation accuracy {accuracy:.4f}")

tests = ["BPBTSSSSSSSXXTTVPXVPXTTTTTVVETE", "BPBTSSSSSSSXXTTVPXVPXTTTTTVVEPE"]
with torch.no_grad():
    X_test = pad_sequence([encode(s) for s in tests], batch_first=True)
    probas = torch.sigmoid(model(X_test, torch.tensor([len(s) for s in tests])))
for string, proba in zip(tests, probas):
    print(f"{string}: {proba.item():.2%} valid")
```

Expected output: the validation accuracy starts around 0.97 after the
first epoch and reaches 0.99 to 1.00 by the last (1.0000 in our run, with
some wobble along the way). The string ending in ETE gets a probability
near 0% (0.06% in our run) and the one ending in EPE near 100% (99.98%).

## 10. Date format conversion with an encoder-decoder
Source: book exercise 8
Solution: ours

Train an encoder-decoder model that converts a date string from one format
to another, for example from "April 22, 2019" to "2019-04-22". Work at the
character level. The starter generates random dates between the years 1000
and 9999 in both formats.

Use 10,000 date pairs for training and 1,000 fresh ones for testing (NumPy
seed 42, PyTorch seed 42). The encoder is an embedding plus a GRU that reads
the input string (packed, since month names have different lengths); the
decoder is another embedding plus a GRU, initialized with the encoder's
final state and trained with teacher forcing, followed by a linear layer
over the output characters. The output is always 10 characters, so no
end-of-sequence token is needed. Train for 15 epochs, printing the loss
after each, then decode the test set greedily (feeding the decoder its own
predictions) and print the exact-match accuracy and the conversions of
"April 22, 2019" and "December 5, 1789". The target is at least 99% of
test dates converted exactly.

### Starter
```python
from datetime import date

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

torch.manual_seed(42)
rng = np.random.default_rng(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def random_dates(n):
    low, high = date(1000, 1, 1).toordinal(), date(9999, 12, 31).toordinal()
    dates = [date.fromordinal(int(o)) for o in rng.integers(low, high + 1, n)]
    inputs = [f"{MONTHS[d.month - 1]} {d.day}, {d.year}" for d in dates]
    return inputs, [d.isoformat() for d in dates]
```

### Hints
1. Build the input vocabulary: the sorted set of every character in the
   month names, plus the digits, the space and the comma. Map each
   character to its index plus 1, keeping 0 for padding.
2. Build the output vocabulary: the ten digits and the dash, mapped to
   indices starting at 1. Keep 0 as the start-of-sequence ID for the
   decoder.
3. Write a function that encodes a list of input strings as a padded
   tensor (pad_sequence() with batch_first=True) plus a tensor of their
   lengths, and one that encodes the output strings as a [n, 10] tensor.
4. The model has an input embedding and an encoder GRU, an output
   embedding and a decoder GRU (all batch_first), and a linear layer from
   the hidden size to the output vocabulary size.
5. Give the model an encode(X, lengths) method: embed, pack with the true
   lengths (enforce_sorted=False), run the encoder GRU, return its final
   hidden state.
6. forward(X, lengths, decoder_inputs): embed the decoder inputs, run the
   decoder GRU starting from the encoder's final state, and apply the
   linear layer; return logits of shape [batch, 10, vocab].
7. Teacher forcing: the decoder inputs are the targets shifted right by
   one, with a column of start-of-sequence IDs in front and the last
   target character dropped.
8. Train with cross-entropy (flatten the logits to [batch × 10, vocab] and
   the targets to [batch × 10], or permute the class dimension to second)
   and Adam; each epoch, shuffle with torch.randperm() and use
   mini-batches of 64.
9. Greedy decoding: encode the inputs once to get the hidden state, and
   start with a [batch, 1] tensor of start-of-sequence IDs. Ten times: run
   the decoder GRU for one step from the current hidden state, take the
   argmax of the logits, store it, and use it as the next decoder input,
   carrying the updated hidden state forward.
10. Convert the predicted IDs back to strings and compare each with its
    target to get the exact-match accuracy.

### Solution
The encoder reads the whole input date and compresses it into its final
hidden state; the decoder starts from that state and writes the output one
character at a time. During training, teacher forcing feeds the decoder
the correct previous character whatever it predicted, so all 10 output
steps are computed in one call. At inference there are no targets, so the
decoder is fed its own previous prediction, one step at a time, carrying
its hidden state along (unlike problem 7's loop, this doesn't rerun the
whole model at each step).

The input and output use different alphabets, so they get separate
vocabularies and embedding layers. The inputs are packed so the encoder's
final state is the state after the last real character, not after
padding. The task is easy to learn almost perfectly: the year and day are
copied digit by digit and the model only has to memorize 12 month names.

```python
from datetime import date

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

torch.manual_seed(42)
rng = np.random.default_rng(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def random_dates(n):
    low, high = date(1000, 1, 1).toordinal(), date(9999, 12, 31).toordinal()
    dates = [date.fromordinal(int(o)) for o in rng.integers(low, high + 1, n)]
    inputs = [f"{MONTHS[d.month - 1]} {d.day}, {d.year}" for d in dates]
    return inputs, [d.isoformat() for d in dates]


INPUT_CHARS = sorted(set("".join(MONTHS) + "0123456789, "))
OUTPUT_CHARS = "0123456789-"
in_ids = {char: i + 1 for i, char in enumerate(INPUT_CHARS)}  # 0 = padding
out_ids = {char: i + 1 for i, char in enumerate(OUTPUT_CHARS)}  # 0 = SoS
SOS = 0


def encode_inputs(strings):
    seqs = [torch.tensor([in_ids[c] for c in s]) for s in strings]
    return (pad_sequence(seqs, batch_first=True).to(device),
            torch.tensor([len(s) for s in strings]))


def encode_outputs(strings):
    return torch.tensor([[out_ids[c] for c in s] for s in strings],
                        device=device)


class DateConverter(nn.Module):
    def __init__(self, embed_dim=32, hidden_dim=128):
        super().__init__()
        self.in_embed = nn.Embedding(len(INPUT_CHARS) + 1, embed_dim,
                                     padding_idx=0)
        self.out_embed = nn.Embedding(len(OUTPUT_CHARS) + 1, embed_dim)
        self.encoder = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.decoder = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, len(OUTPUT_CHARS) + 1)

    def encode(self, X, lengths):
        packed = pack_padded_sequence(self.in_embed(X), lengths,
                                      batch_first=True, enforce_sorted=False)
        _, hidden = self.encoder(packed)
        return hidden

    def forward(self, X, lengths, decoder_inputs):
        hidden = self.encode(X, lengths)
        outputs, _ = self.decoder(self.out_embed(decoder_inputs), hidden)
        return self.output(outputs)  # [batch, 10, vocab]

    @torch.no_grad()
    def convert(self, strings):
        X, lengths = encode_inputs(strings)
        hidden = self.encode(X, lengths)
        token = torch.full((len(strings), 1), SOS, device=device)
        predicted = []
        for _ in range(10):
            outputs, hidden = self.decoder(self.out_embed(token), hidden)
            token = self.output(outputs).argmax(dim=-1)  # [batch, 1]
            predicted.append(token)
        ids = torch.cat(predicted, dim=1).tolist()
        return ["".join(OUTPUT_CHARS[i - 1] if i > 0 else "?" for i in row)
                for row in ids]


train_in, train_out = random_dates(10_000)
test_in, test_out = random_dates(1_000)
X_train, len_train = encode_inputs(train_in)
Y_train = encode_outputs(train_out)
sos_column = torch.full((len(Y_train), 1), SOS, device=device)
decoder_in_train = torch.cat((sos_column, Y_train[:, :-1]), dim=1)

model = DateConverter().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(15):
    total = 0.0
    for batch in torch.randperm(len(X_train)).split(64):
        logits = model(X_train[batch], len_train[batch], decoder_in_train[batch])
        loss = loss_fn(logits.flatten(0, 1), Y_train[batch].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(batch)
    print(f"epoch {epoch + 1}: loss {total / len(X_train):.4f}")

model.eval()
predictions = model.convert(test_in)
accuracy = np.mean([p == t for p, t in zip(predictions, test_out)])
print(f"test exact-match accuracy: {accuracy:.3f}")
for text in ("April 22, 2019", "December 5, 1789"):
    print(text, "->", model.convert([text])[0])
```

Expected output: the loss falls from about 1.1 to about 0.001, the test
exact-match accuracy is 0.99 or better (0.999 on GPU and 1.000 on CPU in
our runs), and the two examples come out as 2019-04-22 and 1789-12-05.
Exact numbers vary a little between machines.
