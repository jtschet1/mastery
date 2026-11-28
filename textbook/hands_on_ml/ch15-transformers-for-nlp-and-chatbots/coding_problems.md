# Chapter 15 — Transformers for Natural Language Processing and Chatbots

Coding problems for *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (Aurélien Géron). Problems 4 and 5 used to be flashcards in
additional_exercises.md (cards 5 and 7) and were turned into tasks here.
Problems 7 to 10 are the book's four coding exercises (12 to 15), scaled
down to run in a few minutes on one 12 GB GPU; the author hasn't published
solutions for this chapter, so those solutions are ours. Problems 1, 2, 3
and 6 are ours, implementing the chapter's building blocks from scratch:
sinusoidal positional encodings, multi-head attention, BERT's masking
procedure and the DPO loss. All solutions are ours, not the author's. No
book coding exercise was left out.

## 1. Sinusoidal positional encodings
Source: ours
Solution: ours

Write sinusoidal_encodings(max_length, embed_dim), which returns a
[max_length, embed_dim] tensor holding the original Transformer's fixed
positional encodings: for position p and each even dimension index i, the
value at dimension i is sin(p / 10000^(i / embed_dim)) and the value at
dimension i + 1 is the cosine of the same angle.

Compute the encodings for 50 positions and 8 dimensions. Print the shape,
then rows 0 and 1 rounded to 4 decimals. Then print the dot product of
rows 3 and 7 and the dot product of rows 20 and 24 (they should be equal:
it depends only on the offset between the positions). Finally, add the
encodings to a batch of embeddings of shape [2, 10, 8] and print the
resulting shape.

### Hints
1. Create the positions 0 to max_length − 1 with torch.arange() and add a
   trailing dimension, so the shape is [max_length, 1].
2. Create the even dimension indices 0, 2, 4, ... with torch.arange() and a
   step of 2; shape [embed_dim / 2].
3. Compute the angles by dividing the positions by 10,000 raised to the
   power (i / embed_dim). Broadcasting gives a [max_length, embed_dim / 2]
   tensor: each pair of dimensions gets its own wavelength.
4. Create an empty [max_length, embed_dim] tensor. Fill its even columns
   with the sines of the angles and its odd columns with the cosines,
   using slices with a step of 2.
5. Return it, then print what the statement asks. A dot product between
   two rows is the @ operator on two 1D tensors.
6. To add the encodings to a [batch, length, embed_dim] tensor, slice the
   first length rows; broadcasting takes care of the batch dimension.

### Solution
Attention and dense layers treat all positions the same way, so the model
needs positional information added to the token embeddings. The original
Transformer used these fixed sinusoids: each pair of dimensions is a sine
and a cosine at one wavelength, with wavelengths growing geometrically from
2π to 10000 × 2π. Because sin(a)sin(b) + cos(a)cos(b) = cos(a − b), the dot
product of two positions' encodings depends only on their offset, which
makes it easy for the model to attend by relative position. Row 0 is all
zeros in the sine columns and ones in the cosine columns.

In a module, you would store the tensor with register_buffer() (it isn't a
trainable parameter, but it should move with the model across devices),
and forward() would return X plus the first X.size(1) rows, usually
followed by dropout. Most modern models use trainable positional
embeddings (an nn.Parameter of the same shape) or relative schemes
instead.

```python
import torch


def sinusoidal_encodings(max_length, embed_dim):
    p = torch.arange(max_length).unsqueeze(1)  # [max_length, 1]
    i = torch.arange(0, embed_dim, 2)  # [embed_dim // 2]
    angle = p / 10_000 ** (i / embed_dim)  # [max_length, embed_dim // 2]
    encodings = torch.empty(max_length, embed_dim)
    encodings[:, ::2] = angle.sin()
    encodings[:, 1::2] = angle.cos()
    return encodings


pe = sinusoidal_encodings(50, 8)
print("shape:", tuple(pe.shape))
print("row 0:", [round(v, 4) for v in pe[0].tolist()])
print("row 1:", [round(v, 4) for v in pe[1].tolist()])
print(f"rows 3·7: {(pe[3] @ pe[7]).item():.4f}  "
      f"rows 20·24: {(pe[20] @ pe[24]).item():.4f}")

X = torch.zeros(2, 10, 8)  # [batch, length, embed_dim] token embeddings
print("embeddings + encodings:", tuple((X + pe[:X.size(1)]).shape))
```

Expected output: shape (50, 8); row 0 is [0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
0.0, 1.0]; row 1 is [0.8415, 0.5403, 0.0998, 0.995, 0.01, 0.9999, 0.001,
1.0]; both dot products are 2.2666; and the final shape is (2, 10, 8).

## 2. Multi-head attention from scratch
Source: ours
Solution: ours

Implement a MultiheadAttention module from scratch (without dropout) and
check it against PyTorch's. The constructor takes embed_dim and num_heads
and creates four linear layers named q_proj, k_proj, v_proj and out_proj.
forward(query, key, value, attn_mask=None, key_padding_mask=None) takes
batch-first tensors and returns the output [B, Lq, embed_dim] and the
attention weights [B, heads, Lq, Lk]. In both masks, True means "don't
attend": attn_mask has shape [Lq, Lk] and key_padding_mask has shape
[B, Lk].

The starter creates the reference nn.MultiheadAttention, the inputs, a
causal mask and a padding mask, and code that copies the reference's
weights into your module. Print the shapes of your output and weights, the
largest absolute difference between your output and the reference's
(it should be below 1e-6), and the first head's weights for the first
instance (lower triangular, because of the causal mask).

### Starter
```python
import torch
import torch.nn as nn

torch.manual_seed(42)
embed_dim, num_heads = 16, 4


class MultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        ...

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None):
        ...


reference = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
mha = MultiheadAttention(embed_dim, num_heads)
with torch.no_grad():  # copy the reference's weights into our module
    weights = reference.in_proj_weight.chunk(3)  # stacked q, k, v weights
    biases = reference.in_proj_bias.chunk(3)
    for layer, W, b in zip((mha.q_proj, mha.k_proj, mha.v_proj), weights, biases):
        layer.weight.copy_(W)
        layer.bias.copy_(b)
    mha.out_proj.load_state_dict(reference.out_proj.state_dict())

X = torch.randn(2, 5, embed_dim)
causal_mask = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
padding_mask = torch.tensor([[False] * 5, [False] * 3 + [True] * 2])
```

### Hints
1. In the constructor, store the number of heads h and the size of each
   head, d = embed_dim // num_heads, and create the four linear layers,
   each from embed_dim to embed_dim.
2. Write a split_heads() helper: view a [B, L, h × d] tensor as
   [B, L, h, d], then swap dimensions 1 and 2 to get [B, h, L, d]. The
   matrix product only acts on the last two dimensions, so B and h both
   behave as batch dimensions.
3. In forward(), project the query, key and value with their linear layers
   and split each into heads.
4. Compute the scores: q times k with its last two dimensions swapped,
   divided by the square root of d. Shape [B, h, Lq, Lk]. The scaling keeps
   the softmax from saturating.
5. If there is an attention mask, set the scores to minus infinity where
   it is True, with masked_fill(). Its [Lq, Lk] shape broadcasts over B
   and h.
6. If there is a key padding mask of shape [B, Lk], insert two dimensions
   to make it [B, 1, 1, Lk] so it broadcasts over heads and queries, and
   fill the same way.
7. Apply a softmax over the last dimension (minus infinity becomes a
   weight of 0), then multiply the weights by v to get [B, h, Lq, d].
8. Swap dimensions 1 and 2 back to [B, Lq, h, d] and reshape to
   [B, Lq, h × d], which concatenates the heads. Use reshape() rather than
   view(), since the transposed tensor isn't contiguous.
9. Return the output projection of that, together with the weights.
10. Call both modules with X as query, key and value and both masks. Pass
    average_attn_weights=False to the reference so it returns per-head
    weights. Print the largest absolute difference between the outputs.

### Solution
Each head computes scaled dot-product attention, softmax(QKᵀ / √d)·V, and
all heads run at once as batched matrix products. The module never loops
over heads: after split_heads(), the head dimension sits next to the batch
dimension and the @ operator treats both as batch dimensions. Masked
positions get a score of minus infinity, so their softmax weight is
exactly 0.

nn.MultiheadAttention stores the query, key and value projections stacked
in one in_proj_weight matrix, which is why the starter splits it into
three chunks. With the same weights, the two modules agree to within
floating-point rounding. In the first head's weights, row t has nonzero
entries only up to column t: the causal mask stops each position from
attending to later ones.

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
embed_dim, num_heads = 16, 4


class MultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.h = num_heads
        self.d = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def split_heads(self, X):
        return X.view(X.size(0), X.size(1), self.h, self.d).transpose(1, 2)

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None):
        q = self.split_heads(self.q_proj(query))  # [B, h, Lq, d]
        k = self.split_heads(self.k_proj(key))  # [B, h, Lk, d]
        v = self.split_heads(self.v_proj(value))  # [B, h, Lk, d]
        scores = q @ k.transpose(2, 3) / self.d ** 0.5  # [B, h, Lq, Lk]
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask, -torch.inf)
        if key_padding_mask is not None:
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, Lk]
            scores = scores.masked_fill(mask, -torch.inf)
        weights = scores.softmax(dim=-1)  # [B, h, Lq, Lk]
        Z = weights @ v  # [B, h, Lq, d]
        Z = Z.transpose(1, 2)  # [B, Lq, h, d]
        Z = Z.reshape(Z.size(0), Z.size(1), self.h * self.d)  # [B, Lq, h × d]
        return self.out_proj(Z), weights


reference = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
mha = MultiheadAttention(embed_dim, num_heads)
with torch.no_grad():  # copy the reference's weights into our module
    weights = reference.in_proj_weight.chunk(3)  # stacked q, k, v weights
    biases = reference.in_proj_bias.chunk(3)
    for layer, W, b in zip((mha.q_proj, mha.k_proj, mha.v_proj), weights, biases):
        layer.weight.copy_(W)
        layer.bias.copy_(b)
    mha.out_proj.load_state_dict(reference.out_proj.state_dict())

X = torch.randn(2, 5, embed_dim)
causal_mask = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
padding_mask = torch.tensor([[False] * 5, [False] * 3 + [True] * 2])

with torch.no_grad():
    out, attn = mha(X, X, X, attn_mask=causal_mask,
                    key_padding_mask=padding_mask)
    ref_out, ref_attn = reference(X, X, X, attn_mask=causal_mask,
                                  key_padding_mask=padding_mask,
                                  average_attn_weights=False)
print("output:", tuple(out.shape), "weights:", tuple(attn.shape))
print(f"max |ours - reference|: {(out - ref_out).abs().max().item():.1e}")
print("weights match:", torch.allclose(attn, ref_attn, atol=1e-6))
print(attn[0, 0].round(decimals=3))
```

Expected output: output shape (2, 5, 16), weights shape (2, 4, 5, 5), a
maximum difference around 1e-7 (8.9e-08 in our run), weights match: True,
and a lower-triangular 5 × 5 weight matrix whose first row is
[1, 0, 0, 0, 0] and whose rows each sum to 1.

## 3. BERT's masked language modeling inputs
Source: ours
Solution: ours

Write mask_tokens(input_ids, mlm_proba=0.15), which prepares a batch for
masked language modeling the way BERT does. Each token that isn't a special
token ([CLS], [SEP] or padding) is selected with probability 15%. Of the
selected tokens, 80% are replaced with the [MASK] ID, 10% with a random
ordinary token ID, and 10% are left unchanged. Return the corrupted inputs
and the labels: the original ID at selected positions and −100 everywhere
else, so the loss ignores them.

Use the fake batch in the starter. Print the fraction of ordinary tokens
that were selected, and, among the selected ones, the fractions that became
[MASK], that were changed to another token, and that were left unchanged.
Then compute the cross-entropy between all-zero logits of shape
[batch, length, vocab] and the labels, and print it next to ln(1000).

### Starter
```python
import math

import torch
import torch.nn.functional as F

torch.manual_seed(42)
VOCAB_SIZE, PAD_ID, CLS_ID, SEP_ID, MASK_ID = 1000, 0, 1, 2, 3
N_SPECIAL = 4  # ordinary tokens have IDs 4 to 999

input_ids = torch.randint(N_SPECIAL, VOCAB_SIZE, (64, 128))
input_ids[:, 0] = CLS_ID
input_ids[:32, 99], input_ids[:32, 100:] = SEP_ID, PAD_ID  # shorter sequences
input_ids[32:, -1] = SEP_ID
```

### Hints
1. Build a boolean tensor that is True where the input is a special token:
   every ID below N_SPECIAL.
2. Draw a uniform random number per position with torch.rand(). A position
   is selected if its number is below mlm_proba and it is not special.
3. Clone the input IDs to make the labels, and set the labels to −100 at
   every position that was not selected.
4. Draw a second uniform random number per position to decide what happens
   to each selected token: below 0.8 it gets masked, between 0.8 and 0.9
   it gets a random token, otherwise it is left alone.
5. Clone the input IDs again for the corrupted inputs. Assign the mask ID
   at the positions that are selected and in the first group.
6. Draw a full tensor of random ordinary token IDs with torch.randint(),
   and copy it into the corrupted inputs at the positions that are
   selected and in the second group.
7. Return the corrupted inputs and the labels.
8. For the statistics, the selected positions are those where the labels
   differ from −100. Compare the inputs with the mask ID and with the
   labels at those positions.
9. For the loss, F.cross_entropy() needs the class dimension second, so
   permute the logits to [batch, vocab, length]; pass ignore_index=-100.

### Solution
Masked language modeling is a fill-in-the-blanks task: the model must
predict the original selected tokens from their context, and the loss is
computed only on the selected positions (the −100 labels are skipped by
cross-entropy's ignore_index, which is −100 by default). Most selected
tokens are replaced with [MASK], but 10% become a random token, which
forces the model to perform well even when there are no mask tokens (as in
most downstream tasks), and 10% are left unchanged, which encourages it to
pay attention to the actual token at the position.

With all-zero logits the model predicts a uniform distribution over the
1,000 tokens, so the loss is exactly ln(1000) whatever the labels are; the
check shows that the loss runs without errors on labels that are mostly
−100. In the Transformers library, DataCollatorForLanguageModeling does
this masking for you.

```python
import math

import torch
import torch.nn.functional as F

torch.manual_seed(42)
VOCAB_SIZE, PAD_ID, CLS_ID, SEP_ID, MASK_ID = 1000, 0, 1, 2, 3
N_SPECIAL = 4  # ordinary tokens have IDs 4 to 999

input_ids = torch.randint(N_SPECIAL, VOCAB_SIZE, (64, 128))
input_ids[:, 0] = CLS_ID
input_ids[:32, 99], input_ids[:32, 100:] = SEP_ID, PAD_ID  # shorter sequences
input_ids[32:, -1] = SEP_ID


def mask_tokens(input_ids, mlm_proba=0.15):
    special = input_ids < N_SPECIAL
    selected = (torch.rand(input_ids.shape) < mlm_proba) & ~special
    labels = input_ids.clone()
    labels[~selected] = -100  # ignored by the loss

    action = torch.rand(input_ids.shape)
    inputs = input_ids.clone()
    inputs[selected & (action < 0.8)] = MASK_ID
    randomized = selected & (action >= 0.8) & (action < 0.9)
    random_ids = torch.randint(N_SPECIAL, VOCAB_SIZE, input_ids.shape)
    inputs[randomized] = random_ids[randomized]
    return inputs, labels


inputs, labels = mask_tokens(input_ids)
selected = labels != -100
n_ordinary = (input_ids >= N_SPECIAL).sum().item()
n_selected = selected.sum().item()
masked = (inputs[selected] == MASK_ID).sum().item()
unchanged = (inputs[selected] == labels[selected]).sum().item()
print(f"selected: {n_selected / n_ordinary:.3f} of ordinary tokens")
print(f"masked: {masked / n_selected:.3f}  "
      f"random: {(n_selected - masked - unchanged) / n_selected:.3f}  "
      f"unchanged: {unchanged / n_selected:.3f}")
print("special tokens touched:", (inputs != input_ids)[input_ids < N_SPECIAL].any().item())

logits = torch.zeros(64, 128, VOCAB_SIZE)
loss = F.cross_entropy(logits.permute(0, 2, 1), labels, ignore_index=-100)
print(f"loss: {loss.item():.4f}  ln(1000): {math.log(1000):.4f}")
```

Expected output: selected: 0.154 of ordinary tokens; masked: 0.807,
random: 0.096, unchanged: 0.097; special tokens touched: False; loss 6.9078
next to ln(1000) = 6.9078.

## 4. Load a causal language model and generate text
Source: flashcard a5
Solution: ours

Load GPT-2 (the 124M-parameter gpt2 checkpoint, about 550 MB on first
download) with the Transformers library and write a helper
generate(prompt, max_new_tokens=50, **kwargs) that tokenizes the prompt,
calls the model's generate() method, and returns the decoded text.

Print three things for the prompt "The capital of France is": the greedy
continuation with 15 new tokens; the same continuation without the prompt
in front; and, after seeding PyTorch with 42, a sampled continuation of 30
new tokens with do_sample=True, top_p=0.9 and temperature=0.8. Also print
the class of the loaded model.

### Starter
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
prompt = "The capital of France is"
```

### Hints
1. Load the tokenizer with AutoTokenizer.from_pretrained() and the model
   with AutoModelForCausalLM.from_pretrained(), both from the gpt2
   checkpoint, and move the model to the device.
2. In the helper, tokenize the prompt, asking for PyTorch tensors, and move
   the result to the model's device.
3. Call the model's generate() method, unpacking the tokenizer's output as
   keyword arguments (it carries the input IDs and the attention mask).
   Pass max_new_tokens, and forward any extra keyword arguments.
4. GPT-2 has no padding token, so also pass pad_token_id set to the
   tokenizer's end-of-sequence token ID; this silences a warning.
5. generate() returns a batch of token ID sequences, each starting with
   the prompt's tokens. Decode the first one with the tokenizer's decode()
   method, skipping special tokens, and return the text.
6. Greedy decoding is the default (do_sample is False), so the first call
   only needs max_new_tokens=15.
7. To drop the prompt, slice the returned string from len(prompt) on.
8. For sampling, seed PyTorch first, then pass do_sample=True with top_p
   and temperature through the helper's keyword arguments.

### Solution
AutoModelForCausalLM picks the right class for the checkpoint
(GPT2LMHeadModel here). GPT-2 was pretrained without a padding token, so
the end-of-sequence token is reused for padding. Decoder-only models are
often padded on the left, since new tokens get appended on the right. The
output starts with the prompt, so slice it off if you only want the
continuation.

The chapter loads the model with device_map="auto" and dtype="auto"
instead of calling .to(device). device_map="auto" places the model on the
best available device, even sharding it across GPUs if it's too big for
one (it needs the accelerate package, which is why this solution moves the
model by hand). dtype="auto" picks the weight type from the checkpoint and
your hardware, typically 16-bit floats on a modern GPU: half the memory,
and faster.

Greedy decoding picks the most likely token at every step, which is
deterministic but tends to loop; do_sample=True samples instead, top_p
restricts the choice to the smallest set of tokens whose probabilities add
up to 0.9, and a temperature below 1 sharpens the distribution.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
prompt = "The capital of France is"

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
print("model class:", type(model).__name__)


def generate(prompt, max_new_tokens=50, **kwargs):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             pad_token_id=tokenizer.eos_token_id, **kwargs)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


greedy = generate(prompt, max_new_tokens=15)
print("greedy:", greedy)
print("continuation only:", greedy[len(prompt):])

torch.manual_seed(42)
print("sampled:", generate(prompt, max_new_tokens=30, do_sample=True,
                           top_p=0.9, temperature=0.8))
```

Expected output: the model class is GPT2LMHeadModel, and the greedy
continuation is "The capital of France is the capital of the French
Republic, and the capital of the French Republic is" (greedy decoding
looping, as it tends to). The sampled text depends on the device and
library versions; in our GPU run it began "The capital of France is home
to several major industries, including aviation and energy."

## 5. Sequence log-probabilities for a padded batch
Source: flashcard a7
Solution: ours

Write sequence_log_probas(texts), which returns the log-probability that
GPT-2 assigns to each text in a list, computed in a single padded batch:
the sum over the text's tokens (from the second one on) of the
log-probability of that token given the tokens before it.

Use the four sentences in the starter. Print each sentence's
log-probability from the batched function. Then verify the padding is
handled correctly: compute each sentence's log-probability on its own (a
batch of one, so no padding) and print the largest absolute difference
from the batched values (it should be around 1e-4 or less).

### Starter
```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token  # GPT-2 has no padding token
model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

texts = ["The cat sat on the mat.",
         "The cat sat on the moon and sang a song about cheese.",
         "Mat the on sat cat the.",
         "Paris is the capital of France."]
```

### Hints
1. Tokenize the list of texts with padding and PyTorch tensors, and move
   the encodings to the model's device.
2. Run the model on the encodings without tracking gradients and take the
   logits, of shape [B, L, vocab_size].
3. The logits at position t predict token t + 1. So drop the last
   position of the logits, and use the input IDs from the second position
   on as the targets: both now have length L − 1.
4. F.cross_entropy() computes the negative log-probability of each target
   in one step, but it expects the class dimension second, so permute the
   logits to [B, vocab_size, L − 1]. Pass reduction set to none to keep
   one value per token instead of the mean.
5. Negate the result to turn negative log-likelihoods back into
   log-probabilities, shape [B, L − 1].
6. A (position, next position) pair only counts if both tokens are real:
   multiply the attention mask without its last column by the mask without
   its first column.
7. Multiply the token log-probabilities by that mask and sum over the time
   dimension to get one value per text.
8. For the check, call the function on each text alone, concatenate the
   results, and compare with the batched results.

### Solution
The logits at position t predict token t + 1, so align logits[:, :-1] with
the targets input_ids[:, 1:]. You could apply F.log_softmax() and pick each
target's value with torch.gather(), but F.cross_entropy() does both in one
step: permute(0, 2, 1) because it expects the class dimension at index 1,
reduction="none" to keep one value per token, and a minus sign to turn the
negative log-likelihood back into a log-probability. The mask skips every
pair that involves a padding token, and summing gives the log-probability
of the whole sequence (strictly, of everything after the first token,
since nothing predicts the first one).

Causal attention means the real tokens' logits don't depend on the padding
to their right, so the batched and one-at-a-time results agree up to
floating-point noise. For DPO you can score prompt plus answer instead of
the answer alone, since log p(xy) = log p(x) + log p(y | x) and the
log p(x) terms cancel between the chosen and rejected answers.

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token  # GPT-2 has no padding token
model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

texts = ["The cat sat on the mat.",
         "The cat sat on the moon and sang a song about cheese.",
         "Mat the on sat cat the.",
         "Paris is the capital of France."]


@torch.no_grad()
def sequence_log_probas(texts):
    encodings = tokenizer(texts, return_tensors="pt", padding=True).to(device)
    logits = model(**encodings).logits  # [B, L, vocab_size]
    targets = encodings.input_ids[:, 1:]  # the next token at each position
    token_log_probas = -F.cross_entropy(
        logits[:, :-1].permute(0, 2, 1), targets, reduction="none")  # [B, L-1]
    mask = encodings.attention_mask
    valid = mask[:, :-1] * mask[:, 1:]  # skip pairs involving padding
    return (token_log_probas * valid).sum(dim=1)  # [B]


batched = sequence_log_probas(texts)
for text, log_proba in zip(texts, batched):
    print(f"{log_proba.item():8.2f}  {text}")

single = torch.cat([sequence_log_probas([text]) for text in texts])
print(f"max |batched - single|: {(batched - single).abs().max().item():.1e}")
```

Expected output: log-probabilities of about −27.02, −49.66, −51.12 and
−16.56 for the four sentences (the scrambled sentence is far less likely
than the original, though it has the same words), and a maximum difference
between batched and single around 1e-4 or less (8.8e-05 in our GPU run).

## 6. The DPO loss
Source: ours
Solution: ours

Implement the direct preference optimization (DPO) loss and take a few
training steps with it. For a prompt x with a chosen answer y_c and a
rejected answer y_r:

loss = −log σ(β · [δ(y_c) − δ(y_r)]), where δ(y) = log p_θ(y | x) − log p_ref(y | x)

p_θ is the model being fine-tuned and p_ref a frozen copy of the model as
it was at the start. Score the full text (prompt plus answer) with the
sum_of_log_probas() function in the starter; the prompt's own
log-probability cancels out.

Use GPT-2 as the model and a deep copy of it as the reference, with the
preference pair in the starter and β = 0.1. Print the loss before any
training (it must equal ln 2 ≈ 0.6931), then take 5 SGD steps with learning
rate 1e-4, printing the loss at each step. Finally print the model's
log-probability of the chosen and rejected texts, before and after.

### Starter
```python
import copy

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

prompt = "Customer: My order arrived broken.\nAssistant:"
chosen = [prompt + " I'm so sorry about that. Let me send a replacement."]
rejected = [prompt + " That is not my problem."]


def sum_of_log_probas(model, texts):
    encodings = tokenizer(texts, return_tensors="pt", padding=True).to(device)
    logits = model(**encodings).logits
    token_log_probas = -F.cross_entropy(
        logits[:, :-1].permute(0, 2, 1), encodings.input_ids[:, 1:],
        reduction="none")
    mask = encodings.attention_mask
    return (token_log_probas * mask[:, :-1] * mask[:, 1:]).sum(dim=1)
```

### Hints
1. Make the reference model: a deep copy of the model, with gradients
   turned off for all its parameters via requires_grad_(False).
2. In dpo_loss(), compute the model's log-probabilities of the chosen and
   rejected texts with sum_of_log_probas(). These need gradients.
3. Compute the same two quantities with the reference model, inside a
   torch.no_grad() block since the reference is frozen.
4. δ for each answer is the model's log-probability minus the reference's.
5. The loss is minus the log-sigmoid of β times (δ chosen − δ rejected),
   averaged over the batch. Use F.logsigmoid() rather than composing log
   and sigmoid, for numerical stability.
6. Before training, the model and the reference are identical, so both
   δ values are 0 and the loss is −log σ(0) = ln 2.
7. Record the model's log-probabilities of the two texts before training.
8. Create an SGD optimizer on the model's parameters, then loop 5 times:
   compute the loss, zero the gradients, backpropagate, step, print.
9. Recompute the two log-probabilities without gradients and print them
   next to the earlier values: the chosen text should gain log-probability
   relative to the rejected one.

### Solution
δ(y) measures how much more likely the fine-tuned model makes answer y
than the reference does. The loss falls as the chosen answer gains
probability relative to the rejected one, compared with the reference; σ
is the sigmoid, and β (typically 0.1 to 0.5) sets its steepness: a high β
keeps the model close to the reference, a low β follows the preferences
more. DPO is roughly equivalent to RLHF but needs no separate reward model
and no reinforcement learning, so it's simpler and more stable.

The model stays in eval mode here so that dropout doesn't add noise to the
log-probabilities (which would also make the starting loss differ from
ln 2); gradients still flow in eval mode. Real DPO fine-tuning uses
thousands of preference pairs, a small learning rate and usually LoRA
adapters; five steps on one pair just shows the mechanics.

```python
import copy

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

prompt = "Customer: My order arrived broken.\nAssistant:"
chosen = [prompt + " I'm so sorry about that. Let me send a replacement."]
rejected = [prompt + " That is not my problem."]


def sum_of_log_probas(model, texts):
    encodings = tokenizer(texts, return_tensors="pt", padding=True).to(device)
    logits = model(**encodings).logits
    token_log_probas = -F.cross_entropy(
        logits[:, :-1].permute(0, 2, 1), encodings.input_ids[:, 1:],
        reduction="none")
    mask = encodings.attention_mask
    return (token_log_probas * mask[:, :-1] * mask[:, 1:]).sum(dim=1)


ref_model = copy.deepcopy(model).requires_grad_(False)


def dpo_loss(model, ref_model, chosen, rejected, beta=0.1):
    p_c = sum_of_log_probas(model, chosen)
    p_r = sum_of_log_probas(model, rejected)
    with torch.no_grad():  # the reference model is frozen
        p_ref_c = sum_of_log_probas(ref_model, chosen)
        p_ref_r = sum_of_log_probas(ref_model, rejected)
    return -F.logsigmoid(beta * ((p_c - p_ref_c) - (p_r - p_ref_r))).mean()


with torch.no_grad():
    before = (sum_of_log_probas(model, chosen).item(),
              sum_of_log_probas(model, rejected).item())
    print(f"initial loss: {dpo_loss(model, ref_model, chosen, rejected).item():.4f}")

optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
for step in range(1, 6):
    loss = dpo_loss(model, ref_model, chosen, rejected)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"step {step}: loss {loss.item():.4f}")

with torch.no_grad():
    after = (sum_of_log_probas(model, chosen).item(),
             sum_of_log_probas(model, rejected).item())
print(f"chosen:   {before[0]:.2f} -> {after[0]:.2f}")
print(f"rejected: {before[1]:.2f} -> {after[1]:.2f}")
```

Expected output: the initial loss is 0.6931 and so is the loss at step
1 (computed before the first update); it then falls at every step, to
0.4474, 0.3195, 0.2456 and 0.1985 in our GPU run. The chosen text's
log-probability rises (−89.15 to −78.48) while the rejected text's falls
(−71.47 to −77.90). Exact values vary slightly between machines.

## 7. Fine-tune BERT for sentiment analysis on IMDb
Source: book exercise 12
Solution: ours

Fine-tune BERT for sentiment analysis on the IMDb dataset, with a plain
PyTorch training loop rather than the Trainer (chapter 14's coding problem
8 does the Trainer version). Scaled down to run in about two minutes on a
12 GB GPU: fine-tune bert-base-uncased on 2,000 random training reviews
for 2 epochs (batch size 16, AdamW, learning rate 2e-5, reviews truncated
to 256 tokens) and evaluate on 1,000 random test reviews. Print the mean
training loss of each epoch and the test accuracy. The scaled-down target
is about 87% or more (the full dataset and a few epochs reach about 93%).

The starter downloads the original IMDb archive (84 MB) to
datasets/aclImdb_v1.tar.gz and reads the reviews straight from it; BERT
itself is a 440 MB download the first time.

### Starter
```python
import random
import tarfile
import urllib.request
from pathlib import Path

import torch
from transformers import AutoTokenizer, BertForSequenceClassification

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_imdb(n_train=2000, n_test=1000, seed=42):
    """Returns two lists of (review text, label) pairs; label 1 = positive."""
    path = Path("datasets/aclImdb_v1.tar.gz")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
        urllib.request.urlretrieve(url, path)
    reviews = {"train": [], "test": []}
    with tarfile.open(path) as tar:
        for member in tar:  # e.g. aclImdb/train/pos/123_8.txt
            parts = member.name.split("/")
            if len(parts) == 4 and parts[2] in ("pos", "neg"):
                text = tar.extractfile(member).read().decode("utf-8")
                reviews[parts[1]].append((text, int(parts[2] == "pos")))
    rng = random.Random(seed)
    return rng.sample(reviews["train"], n_train), rng.sample(reviews["test"], n_test)


train_set, test_set = load_imdb()
```

### Hints
1. Load the bert-base-uncased tokenizer, and BertForSequenceClassification
   from the same checkpoint with num_labels=2; move the model to the
   device. The classification head is new and untrained.
2. Write a helper that turns a list of (text, label) pairs into a batch:
   tokenize the texts with padding, truncation, max_length=256 and PyTorch
   tensors, build a tensor of the labels, and move both to the device.
3. Create an AdamW optimizer with learning rate 2e-5.
4. For each epoch, put the model in training mode and shuffle the training
   list; then loop over slices of 16 examples.
5. For each batch, call the model with the encodings unpacked as keyword
   arguments plus labels=. When labels are given, the output has a loss
   attribute (cross-entropy over the two logits). Wrap the call in a
   torch.autocast() block with dtype torch.bfloat16, which runs the
   forward pass in 16-bit floats and roughly halves the training time.
6. Zero the gradients, backpropagate the loss, step the optimizer, and
   accumulate the loss to print the epoch's mean.
7. To evaluate, put the model in eval mode and loop over the test list in
   slices of 64 without tracking gradients. The predicted class is the
   argmax of the output's logits; count how many equal the labels.
8. Print the number correct divided by the number of test reviews.

### Solution
BertForSequenceClassification adds a dropout layer and a linear layer with
two outputs on top of BERT's pooled [CLS] representation. Hugging Face
treats binary classification as 2-class classification, so the loss is
cross-entropy and the prediction is the argmax of the two logits. The
whole model is fine-tuned, with a small learning rate (2e-5) so the
pretrained weights aren't wrecked by the large early gradients coming from
the untrained head.

Tokenizing per batch with padding=True pads only to the longest review in
that batch. Truncating to 256 tokens loses the end of long reviews but
makes training about 4 times cheaper than BERT's 512-token maximum. The
torch.autocast() blocks run the forward passes in bfloat16 (mixed
precision, see appendix B), which is faster and needs no gradient scaler;
remove them if your device doesn't support it. Even
with only 2,000 training reviews BERT gets close to 90%, since it already
knows the language and only has to learn the task.

```python
import random
import tarfile
import urllib.request
from pathlib import Path

import torch
from transformers import AutoTokenizer, BertForSequenceClassification

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_imdb(n_train=2000, n_test=1000, seed=42):
    """Returns two lists of (review text, label) pairs; label 1 = positive."""
    path = Path("datasets/aclImdb_v1.tar.gz")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
        urllib.request.urlretrieve(url, path)
    reviews = {"train": [], "test": []}
    with tarfile.open(path) as tar:
        for member in tar:  # e.g. aclImdb/train/pos/123_8.txt
            parts = member.name.split("/")
            if len(parts) == 4 and parts[2] in ("pos", "neg"):
                text = tar.extractfile(member).read().decode("utf-8")
                reviews[parts[1]].append((text, int(parts[2] == "pos")))
    rng = random.Random(seed)
    return rng.sample(reviews["train"], n_train), rng.sample(reviews["test"], n_test)


train_set, test_set = load_imdb()

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased", num_labels=2).to(device)


def make_batch(examples):
    texts, labels = zip(*examples)
    encodings = tokenizer(list(texts), padding=True, truncation=True,
                          max_length=256, return_tensors="pt").to(device)
    return encodings, torch.tensor(labels, device=device)


optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
shuffler = random.Random(42)
for epoch in range(2):
    model.train()
    shuffler.shuffle(train_set)
    total_loss = 0.0
    for start in range(0, len(train_set), 16):
        encodings, labels = make_batch(train_set[start:start + 16])
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            loss = model(**encodings, labels=labels).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
    print(f"epoch {epoch + 1}: mean training loss {total_loss / len(train_set):.4f}")

model.eval()
n_correct = 0
with torch.no_grad():
    for start in range(0, len(test_set), 64):
        encodings, labels = make_batch(test_set[start:start + 64])
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            predictions = model(**encodings).logits.argmax(dim=-1)
        n_correct += (predictions == labels).sum().item()
print(f"test accuracy: {n_correct / len(test_set):.3f}")
```

Expected output: the mean training loss is about 0.45 in the first epoch
and 0.20 in the second, and the test accuracy is about 0.89 (0.888 in our
run, which took about 90 seconds on an RTX 3060 once the downloads were
cached; expect 0.87 to 0.91).

## 8. Fine-tune GPT-2 on Shakespeare
Source: book exercise 13
Solution: ours

Fine-tune GPT-2 on the Shakespeare dataset from chapter 14, then generate
Shakespeare-like text. Scaled down to about a minute on a 12 GB GPU: use
the small gpt2 checkpoint (124M parameters), cut the tokenized text into
blocks of 128 tokens, hold out the last 10% of the blocks for validation,
and train for one pass over the rest (batch size 16, AdamW, learning rate
5e-5).

Print the validation loss before and after fine-tuning (mean cross-entropy
per token), and one sampled continuation of the prompt "To be, or not to
be" before and after (60 new tokens, top_p=0.9, temperature=0.8, PyTorch
seeded with 42 before each). The validation loss should drop from roughly
4.6 to roughly 3.5.

### Starter
```python
import urllib.request
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"


def download_shakespeare_text():
    path = Path("datasets/shakespeare/shakespeare.txt")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = "https://homl.info/shakespeare"
        urllib.request.urlretrieve(url, path)
    return path.read_text()


shakespeare_text = download_shakespeare_text()
```

### Hints
1. Load the gpt2 tokenizer and AutoModelForCausalLM, and move the model to
   the device.
2. Tokenize the whole text in one call and take the list of input IDs (the
   tokenizer warns that the sequence is longer than the model's 1,024-token
   limit; that's fine, since it gets cut into blocks next).
3. Turn the IDs into a tensor, drop the leftover tokens at the end so the
   length is a multiple of 128, and view it as [n_blocks, 128].
4. Split the blocks: the first 90% for training, the rest for validation.
5. Write evaluate(): in eval mode and without gradients, loop over the
   validation blocks in batches, call the model with input_ids and with
   labels set to the same tensor, and average the returned losses. When
   labels equal the inputs, the model shifts them itself and returns the
   next-token cross-entropy.
6. Write a generation helper as in problem 4: tokenize the prompt, call
   generate() with sampling arguments and pad_token_id set to the
   end-of-sequence ID, and decode.
7. Print the validation loss and a seeded sample before training.
8. Create an AdamW optimizer with learning rate 5e-5. Put the model in
   training mode, shuffle the training block indices with
   torch.randperm(), and loop over index batches of 16.
9. For each batch, move the blocks to the device, get the loss the same
   way as in evaluate(), then zero the gradients, backpropagate and step.
10. Print the validation loss and a seeded sample again.

### Solution
Fine-tuning a causal language model needs no labels beyond the text
itself: every position's target is the next token. Hugging Face's causal
models compute that loss for you when you pass labels equal to input_ids
(they shift the labels by one position internally). The text is one long
stream, so it's simply cut into fixed-length blocks; a block's first
tokens have little context, which costs a bit of accuracy but keeps the
code short.

A single pass over about 300,000 tokens is enough to move GPT-2 from
modern web prose to the play format: speaker names in capitals followed by
a colon, short verse lines, archaic vocabulary. The validation loss is
measured on the last 10% of the text, which the model never trains on.

```python
import urllib.request
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"


def download_shakespeare_text():
    path = Path("datasets/shakespeare/shakespeare.txt")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = "https://homl.info/shakespeare"
        urllib.request.urlretrieve(url, path)
    return path.read_text()


shakespeare_text = download_shakespeare_text()

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)

block_size = 128
ids = torch.tensor(tokenizer(shakespeare_text)["input_ids"])
n_blocks = len(ids) // block_size
blocks = ids[:n_blocks * block_size].view(n_blocks, block_size)
n_train = int(0.9 * n_blocks)
train_blocks, valid_blocks = blocks[:n_train], blocks[n_train:]
print(f"{len(ids):,} tokens, {n_train} training blocks, "
      f"{n_blocks - n_train} validation blocks")


@torch.no_grad()
def evaluate():
    model.eval()
    losses = []
    for batch in valid_blocks.split(32):
        batch = batch.to(device)
        losses.append(model(input_ids=batch, labels=batch).loss.item())
    return sum(losses) / len(losses)


def sample(prompt="To be, or not to be", max_new_tokens=60):
    torch.manual_seed(42)
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=True, top_p=0.9, temperature=0.8,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


print(f"validation loss before: {evaluate():.3f}")
print("--- sample before ---\n" + sample())

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
model.train()
torch.manual_seed(42)
for indices in torch.randperm(n_train).split(16):
    batch = train_blocks[indices].to(device)
    loss = model(input_ids=batch, labels=batch).loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print(f"validation loss after: {evaluate():.3f}")
print("--- sample after ---\n" + sample())
```

Expected output: 338,025 tokens, 2,376 training blocks and 264
validation blocks. The validation loss falls from 4.569 to about 3.48.
Before fine-tuning the sample is ordinary GPT-2 prose (in our run it got
stuck repeating "the only way to be"); afterward it looks like a play,
with short verse lines and speaker names such as KING RICHARD III: in
capitals. It took about 90 seconds on an RTX 3060.

## 9. Semantic movie search with sentence embeddings
Source: book exercise 14
Solution: ours

Download the Wikipedia Movie Plots dataset, embed every movie description
with an SBERT model, and write a function that takes a search query,
embeds it, finds the most similar embeddings, and lists the corresponding
movies. Scaled down: keep only the movies released in 2000 or later
(about 12,500 of the 34,886) and truncate each plot to 256 tokens, which
takes well under a minute on a GPU.

Do the embedding at a low level, without the sentence-transformers
package: load the SBERT checkpoint sentence-transformers/all-MiniLM-L6-v2
(90 MB) with AutoModel, average its token outputs over the real tokens
(mean pooling with the attention mask), and scale each embedding to unit
length. Then search(query, k=5) is a matrix product followed by topk().
Print the shape of the embedding matrix and the top 5 titles, years and
similarities for these queries: "a rat who dreams of becoming a chef in
Paris", "a boy wizard attends a school of magic", and "a clownfish
searches the ocean for his missing son".

The starter downloads the dataset (a 95 MB CSV from the Hugging Face hub,
cached in datasets/movie_plots/).

### Starter
```python
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"

csv_path = hf_hub_download(
    "vishnupriyavr/wiki-movie-plots-with-summaries",
    "wiki_movie_plots_deduped_with_summaries.csv",
    repo_type="dataset", local_dir="datasets/movie_plots")
movies = pd.read_csv(csv_path)
movies = movies[movies["Release Year"] >= 2000].reset_index(drop=True)
plots = movies["Plot"].tolist()
```

### Hints
1. Load the tokenizer and AutoModel for the checkpoint
   sentence-transformers/all-MiniLM-L6-v2; move the model to the device
   and put it in eval mode.
2. Write embed(texts, batch_size=128), decorated with torch.no_grad(). Loop
   over the texts in slices of batch_size.
3. Tokenize each slice with padding, truncation, max_length=256 and
   PyTorch tensors, and move it to the device.
4. Run the model and take last_hidden_state, of shape [B, L, 384]: one
   contextual vector per token.
5. Mean pooling: turn the attention mask into a float tensor of shape
   [B, L, 1], multiply the token vectors by it to zero out the padding,
   sum over the length dimension, and divide by the number of real tokens
   (the mask summed over the length dimension).
6. Normalize each pooled vector to unit length with F.normalize(), move it
   to the CPU, and collect it. After the loop, concatenate the batches
   into one [N, 384] tensor.
7. Embed all the plots once and keep the matrix.
8. search(query, k): embed the query (a list with one string) to get a
   [1, 384] tensor. Since all vectors have unit length, the cosine
   similarities are just the matrix product of the plot embeddings with
   the query vector, giving N scores.
9. Take the k best with torch.topk(), which returns values and indices,
   and print each index's title and release year from the DataFrame along
   with its similarity.

### Solution
A plain BERT model would have to read the query together with each plot to
compare them, one forward pass per pair. SBERT models are fine-tuned to
produce sentence embeddings that can be compared directly, so each plot is
encoded once, and a query costs one small forward pass plus one matrix
product. all-MiniLM-L6-v2 was trained with mean pooling and cosine
similarity, which is why the pooling must ignore padding (otherwise the
embedding would depend on the batch's longest text) and why the vectors
are normalized.

With the Sentence Transformers library, the same thing is
SentenceTransformer("all-MiniLM-L6-v2").encode(plots,
convert_to_tensor=True) followed by model.similarity(); doing it by hand
shows there's no magic. Brute-force search over 12,500 vectors is instant;
for millions of documents you'd use an approximate nearest neighbour index
such as FAISS or a vector database. Truncating to 256 tokens means long
plots are represented by their first part only.

```python
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"

csv_path = hf_hub_download(
    "vishnupriyavr/wiki-movie-plots-with-summaries",
    "wiki_movie_plots_deduped_with_summaries.csv",
    repo_type="dataset", local_dir="datasets/movie_plots")
movies = pd.read_csv(csv_path)
movies = movies[movies["Release Year"] >= 2000].reset_index(drop=True)
plots = movies["Plot"].tolist()

model_id = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModel.from_pretrained(model_id).to(device).eval()


@torch.no_grad()
def embed(texts, batch_size=128):
    embeddings = []
    for start in range(0, len(texts), batch_size):
        encodings = tokenizer(texts[start:start + batch_size], padding=True,
                              truncation=True, max_length=256,
                              return_tensors="pt").to(device)
        outputs = model(**encodings).last_hidden_state  # [B, L, 384]
        mask = encodings.attention_mask.unsqueeze(-1).float()  # [B, L, 1]
        pooled = (outputs * mask).sum(dim=1) / mask.sum(dim=1)  # mean pooling
        embeddings.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(embeddings)


plot_embeddings = embed(plots)
print("embeddings:", tuple(plot_embeddings.shape))


def search(query, k=5):
    query_embedding = embed([query])[0]  # [384]
    similarities = plot_embeddings @ query_embedding  # cosine similarities
    top = torch.topk(similarities, k)
    print(f"\n{query}")
    for score, index in zip(top.values.tolist(), top.indices.tolist()):
        movie = movies.iloc[index]
        print(f"  {score:.3f}  {movie['Title']} ({movie['Release Year']})")


search("a rat who dreams of becoming a chef in Paris")
search("a boy wizard attends a school of magic")
search("a clownfish searches the ocean for his missing son")
```

Expected output: an embedding matrix of shape (12560, 384). In our run
the rat query returns Ratatouille (2007) first with similarity 0.523; the
wizard query returns Magic to Win (2011) first at 0.453, followed by three
Harry Potter films at 0.445, 0.445 and 0.427; the clownfish query returns
Ocean Heaven (2010) twice at 0.531, then Finding Nemo 3D (2012) and Finding
Nemo (2003) at 0.466. Some movies appear twice because the dataset lists
them under two countries of origin. Similarities can differ in the third
decimal on other hardware.

## 10. A movie-expert chatbot with retrieval
Source: book exercise 15
Solution: ours

Use an instruction-tuned model to build a little chatbot that acts like a
movie expert, then add RAG: before answering, retrieve the most relevant
movie plot (with the search from problem 9) and inject it into the prompt.
The book suggests Qwen-7B-Instruct; scaled down for a 12 GB GPU, use
HuggingFaceTB/SmolLM2-1.7B-Instruct in 16-bit floats (a 3.4 GB download if
you don't have it; any small instruct model with a chat template works,
for example Qwen/Qwen2.5-1.5B-Instruct).

Write a MovieChatbot class that keeps the conversation as a list of
messages (role and content), starting with a system message that sets the
movie-expert persona. Its chat(user_message) method optionally retrieves
the best-matching plot (searching with all the user's questions so far,
and skipping a plot that is already in the conversation) and adds it to
the user's turn as context, builds
the prompt with the tokenizer's chat template, generates greedily (up to
150 new tokens), stores the answer in the history, and returns it.

Ask one bot without RAG and one with RAG the same question: "In the 2010
movie Inception, what does Cobb use as his totem and how does it work?",
then ask the RAG bot the follow-up "Who is his wife and what happened to
her?" Print the retrieved titles and the answers.

This assumes problem 9: the starter repeats its dataset loading and
embedding code, and caches the plot embeddings in
datasets/movie_plots/plot_embeddings.pt.

### Starter
```python
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"

# --- setup from problem 9: movies, an SBERT embedder, plot embeddings ---
csv_path = hf_hub_download(
    "vishnupriyavr/wiki-movie-plots-with-summaries",
    "wiki_movie_plots_deduped_with_summaries.csv",
    repo_type="dataset", local_dir="datasets/movie_plots")
movies = pd.read_csv(csv_path)
movies = movies[movies["Release Year"] >= 2000].reset_index(drop=True)

sbert_id = "sentence-transformers/all-MiniLM-L6-v2"
sbert_tokenizer = AutoTokenizer.from_pretrained(sbert_id)
sbert = AutoModel.from_pretrained(sbert_id).to(device).eval()


@torch.no_grad()
def embed(texts, batch_size=128):
    embeddings = []
    for start in range(0, len(texts), batch_size):
        encodings = sbert_tokenizer(texts[start:start + batch_size],
                                    padding=True, truncation=True,
                                    max_length=256, return_tensors="pt").to(device)
        outputs = sbert(**encodings).last_hidden_state
        mask = encodings.attention_mask.unsqueeze(-1).float()
        pooled = (outputs * mask).sum(dim=1) / mask.sum(dim=1)
        embeddings.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(embeddings)


cache_path = Path("datasets/movie_plots/plot_embeddings.pt")
if cache_path.is_file():
    plot_embeddings = torch.load(cache_path)
else:
    plot_embeddings = embed(movies["Plot"].tolist())
    torch.save(plot_embeddings, cache_path)
```

### Hints
1. Load the chat model's tokenizer and AutoModelForCausalLM with
   dtype=torch.float16 (on a GPU), move it to the device, eval mode.
2. Write retrieve(query): embed the query, multiply the plot embeddings by
   it to get the similarities, take the argmax, and return that row of
   the movies DataFrame.
3. In the chatbot's constructor, store whether RAG is on, create an empty
   list of questions and an empty set of already-retrieved movies, and
   start the message history with one dictionary whose role is system and whose
   content describes the persona: a friendly movie expert who answers
   concisely.
4. In chat(), start with the user's message as the content, and add the
   message to a list of the user's raw questions. If RAG is on, retrieve
   the best movie for all the questions so far joined together (a
   follow-up such as "Who is his wife?" retrieves nothing useful on its
   own). Unless that movie's plot is already in the conversation, put a
   context paragraph in front of the question: the movie's title and
   year, then its plot (cut to about 3,000 characters so the prompt stays
   small), then an instruction to use the context if it is relevant.
5. Append a user message with that content to the history.
6. Build the model input with the tokenizer's apply_chat_template() on the
   whole history, with add_generation_prompt=True (so the prompt ends with
   the start of the assistant's turn), return_tensors set to pt and
   return_dict=True; move it to the device.
7. Call generate() with max_new_tokens=150 and do_sample=False for a
   deterministic, greedy answer.
8. The output contains the prompt followed by the answer: slice off the
   first input_ids.shape[1] tokens and decode the rest, skipping special
   tokens.
9. Append an assistant message holding the answer to the history, so
   follow-up questions see the conversation so far, and return the answer.
10. Create one bot with RAG off and one with RAG on, ask the questions, and
    print the answers.

### Solution
An instruction-tuned model expects the conversation in the exact format it
was fine-tuned on, with special tokens marking each role;
apply_chat_template() produces that format from a list of role/content
messages. The chatbot itself is stateless text completion: the memory is
just the growing message list that gets re-encoded at every turn.

RAG adds a retrieval step before generation: embed the user's message,
find the most similar plot, and paste it into the prompt, so the model can
answer from the retrieved text rather than from what it happens to
remember. A small model like this one gets plot details wrong on its own;
with the plot in its context it can read the answer instead, though a
model this small still garbles some details even then. The retrieved plot
stays in the history, which lets the follow-up question be answered from
it. A follow-up such as "Who is his wife..." doesn't name the movie, so
on its own it would retrieve something irrelevant; the retrieval query
is therefore all of the user's questions joined together, a crude version
of the query rewriting real systems do. Plots are cut to 3,000
characters, so details from the end of a long plot are lost.

```python
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"

# --- setup from problem 9: movies, an SBERT embedder, plot embeddings ---
csv_path = hf_hub_download(
    "vishnupriyavr/wiki-movie-plots-with-summaries",
    "wiki_movie_plots_deduped_with_summaries.csv",
    repo_type="dataset", local_dir="datasets/movie_plots")
movies = pd.read_csv(csv_path)
movies = movies[movies["Release Year"] >= 2000].reset_index(drop=True)

sbert_id = "sentence-transformers/all-MiniLM-L6-v2"
sbert_tokenizer = AutoTokenizer.from_pretrained(sbert_id)
sbert = AutoModel.from_pretrained(sbert_id).to(device).eval()


@torch.no_grad()
def embed(texts, batch_size=128):
    embeddings = []
    for start in range(0, len(texts), batch_size):
        encodings = sbert_tokenizer(texts[start:start + batch_size],
                                    padding=True, truncation=True,
                                    max_length=256, return_tensors="pt").to(device)
        outputs = sbert(**encodings).last_hidden_state
        mask = encodings.attention_mask.unsqueeze(-1).float()
        pooled = (outputs * mask).sum(dim=1) / mask.sum(dim=1)
        embeddings.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(embeddings)


cache_path = Path("datasets/movie_plots/plot_embeddings.pt")
if cache_path.is_file():
    plot_embeddings = torch.load(cache_path)
else:
    plot_embeddings = embed(movies["Plot"].tolist())
    torch.save(plot_embeddings, cache_path)

# --- the chatbot ---
chat_id = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(chat_id)
dtype = torch.float16 if device == "cuda" else torch.float32
model = AutoModelForCausalLM.from_pretrained(chat_id, dtype=dtype).to(device).eval()


def retrieve(query):
    similarities = plot_embeddings @ embed([query])[0]
    return movies.iloc[similarities.argmax().item()]


class MovieChatbot:
    def __init__(self, use_rag=False):
        self.use_rag = use_rag
        self.questions = []  # the user's raw questions, for retrieval
        self.retrieved = set()  # movies whose plot is already in the history
        self.messages = [{
            "role": "system",
            "content": "You are a friendly movie expert. Answer questions "
                       "about movies accurately and concisely."}]

    def chat(self, user_message, max_new_tokens=150):
        content = user_message
        self.questions.append(user_message)
        if self.use_rag:
            movie = retrieve(" ".join(self.questions))
            title = f"{movie['Title']} ({movie['Release Year']})"
            print(f"[retrieved: {title}]")
            if title not in self.retrieved:  # don't paste the same plot twice
                self.retrieved.add(title)
                content = (f"Context: the plot of {title}:\n"
                           f"{movie['Plot'][:3000]}\n\n"
                           "Use the context above if it is relevant.\n"
                           f"Question: {user_message}")
        self.messages.append({"role": "user", "content": content})
        inputs = tokenizer.apply_chat_template(
            self.messages, add_generation_prompt=True, return_tensors="pt",
            return_dict=True).to(device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                     do_sample=False)
        answer = tokenizer.decode(outputs[0, inputs["input_ids"].shape[1]:],
                                  skip_special_tokens=True).strip()
        self.messages.append({"role": "assistant", "content": answer})
        return answer


question = ("In the 2010 movie Inception, what does Cobb use as his totem "
            "and how does it work?")
print("=== without RAG ===")
print(MovieChatbot(use_rag=False).chat(question))

print("\n=== with RAG ===")
bot = MovieChatbot(use_rag=True)
print(bot.chat(question))
print()
print(bot.chat("Who is his wife and what happened to her?"))
```

Expected output: both bots say Cobb's totem is a spinning top and
explain it roughly (the small model muddles which way round it works). The
RAG bot prints [retrieved: Inception (2010)] for both questions, and
answers the follow-up by naming his wife, Mal; in our run the rest of that
answer was partly wrong, which is typical of a 1.7B model. The exact
wording depends on the model and hardware. It took about a minute on an
RTX 3060 with the model already downloaded.
