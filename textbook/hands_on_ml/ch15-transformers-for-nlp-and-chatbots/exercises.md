# Chapter 15 — Transformers for Natural Language Processing and Chatbots

Exercises from *Hands-On Machine Learning with Scikit-Learn and PyTorch*
(Aurélien Géron). Questions are copied verbatim from the book. The author
hasn't published solutions for this chapter yet (the exercise section of
`handson-mlp-main/15_transformers_for_nlp_and_chatbots.ipynb` says it's a
work in progress), so the answers below were written by Claude from the
chapter text, not by the author. If the author publishes solutions later,
swap theirs in.

What changed in the revision: exercise 11 ("What is MCP used for?") was
removed because it is about a product protocol rather than an algorithm or
a concept, so the numbering now stops at 10. Since the answers here are
ours, several were tightened, formulas were moved into display blocks, and
figures were added. Every card now ends with a `### Choices` block for
multiple-choice mode. The Choices blocks and the figures (made by
`figures/make_figures.py`) were written by Claude, not the author.

Each `##` heading is a flashcard front; the text under it is the back.
Run `python3 textbook/flashcards/build_cards.py` after editing.

### Hands-on exercises (not flashcards; they are coding problems in coding_problems.md)

Summarized here; see the book for the full text. They are problems 7 to 10
in coding_problems.md, scaled down, with solutions written by Claude.

- 12. Fine-tune BERT for sentiment analysis on the IMDb dataset.
- 13. Fine-tune GPT-2 on the Shakespeare dataset (from Chapter 14), then
  generate Shakespeare-like text.
- 14. Embed the Wikipedia Movie Plots dataset with SBERT and write a
  function that finds the movies most similar to a search query.
- 15. Build a movie-expert chatbot on an instruction-tuned model (e.g.,
  Qwen-7B-Instruct), then add RAG by injecting the most relevant movie plot
  into the prompt.

## 1. What is the most important layer in the Transformer architecture? What is its purpose?

The multi-head attention (MHA) layer. Every other layer (embeddings, dense layers, layer normalization) processes each token on its own, so MHA is the only place where tokens exchange information. Its purpose is to update each token's representation using the tokens it attends to, turning vague token embeddings into contextualized ones. For example, in "I like soccer", attending to "I" helps the model infer that "like" is a verb meaning "to be fond of", not the "like" of "I'm like a cat".

Each attention head computes scaled dot-product attention:

```math
Attention(Q, K, V) = softmax(Q Kᵀ / √dₖ) V
```

Q holds the queries (the tokens being updated), K the keys and V the values (the tokens being looked at), and dₖ is the dimension of the keys. Q Kᵀ gives one similarity score per query/key pair, the softmax turns each row of scores into weights that sum to 1, and the output for each query is the weighted sum of the values.

Figure: multi_head_attention.svg | Multi-head attention: project, attend in several heads at once, concatenate, project again

MHA runs several heads in parallel, each on its own linear projection of the queries, keys and values, so different heads can focus on different characteristics of the tokens (tense, meaning, position); their outputs are concatenated and linearly projected. It is used three ways: self-attention in the encoder, masked (causal) self-attention in the decoder, and cross-attention from the decoder to the encoder's outputs. Because attention connects all positions directly and in parallel, transformers capture long-range patterns much better than recurrent networks and are easy to parallelize.

Pages: 923-924, 927, 929-931 (Attention Is All You Need: The Original Transformer Architecture; Multi-Head Attention)

### Choices
- The feedforward module: its two dense layers expand each token's representation to a larger size and back, which is where tokens are compared with one another to build contextualized embeddings.
+ The multi-head attention layer: it is the only layer where tokens exchange information, so it updates each token's representation from the tokens it attends to, giving contextualized embeddings.
- The positional encoding layer: it adds a dense vector for each position to the token embeddings, which is what lets a token's representation depend on the other tokens in the sentence.
- The layer normalization module: it rescales each token's features after every skip connection, which stabilizes training and is what allows the model to capture long-range patterns.

## 2. Why does the Transformer architecture need positional encodings?

Because all of the Transformer's layers are position-agnostic. Attention layers and dense layers treat every position the same way (unlike recurrent or convolutional layers), so when a layer processes a token, it has no idea where that token sits in the sentence or relative to the other tokens. Without positional information, the model would see each sentence as a bag of tokens: "the dog bit the man" and "the man bit the dog" would look the same, and shuffling an encoder's inputs would just shuffle its outputs.

The fix is positional encodings: one dense vector per position, added to the token embeddings (the ith positional encoding is added to the embedding of the ith token of every sentence), so each token's representation carries both what the token is and where it is.

They can be trainable (an embedding table with one row per position) or fixed, like the sine/cosine scheme of the original paper, which doesn't really perform better than trainable ones. Newer approaches such as relative position bias (RPB), rotary positional encoding (RoPE) and attention with linear bias (ALiBi) generally perform better.

Pages: 925-927 (Attention Is All You Need: The Original Transformer Architecture; Positional Encodings)

### Choices
- Because attention is causal by default, so each token only sees earlier tokens; positional encodings are what allow the encoder to look at tokens located after the current one.
- Because the softmax in attention saturates on long sentences; adding a position-dependent vector to each embedding keeps the similarity scores small and the gradients large.
+ Because attention and dense layers treat all positions alike, so without a position vector added to each token embedding the model would see a sentence as an unordered bag of tokens.
- Because padded batches contain tokens that should be ignored; positional encodings mark which positions are real tokens so that attention gives the padding positions zero weight.

## 3. What tasks are encoder-only models best at? How about decoder-only models? And encoder-decoder models?

- Encoder-only models (e.g., BERT) are best at natural language understanding: text classification (sentiment analysis), token classification (named entity recognition), sentence-pair tasks (natural language inference), multiple-choice and extractive question answering, and text embeddings for semantic search or clustering. Their attention is unmasked, so every token sees the whole input in both directions, and one pass over the input is enough. They are not used to generate text: nothing can be cached, so every new token would mean recomputing everything.
- Decoder-only models (e.g., GPT) are best at text generation: auto-completion, code generation, free-form question answering, chatbots. Their attention is causal (each token sees only itself and earlier tokens), so a token's representation never changes when tokens are appended, and the model can cache its previous state and generate one token at a time. Large ones also handle classification, translation or summarization through prompting.
- Encoder-decoder models (e.g., the original Transformer, T5, BART) are best at turning one text into another, especially translation and summarization: the bidirectional encoder builds excellent contextual embeddings of the source, which the decoder reads through cross-attention, typically beating a decoder-only model of similar size.

Figure: encoder_decoder_blocks.svg | An encoder block and a decoder block; encoder-only models keep the left stack, decoder-only models keep the right stack without cross-attention

Pages: 941-942, 969-970, 1021-1023 (Encoder-Only Transformers for Natural Language Understanding; Decoder-Only Transformers; Encoder-Decoder Models)

### Choices
- Encoder-only models are best at text generation because they see the whole context, decoder-only models at classification and embeddings, and encoder-decoder models at question answering over long documents.
- Encoder-only models are best at translation and summarization, decoder-only models at understanding tasks such as classification, and encoder-decoder models at open-ended generation such as chatbots.
- All three do equally well on every task at a given size; the choice only affects speed, with encoder-only models slowest because they must run once per generated token.
+ Encoder-only models are best at understanding tasks (classification, extractive question answering, embeddings), decoder-only models at generating text, and encoder-decoder models at text-to-text tasks such as translation and summarization.

## 4. What is the most important technique used to pretrain BERT?

Masked language modeling (MLM), a self-supervised fill-in-the-blanks task (also called a cloze task). Each input token has a 15% probability of being selected, and the model must predict the original token at every selected position from the context on both sides; the loss is computed only on those positions. No labels are needed, since the text itself supplies the targets.

Figure: masked_language_modeling.svg | Masked language modeling: predict the selected tokens, which are mostly but not always replaced by [MASK]

Not every selected token is replaced with the [MASK] token: 10% are replaced with a random token and 10% are left unchanged. The random tokens force the model to perform well even when there are no mask tokens, which matters because most downstream tasks never contain [MASK]. The unchanged tokens make the model pay attention to the token actually sitting at the predicted position, instead of learning to ignore it and rely only on the neighbours.

Since an encoder sees the whole sentence at once, MLM teaches BERT deep bidirectional representations from a large unlabeled corpus. BERT was also pretrained with next sentence prediction (NSP: are these two sentences consecutive?), but it turned out not to help much, so most later models dropped it. RoBERTa added dynamic masking, where each text is masked differently at each epoch rather than once before training.

Pages: 943-945, 958 (BERT Pretraining; RoBERTa by Facebook AI, July 2019 (125M to 355M parameters))

### Choices
- Next token prediction: the model predicts the following token at every position using a causal mask, so the targets are simply the inputs shifted by one token.
- Next sentence prediction: the class token's output is used to predict whether two sentences are consecutive, which later work showed to be the main source of BERT's sentence understanding.
+ Masked language modeling: about 15% of the tokens are selected (mostly replaced by a mask token) and the model must predict the originals from the context on both sides.
- Replaced token detection: a small generator swaps some tokens for plausible alternatives and the model must say, for every token, whether it is the original or a replacement.

## 5. Can you name four BERT variants and explain their main benefits?

Here are five popular ones:
- RoBERTa (Facebook AI): better than BERT across the board, mostly thanks to pretraining longer on more data, using dynamic masking (tokens are masked on the fly, differently at each epoch) and dropping next sentence prediction.
- DistilBERT (Hugging Face): about 40% smaller and 60% faster than BERT while keeping about 97% of its performance, great for low-resource devices and low latency. It was distilled from BERT: a small student is trained to reproduce the temperature-softened output probabilities of the large teacher, plus the masked language modeling loss and a loss aligning its final hidden states with the teacher's.
- ALBERT (Google): shares the same weights across all encoder layers and factorizes the embedding matrix (small 128-dimensional embeddings projected up by a linear layer), making it much smaller than BERT, though not faster. Handy when memory is limited. It also replaced next sentence prediction with sentence order prediction (which of two consecutive sentences comes first?), which gave better sentence embeddings.
- ELECTRA (Google): pretrained with replaced token detection: a small generator fills in masked tokens and the main model (the discriminator) must say for every token whether it is the original. It learns from every token, not just the 15% that were masked, so it is more sample-efficient and converges faster.
- DeBERTa (Microsoft): instead of adding absolute positional embeddings at the input, it uses relative positional embeddings inside every attention layer (disentangled attention), beating the state of the art on many understanding tasks. DeBERTaV3 adds ELECTRA-style pretraining.

Pages: 958-964, 966 (RoBERTa by Facebook AI, July 2019 (125M to 355M parameters); DistilBERT by Hugging Face, October 2019 (66M); ALBERT by Google Research, December 2019 (12M–235M); ELECTRA by Google Research, March 2020 (14M–335M); DeBERTa by Microsoft, January 2021 (139M–1.5B))

### Choices
- RoBERTa is smaller and faster thanks to distillation; DistilBERT shares weights across layers; ALBERT detects replaced tokens; ELECTRA trains longer with dynamic masking and no next sentence prediction.
- RoBERTa uses relative positions in every attention layer; DistilBERT factorizes its embedding matrix; ALBERT is distilled from a teacher; ELECTRA drops masking and predicts the next token instead.
+ RoBERTa trains longer with dynamic masking and no next sentence prediction; DistilBERT is distilled to be smaller and faster; ALBERT shares layer weights to save memory; ELECTRA learns from every token by detecting replaced ones.
- RoBERTa shares weights across layers to save memory; DistilBERT learns by detecting replaced tokens; ALBERT is faster because it has fewer layers; ELECTRA is distilled from BERT using soft targets.

## 6. What is the main task used to pretrain GPT and its successors?

Next token prediction (NTP), also called causal language modeling: the model is fed sequences of text from a huge unlabeled corpus and trained to predict the next token at every position. A causal mask ensures that each position can only attend to itself and the tokens before it, so it cannot simply look at the answer.

Figure: next_token_prediction.svg | Next token prediction: the targets are the inputs shifted by one token

For example, given "Happy birthday", the model should output "birthday to": "birthday" after "Happy", and "to" after "birthday". The task is self-supervised, since the targets are just the inputs shifted by one token, and it is simple and efficient: GPT-1 was trained on 512-token sequences sampled from a corpus of books, with no padding or special tokens at all, and every position provides a training signal (masked language modeling only learns from about 15% of the positions).

A model pretrained this way can generate text one token at a time, by appending each predicted token to its input and running again. This is why GPT-2, GPT-3 and today's base large language models are pretrained with NTP before being fine-tuned for chat and instruction following.

Pages: 969, 971, 997-998 (Decoder-Only Transformers; GPT-1 Architecture and Generative Pretraining; Fine-Tuning a Model for Chatting and Following Instructions Using SFT and RLHF)

### Choices
- Masked language modeling: about 15% of the tokens are hidden and the model predicts them from the context on both sides, with the loss computed only on the hidden positions.
- Masked span corruption: contiguous spans of the input are hidden and a decoder must generate the missing text, given an encoder's representation of the corrupted input.
- Supervised fine-tuning on instruction and response pairs, with the loss computed only on the response tokens so that the model learns to answer rather than to imitate prompts.
+ Next token prediction: with a causal mask, the model predicts the following token at every position, so the targets are just the inputs shifted by one token.

## 7. The generate() method has many arguments, including do_sample, top_k, top_p, temperature, and num_beams. What do these five arguments do?

They control how the next token is chosen from the model's estimated probabilities.
- do_sample: by default (False), generation uses greedy decoding, always picking the most likely next token. That suits structured outputs or question answering, but for creative writing it often makes the model repeat itself in a loop. With do_sample=True, each token is drawn at random according to the estimated probabilities.
- temperature (default 1): the logits are divided by the temperature before the softmax. Below 1, the distribution sharpens and the output becomes more predictable (near 0, sampling approaches greedy decoding); above 1, it flattens and the output becomes more diverse, eventually incoherent.
- top_k: only sample from the k most likely next tokens.
- top_p (nucleus sampling): only sample from the smallest set of most likely tokens whose total probability is at least top_p.
- num_beams: the beam width for beam search (default 1, meaning no beam search). Beam search keeps the num_beams most likely partial sequences, extends each by one token at every step and keeps the best ones, so an early mistake can still be corrected.

Figure: top_k_vs_top_p.svg | Top-p adapts to the shape of the distribution; top-k always keeps the same number of tokens

Top-p is often preferred to top-k because it adapts: after "The capital city of France is", the set contains essentially just "Paris", while after "My favorite city is", it includes many plausible cities. Top-k would sometimes allow bad tokens in the first case and exclude good ones in the second. Note that temperature, top_k and top_p only have an effect when sampling.

Pages: 878, 904, 979-981 (Generating Fake Shakespearean Text; Beam Search; Using GPT-2 to Generate Text)

### Choices
+ do_sample switches from greedy decoding to random sampling; temperature divides the logits (lower is more predictable); top_k keeps the k likeliest tokens; top_p keeps the smallest set reaching that total probability; num_beams sets the beam width.
- do_sample switches from beam search to greedy decoding; temperature multiplies the logits (lower is more diverse); top_k keeps the k likeliest tokens; top_p drops tokens above that probability; num_beams sets how many answers are returned.
- do_sample switches from greedy decoding to random sampling; temperature divides the logits (higher is more predictable); top_p keeps the p likeliest tokens; top_k keeps the smallest set reaching a total probability of k; num_beams sets the beam width.
- do_sample turns on dropout at inference; temperature rescales the output probabilities after the softmax; top_k and top_p limit how many tokens are generated; num_beams sets the number of attention heads used for decoding.

## 8. What is prompt engineering? Can you describe five prompt engineering techniques?

Prompt engineering is the art of crafting and tweaking a prompt until the model reliably behaves the way you want. Large language models are very sensitive to phrasing, so it is worth experimenting, even programmatically, by evaluating many prompt variants. Five techniques:
1. Clear, well-framed instructions: add context, give the model a persona to imitate (e.g., "You are a friendly real-estate expert"), specify the output format and style, and list pitfalls to avoid.
2. Few-shot prompting (in-context learning): include a few solved examples of the task in the prompt, such as "Capital city of France = Paris" before asking about another country, so the model infers the task and the expected format without any weight update.
3. Prompt chaining: break a complex task into subtasks with one prompt each, feeding each output into the next prompt (write a lesson outline, then check and complete it, then write the lesson from it).
4. Chain-of-thought prompting: ask the model to reason step by step, or show it step-by-step example answers, rather than jumping to the first answer that comes to mind. For more reliability, run it several times and keep the most frequent answer (self-consistency). Tree-of-thoughts goes further by generating several candidate steps, evaluating them and exploring the most promising branch, with backtracking, at a high cost.
5. Retrieval augmented generation (RAG): retrieve relevant, reliable information (from a database or a search engine) and inject it into the prompt, which greatly reduces hallucinations, meaning convincing but false statements.

Other options include automatic prompt optimization (e.g., prompt tuning, where a few learned embeddings are prepended to the inputs), multi-agent debate, self-critique and refinement, and having one model write prompts for another.

Pages: 981-982, 990, 995-997 (Using GPT-2 for Question Answering; Turning a Large Language Model into a Chatbot)

### Choices
- Fine-tuning the model's weights on a small set of prompts; techniques include supervised fine-tuning, loss masking, direct preference optimization, adapters and distillation from a larger model.
+ Tweaking the prompt until the model reliably behaves as wanted; techniques include clear instructions with a persona, few-shot examples, prompt chaining, step-by-step (chain-of-thought) reasoning and retrieval augmented generation.
- Constraining the tokens the model may sample so that its output follows a grammar; techniques include greedy decoding, beam search, top-k sampling, nucleus sampling and a low temperature.
- Tweaking the prompt until the model reliably behaves as wanted; techniques include masked language modeling, next sentence prediction, dynamic masking, replaced token detection and sentence order prediction.

## 9. What are the main steps to build a chatbot, starting from a pretrained decoder-only model?

A model that was only pretrained with next token prediction (a base model) completes text; it doesn't answer. Asked to list places to visit in Paris, it just continues the question. Turning it into a chatbot takes two fine-tuning steps, then deployment.
1. Supervised fine-tuning (SFT): fine-tune the base model on a curated dataset of instructions and responses, conversations, question/answer pairs, code and math problems with solutions, role-play, and safety-aligned answers (declining to explain how to rob a bank). This is ordinary next token prediction, usually with loss masking: the loss is computed only on the answer tokens, so the model improves its answers instead of learning to mimic user prompts. Multi-turn conversations with role tags (such as "User:" and "Assistant:") teach it to hold a conversation.
2. Fine-tuning with human feedback: human raters compare or rank the model's answers, and the model is fine-tuned to produce the preferred ones. Reinforcement learning from human feedback (RLHF) trains a reward model on these preferences, then optimizes the language model with a reinforcement learning algorithm (proximal policy optimization) while keeping it close to the original model. Direct preference optimization (DPO) is a simpler, more stable alternative that trains directly on (prompt, chosen answer, rejected answer) triplets against a frozen reference model.
3. Deployment in a full chatbot system: the model is wrapped with an orchestrator that keeps the conversation as context and coordinates tools such as a calculator, web search, retrieval augmented generation or long-term memory.

Alternatively, skip the fine-tuning by starting from a model that is already fine-tuned for chat (e.g., Mistral-7B-Instruct).

Pages: 1000-1001, 1006-1007, 1010-1011 (Fine-Tuning a Model for Chatting and Following Instructions Using SFT and RLHF; Direct Preference Optimization (DPO); Fine-Tuning a Model Using the TRL Library; From a Chatbot Model to a Full Chatbot System)

### Choices
- Pretrain again with masked language modeling on conversations, then add a classification head on the class token to pick the best answer, then deploy it behind an orchestrator.
- Fine-tune on human preference rankings first (with RLHF or DPO), then run supervised fine-tuning on raw web text to restore fluency, then deploy the model behind an orchestrator with tools.
+ Supervised fine-tuning on curated conversations and instructions (next token prediction, loss on the answers), then fine-tuning on human preferences (RLHF or DPO), then deployment in a system with an orchestrator and tools.
- Distill the base model into a smaller student using soft targets, then freeze it and train adapters with next sentence prediction, then deploy it with a retrieval system for facts.

## 10. How can a chatbot use tools like a calculator or web search?

Through an orchestrator, the component of the chatbot system that sits between the user and the model and coordinates the tools. The model itself only reads and writes text, so every tool call is ultimately text going into or coming out of the prompt. There are two main approaches:
- The orchestrator decides: it detects a math expression in the user's prompt, evaluates it with a calculator, and adds the result to the prompt (e.g., "System: Calculator result = 42") before calling the model, which then only has to phrase the answer. If the user mentions a URL, it can fetch the page and inject its text, a summary of it, or just its most relevant chunks, found by comparing each chunk's embedding with the prompt's embedding.
- The model decides (tool augmentation, also called function calling): the model is fine-tuned to emit a special tool invocation when needed, such as "[calculator_tool] 525.6 × 315 / 3942 [/calculator_tool]" or "[search_tool] What is the population of Ottawa? [/search_tool]". The orchestrator detects it and runs the tool. It can then substitute the result directly into the model's output, or feed it back to the model for a final answer: that costs an extra call, but the model gets to see the result, so it can comment on it and cite its sources.

The same pattern covers retrieval augmented generation over private data, long-term memory (facts stored in a database and injected at the start of later conversations), code interpreters and other tools.

Pages: 1011-1013, 1015 (From a Chatbot Model to a Full Chatbot System; Model Context Protocol)

### Choices
- The model's weights are updated after each tool call, so that the result of the calculation or the search becomes part of what the model knows for the rest of the conversation.
- The tool is added as an extra attention head: its numeric output is concatenated with the other heads' outputs, so the model reads the result directly without any change to the prompt.
+ An orchestrator runs the tool, either when it spots the need in the user's prompt or when the fine-tuned model emits a tool invocation, and puts the result into the prompt or the answer.
- The model is pretrained on calculator and search-engine logs with masked language modeling, so it can reproduce exact results from memory without calling anything at inference time.
