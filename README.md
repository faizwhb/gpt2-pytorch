# GPT-2 from scratch in PyTorch

GPT-2 implemented from scratch, trained on TinyStories, and verified against Hugging Face's implementation.

**Contents:** [Overview](#overview) · [Architecture](#architecture) · [Training on TinyStories](#training-on-tinystories) · [Comparison with the Hugging Face implementation](#comparison-with-the-hugging-face-implementation) · [Code overview](#code-overview) · [Next steps](#next-steps)

---

## Overview

The goal is to understand how a GPT-style language model works by building every part of it: the model, the training loop, evaluation and inference. That decides how the code is written:

- **Plain PyTorch for everything that matters.** The model and training loop use only `torch.nn` and `torch.optim`, with no `transformers` model classes, Lightning or Accelerate.
- **Readable over fast.** Attention is written out by hand as a few lines of tensor operations. There is no flash attention, `torch.compile` or KV cache, so every step is visible in the code.
- **Hugging Face only around the edges.** `datasets` and `huggingface_hub` download and tokenize the data, and the GPT-2 tokenizer turns text into ids. Hugging Face's GPT-2 also serves as a reference implementation to check against; it's never used for training.
- **Vanilla GPT-2 by default, configurable on purpose.** Learned absolute position embeddings, multi-head attention, GELU MLP, pre-LayerNorm and tied embeddings. Depth, width, heads, MLP size, activation, positional embedding and the optimizer can all be changed from a config file, for experiments.

**Results so far:**
- **The architecture is exactly GPT-2.** OpenAI's GPT-2 weights load into this model and reproduce Hugging Face's outputs to within float32 rounding ([details](#comparison-with-the-hugging-face-implementation)).
- **A 30M-parameter model trained from scratch writes coherent children's stories.** After 2 hours on a laptop GPU it reaches a val loss of 1.355, a perplexity of 3.88, and 64% next-token accuracy on TinyStories ([details](#training-on-tinystories)).
- **Tools to look inside the model.** A walk through a real story compares the model's guesses with the true next tokens. A simulation shows where the model's own continuation drifts from the ground truth.

Design decisions and progress against the original plan are recorded in [PLAN.md](PLAN.md).

---

## Architecture

The figures below zoom in one level at a time: the whole model, one block, the attention inside a block, then the layers at both ends: how token ids become vectors and back, a worked example, the position embeddings, where each layer attends, and which words a prediction depends on.

**Notation** used in the figures and the code (`B, T, C = x.shape` in the attention module):

| Symbol | Meaning | Config field | Our value (`tiny`) |
|---|---|---|---|
| B | batch size | `train.batch_size` | 32 |
| T | sequence length | `model.seq_len` | 256 |
| C | width: size of each token's vector | `model.n_embd` | 384 |
| N | number of transformer blocks | `model.n_layer` | 6 |
| nh | attention heads per block | `model.n_head` | 6 |
| hd | size of each head, C / nh | (derived) | 64 |
| V | vocabulary size | `model.vocab_size` | 50,257 |

### Figure 1: overview

![GPT-2 architecture overview: the embeddings start the residual stream; N transformer blocks each read the stream and add their update back to it; then a final LayerNorm and the output head, which shares its weights with the token embedding, produce logits](artifacts/architecture_overview.svg)

- **Residual stream:** a `(B, T, C)` tensor, one C-dimensional vector per token, runs from the embeddings straight to the output.
- **Blocks:** each block reads the stream and **adds** its update back (`x = x + Δ(x)`); it never replaces it. Block 2 therefore sees the embeddings plus block 1's update, and so on, and the output head sees the sum of everything. These additions are the residual connections. They also give gradients a direct path back to every layer, which is what makes deep stacks trainable.
- **Output head:** after the last block, a final LayerNorm and the output head turn each vector into V scores (logits).
- **Shared input and output embedding:** the model has **one** V × C matrix, `wte`, used at both ends. The input looks up a token's vector in it (row *id*). The output scores every token against it (`logits = h · wteᵀ`). In code the output layer doesn't have its own weight: `self.lm_head.weight = self.wte.weight`. This is called weight tying, and GPT-2 does it too. It saves V × C parameters: without it `tiny` would have 49.3M instead of 30.0M. It's on by default and can be turned off with `model.tie_embeddings=false`.
- **In code:** `GPT` in [gpt/model/gpt.py](gpt/model/gpt.py). `forward` is the loop `for block in self.blocks: x = block(x)`.

### Figure 2: one transformer block

![One transformer block: LayerNorm then multi-head attention, added to the residual stream; then LayerNorm then the MLP, added to the residual stream](artifacts/transformer_block.svg)

- **Two sublayers:** a block's update Δ is two residual additions in a row: first **attention**, where tokens exchange information, then the **MLP**, where each token is processed on its own.
- **Pre-LayerNorm:** each sublayer normalizes its input first (`ln_1`, `ln_2`), while the stream itself is never normalized inside the block. This is the layout GPT-2 introduced, and it trains more stably than the original Transformer's norm-after-add.
- **MLP:** widens each vector to 4C, applies GELU, and projects back to C.
- **In code:** `Block` in [gpt/model/gpt.py](gpt/model/gpt.py) (its `forward` is exactly the two lines on the left of the figure), `MLP` in [gpt/model/mlp.py](gpt/model/mlp.py).

### Figure 3: multi-head causal self-attention

![Multi-head causal self-attention: one linear layer produces Q, K and V; each is split into heads; scores Q Kᵀ / √hd are masked so position i only sees positions up to i, softmaxed, used to mix the values; heads are merged and projected back to C](artifacts/attention.svg)

1. **Q, K and V:** one `Linear(C, 3C)` produces queries, keys and values for every token, which are split into `nh` heads of size `hd = C / nh`.
2. **Scores:** each head compares every query with every key (`Q Kᵀ / √hd`, a `T × T` matrix per head). Dividing by `√hd` keeps the scores in a range where softmax still spreads attention over several tokens.
3. **Causal mask:** it sets scores for *future* positions to −∞, so after the softmax they get weight 0. This is what makes it a language model: position *i* can't peek at token *i+1*.
4. **Mix and merge:** each position's output is a weighted average of the value vectors it can see. The heads are concatenated back to C and mixed by `c_proj`.
5. **In code:** [gpt/model/attention.py](gpt/model/attention.py), written out by hand: about 15 lines of tensor operations, with no fused kernels.

### Figure 4: token ids ↔ vectors, one matrix used both ways

![The input multiplies a one-hot vector by the V × C matrix wte, which picks out the token's row; the output multiplies the hidden state by wte transposed, giving one logit per token, the dot product with each token's vector](artifacts/embedding_matrix.svg)

- **Input:** a token id is equivalent to a one-hot vector of length V, with a 1 at position *id*. Multiplying it by `wte (V × C)` picks out row *id*, so an embedding is just a lookup. The code does the lookup directly (`self.wte(idx)`) instead of the multiplication.
- **Output:** the final hidden state `h (1 × C)` times `wteᵀ (C × V)` gives V logits, where `logit[v] = h · wte[v]`. The token whose own vector `h` points along scores highest.
- **One matrix:** both directions use the same `wte`, transposed at the output. This is the shared input/output embedding from figure 1.

### Figure 5: input and output layers, a worked example

![Input: the text is tokenized into ids, each id selects a row of the token-embedding table, the row for its position is added from the position table, giving one vector per token. Output: the last hidden state is multiplied with the transposed token-embedding table to get one logit per vocabulary token, softmax turns them into probabilities, and the next token is picked](artifacts/input_output.svg)

- **In:** an embedding is a **table lookup**. Token id 640 (" time") selects row 640 of the V × C `wte` table, and position 3 selects row 3 of the T × C `wpe` table. Their sum is that token's input vector.
- **Out:** the output layer runs the same table **in reverse**. The score (logit) for token *v* is the dot product of the final hidden state with row *v* of `wte`, so a token scores high when the hidden state points in the same direction as that token's embedding.
- **Probabilities:** softmax turns the V logits into probabilities. In this real example from the trained `tiny` model, "Once upon a time" is followed by "," with probability 0.934.
- **In code:** `GPT.forward` and `GPT.generate` in [gpt/model/gpt.py](gpt/model/gpt.py), `PositionalEmbedding` in [gpt/model/embeddings.py](gpt/model/embeddings.py).

### Figure 6: positional embeddings

Attention weighs tokens by how well their content matches; it has no notion of order of its own. So each position *t* gets a vector `wpe[t]`, added to the token's vector: `x = wte[id] + wpe[t]`. The same word then enters the model differently at different positions.

![Cosine similarity between position vectors: before training all pairs are unrelated; after training, nearby positions are similar and distant positions opposite; the sinusoidal table, for reference, is most similar along the diagonal and stays positive](artifacts/position_similarity.svg)

- **Before training (left):** `wpe` is random, so every pair of positions is unrelated, with similarity ≈ 0.
- **After training (middle):** neighboring positions are similar (cosine similarity 0.81 at distance 1, 0.46 at 50) and distant ones opposite (−0.32 at 200). The model learned that positions are ordered without ever being told.
- **Two options** (`model.pos_emb`): `learned`, a trainable T × C table (the default, as in GPT-2), or `sinusoidal`, a fixed formula with no parameters (right, for reference).
- **In code:** `PositionalEmbedding` in [gpt/model/embeddings.py](gpt/model/embeddings.py).

### Figure 7: how far back each layer attends

![One histogram per layer of how many tokens back each prediction needs to cover 90% of its attention: layer 2 is a narrow spike around 12 tokens, layers 3 and 4 wider, layers 5 and 6 spread from about 26 to 140 tokens, and layer 1 sits near the far end](artifacts/attention_by_layer.svg)

- **What's measured:** on validation text, for every token that predicts the next one (t − 1 → t), how many tokens back cover 90% of its attention, averaged over heads. That's its reach, and each layer gets one histogram of it over 8,192 predictions. The context length is T = 256, and each of these predictions has 128–255 tokens before it.
- **Sliding window:** layer 2's reach is nearly fixed. Its median is 12 tokens, only 7% of the tokens it could see, and 80% of predictions fall within 9–18.
- **As far as needed:** layers 5 and 6 reach anywhere from about 26 to 140 tokens (median about 85, 45% of their context), depending on the text. Layer 1 always spreads over most of the context (median 150 tokens, 78%).

### Figure 8: which words matter for the next word

![Two sentences, each run as the original and as perturbed copies with one earlier word replaced by "it": replacing the verb or the noun collapses the probability of the correct next word, while replacing other words leaves it unchanged](artifacts/word_importance.svg)

- **The experiment:** for each sentence, make perturbed copies that each replace one earlier word with "it", run the model on each, and compare p(correct word) with the original. Here p is the softmax over the scores `h · wte[v]` of all V tokens (figure 4), and `h` is the model's final vector at the last word.
- **The verb and the noun carry the prediction:**
  - Replacing "pet" drops p(dog) from 99% to 0.4%, and the model guesses "next" instead.
  - Replacing "dog" drops it to 28%: the model still expects an animal but isn't sure which.
  - "picked" (→ <0.1%) and "key" (→ 4%) behave the same way.
- **Other words don't matter:** perturbing "park", "big", "garden" or "shiny" leaves the prediction at 98–100%.
- **Inside the model:** the last layer's contribution to the correct word's score comes almost entirely from the noun, while the verb's influence arrives through the local layers 2 and 3, where the predicting word gives it 24–36% of its attention.

---

## Training on TinyStories

### Data

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) is a dataset of short, synthetic children's stories in simple English. Its narrow domain lets a small model learn to write coherent text in a few hours on one GPU, so it's quick to tell whether training works.

- **Version:** TinyStories **V2** (the GPT-4-generated subset). The default V1 split was ruled out because ~5.6% of its stories contain garbled characters (`â€œ` instead of `"`); V2 has none.
- **Size after tokenizing** with GPT-2's tokenizer (about 4 characters per token):

  | Split | Stories | Tokens |
  |---|---|---|
  | train | 2,717,495 | 541.5M |
  | val | 27,630 | 5.5M |

- **Format:** `scripts/prepare_data.py` writes each split as one flat stream of `uint16` token ids, with an end-of-text token after every story. Training samples random 256-token windows from that stream, so a window can start mid-story or span two stories.

### Setup

| | `tiny` config ([configs/tiny.yaml](configs/tiny.yaml)) |
|---|---|
| Model | 6 blocks, 6 heads, width 384, context 256 → **30.0M parameters** (19.3M of them in the 50,257 × 384 token-embedding table) |
| Batch | 32 sequences × 4 gradient-accumulation steps × 256 tokens = 32,768 tokens per optimizer step |
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 0.1 on matrices only, gradient clipping at 1.0 |
| Learning rate | 500 warmup steps to 1e-3, then cosine decay to 1e-4 |
| Length | 10,000 steps = 328M tokens, about 0.6 of a pass over the training data |
| Precision and hardware | bf16 autocast on an RTX 4070 Laptop GPU (8 GB), ~44–50k tokens/s, **2h11m** in total |

### Results

| Step | Val loss | Val perplexity | Val bits/byte | Next-token accuracy |
|---|---|---|---|---|
| 0 | 10.89 | 53,580 | 3.88 | 0.0% |
| 1,000 | 1.90 | 6.71 | 0.68 | 54.6% |
| 3,000 | 1.58 | 4.87 | 0.56 | 59.9% |
| 6,000 | 1.44 | 4.24 | 0.52 | 62.6% |
| 9,999 | **1.355** | **3.88** | **0.484** | **64.3%** |

![Training curves of the tiny run: loss, bits per byte, next-token accuracy and learning rate against tokens seen](artifacts/training_curves_tiny.png)

- **Loss:** it falls from 10.9 (a uniform guess over 50,257 tokens) to 2.0 within the first ~25M tokens. After that it improves slowly and steadily to 1.355 as the learning rate decays.
- **Train vs. val:** the train (dashed) and val (solid) curves lie on top of each other the whole way, so there's no overfitting. That's expected, since no token is seen more than about once.
- **The metrics** are all views of the same loss: perplexity is `exp(loss)`, and bits per byte is the loss per byte of text rather than per token, which makes it comparable across tokenizers.

A sample from the final checkpoint (prompt "Once upon a time"):

> Once upon a time, there was a thoughtful little girl named Sue. Sue loved to help her mom in the kitchen. One day, Sue's mom asked her to wash a plate for her. Sue was very excited and ran to get the plate. […] The cookie fell too and broke in the middle. Sue was very sad and said, "I'm sorry, Mom."

The grammar and story structure are right; what's still weak is keeping the plot consistent over longer stretches.

### Looking inside the predictions

**Walk through a story.** `scripts/inference.py --mode walk` takes a validation story and, at each position, shows the model's top guesses next to the true next token, with the probability and rank it gave the true token (`*` = the true token was its top guess):

```
 pos |    prefix (last 25 chars) | target       | p(target) |  rank | top-3 predictions
  10 | e was a unique bird named |  Bob         |     0.377 |    1* |  Bob:0.38   Blue:0.18   Tim:0.09
  15 | d named Bob. Bob loved to |  race        |     0.002 |   48  |  fly:0.29   sing:0.14   soar:0.11
  37 | squirrel, "Do you want to |  race        |     0.992 |    1* |  race:0.99   play:0.00   see:0.00
tokens: 44  loss: 0.7462  ppl: 2.1089  top1_acc: 0.8182  top3_acc: 0.9318
```

The model is nearly certain of stock phrases and of words it has already seen in the story ("race" at position 37, after "loved to race" earlier). It misses genuinely surprising content words ("race" at position 15).

**Teacher-forced vs. free-running.** `scripts/simulate.py` runs two walks from the same true prompt:
- **Teacher-forced:** at every step the model sees the *true* prefix. This is what the training loss measures.
- **Free-running:** the model continues from its *own* guesses, as in generation.

```
GROUND TRUTH:    ...a unique bird[ named Bob. Bob loved to race with his friends. One day, he asked his friend, Sam the squirrel, ...]
TEACHER-FORCED:  ...a unique bird[ named Bobo Bob loved to fly with his friends. They day, Bob saw his friend, a the squirrel, ...]
FREE-RUNNING:    ...a unique bird[ named Bobo. Bobo loved to fly high in the sky. One day, Bobo saw a big tree with a lot of fruit. He]

teacher-forced: 80% of 30 guesses correct | loss 0.785 | ppl 2.19
free-running:   matched the ground truth for 2 tokens before diverging | 7% of positions match overall
```

80% of the teacher-forced guesses are right, but one wrong token ("Bob" + "o") sends the free-running walk into a different story of its own, which is still coherent. A low training loss means good next-token guesses given the true text, not that the model will reproduce that text.

### Reproduce

```bash
python scripts/prepare_data.py                        # ~10 min: download + tokenize → data/tinystories/
python scripts/train.py --config tiny                 # ~2 h → out/tiny/ckpt.pt, log.csv
python scripts/plot.py out/tiny --png artifacts/training_curves_tiny.png
python scripts/inference.py --mode generate --prompt "Once upon a time"
python scripts/simulate.py --seed 0 --prompt_tokens 10 --steps 30
```

---

## Comparison with the Hugging Face implementation

### Parity check: same weights, same outputs

This check tests the *code*, not a training run; no training is involved. `python scripts/check_hf_parity.py` loads OpenAI's published GPT-2 (124M) weights into two implementations, this project's `GPT` class and Hugging Face's `GPT2LMHeadModel`, and feeds both the same text:

| Check | Result |
|---|---|
| Parameters | 124,439,808 in both |
| Max \|logit difference\| (3 texts: story, facts, code) | 6.1e-5 to 1.7e-4, i.e. float32 rounding (tolerance 1e-3) |
| Top-1 prediction agreement | 100% of positions |
| Loss on each text | identical to 4 decimals (e.g. 2.6726 vs 2.6726) |
| Greedy generation, 30 tokens | identical |

Same weights and same input giving the same outputs means the hand-written model computes exactly what GPT-2 computes: the same embeddings, attention, MLP, LayerNorm placement and weight tying.

The converter is [gpt/model/pretrained.py](gpt/model/pretrained.py). Apart from renaming parameters, its one real job is a transpose: Hugging Face stores the attention and MLP matrices as `Conv1D` with shape `(in, out)`, while `nn.Linear` uses `(out, in)`. [tests/test_pretrained.py](tests/test_pretrained.py) runs the same comparison on a small random model, so it works without downloading anything.

### `tiny` vs. OpenAI's GPT-2 on TinyStories

Both models scored on the same TinyStories validation windows (50 batches × 32 × 256 tokens):

| Model | Params | Trained on | Val loss | Val perplexity | Bits/byte | Next-token accuracy |
|---|---|---|---|---|---|---|
| `tiny` (this project) | 30M | TinyStories only (328M tokens) | **1.352** | **3.87** | **0.482** | **64.5%** |
| GPT-2 (OpenAI) | 124M | WebText, ~40 GB of web pages; no TinyStories | 2.618 | 13.70 | 0.934 | 43.7% |

This is **not** a same-data comparison: each model was trained on different text. The 4× smaller `tiny` model wins because it specialized in children's stories. GPT-2 knows far more about the world and would easily win on ordinary web text. A same-data comparison, training the 124M `gpt2` config on TinyStories, is in the [next steps](#next-steps).

### The same story through both models

`scripts/simulate.py` accepts `--ckpt hf:gpt2`, which runs OpenAI's GPT-2 through this project's own model class. Here is the story from [Looking inside the predictions](#looking-inside-the-predictions), with the same 10-token prompt given to both models:

```bash
python scripts/simulate.py --seed 0 --prompt_tokens 10 --steps 30                   # tiny
python scripts/simulate.py --seed 0 --prompt_tokens 10 --steps 30 --ckpt hf:gpt2    # OpenAI GPT-2
```

| | `tiny` (30M, TinyStories) | GPT-2 (124M, WebText) |
|---|---|---|
| Teacher-forced: correct next-token guesses | **80%** of 30 | 47% of 30 |
| Teacher-forced: loss on this story | **0.785** (perplexity 2.19) | 2.832 (perplexity 16.98) |
| Free-running: tokens matching the ground truth before diverging | 2 | 0 |

The prompt is "Once upon a time, there was a unique bird", and the predicted part is in brackets:

```
GROUND TRUTH           …a unique bird[ named Bob. Bob loved to race with his friends. One day, he asked his friend, Sam the squirrel, "Do you want to race with]

tiny, teacher-forced   …a unique bird[ named Bobo Bob loved to fly with his friends. They day, Bob saw his friend, a the squirrel, "Do you want to race with]
GPT-2, teacher-forced  …a unique bird[ that ". He was to fly, his friends and He day, Bob was his friend, ", bird, toWhat you want to go with]

tiny, free-running     …a unique bird[ named Bobo. Bobo loved to fly high in the sky. One day, Bobo saw a big tree with a lot of fruit. He]
GPT-2, free-running    …a unique bird[ that was able to fly through the air. It was called the "Flying Bird". ⏎⏎ The Flying Bird was a bird that was able to fly]
```

- **Teacher-forced:** `tiny` knows how these stories go. It expects "named" after "a unique bird" and then a name, and predicts "race" once racing has been mentioned. GPT-2's guesses fit web text better than children's stories ("that …"), so it gets fewer right.
- **Free-running:** both continue fluently, but in their own styles. `tiny` writes a TinyStories-style plot ("One day, Bobo saw…"). GPT-2 writes like an encyclopedia entry ("It was called the "Flying Bird"") and starts repeating itself, a common failure of greedy decoding.
- **Takeaway:** the loss gap from the table above shows up directly in the text each model produces.

---

## Code overview

### Quickstart

Run everything from the repo root.

```bash
# Environment: Python 3.12 with the pinned packages
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # pick the torch build for your CUDA version (see the file)

# Data, training, inspection: see "Training on TinyStories" above
python scripts/prepare_data.py
python scripts/train.py --config tiny

# Check the model against Hugging Face's GPT-2 (downloads ~550 MB once)
python scripts/check_hf_parity.py

# Tests (~2 min, CPU)
python -m unittest discover -s tests -t .
```

### Layout

```
gpt2-pytorch/
├── gpt/                        # the library
│   ├── config.py               # experiment config: Config = model + optim + train; YAML loading and overrides
│   ├── model/
│   │   ├── config.py           # GPTConfig: the architecture hyperparameters
│   │   ├── embeddings.py       # positional embeddings (learned table, or fixed sinusoidal)
│   │   ├── attention.py        # CausalSelfAttention (hand-written multi-head attention)
│   │   ├── mlp.py              # MLP (Linear → activation → Linear)
│   │   ├── gpt.py              # Block (pre-LayerNorm) and GPT (embeddings → blocks → logits, generate)
│   │   └── pretrained.py       # load OpenAI's GPT-2 weights (via Hugging Face) into GPT
│   ├── data/
│   │   ├── tokenizer.py        # GPT-2 tokenizer (HF), byte length of each token (for bits-per-byte)
│   │   ├── prepare.py          # TinyStories V2 → tokenized train.bin / val.bin
│   │   └── loader.py           # TokenLoader (random training windows), random_story
│   ├── training/
│   │   ├── loss.py             # next-token cross-entropy
│   │   ├── optim.py            # optimizer (adamw / adam / sgd) and LR schedule
│   │   ├── checkpoint.py       # save / load checkpoints
│   │   └── trainer.py          # the training loop: train(cfg)
│   ├── metrics.py              # perplexity, bits/token, bits/byte, accuracy, evaluate()
│   ├── inference.py            # GPTInference: generate, teacher_forced, simulate
│   └── plotting.py             # training curves → self-contained HTML report
├── scripts/                    # command-line entry points (thin wrappers around gpt/)
├── configs/                    # one YAML file per experiment: tiny.yaml (every option, commented), gpt2.yaml
├── tests/                      # unittest suite, CPU only
├── artifacts/                  # generated images kept in the repo: training curves, architecture diagrams
├── data/tinystories/           # generated, not in git: train.bin, val.bin
└── out/                        # generated, not in git: <run>/ckpt.pt, log.csv, config.yaml
```

### How the pieces connect

```
prepare_data.py ─► gpt.data.prepare ─► data/tinystories/{train,val}.bin
                                                 │
train.py ─► gpt.config.load_config(configs/*.yaml + overrides) ─► Config
              │
              └─► gpt.training.trainer.train(cfg)
                    ├─ gpt.model.GPT(cfg.model)
                    ├─ gpt.data.TokenLoader(…, cfg.model.seq_len) ◄── .bin files
                    ├─ gpt.training.optim (optimizer + LR schedule from cfg.optim)
                    ├─ gpt.training.loss.lm_loss, gpt.metrics.evaluate
                    └─► out/<run>/ckpt.pt, log.csv, config.yaml   (gpt.training.checkpoint)
                                     │
inference.py / simulate.py ─► gpt.inference.GPTInference.from_checkpoint
```

### Configuration

Each experiment is one YAML file in [configs/](configs/) with three sections:
- **`model`:** the architecture
- **`optim`:** the optimizer and LR schedule
- **`train`:** data, batch size, run length and logging

[configs/tiny.yaml](configs/tiny.yaml) lists every option with a comment. Options left out of a file take the defaults in [gpt/config.py](gpt/config.py) and [gpt/model/config.py](gpt/model/config.py). Any option can be overridden on the command line as `section.key=value`:

```bash
# deeper and wider (n_head must divide n_embd)
python scripts/train.py --config tiny model.n_layer=8 model.n_embd=512 model.n_head=8 train.out_dir=out/tiny_8L

# architecture variants
python scripts/train.py --config tiny model.pos_emb=sinusoidal model.activation=relu model.tie_embeddings=false \
    train.out_dir=out/tiny_variant

# a different optimizer and schedule
python scripts/train.py --config tiny optim.name=sgd optim.lr=0.05 optim.schedule=linear train.out_dir=out/tiny_sgd

# check the resolved config and parameter count without training
python scripts/train.py --config tiny model.n_layer=12 --dry_run
```

| Section | Options |
|---|---|
| `model` | `seq_len`, `vocab_size`, `n_layer`, `n_head`, `n_embd`, `mlp_ratio`, `activation` (gelu \| relu), `dropout`, `bias`, `tie_embeddings`, `pos_emb` (learned \| sinusoidal) |
| `optim` | `name` (adamw \| adam \| sgd), `lr`, `min_lr`, `schedule` (cosine \| linear \| constant), `warmup_steps`, `weight_decay`, `beta1`, `beta2`, `eps`, `momentum` (sgd), `grad_clip` (0 = off) |
| `train` | `data_dir`, `out_dir`, `init_from` (scratch \| resume), `overwrite`, `batch_size`, `grad_accum_steps`, `max_steps`, `log_interval`, `eval_interval`, `eval_batches`, `sample_interval`, `sample_prompt`, `seed`, `device` |

- **Validation:** mistakes fail before training starts, with a message saying what's wrong: an unknown option (`model.n_layers`), a wrong type (`model.n_layer=abc`), an invalid choice (`optim.name=lion`), or `n_head` not dividing `n_embd`.
- **Reproducibility:** each run saves its resolved config to `out/<run>/config.yaml`, and the full config is also stored in `ckpt.pt`.

| Config | Layers / heads / dim | Context | Params | Micro-batch × accumulation steps | Tokens per optimizer step | Measured speed |
|---|---|---|---|---|---|---|
| `tiny` | 6 / 6 / 384 | 256 | 30.0M | 32 × 4 | 32,768 | ~49k tok/s |
| `gpt2` | 12 / 12 / 768 | 256 | 123.9M | 16 × 32 | 131,072 | ~15k tok/s |

GPT-2 small itself has 124.4M parameters. The difference is the position table: 1024 rows there, 256 here.

### Scripts

| Script | What it does | Writes |
|---|---|---|
| [scripts/prepare_data.py](scripts/prepare_data.py) | Downloads TinyStories V2, tokenizes it with GPT-2 BPE (EOS after each story), writes flat `uint16` token files | `data/tinystories/train.bin`, `val.bin` |
| [scripts/train.py](scripts/train.py) | Trains from a config (`--config tiny`, plus overrides); evaluates, samples and checkpoints as it goes | `out/<run>/ckpt.pt`, `log.csv`, `config.yaml` |
| [scripts/inference.py](scripts/inference.py) | Loads a checkpoint; generates text (`--mode generate`), or walks through a real story comparing predictions with the true next tokens (`--mode walk`) | nothing (prints to stdout) |
| [scripts/simulate.py](scripts/simulate.py) | Teacher-forced and free-running walks from the same true prompt, next to the ground truth; `--interactive` steps one token per Enter key | nothing (prints to stdout) |
| [scripts/plot.py](scripts/plot.py) | Training curves from one or more runs' `log.csv` | `out/training_curves.html`; with `--png`, a static image |
| [scripts/check_hf_parity.py](scripts/check_hf_parity.py) | Loads OpenAI's GPT-2 into `GPT` and compares logits, predictions, loss and greedy generation with Hugging Face | nothing (prints PASS/FAIL; exits non-zero on mismatch) |
| [scripts/draw_diagrams.py](scripts/draw_diagrams.py) | Draws the eight architecture figures (figures 6–8 read the trained model from `out/tiny/ckpt.pt`) | `artifacts/*.svg` |

Useful options:
- **`train.py`:** `--config` (a name in `configs/` or a path), `--dry_run`, then any number of `section.key=value` overrides. Resume an interrupted run with `train.init_from=resume`. A scratch run refuses to overwrite an existing `ckpt.pt` unless you pass `train.overwrite=true`.
- **`inference.py` / `simulate.py`:** `--ckpt` (a checkpoint path, or `hf:gpt2` / `hf:gpt2-medium` / `-large` / `-xl`), `--text` for your own ground-truth text instead of a random validation story, `--seed` to pick the story, `--device cpu`.
- **`plot.py`:** pass several run directories to compare them in one report (one color per run, up to 8). The HTML report has hover tooltips, light and dark mode, and the full numbers as tables. `--png` needs Chrome or Chromium for headless rendering.

### Library

| Module | Main contents |
|---|---|
| [gpt/config.py](gpt/config.py) | `Config` (`model` / `optim` / `train`), `OptimConfig`, `TrainConfig`, `load_config(name_or_path, overrides)`, `save_config` |
| [gpt/model/](gpt/model/) | `GPTConfig`; `GPT` with `forward(idx) -> logits` of shape `(B, T, V)`, `generate(idx, max_new_tokens, temperature, top_k, eos_id)` and `num_params()`; building blocks `Block`, `CausalSelfAttention`, `MLP`, `PositionalEmbedding`; `pretrained.load_hf_gpt2(name)` |
| [gpt/data/](gpt/data/) | `load_tokenizer()`, `token_byte_lengths(tokenizer)`; `prepare_tinystories(out_dir, num_proc)`; `TokenLoader(bin_path, batch_size, seq_len, device).get_batch() -> (x, y)`; `random_story(bin_path, eos_id, max_tokens, seed)` |
| [gpt/training/](gpt/training/) | `train(cfg)` and `TrainingError`; `lm_loss(logits, targets)`; `build_optimizer(model, optim_cfg)`, `get_lr(step, optim_cfg, max_steps)`; `save_checkpoint`, `load_checkpoint`, `model_from_checkpoint` |
| [gpt/metrics.py](gpt/metrics.py) | `evaluate(model, loader, num_batches, autocast_ctx, token_bytes)` returns `loss`, `ppl`, `bits_per_token`, `bits_per_byte` and `acc`; also `perplexity`, `bits_per_token`, `token_accuracy` |
| [gpt/inference.py](gpt/inference.py) | `GPTInference.from_checkpoint(path_or_"hf:gpt2", device)` with `generate(prompt)`, `next_token_probs(ids)`, `teacher_forced(ids, top_k)`, `simulate(ids, prompt_len, max_steps, temperature, top_k)`, `encode` / `decode` |
| [gpt/plotting.py](gpt/plotting.py) | `write_report(run_dirs, out_path)`, `write_png(html_path, png_path)`, `find_runs(out_root)`, `read_log(path)` |

From Python (run from the repo root so `gpt` is importable):

```python
from gpt.config import load_config
from gpt.inference import GPTInference
from gpt.model import GPT
from gpt.model.pretrained import load_hf_gpt2

cfg = load_config("tiny", ["model.n_layer=8", "model.pos_emb=sinusoidal"])  # a config with overrides
print(GPT(cfg.model).num_params())

gpt2 = load_hf_gpt2("gpt2")  # OpenAI's GPT-2 weights in this project's GPT class

inf = GPTInference.from_checkpoint("out/tiny/ckpt.pt", device="cpu")  # or "hf:gpt2"
print(inf.generate("Once upon a time", max_new_tokens=100))
preds, summary = inf.teacher_forced(inf.encode("Once upon a time, there was a little dog."), top_k=3)
steps, summary = inf.simulate(inf.encode("Once upon a time, there was a little dog named Max."), prompt_len=5, max_steps=10)
```

### Tests

```bash
python -m unittest discover -s tests -t .           # everything (~2 min on CPU)
python -m unittest tests.test_model                 # one file
python -m unittest tests.test_model.TestModel.test_causal
```

The 64 tests use tiny models and small temporary token files, all on CPU, so they need neither a GPU nor the real dataset and are safe to run during a training run. They use Python's built-in `unittest`, so there's nothing extra to install; pytest runs them unchanged too.

| File | What it checks |
|---|---|
| [tests/test_model.py](tests/test_model.py) | output shapes; causality (future tokens don't change earlier logits); loss at init ≈ ln(vocab); 124.44M parameters for GPT-2 small; overfitting one batch; weight tying; learned vs. sinusoidal positions; architecture options; invalid configs; `generate` |
| [tests/test_config.py](tests/test_config.py) | the `tiny` / `gpt2` configs; typed overrides; `1e-3` in YAML; save/reload; every kind of invalid config |
| [tests/test_optim.py](tests/test_optim.py) | warmup and the cosine / linear / constant schedules; each optimizer and its settings; weight decay only on matrices |
| [tests/test_data.py](tests/test_data.py) | splitting stories on EOS; writing `.bin` files; `TokenLoader` windows (`y` = `x` shifted by one); `random_story` |
| [tests/test_metrics.py](tests/test_metrics.py) | token byte lengths match UTF-8 exactly; `evaluate()` against hand-computed values |
| [tests/test_inference.py](tests/test_inference.py) | the one-pass teacher-forced walk equals feeding each prefix separately; both simulation walks; checkpoint round trip |
| [tests/test_train.py](tests/test_train.py) | end to end: train → checkpoint → resume; refusing to overwrite; architecture and optimizer variants; a diverging run stops with a clear error; `--dry_run` |
| [tests/test_pretrained.py](tests/test_pretrained.py) | a random small HF GPT-2 converts with identical logits (no download); Conv1D transposes; OpenAI's real GPT-2 matches HF (skipped until the weights are downloaded) |
| [tests/test_plotting.py](tests/test_plotting.py) | the report reads exactly the trainer's log columns; hostile run names can't inject markup; limits; PNG export (skipped without Chrome) |
| [tests/test_package.py](tests/test_package.py) | every module imports on its own (no circular imports); a trained `out/tiny/ckpt.pt` still loads and predicts well (skipped if it isn't there) |

### Things to know

- **Sequence length is set only by the model config.** `model.seq_len` sizes the position embeddings and the causal mask, and the trainer passes the same value to `TokenLoader`. The `.bin` files have no fixed row length, so the same data works for any context length.
- **Context is 256 for now.** With hand-written attention, the stored `(B, nh, T, T)` attention matrices dominate memory on an 8 GB GPU. At T = 1024 the 124M model only fits at batch 2 (see PLAN.md §6).
- **Checkpoints.** `ckpt.pt` is the latest checkpoint, not the best one; it's overwritten at every eval (every 250 steps). It stores the model config, so `GPTInference.from_checkpoint` rebuilds the right model shape. Saves are atomic (write to a temp file, then rename), so it's safe to read during training.
- **Resuming.** `train.init_from=resume` restores the model, optimizer and step, and refuses to start if the model config differs from the checkpoint's. The LR schedule depends on `train.max_steps`, so keep it the same when resuming. Random-number state isn't restored, so a resumed run sees different batches than an uninterrupted one would.
- **Diverging runs.** If the loss becomes NaN or infinite, training stops with a suggestion (lower `optim.lr`, or enable `optim.grad_clip`). For example, SGD at `lr=0.3` with clipping off diverges within ~30 steps.
- **Inference while training.** Training `tiny` uses ~6.9 of 8 GB of GPU memory. Run inference with `--device cpu` while a run is going, to avoid crashing it with an out-of-memory error.

---

## Next steps

1. Train the 124M `gpt2` config on TinyStories: the same-data comparison with `tiny`, at 4× the parameters.
2. Fine-tune OpenAI's GPT-2 on TinyStories (starting from `load_hf_gpt2`) and compare with training from scratch.
3. Prepare a slice of FineWeb-Edu and train on general web text.
4. Architecture experiments with the config system, e.g. depth vs. width at a fixed parameter count, learned vs. sinusoidal positions, AdamW vs. SGD, compared in one `plot.py` report.
5. Later, as separate experiments: memory and speed optimizations (to get back to longer context), then RoPE, GQA, SwiGLU and RMSNorm.
