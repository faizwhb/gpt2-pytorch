# GPT-2 from scratch in PyTorch

GPT-2 implemented from scratch, trained on TinyStories, and verified against Hugging Face's implementation.

**Contents:** [Overview](#overview) · [Architecture](#architecture) · [Training on TinyStories](#training-on-tinystories) · [What the trained model learned](#what-the-trained-model-learned) · [Comparison with the Hugging Face implementation](#comparison-with-the-hugging-face-implementation) · [Code overview](#code-overview)

---

## Overview

The goal is to understand how a GPT-style language model works by building every part of it: the model, the training loop, evaluation and inference. That decides how the code is written:

- **Plain PyTorch for everything that matters.** The model and training loop use only `torch.nn` and `torch.optim`, with no `transformers` model classes, Lightning or Accelerate.
- **Readable over fast.** Attention is written out by hand as a few lines of tensor operations. There is no flash attention, `torch.compile` or KV cache, so every step is visible in the code.
- **Hugging Face only around the edges.** `datasets` and `huggingface_hub` download and tokenize the data, and the GPT-2 tokenizer turns text into ids. Hugging Face's GPT-2 also serves as a reference implementation to check against; it's never used for training.
- **Vanilla GPT-2 by default, configurable on purpose.** Learned absolute position embeddings, multi-head attention, GELU MLP, pre-LayerNorm and tied embeddings. Depth, width, heads, MLP size, activation, positional embedding and the optimizer can all be changed from a config file, for experiments.

---

## Architecture

The figures below zoom in one level at a time: the whole model, one block, the attention inside a block and its causal mask, then the layers that turn token ids into vectors and back.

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

### Figure 4: the causal mask

![The causal mask on one real attention head: the raw scores for every pair of words, then the scores for future words set to minus infinity, then the softmax, which turns those into zeros and leaves a lower-triangular matrix whose rows sum to 1](artifacts/causal_mask.svg)

- **Why it's needed:** the raw scores (left) include every pair of words, the future too. Here "saw" would give its highest score to "dog", a word that comes after it.
- **What it does:** the mask sets every future score to −∞ (middle), so after the softmax its weight is exactly 0 (right). Each row then spreads its attention over the current and earlier words only, which gives a lower-triangular matrix.
- **In code:** a single `masked_fill` before the softmax in [gpt/model/attention.py](gpt/model/attention.py), applied in every head of every layer.

### Figure 5: input, token ids → embeddings

![Input: a token id as a one-hot vector times the token-embedding matrix picks out that token's row; in the example, "Once upon a time" becomes four ids, each id selects its row of wte and each position its row of wpe, and their sum is the input to the first block](artifacts/embed_input.svg)

- **The idea:** a token id is a one-hot vector of length V. Multiplied by `wte (V × C)`, it picks out row *id*, so an embedding is a lookup. The code does the lookup directly (`self.wte(idx)`).
- **Example:** "Once upon a time" becomes four token ids. Each id selects its row of `wte`, each position *t* its row of `wpe (T × C)`, and their sum `x₀` is the input to the first block.
- **In code:** `GPT.forward` in [gpt/model/gpt.py](gpt/model/gpt.py), `PositionalEmbedding` in [gpt/model/embeddings.py](gpt/model/embeddings.py).

### Figure 6: output, embeddings → token ids

![Output: the final vector h times the transposed token-embedding matrix gives one score per token; in the example, softmax turns the scores into probabilities and the most likely next token, a comma, is picked](artifacts/embed_output.svg)

- **The idea:** the final vector `h (1 × C)` times `wteᵀ (C × V)` gives V scores (logits), where `logit[v] = h · wte[v]`. The token whose own vector `h` points along scores highest. This is the same `wte` as the input (the shared embedding from figure 1).
- **Example:** softmax turns the scores into probabilities. After "Once upon a time", the trained model gives "," a probability of 0.934 and picks it.
- **In code:** `GPT.forward` and `GPT.generate` in [gpt/model/gpt.py](gpt/model/gpt.py).

---

## Training on TinyStories

### Data

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) is a collection of short children's stories, generated by GPT-3.5 and GPT-4 using only words a young child would know. Each story is a few short paragraphs, about 200 tokens on average. A typical one starts:

> Once upon a time, there was a regular cat named Tom. Tom lived in a small house with his friend, a little girl named Sue. They played together every day and had lots of fun.

The narrow, simple domain lets a small model learn to write coherent text quickly, so it's easy to tell whether training works. This project uses the **V2** version (GPT-4 stories only), because about 5.6% of V1's stories contain garbled characters.

**Split:** the dataset's own train and validation files are used as they are, so about 1% of the stories are held out for validation:

| Split | Stories | Tokens (GPT-2 tokenizer) |
|---|---|---|
| train | 2,717,495 | 541.5M |
| val | 27,630 | 5.5M |

**Preparation:** `python scripts/prepare_data.py` ([gpt/data/prepare.py](gpt/data/prepare.py)) downloads both files, tokenizes them, and writes each split to `data/tinystories/` as one stream of token ids with an end-of-text token after every story.

### Setup

| | `tiny` config ([configs/tiny.yaml](configs/tiny.yaml)) |
|---|---|
| Model | 6 blocks, 6 heads, width 384, context 256: **30.0M parameters** |
| Batch | 32,768 tokens per optimizer step |
| Optimizer | AdamW, weight decay 0.1, gradient clipping at 1.0 |
| Learning rate | warmup to 1e-3 over 500 steps, then cosine decay to 1e-4 |
| Length | 10,000 steps = 328M tokens, about 0.6 of a pass over the training data |

### Results

![Training curves of the tiny run: validation and training loss going down and overlapping, next-token accuracy going up, and the learning rate warming up and then decaying along a cosine](artifacts/training_curves_tiny.svg)

- **Loss** (cross-entropy, in nats per token) goes down steadily, fastest in the first ~25M tokens.
- **No overfitting:** the training and validation curves lie on top of each other, as expected when no token is seen more than about once.
- **Accuracy** of the top guess rises along with it.
- **Learning rate:** a short warmup, then a cosine decay over the rest of training.

A sample from the final checkpoint (prompt "Once upon a time"):

> Once upon a time, there was a thoughtful little girl named Sue. Sue loved to help her mom in the kitchen. One day, Sue's mom asked her to wash a plate for her. Sue was very excited and ran to get the plate. […] The cookie fell too and broke in the middle. Sue was very sad and said, "I'm sorry, Mom."

The grammar and story structure are right; what's still weak is keeping the plot consistent over longer stretches.

### Teacher-forced vs. free-running

A model can be run on a known story in two ways, which differ in where each input word comes from:

![Two rows of steps for the same prompt: teacher-forced, where every input is the real text and the model's guesses are checked against it, and free-running, where every input is the model's own previous guess, so after one wrong guess it continues its own story](artifacts/teacher_forcing.svg)

- **Teacher-forced (how training works):** the input is always the real text. A wrong guess is forgotten, because the next input is the real word again, and the training loss is measured this way.
- **Free-running (how generation works):** the input is the model's own previous guess. After one "wrong" guess ("Bob" + "o"), it reads its own "Bobo" and writes a different, still sensible story.
- **So:** a low loss means good guesses given the real text, not that the model reproduces that text when writing on its own; there are many good continuations. `scripts/simulate.py` runs both walks on any story.

---

## What the trained model learned

These figures look inside the trained `tiny` model from the previous section.

### Figure 7: positional embeddings

Attention weighs tokens by how well their content matches; it has no notion of order of its own. So each position *t* gets a vector `wpe[t]`, added to the token's vector: `x = wte[id] + wpe[t]`. The same word then enters the model differently at different positions.

![Cosine similarity between position vectors: before training all pairs are unrelated; after training, nearby positions are similar and distant positions opposite; the sinusoidal table, for reference, is most similar along the diagonal and stays positive](artifacts/position_similarity.svg)

- **Before training (left):** `wpe` is random, so every pair of positions is unrelated, with similarity ≈ 0.
- **After training (middle):** neighboring positions are similar (cosine similarity 0.81 at distance 1, 0.46 at 50) and distant ones opposite (−0.32 at 200). The model learned that positions are ordered without ever being told.
- **Two options** (`model.pos_emb`): `learned`, a trainable T × C table (the default, as in GPT-2), or `sinusoidal`, a fixed formula with no parameters (right, for reference).
- **In code:** `PositionalEmbedding` in [gpt/model/embeddings.py](gpt/model/embeddings.py).

### Figure 8: how far back each layer attends

![One histogram per layer of how many tokens back each prediction needs to cover 90% of its attention: layer 2 is a narrow spike around 12 tokens, layers 3 and 4 wider, layers 5 and 6 spread from about 26 to 140 tokens, and layer 1 sits near the far end](artifacts/attention_by_layer.svg)

- **What's measured:** on validation text, for every token that predicts the next one (t − 1 → t), how many tokens back cover 90% of its attention, averaged over heads. That's its reach, and each layer gets one histogram of it over 8,192 predictions. The context length is T = 256, and each of these predictions has 128–255 tokens before it.
- **Sliding window:** layer 2's reach is nearly fixed. Its median is 12 tokens, only 7% of the tokens it could see, and 80% of predictions fall within 9–18.
- **As far as needed:** layers 5 and 6 reach anywhere from about 26 to 140 tokens (median about 85, 45% of their context), depending on the text. Layer 1 always spreads over most of the context (median 150 tokens, 78%).

### Figure 9: which words matter for the next word

![Two sentences, each run as the original and as perturbed copies with one earlier word replaced by "it": replacing the verb or the noun collapses the probability of the correct next word, while replacing other words leaves it unchanged](artifacts/word_importance.svg)

- **The experiment:** for each sentence, make perturbed copies that each replace one earlier word with "it", run the model on each, and compare p(correct word) with the original. Here p is the softmax over the scores `h · wte[v]` of all V tokens (figure 6), and `h` is the model's final vector at the last word.
- **The verb and the noun carry the prediction:**
  - Replacing "pet" drops p(dog) from 99% to 0.4%, and the model guesses "next" instead.
  - Replacing "dog" drops it to 28%: the model still expects an animal but isn't sure which.
  - "picked" (→ <0.1%) and "key" (→ 4%) behave the same way.
- **Other words don't matter:** perturbing "park", "big", "garden" or "shiny" leaves the prediction at 98–100%.
- **Inside the model:** the last layer's contribution to the correct word's score comes almost entirely from the noun, while the verb's influence arrives through the local layers 2 and 3, where the predicting word gives it 24–36% of its attention.

---

## Comparison with the Hugging Face implementation

### Parity check: same weights, same outputs

Every weight in this project's `GPT` class has the same shape as in OpenAI's GPT-2, so its weights load directly, and the outputs then match Hugging Face's `GPT2LMHeadModel` up to float32 rounding: the architecture is exactly GPT-2 (`scripts/check_hf_parity.py`).

### `tiny` vs. OpenAI's GPT-2 on TinyStories

OpenAI's GPT-2 was trained on **WebText**, about 40 GB of web pages, and **never saw TinyStories**. `tiny` was trained only on TinyStories. Both are scored on the same TinyStories validation text:

| Model | Params | Trained on | Val loss | Next-token accuracy |
|---|---|---|---|---|
| `tiny` (this project) | 30M | TinyStories | **1.352** | **64.5%** |
| GPT-2 (OpenAI) | 124M | WebText | 2.618 | 43.7% |

### The same story through both models

![The same story given to tiny and to OpenAI's GPT-2, teacher-forced: each model reads the real text and guesses each next word, and wrong guesses are marked with the real word](artifacts/tiny_vs_gpt2.svg)

Both models read the same real story (teacher-forced) and guess each next word; a ✗ marks a wrong guess and shows the real word. `scripts/simulate.py --ckpt hf:gpt2` runs OpenAI's GPT-2 through this project's model class on any story.

---

## Code overview

### Project structure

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
│   └── plotting.py             # training curves: HTML report, README figure
├── scripts/                    # command-line entry points (thin wrappers around gpt/)
├── configs/                    # one YAML file per experiment: tiny.yaml (every option, commented), gpt2.yaml
├── tests/                      # unittest suite, CPU only
├── artifacts/                  # generated images kept in the repo: training curves, architecture diagrams
├── data/tinystories/           # generated, not in git: train.bin, val.bin
├── out/                        # generated, not in git: <run>/ckpt.pt, log.csv, config.yaml
├── pyproject.toml              # package definition: pip install -e .
└── requirements.txt            # exact versions the project was tested with
```

### Setup

Create an environment and install the project (Python 3.10 or newer; tested with 3.12):

```bash
python -m venv .venv              # create the environment
source .venv/bin/activate         # activate it
pip install -e .                  # install the gpt package and its dependencies
```

`pip install -e .` is an editable install: the package points at this repo, so code changes apply immediately and configs like `configs/tiny.yaml` are found by name. To reproduce the exact tested versions, first run `pip install -r requirements.txt`. For torch, pick the build that matches your CUDA version.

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

Each experiment is one YAML file in [configs/](configs/), with a `model` section (the architecture), an `optim` section (the optimizer and learning-rate schedule) and a `train` section (data, batch size, run length and logging). The `tiny` model was trained with [configs/tiny.yaml](configs/tiny.yaml):

```yaml
model:
  seq_len: 256            # max context length (tokens)
  vocab_size: 50257       # GPT-2 BPE
  n_layer: 6              # depth: number of transformer blocks
  n_head: 6               # attention heads per block (must divide n_embd)
  n_embd: 384             # width of the residual stream
  mlp_ratio: 4            # MLP hidden width = mlp_ratio * n_embd
  activation: gelu        # gelu | relu
  dropout: 0.0
  bias: true              # biases in Linear and LayerNorm layers
  tie_embeddings: true    # output layer shares the token-embedding weight
  pos_emb: learned        # learned (GPT-2) | sinusoidal (fixed, original Transformer)

optim:
  name: adamw             # adamw | adam | sgd
  lr: 1.0e-3              # peak learning rate
  min_lr: 1.0e-4          # final learning rate
  schedule: cosine        # cosine | linear | constant (after warmup)
  warmup_steps: 500
  weight_decay: 0.1       # on weight matrices / embeddings only
  beta1: 0.9              # adam / adamw
  beta2: 0.95             # adam / adamw
  eps: 1.0e-8             # adam / adamw
  momentum: 0.9           # sgd
  grad_clip: 1.0          # max gradient norm, 0 = off

train:
  data_dir: data/tinystories
  out_dir: out/tiny
  init_from: scratch      # scratch | resume (from out_dir/ckpt.pt)
  overwrite: false        # allow a scratch run to replace an existing out_dir/ckpt.pt
  batch_size: 32          # micro-batch; tokens/step = batch_size * grad_accum_steps * seq_len = 32,768
  grad_accum_steps: 4
  max_steps: 10000
  log_interval: 10
  eval_interval: 250
  eval_batches: 50
  sample_interval: 500
  sample_prompt: Once upon a time
  seed: 1337
  device: cuda
```

| Section | Options |
|---|---|
| `model` | `seq_len`, `vocab_size`, `n_layer`, `n_head`, `n_embd`, `mlp_ratio`, `activation` (gelu \| relu), `dropout`, `bias`, `tie_embeddings`, `pos_emb` (learned \| sinusoidal) |
| `optim` | `name` (adamw \| adam \| sgd), `lr`, `min_lr`, `schedule` (cosine \| linear \| constant), `warmup_steps`, `weight_decay`, `beta1`, `beta2`, `eps`, `momentum` (sgd), `grad_clip` (0 = off) |
| `train` | `data_dir`, `out_dir`, `init_from` (scratch \| resume), `overwrite`, `batch_size`, `grad_accum_steps`, `max_steps`, `log_interval`, `eval_interval`, `eval_batches`, `sample_interval`, `sample_prompt`, `seed`, `device` |

### Entry points

| Script | What it does |
|---|---|
| [scripts/prepare_data.py](scripts/prepare_data.py) | Downloads TinyStories V2, tokenizes it and writes `data/tinystories/{train,val}.bin` |
| [scripts/train.py](scripts/train.py) | Trains a model from a config, e.g. `--config tiny`, saving checkpoints and a metrics log to `out/<run>/` |
| [scripts/inference.py](scripts/inference.py) | Generates text from a checkpoint (`--mode generate`), or walks through a story comparing guesses with the real next words (`--mode walk`) |
| [scripts/simulate.py](scripts/simulate.py) | Runs the teacher-forced and free-running walks on a story |

### Library

After `pip install -e .`, import the `gpt` package from your own code:

| Module | Main contents |
|---|---|
| `gpt.config` | `Config` (`model` / `optim` / `train`), `OptimConfig`, `TrainConfig`, `load_config(name_or_path, overrides)`, `save_config` |
| `gpt.model` | `GPTConfig`; `GPT` with `forward(idx) -> logits` of shape `(B, T, V)`, `generate(idx, max_new_tokens, temperature, top_k, eos_id)` and `num_params()`; `Block` |
| `gpt.model.attention`, `.mlp`, `.embeddings` | the building blocks `CausalSelfAttention`, `MLP`, `PositionalEmbedding` |
| `gpt.model.pretrained` | `load_hf_gpt2(name)`: OpenAI's GPT-2 weights in this project's `GPT` class |
| `gpt.data` | `load_tokenizer()`, `TokenLoader(bin_path, batch_size, seq_len, device).get_batch() -> (x, y)`, `random_story(bin_path, eos_id, max_tokens, seed)` |
| `gpt.data.tokenizer`, `gpt.data.prepare` | `token_byte_lengths(tokenizer)`; `prepare_tinystories(out_dir, num_proc)` |
| `gpt.training.trainer` | `train(cfg)` and `TrainingError` |
| `gpt.training.loss`, `.optim`, `.checkpoint` | `lm_loss(logits, targets)`; `build_optimizer(model, optim_cfg)`, `get_lr(step, optim_cfg, max_steps)`; `save_checkpoint`, `load_checkpoint`, `model_from_checkpoint` |
| `gpt.metrics` | `evaluate(model, loader, num_batches, autocast_ctx, token_bytes)` returns `loss`, `ppl`, `bits_per_token`, `bits_per_byte` and `acc`; also `perplexity`, `bits_per_token`, `token_accuracy` |
| `gpt.inference` | `GPTInference.from_checkpoint(path_or_"hf:gpt2", device)` with `generate(prompt)`, `next_token_probs(ids)`, `teacher_forced(ids, top_k)`, `simulate(ids, prompt_len, max_steps, temperature, top_k)`, `encode` / `decode` |
| `gpt.plotting` | `write_report(run_dirs, out_path)`, `write_curves_svg(run_dir, out_path)`, `write_png(html_path, png_path)`, `find_runs(out_root)`, `read_log(path)` |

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
