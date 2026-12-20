# GPT-2 From Scratch

A GPT-2-style language model, written and pretrained from scratch.

- **Model and training loop:** plain PyTorch. No `transformers` model classes, Lightning or Accelerate.
- **Data prep:** Hugging Face `datasets`, `huggingface_hub` and the GPT-2 tokenizer.
- **Architecture:** vanilla GPT-2 by default (learned absolute positional embeddings, multi-head attention, GELU MLP, pre-LayerNorm, tied embeddings). Depth, width, heads, MLP size, activation, positional embedding, bias and weight tying are all configurable.
- **Style:** the code favors readability over speed. Attention is written out by hand; there is no flash attention, `torch.compile` or KV cache.

Design decisions and progress against the plan are in [PLAN.md](PLAN.md).

---

## Status

**Done**
- GPT-2 model, split into embeddings / attention / MLP / blocks ([gpt/model/](gpt/model/))
- Config system: YAML experiment files plus `section.key=value` command-line overrides for the model, optimizer and training settings ([gpt/config.py](gpt/config.py), [configs/](configs/))
- TinyStories V2 data pipeline: download, tokenize, write flat token files ([gpt/data/](gpt/data/))
- Training: AdamW / Adam / SGD; cosine / linear / constant LR schedule with warmup; gradient accumulation and clipping; bf16; eval; checkpoint and resume; stops cleanly if the loss diverges ([gpt/training/](gpt/training/))
- Metrics: loss, perplexity, bits-per-token, bits-per-byte, next-token accuracy ([gpt/metrics.py](gpt/metrics.py))
- Inference: generation, a ground-truth walk-through of next-token predictions, and a simulation comparing teacher-forced and free-running walks ([gpt/inference.py](gpt/inference.py))
- A full training run of the `tiny` config (results below)
- Training curves: a self-contained HTML report from one or more runs' `log.csv` ([gpt/plotting.py](gpt/plotting.py))
- **Verified identical to GPT-2:** OpenAI's GPT-2 weights load into our `GPT` and reproduce Hugging Face's outputs ([gpt/model/pretrained.py](gpt/model/pretrained.py), [results below](#gpt-2-parity-check))
- A test suite: 64 tests, CPU only, ~2 min ([tests/](tests/))

**Not done yet**
- The 124M `gpt2` config hasn't been trained.
- No FineWeb-Edu data prep.

### Results: `tiny` config on TinyStories V2

30.0M parameters (6 layers, 6 heads, 384 dims, 256-token context), 10,000 steps, 328M tokens (~0.6 of a pass over the data). The run took 2h11m on an RTX 4070 Laptop GPU at ~44–50k tok/s.

| Step | Val loss | Val perplexity | Val bits/byte | Next-token accuracy |
|---|---|---|---|---|
| 0 | 10.89 | 53,580 | 3.88 | 0.0% |
| 1,000 | 1.90 | 6.71 | 0.68 | 54.6% |
| 3,000 | 1.58 | 4.87 | 0.56 | 59.9% |
| 6,000 | 1.44 | 4.24 | 0.52 | 62.6% |
| 9,999 | **1.355** | **3.88** | **0.484** | **64.3%** |

![Training curves of the tiny run: loss, bits per byte, next-token accuracy and learning rate against tokens seen](artifacts/training_curves_tiny.png)

- **Loss:** the loss falls from 10.9 (a uniform guess over 50,257 tokens) to 2.0 within the first ~25M tokens. After that it improves slowly and steadily to 1.355 as the learning rate decays.
- **Train vs. val:** the train (dashed) and val (solid) curves lie on top of each other the whole way, so there's no overfitting.

Regenerate the image after a run with `python scripts/plot.py out/tiny --png artifacts/training_curves_tiny.png`. The same command writes the interactive version to `out/training_curves.html`.

A sample from the final checkpoint:

> Once upon a time, there was a thoughtful little girl named Sue. Sue loved to help her mom in the kitchen. One day, Sue's mom asked her to wash a plate for her. Sue was very excited and ran to get the plate. […] The cookie fell too and broke in the middle. Sue was very sad and said, "I'm sorry, Mom."

The checkpoint is `out/tiny/ckpt.pt`, the per-eval metrics are in `out/tiny/log.csv`, and the full console log is `out/tiny/train.log`.
`python scripts/plot.py` turns the log into training curves (see [Training curves](#training-curves)).

### GPT-2 parity check

`python scripts/check_hf_parity.py` loads OpenAI's pretrained GPT-2 (124M) weights into our `GPT` class and compares it with Hugging Face's `GPT2LMHeadModel` on the same input:

| Check | Result |
|---|---|
| Parameters | 124,439,808 in both |
| Max \|logit difference\| (3 texts: story, facts, code) | 6.1e-5 to 1.7e-4, i.e. float32 rounding (tolerance 1e-3) |
| Top-1 prediction agreement | 100% of positions |
| Loss on each text | identical to 4 decimals (e.g. 2.6726 vs 2.6726) |
| Greedy generation, 30 tokens | identical |

So the hand-written model is exactly GPT-2: the same embeddings, attention, MLP, LayerNorm placement and weight tying.
The converter is in [gpt/model/pretrained.py](gpt/model/pretrained.py). Hugging Face stores the attention and MLP matrices as `Conv1D` with shape `(in, out)`, so they're transposed into `nn.Linear`'s `(out, in)`.

**Bonus: tiny vs. GPT-2 on TinyStories.** Same validation windows (50 batches × 32 × 256 tokens):

| Model | Params | Trained on | Val loss | Val perplexity | Bits/byte | Next-token accuracy |
|---|---|---|---|---|---|---|
| `tiny` (ours) | 30M | 328M TinyStories tokens | **1.352** | **3.87** | **0.482** | **64.5%** |
| GPT-2 (OpenAI) | 124M | ~40 GB of web text | 2.618 | 13.70 | 0.934 | 43.7% |

A model 4× smaller and trained on in-domain text beats general-purpose GPT-2 on this domain. GPT-2 knows far more about the world, but it hasn't specialized in children's stories.

---

## Quickstart

Run everything from the repo root.

```bash
# 0. Environment: a Python 3.12 venv with the pinned packages
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # pick the torch build for your CUDA version (see the file)

# 1. Data: download and tokenize TinyStories V2 → data/tinystories/{train,val}.bin (~10 min)
python scripts/prepare_data.py

# 2. Train with configs/tiny.yaml → out/tiny/ (~2 h)
python scripts/train.py --config tiny

# 3. Inspect the trained model
python scripts/inference.py --mode generate --prompt "Once upon a time"
python scripts/inference.py --mode walk
python scripts/simulate.py
python scripts/plot.py                      # training curves → out/training_curves.html
python scripts/check_hf_parity.py           # confirm the model is exactly GPT-2 (downloads ~550 MB once)

# Run the tests (~2 min, CPU)
python -m unittest discover -s tests -t .
```

---

## Project layout

```
llms_basics_pretraining/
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
│   ├── prepare_data.py
│   ├── train.py
│   ├── inference.py
│   ├── simulate.py
│   ├── plot.py
│   ├── check_hf_parity.py
│   └── draw_diagrams.py
├── configs/                    # one YAML file per experiment
│   ├── tiny.yaml               # 30M model; lists every option with comments
│   └── gpt2.yaml               # 124M GPT-2 small shape
├── tests/                      # unittest suite
├── artifacts/                  # generated images kept in the repo: training curves, architecture diagrams
├── data/tinystories/           # generated: train.bin, val.bin
└── out/                        # generated: <run>/ckpt.pt, log.csv, config.yaml; training_curves.html
```

---

## Architecture

The four figures below are generated by `python scripts/draw_diagrams.py` into [artifacts/](artifacts/). Each one zooms into a box of the one before it: the whole model, one block, the attention inside a block, then the layers at both ends.

**Notation.** The figures and the code use the same letters (`B, T, C = x.shape` in the attention module, as in nanoGPT). Papers name the same quantities differently:

| Symbol | Meaning | Config field | `tiny` | GPT-2 small | Also written as |
|---|---|---|---|---|---|
| B | batch size | `train.batch_size` | 32 | — | b |
| T | sequence length (tokens of context) | `model.seq_len` | 256 | 1024 | n, L, `n_ctx` |
| C | width: size of each token's vector | `model.n_embd` | 384 | 768 | d, `d_model`, H |
| N | number of transformer blocks | `model.n_layer` | 6 | 12 | L, `n_layer` |
| nh | attention heads per block | `model.n_head` | 6 | 12 | h, A, `n_head` |
| hd | size of each head, C / nh | (derived) | 64 | 64 | d_k, d_head |
| V | vocabulary size | `model.vocab_size` | 50,257 | 50,257 | \|V\| |

The same letter can mean different things in different papers: BERT's "L = 12, H = 768" is 12 layers of width 768, and the original Transformer's "N = 6" is 6 layers. Check each paper's definitions.

### Figure 1: overview

![GPT-2 architecture overview: the embeddings start the residual stream; N transformer blocks each read the stream and add their update back to it; then a final LayerNorm and the output head, which shares its weights with the token embedding, produce logits](artifacts/architecture_overview.svg)

- **Residual stream:** a `(B, T, C)` tensor, one C-dimensional vector per token, runs from the embeddings straight to the output.
- **Blocks:** each block reads the stream and **adds** its update back (`x = x + Δ(x)`); it never replaces it. Block 2 therefore sees the embeddings plus block 1's update, and so on, and the output head sees the sum of everything. These additions are the residual connections. They also give gradients a direct path back to every layer, which is what makes deep stacks trainable.
- **Output head:** after the last block, a final LayerNorm and the output head turn each vector into V scores (logits). The head's weight *is* the token-embedding matrix (weight tying).
- **In code:** `GPT` in [gpt/model/gpt.py](gpt/model/gpt.py). `forward` is the loop `for block in self.blocks: x = block(x)`.

### Figure 2: one transformer block

![One transformer block: LayerNorm then multi-head attention, added to the residual stream; then LayerNorm then the MLP, added to the residual stream](artifacts/transformer_block.svg)

- **Two sublayers:** a block's update Δ is two residual additions in a row: first **attention**, where tokens exchange information, then the **MLP**, where each token is processed on its own.
- **Pre-LayerNorm:** each sublayer normalizes its input first (`ln_1`, `ln_2`), while the stream itself is never normalized inside the block. This is the layout GPT-2 introduced, and it trains more stably than the original Transformer's norm-after-add.
- **MLP:** widens each vector to 4C, applies GELU, and projects back to C.
- **In code:** `Block` in [gpt/model/gpt.py](gpt/model/gpt.py) (its `forward` is exactly the two lines on the left of the figure), `MLP` in [gpt/model/mlp.py](gpt/model/mlp.py).

### Figure 3: multi-head causal self-attention

![Multi-head causal self-attention: one linear layer produces Q, K and V; each is split into heads; scores q·kᵀ/√hd are masked so position i only sees positions up to i, softmaxed, used to mix the values; heads are merged and projected back to C](artifacts/attention.svg)

1. **Q, K and V:** one `Linear(C, 3C)` produces queries, keys and values for every token, which are split into `nh` heads of size `hd = C / nh`.
2. **Scores:** each head compares every query with every key (`q · kᵀ / √hd`, a `T × T` matrix per head). Dividing by `√hd` keeps the scores in a range where softmax still spreads attention over several tokens.
3. **Causal mask:** it sets scores for *future* positions to −∞, so after the softmax they get weight 0. This is what makes it a language model: position *i* can't peek at token *i+1*.
4. **Mix and merge:** each position's output is a weighted average of the value vectors it can see. The heads are concatenated back to C and mixed by `c_proj`.
5. **In code:** [gpt/model/attention.py](gpt/model/attention.py), written out by hand: about 15 lines of tensor operations, with no fused kernels.

### Figure 4: input and output layers

![Input: the text is tokenized into ids, each id selects a row of the token-embedding table, the row for its position is added from the position table, giving one vector per token. Output: the last hidden state is multiplied with the transposed token-embedding table to get one logit per vocabulary token, softmax turns them into probabilities, and the next token is picked](artifacts/input_output.svg)

- **In:** an embedding is a **table lookup**. Token id 640 (" time") selects row 640 of the 50,257 × 384 `wte` table, and position 3 selects row 3 of `wpe`. Their sum is that token's input vector.
- **Out:** the output layer runs the same table **in reverse**. The score (logit) for token *v* is the dot product of the final hidden state with row *v* of `wte`, so a token scores high when the hidden state points in the same direction as that token's embedding.
- **Probabilities:** softmax turns the 50,257 logits into probabilities. In this real example from the trained `tiny` model, "Once upon a time" is followed by "," with probability 0.934.
- **In code:** `GPT.forward` and `GPT.generate` in [gpt/model/gpt.py](gpt/model/gpt.py), `PositionalEmbedding` in [gpt/model/embeddings.py](gpt/model/embeddings.py).

### Positional embeddings

Attention by itself doesn't know token order: it compares every token with every earlier token in the same way regardless of where they sit. The model gets position information by **adding a position vector to each token's embedding** at the input, before the first block. These are **absolute** positional embeddings: position *t* always gets the same vector, whatever the text.

There are two options (`model.pos_emb`):

| | `learned` (default, GPT-2) | `sinusoidal` (original Transformer, 2017) |
|---|---|---|
| What it is | A trainable table of shape `(seq_len, n_embd)`: row *t* is the vector for position *t* | A fixed table: even dimensions `sin(t / 10000^(i/C))`, odd dimensions `cos(…)`, a different frequency per dimension pair |
| Trained? | Yes, like any other weight | No: a buffer, not a parameter, and not saved in checkpoints |
| Parameters | `seq_len × n_embd` (98k for `tiny`) | 0 |
| Longer inputs than `seq_len`? | No; there are no rows for positions past `seq_len` | The formula extends, but the model never saw those positions in training |

Code: [gpt/model/embeddings.py](gpt/model/embeddings.py). The learned table is stored under the checkpoint key `wpe.weight`.

This project deliberately doesn't use **relative** schemes such as RoPE (rotary embeddings, used by Llama and others). RoPE rotates the query and key vectors inside attention by an angle that depends on position, so attention scores depend on the distance between tokens rather than on absolute positions. It's listed as a later experiment.

---

## Configuration

Each experiment is one YAML file in [configs/](configs/) with three sections:
- **`model`:** the architecture
- **`optim`:** the optimizer and LR schedule
- **`train`:** data, batch size, run length and logging

[configs/tiny.yaml](configs/tiny.yaml) lists every option with a comment. Options left out of a file take the defaults in [gpt/config.py](gpt/config.py) and [gpt/model/config.py](gpt/model/config.py).

Any option can be overridden on the command line as `section.key=value`:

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

**Validation.** Mistakes fail before training starts, with a message saying what's wrong: an unknown option (`model.n_layers`), a wrong type (`model.n_layer=abc`), an invalid choice (`optim.name=lion`), or `n_head` not dividing `n_embd`.

**Each run saves its resolved config** to `out/<run>/config.yaml`, so you can always see exactly what a run used. The full config is also stored in `ckpt.pt`.

| Config | Layers / heads / dim | Context | Params | Micro-batch × accumulation steps | Tokens per optimizer step | Measured speed |
|---|---|---|---|---|---|---|
| `tiny` | 6 / 6 / 384 | 256 | 30.0M | 32 × 4 | 32,768 | ~49k tok/s |
| `gpt2` | 12 / 12 / 768 | 256 | 123.9M | 16 × 32 | 131,072 | ~15k tok/s |

GPT-2 small itself has 124.4M parameters. The difference is the position table: 1024 rows there, 256 here.

---

## Entry points

### Scripts

| Script | What it does | Writes |
|---|---|---|
| [scripts/prepare_data.py](scripts/prepare_data.py) | Downloads TinyStories V2, tokenizes it with GPT-2 BPE (EOS after each story), writes flat `uint16` token files | `data/tinystories/train.bin` (541.5M tokens), `val.bin` (5.5M tokens) |
| [scripts/train.py](scripts/train.py) | Trains from a config (`--config tiny`, plus overrides); evaluates, samples and checkpoints as it goes | `out/<run>/ckpt.pt`, `log.csv`, `config.yaml` |
| [scripts/inference.py](scripts/inference.py) | Loads a checkpoint; generates text, or walks through a real story comparing predictions with the true next tokens | nothing (prints to stdout) |
| [scripts/simulate.py](scripts/simulate.py) | Runs a teacher-forced walk and a free-running walk from the same true prompt and shows them next to the ground truth | nothing (prints to stdout) |
| [scripts/plot.py](scripts/plot.py) | Training curves from one or more runs' `log.csv` | `out/training_curves.html`; with `--png`, a static image |
| [scripts/draw_diagrams.py](scripts/draw_diagrams.py) | Draws the four architecture diagrams shown under [Architecture](#architecture) | `artifacts/architecture_overview.svg`, `transformer_block.svg`, `attention.svg`, `input_output.svg` |
| [scripts/check_hf_parity.py](scripts/check_hf_parity.py) | Loads OpenAI's GPT-2 into our `GPT` and compares logits, predictions, loss and greedy generation with Hugging Face | nothing (prints PASS/FAIL; exits non-zero on mismatch) |

`inference.py` and `simulate.py` also accept `--ckpt hf:gpt2` (or `hf:gpt2-medium`, `-large`, `-xl`) to run on OpenAI's GPT-2 through our own model class, e.g. to compare it with your model on the same story.

**`prepare_data.py`:** `--out_dir` (default `data/tinystories`), `--num_proc` (default 8).

**`train.py`:** `--config` (a name in `configs/` or a path), `--dry_run`, then any number of `section.key=value` overrides (see [Configuration](#configuration)).
- Resume an interrupted run with `train.init_from=resume`.
- A scratch run refuses to overwrite an existing `ckpt.pt` unless you pass `train.overwrite=true`.

**`inference.py`** has two modes:

```bash
# Walk: take a random validation story (or --text), and at each position show the model's top-k
# guesses next to the true next token, with the probability and rank it gave the true token
python scripts/inference.py --mode walk --ckpt out/tiny/ckpt.pt --top_k 3 --max_tokens 60 --seed 0
python scripts/inference.py --mode walk --text "Once upon a time, there was a little dog."

# Generate: free sampling from a prompt
python scripts/inference.py --mode generate --prompt "Once upon a time" --num_samples 2 --temperature 0.8
```

Example walk output (final `tiny` checkpoint; `*` means the true token was the model's top guess):
```
 pos |    prefix (last 25 chars) | target       | p(target) |  rank | top-3 predictions
  10 | e was a unique bird named |  Bob         |     0.377 |    1* |  Bob:0.38   Blue:0.18   Tim:0.09
  15 | d named Bob. Bob loved to |  race        |     0.002 |   48  |  fly:0.29   sing:0.14   soar:0.11
  37 | squirrel, "Do you want to |  race        |     0.992 |    1* |  race:0.99   play:0.00   see:0.00
tokens: 44  loss: 0.7462  ppl: 2.1089  top1_acc: 0.8182  top3_acc: 0.9318
```

**`simulate.py`** compares two walks over one ground-truth story. Both start from the same true prompt (the first `--prompt_tokens` tokens):
- **Teacher-forced:** at every step the model sees the *true* prefix and guesses the next token. This is what the training loss measures.
- **Free-running:** the model continues from its *own* guesses, as in generation. After its first mistake it is predicting from a story that no longer matches the ground truth.

```bash
python scripts/simulate.py --seed 0 --prompt_tokens 10 --steps 30            # random validation story, greedy
python scripts/simulate.py --text "Once upon a time, there was a little dog named Max." --prompt_tokens 5
python scripts/simulate.py --temperature 0.8 --top_k 50                     # sample in the free-running walk
python scripts/simulate.py --interactive                                    # one step per Enter key
```

Example (final `tiny` checkpoint, greedy):
```
prompt given to both walks (10 tokens): 'Once upon a time, there was a unique bird'

 pos | truth        || teacher-forced guess     p p(truth) || free-running guess     p p(truth)
  10 |  named       ||  named       ✓  0.44    0.437 ||  named       ✓  0.44    0.437
  11 |  Bob         ||  Bob         ✓  0.38    0.377 ||  Bob         ✓  0.38    0.377
>>> free-running walk leaves the ground truth here; from now on it predicts from its own story
  12 | .            || o            ✗  0.60    0.400 || o            ✗  0.60    0.400
  13 |  Bob         ||  Bob         ✓  0.96    0.962 || .            ✗  1.00    0.000
  ...

GROUND TRUTH:    ...a unique bird[ named Bob. Bob loved to race with his friends. One day, he asked his friend, Sam the squirrel, ...]
TEACHER-FORCED:  ...a unique bird[ named Bobo Bob loved to fly with his friends. They day, Bob saw his friend, a the squirrel, ...]
FREE-RUNNING:    ...a unique bird[ named Bobo. Bobo loved to fly high in the sky. One day, Bobo saw a big tree with a lot of fruit. He]

teacher-forced: 80% of 30 guesses correct | loss 0.785 | ppl 2.19
free-running:   matched the ground truth for 2 tokens before diverging | 7% of positions match overall
```

The two walks show why a low training loss doesn't mean the model reproduces the ground truth: one wrong token ("Bob" + "o") sends the free-running walk into its own, still coherent, story. After that point its `p(truth)` and position-by-position matches are mostly ~0, because the two texts no longer line up token for token. "Tokens before divergence" is the more meaningful free-running number.

### Training curves

```bash
python scripts/plot.py                                    # every out/<run>/ with a log.csv → out/training_curves.html
python scripts/plot.py out/tiny out/tiny_8L --out out/compare.html
```

The report is one HTML file with no dependencies: open it in a browser. It contains:
- A summary table with each run's final val loss, perplexity, bits/byte and accuracy.
- Four charts against tokens seen:
  - loss (train dashed, val solid; log scale)
  - val bits per byte (log scale)
  - val next-token accuracy
  - learning rate
- A crosshair tooltip on hover (or arrow keys when a chart is focused).
- The full numbers in a "Data tables" section.

Several runs can go in one report, one color per run (up to 8), which is how to compare config experiments. Light and dark mode follow your system setting.

`--png path.png` also saves a static image of the report: light theme, data tables left out, empty space trimmed, 2× resolution. That's how the README image is made. It needs Chrome or Chromium on the PATH (for headless rendering) and Pillow (already in the venv).

### Library

| Module | Main contents |
|---|---|
| [gpt/config.py](gpt/config.py) | `Config` (`model` / `optim` / `train`), `OptimConfig`, `TrainConfig`, `load_config(name_or_path, overrides)`, `save_config` |
| [gpt/model/](gpt/model/) | `GPTConfig`; `GPT` with `forward(idx) -> logits` of shape `(B, T, vocab)`, `generate(idx, max_new_tokens, temperature, top_k, eos_id)` and `num_params()`; building blocks `Block`, `CausalSelfAttention`, `MLP`, `PositionalEmbedding`; `pretrained.load_hf_gpt2(name)` |
| [gpt/data/](gpt/data/) | `load_tokenizer()`, `token_byte_lengths(tokenizer)`; `prepare_tinystories(out_dir, num_proc)`; `TokenLoader(bin_path, batch_size, seq_len, device).get_batch() -> (x, y)`; `random_story(bin_path, eos_id, max_tokens, seed)` |
| [gpt/training/](gpt/training/) | `train(cfg)` and `TrainingError`; `lm_loss(logits, targets)`; `build_optimizer(model, optim_cfg)`, `get_lr(step, optim_cfg, max_steps)`; `save_checkpoint`, `load_checkpoint`, `model_from_checkpoint` |
| [gpt/metrics.py](gpt/metrics.py) | `evaluate(model, loader, num_batches, autocast_ctx, token_bytes)` returns `loss`, `ppl`, `bits_per_token`, `bits_per_byte` and `acc`; also `perplexity`, `bits_per_token`, `token_accuracy` |
| [gpt/plotting.py](gpt/plotting.py) | `write_report(run_dirs, out_path)`, `write_png(html_path, png_path)`, `find_runs(out_root)`, `read_log(path)` |
| [gpt/inference.py](gpt/inference.py) | `GPTInference.from_checkpoint(path_or_"hf:gpt2", device)`, `GPTInference.from_hf(name, device)` with `generate(prompt)`, `next_token_probs(ids)`, `teacher_forced(ids, top_k)`, `simulate(ids, prompt_len, max_steps, temperature, top_k)`, `encode` / `decode` |

From Python (run from the repo root so `gpt` is importable):

```python
from gpt.config import load_config
from gpt.inference import GPTInference
from gpt.model import GPT

# build a model from a config, with overrides
cfg = load_config("tiny", ["model.n_layer=8", "model.pos_emb=sinusoidal"])
print(GPT(cfg.model).num_params())

# OpenAI's GPT-2 weights in our model class
from gpt.model.pretrained import load_hf_gpt2
gpt2 = load_hf_gpt2("gpt2")

# inspect a trained model
inf = GPTInference.from_checkpoint("out/tiny/ckpt.pt", device="cpu")   # or "hf:gpt2"
print(inf.generate("Once upon a time", max_new_tokens=100))
preds, summary = inf.teacher_forced(inf.encode("Once upon a time, there was a little dog."), top_k=3)
steps, summary = inf.simulate(inf.encode("Once upon a time, there was a little dog named Max."), prompt_len=5, max_steps=10)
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

---

## Testing

```bash
python -m unittest discover -s tests -t .           # everything (~2 min on CPU)
python -m unittest tests.test_model                 # one file
python -m unittest tests.test_model.TestModel.test_causal
```

The tests use tiny models and small temporary token files, all on CPU, so they don't need the GPU or the real dataset. They're safe to run during a training run. They use Python's built-in `unittest`, because pytest isn't installed in the shared venv; pytest would also run them unchanged.

| File | What it checks |
|---|---|
| [tests/test_model.py](tests/test_model.py) | output shapes; causality (future tokens don't change earlier logits); loss at init ≈ ln(vocab); 124.44M parameters for GPT-2 small; overfitting one batch; weight tying; learned vs. sinusoidal positions; architecture options; invalid configs; `generate` |
| [tests/test_config.py](tests/test_config.py) | the `tiny` / `gpt2` configs; typed overrides; `1e-3` in YAML; save/reload; every kind of invalid config |
| [tests/test_optim.py](tests/test_optim.py) | warmup and the cosine / linear / constant schedules; each optimizer and its settings; weight decay only on matrices |
| [tests/test_data.py](tests/test_data.py) | splitting stories on EOS; writing `.bin` files; `TokenLoader` windows (`y` = `x` shifted by one); `random_story` |
| [tests/test_metrics.py](tests/test_metrics.py) | token byte lengths match UTF-8 exactly; `evaluate()` against hand-computed values |
| [tests/test_inference.py](tests/test_inference.py) | the one-pass teacher-forced walk equals feeding each prefix separately; both simulation walks; checkpoint round trip |
| [tests/test_train.py](tests/test_train.py) | end to end: train → checkpoint → resume; refusing to overwrite; architecture and optimizer variants; a diverging run stops with a clear error; `--dry_run` |
| [tests/test_pretrained.py](tests/test_pretrained.py) | a random small HF GPT-2 converts to ours with identical logits (no download); Conv1D transposes; OpenAI's real GPT-2 matches HF in logits and greedy generation (skipped until the weights are downloaded) |
| [tests/test_plotting.py](tests/test_plotting.py) | the report contains every run and reads exactly the trainer's log columns; hostile run names can't inject markup; limits; PNG export (skipped without Chrome) |
| [tests/test_package.py](tests/test_package.py) | every module imports on its own (no circular imports); the real `out/tiny/ckpt.pt` still loads and predicts well (skipped if it isn't there) |

---

## Things to know

- **Sequence length is set only by the model config.** `model.seq_len` sizes the position embeddings and the causal mask, and the trainer passes the same value to `TokenLoader`. The `.bin` files are one flat token stream with no fixed row length, so the same data works for any context length. Windows are sampled at random and can cross story boundaries; EOS marks where a new story starts.
- **Context is 256 for now.** With hand-written attention, the stored `(B, heads, T, T)` attention matrices dominate memory on an 8 GB GPU. At T=1024 the 124M model only fits at batch 2 (see PLAN.md §6).
- **Metrics.** Training minimizes per-token cross-entropy. Perplexity is `exp(loss)`. Bits-per-byte expresses the same loss relative to the amount of UTF-8 text instead of the number of tokens, so it can be compared across tokenizers. With one tokenizer, loss and perplexity are enough.
- **Checkpoints.** `ckpt.pt` is the latest checkpoint, not the best one; it's overwritten at every eval (every 250 steps). It stores the model config, so `GPTInference.from_checkpoint` rebuilds the right model shape. Saves are atomic (write to a temp file, then rename), so it's safe to read during training. Checkpoints from before the config system still load: the new model options default to vanilla GPT-2.
- **Resuming.** `train.init_from=resume` restores the model, optimizer and step, and refuses to start if the model config differs from the checkpoint's. The LR schedule depends on `train.max_steps`, so keep it the same when resuming. Random-number state isn't restored, so a resumed run sees different batches than an uninterrupted one would.
- **Diverging runs.** If the loss becomes NaN or infinite, training stops with a suggestion (lower `optim.lr`, or enable `optim.grad_clip`). For example, SGD at `lr=0.3` with clipping off diverges within ~30 steps.
- **Inference while training.** Training `tiny` uses ~6.9 of 8 GB of GPU memory. Run inference with `--device cpu` while a run is going, to avoid crashing it with an out-of-memory error.
- **Dataset choice.** TinyStories **V2** (GPT-4-generated) is used rather than the default V1 split: ~5.6% of V1 stories contain garbled characters (`â€œ` instead of `"`), and V2 has none.

---

## Next steps

1. Train the 124M `gpt2` config (on TinyStories first, then a FineWeb-Edu slice).
2. Small architecture experiments with the config system, e.g. depth vs. width at a fixed parameter count, learned vs. sinusoidal positions, AdamW vs. SGD, compared in one `plot.py` report.
3. Fine-tune OpenAI's GPT-2 on TinyStories, starting from `load_hf_gpt2`, and compare it with training from scratch.
4. Later, as separate experiments: memory and speed optimizations (to get back to longer context), then RoPE, GQA, SwiGLU and RMSNorm.
