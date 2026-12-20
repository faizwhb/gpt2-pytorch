# GPT-2 From Scratch: Implementation Plan

Goal: implement and pretrain a vanilla GPT-2-style decoder-only transformer.
- **Model + training loop:** pure PyTorch.
- **Data prep:** Hugging Face `datasets` + the GPT-2 tokenizer.
- **Architecture:** learned absolute positional embeddings, standard multi-head attention, GELU MLP, pre-LayerNorm, tied embeddings. No RoPE, no GQA.
- **Configurable** depth, width and other architecture options, plus the optimizer, so variations can be tried without editing code.

Usage, entry points and results are in [README.md](README.md). This file records the design and progress against the plan.

---

## 1. Environment

Create a Python 3.12 environment and install the pinned packages:

```bash
python -m venv .venv              # create the environment
source .venv/bin/activate         # activate it
pip install -r requirements.txt   # torch 2.6, datasets, transformers, tokenizers, pyyaml, pillow
```

`requirements.txt` pins the versions the project was tested with (torch 2.6.0, datasets 4.8.3, transformers 5.3.0,
tokenizers 0.22.2). For torch, install the build that matches your CUDA version. The tests use the built-in `unittest`,
so nothing extra is needed to run them.

---

## 2. Code layout

```
gpt/                  # library
  config.py           # experiment config (model + optim + train), YAML + command-line overrides
  model/              # config.py (GPTConfig), embeddings.py, attention.py, mlp.py, gpt.py (Block, GPT),
                      # pretrained.py (OpenAI GPT-2 weights → GPT)
  data/               # tokenizer.py, prepare.py (TinyStories → .bin), loader.py (TokenLoader, random_story)
  training/           # loss.py, optim.py, checkpoint.py, trainer.py (train loop)
  metrics.py          # perplexity, bits/token, bits/byte, accuracy, evaluate()
  inference.py        # GPTInference: generate, teacher_forced, simulate
  plotting.py         # training curves → self-contained HTML report
scripts/              # thin CLIs: prepare_data.py, train.py, inference.py, simulate.py, plot.py, check_hf_parity.py,
                      # draw_diagrams.py
configs/              # tiny.yaml (every option, commented), gpt2.yaml
tests/                # unittest suite (CPU only)
artifacts/            # generated images kept in the repo: training curves, architecture diagrams (README figures)
data/tinystories/     # generated: train.bin, val.bin
out/                  # generated: <run>/{ckpt.pt, log.csv, config.yaml}, training_curves.html
```

Principles:
- Library code lives in `gpt/`. Scripts only parse arguments and call into it.
- Each model component has its own file, so variants (e.g. a different attention) go in one place.
- All run settings come from a config file and command-line overrides, never from editing code.

---

## 3. Data (`gpt/data/`)

1. Load **TinyStories V2** (`roneneldan/TinyStories`, files `TinyStoriesV2-GPT4-{train,valid}.txt`, stories separated by `<|endoftext|>`). It has ~2.7M stories, ~550M GPT-2 tokens, all in simple children's-story English.
   Use V2, not the default V1 parquet split: about 5.6% of V1 stories contain mojibake (`â€œ` for `“`), while V2 has none.
   Later, a slice of **FineWeb-Edu** (`HuggingFaceFW/fineweb-edu`, `sample-10BT`) for a larger run.
2. Stream the stories into an on-disk dataset with `Dataset.from_generator`. Loading the 2.2 GB file into an in-memory dataset ran out of RAM once `map` started 8 worker processes.
3. Tokenize with the GPT-2 tokenizer via `ds.map(batched=True, num_proc=8)`, appending EOS after each story.
4. Concatenate all tokens and save them as flat `uint16` arrays: `train.bin` (541.5M tokens, 2,717,495 stories) and `val.bin` (5.5M tokens, 27,630 stories).

**Batching** (`TokenLoader` in `gpt/data/loader.py`): `np.memmap` the `.bin` file, pick `B` random offsets, and slice `T+1` tokens so that `x = chunk[:-1]`, `y = chunk[1:]`.
The `.bin` files have no fixed row length. The sequence length comes from `model.seq_len`, which the trainer passes to `TokenLoader`, so the same data works for any context length.

---

## 4. Model (`gpt/model/`)

`GPTConfig` (`gpt/model/config.py`); the defaults are GPT-2 small:

| Field | Default | Meaning |
|---|---|---|
| `seq_len` | 1024 | max context length (the configs use 256, see §6) |
| `vocab_size` | 50257 | GPT-2 BPE |
| `n_layer` / `n_head` / `n_embd` | 12 / 12 / 768 | depth / heads / width (`n_head` must divide `n_embd`) |
| `mlp_ratio` | 4 | MLP hidden width = `mlp_ratio × n_embd` |
| `activation` | `gelu` | `gelu` (tanh approximation, as GPT-2) or `relu` |
| `dropout` | 0.0 | |
| `bias` | true | biases in Linear and LayerNorm |
| `tie_embeddings` | true | output layer shares the token-embedding weight |
| `pos_emb` | `learned` | `learned` (trainable table, GPT-2) or `sinusoidal` (fixed) |

| Module | File | Details |
|---|---|---|
| Token embedding | `gpt.py` | `nn.Embedding(vocab_size, n_embd)` |
| `PositionalEmbedding` | `embeddings.py` | absolute: one vector per position, added to the token embedding. Learned `(seq_len, n_embd)` parameter (checkpoint key `wpe.weight`), or a fixed sinusoidal buffer |
| `CausalSelfAttention` | `attention.py` | `Linear(C, 3C)` for Q, K, V → split into heads `(B, nh, T, hd)` → `softmax((QKᵀ)/√hd + causal mask) @ V` → merge heads → `Linear(C, C)` |
| `MLP` | `mlp.py` | `Linear(C, mlp_ratio·C)` → activation → `Linear(mlp_ratio·C, C)` |
| `Block` | `gpt.py` | `x = x + attn(ln_1(x))`; `x = x + mlp(ln_2(x))` |
| Output | `gpt.py` | final LayerNorm → `Linear(C, vocab)`, weight tied to the token embedding by default |

- **Init:** weights ~ N(0, 0.02), biases 0. Residual projections (`c_proj`) are scaled by `1/√(2·n_layer)`.
- **`forward(idx)`** returns logits of shape `(B, T, vocab)`. The loss is computed separately by `lm_loss(logits, targets)` in `gpt/training/loss.py`.
- **`generate(idx, max_new_tokens, temperature, top_k, eos_id)`** is a simple autoregressive sampling loop with no KV cache. It stops early when every sequence has produced `eos_id`.

---

## 5. Training (`gpt/training/`, `gpt/config.py`)

**Configuration.** One YAML file per experiment in `configs/`, with `model` / `optim` / `train` sections, mapped to `GPTConfig` / `OptimConfig` / `TrainConfig`.
- Any option can be overridden on the command line as `section.key=value`.
- Values are converted to the field's type; PyYAML would otherwise read `1e-3` as a string.
- Unknown options, wrong types and invalid choices fail before training starts.
- The resolved config is saved to `out/<run>/config.yaml` and stored in the checkpoint.

**Optimizer** (`optim.py`):
- `adamw` (default; betas (0.9, 0.95)), `adam` or `sgd` (momentum 0.9).
- Weight decay 0.1 on weight matrices and embeddings only, not biases or LayerNorm.

**LR schedule** (`optim.py`):
- Linear warmup (500 steps), then `cosine` (default), `linear` or `constant`, decaying to `min_lr`.
- Per config: `tiny` 1e-3 → 1e-4, `gpt2` 6e-4 → 6e-5.

**Training loop** (`trainer.py`):
- Gradient accumulation to get a reasonable batch size within 8 GB (see §6 for tokens per step).
- Gradient clipping at 1.0 (`optim.grad_clip`, 0 = off).
- bf16 autocast on CUDA.
- Every 250 steps: evaluate on 50 train and 50 val batches, append to `log.csv`, and save `ckpt.pt` (the latest checkpoint, written atomically). Every 500 steps: print a text sample.
- Stops with a clear error if the loss becomes NaN or infinite.
- `train.init_from=resume` continues from `ckpt.pt` and checks the model config matches.
- A scratch run won't overwrite an existing checkpoint unless `train.overwrite=true`.

**Metrics** (`gpt/metrics.py`), all derived from the mean next-token cross-entropy *L*:
- perplexity = `exp(L)`
- bits per token = `L / ln 2`
- bits per byte = total bits / UTF-8 bytes of the target text. This is the tokenizer-independent version.
- next-token accuracy (top-1)

---

## 6. Model sizes

Measured on the RTX 4070 Laptop (bf16, hand-written attention):

| Config | Layers / Heads / Dim | Context | Params | Micro-batch × accum | Tokens / step | Peak mem | Throughput | Data |
|---|---|---|---|---|---|---|---|---|
| `tiny` | 6 / 6 / 384 | 256 | 30.0M | 32 × 4 (64 OOMs) | 32,768 | 5.7 GB | ~44–50k tok/s | TinyStories |
| `gpt2` | 12 / 12 / 768 | 256 | 123.9M | 16 × 32 (24 OOMs) | 131,072 | 6.1 GB | ~15k tok/s | TinyStories, then FineWeb-Edu slice |

Context is 256 for now: at T=1024 the stored (B, heads, T, T) attention matrices limit gpt2 to batch 2 (~8k tok/s),
and at T=512 to batch 4 (~11k tok/s). Longer context comes back once memory is optimized.
At T=1024 the gpt2 shape has 124.4M parameters, matching GPT-2 small; the difference is the position table.

---

## 7. Sanity checks → test suite (`tests/`)

The checks planned here are now automated (64 tests, CPU only, ~2 min: `python -m unittest discover -s tests -t .`):

1. ✓ Output shape is `(B, T, vocab)`.
2. ✓ **Causality:** changing future tokens doesn't change earlier logits.
3. ✓ Loss at init ≈ `ln(vocab)`.
4. ✓ The model can overfit a single batch.
5. ✓ The GPT-2 small config has 124.44M parameters.
6. ✓ Load OpenAI's pretrained GPT-2 weights into our model and check that the logits match Hugging Face's `GPT2LMHeadModel`.
   Max |logit difference| 6.1e-5 to 1.7e-4 (float32 rounding), 100% top-1 agreement, identical loss and greedy generation:
   the architecture is exactly GPT-2. Run it with `scripts/check_hf_parity.py`.
   `tests/test_pretrained.py` checks the conversion offline with a random small HF model, and with the real weights once they're downloaded.

Also covered:
- **Config:** loading, overrides and validation.
- **Optimizers and schedules.**
- **Data:** splitting on EOS, `.bin` writing, `TokenLoader` windows.
- **Metrics:** byte lengths and `evaluate()`.
- **Inference:** the one-pass teacher-forced walk matches step-by-step; both simulation walks.
- **End-to-end training:** train → checkpoint → resume, overwrite protection, architecture/optimizer variants, clean stop on divergence.
- **Package:** each module imports on its own; the trained `out/tiny/ckpt.pt` still loads.
- **Plotting:** the report reads exactly the trainer's log columns; run names can't inject markup.

Bugs the tests found:
- `_write_bin` failed on datasets with fewer rows than its 64 chunks.
- `perplexity()` crashed with `OverflowError` for losses above ~709, so a diverging run crashed in logging before the NaN check could run.
- The plot report embedded run names in its JSON with a raw `<`; every `<` is now escaped as `\u003c`.

---

## 8. Steps

1. ✓ Model + checks 1–3, 5
2. ✓ Training loop; check 4 (overfit one batch)
3. ✓ `scripts/prepare_data.py` for TinyStories V2
4. ✓ Train `tiny` and sample stories: 10k steps, 328M tokens, 2h11m. Final val loss 1.355, perplexity 3.88, 0.484 bits/byte, 64.3% next-token accuracy. Details are in the README.
5. ✓ Inference tools: `GPTInference`, `scripts/inference.py` (generate, teacher-forced walk), `scripts/simulate.py` (teacher-forced vs. free-running walks)
6. ✓ Config system: YAML configs + overrides; configurable architecture (depth, width, heads, MLP ratio, activation, bias, weight tying, positional embedding) and optimizer (AdamW / Adam / SGD, cosine / linear / constant schedule)
7. ✓ Test suite (§7)
8. ✓ Restructure into the `gpt/` package (§2)
9. ✓ Check 6: HF GPT-2 weight parity (`gpt/model/pretrained.py`, `scripts/check_hf_parity.py`); inference tools accept `--ckpt hf:gpt2`.
   On TinyStories val, `tiny` (30M) reaches loss 1.352 vs. OpenAI GPT-2 (124M) 2.618: the in-domain specialist wins.
10. ✓ Training curves: `scripts/plot.py` → `out/training_curves.html` (summary table, loss / bits-per-byte / accuracy / LR charts, data tables; several runs per report);
    `--svg` draws the README figure (loss, accuracy, learning rate) as `artifacts/training_curves_tiny.svg`
11. ✓ Architecture diagrams (`scripts/draw_diagrams.py` → `artifacts/*.svg`): overview (blocks on the residual stream), one transformer block, multi-head attention, input/output layers
12. ☐ Train `gpt2` (124M), on TinyStories first
13. ☐ FineWeb-Edu data prep and a `gpt2` run on it
14. ☐ Architecture experiments with the config system (depth vs. width, learned vs. sinusoidal positions, optimizers), compared in one plot report
15. ☐ Fine-tune OpenAI GPT-2 on TinyStories and compare with training from scratch
16. ☐ Later: memory/speed optimizations for longer context; RoPE, GQA, SwiGLU, RMSNorm
