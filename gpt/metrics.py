"""Evaluation metrics.

All of these are views of the same number, the mean next-token cross-entropy L (in nats):
- perplexity      = exp(L)                      "effective number of equally likely choices per token"
- bits per token  = L / ln 2
- bits per byte   = L * n_tokens / (ln 2 * n_bytes)
  Normalizes by the amount of text instead of the number of tokens, so it can be compared across
  tokenizers (a model with a bigger vocab has fewer, "harder" tokens for the same text).
"""

import math
from contextlib import nullcontext

import torch

from gpt.training.loss import lm_loss


def perplexity(loss: float) -> float:
    return math.exp(loss) if loss < 700 else float("inf")  # math.exp overflows above ~709 (e.g. a diverged run)


def bits_per_token(loss: float) -> float:
    return loss / math.log(2)


def token_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Fraction of positions where the most likely next token is the correct one."""
    return (logits.argmax(dim=-1) == targets).float().mean().item()


@torch.no_grad()
def evaluate(model, loader, num_batches: int, autocast_ctx=nullcontext(), token_bytes: torch.Tensor | None = None) -> dict:
    """Loss, perplexity, bits/token, bits/byte (if token_bytes given) and accuracy over num_batches random batches."""
    model.eval()
    total_nats, total_tokens, total_bytes, total_correct = 0.0, 0, 0, 0
    for _ in range(num_batches):
        x, y = loader.get_batch()
        with autocast_ctx:
            logits = model(x)
            loss = lm_loss(logits, y)
        total_nats += loss.item() * y.numel()
        total_tokens += y.numel()
        total_correct += (logits.argmax(dim=-1) == y).sum().item()
        if token_bytes is not None:
            total_bytes += token_bytes.to(y.device)[y].sum().item()
    model.train()

    loss = total_nats / total_tokens
    metrics = {
        "loss": loss,
        "ppl": perplexity(loss),
        "bits_per_token": bits_per_token(loss),
        "acc": total_correct / total_tokens,
    }
    if token_bytes is not None:
        metrics["bits_per_byte"] = total_nats / (math.log(2) * total_bytes)
    return metrics
