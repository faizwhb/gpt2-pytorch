"""Absolute positional embeddings: one vector per position, added to the token embedding."""

import math

import torch
import torch.nn as nn

from gpt.model.config import GPTConfig


def sinusoidal_table(seq_len: int, dim: int) -> torch.Tensor:
    """(seq_len, dim) fixed position encodings from "Attention Is All You Need":
    even dims sin(pos / 10000^(i/dim)), odd dims cos(...), so each position gets a unique pattern of waves."""
    pos = torch.arange(seq_len).unsqueeze(1)
    freq = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
    table = torch.zeros(seq_len, dim)
    table[:, 0::2] = torch.sin(pos * freq)
    table[:, 1::2] = torch.cos(pos * freq)
    return table


class PositionalEmbedding(nn.Module):
    """Returns the (T, n_embd) position vectors for positions 0..T-1.

    learned:    a trainable (seq_len, n_embd) table, row t = the vector for position t (GPT-2)
    sinusoidal: a fixed table, stored as a non-trainable buffer and not saved in checkpoints

    The learned table is a parameter named `weight`, so as GPT.wpe its checkpoint key is "wpe.weight",
    the same as the nn.Embedding the model used originally.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.kind = config.pos_emb
        if self.kind == "learned":
            self.weight = nn.Parameter(torch.empty(config.seq_len, config.n_embd))
            nn.init.normal_(self.weight, mean=0.0, std=0.02)
        else:
            self.register_buffer("table", sinusoidal_table(config.seq_len, config.n_embd), persistent=False)

    def forward(self, T: int) -> torch.Tensor:
        return self.weight[:T] if self.kind == "learned" else self.table[:T]
