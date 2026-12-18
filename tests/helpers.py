"""Shared helpers for the tests: tiny models and small token files, all on CPU."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from gpt.data import load_tokenizer
from gpt.model import GPTConfig

GPT2_VOCAB = 50257
EOS_ID = 50256


def small_config(**overrides) -> GPTConfig:
    """A model small enough to build and run in milliseconds."""
    return GPTConfig(**{**dict(seq_len=32, vocab_size=100, n_layer=2, n_head=2, n_embd=32), **overrides})


@lru_cache(maxsize=1)
def tokenizer():
    return load_tokenizer()


def write_tokens(path: Path, ids) -> Path:
    np.asarray(ids, dtype=np.uint16).tofile(path)
    return path
