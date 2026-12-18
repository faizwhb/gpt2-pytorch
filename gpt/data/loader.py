"""Reading token files: random training windows and whole stories."""

import random

import numpy as np
import torch


def random_story(bin_path: str, eos_id: int, max_tokens: int, seed: int | None = None) -> list[int]:
    """Token ids of a random story from a token file, starting right after an EOS separator.

    Stops at the story's EOS (included) or after max_tokens, whichever comes first.
    """
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    starts = np.flatnonzero(data[:-max_tokens] == eos_id) + 1
    start = random.Random(seed).choice(starts.tolist())
    ids = data[start:start + max_tokens].tolist()
    return ids[:ids.index(eos_id) + 1] if eos_id in ids else ids


class TokenLoader:
    """Samples random (x, y) windows of length seq_len from a flat uint16 token file."""

    def __init__(self, bin_path: str, batch_size: int, seq_len: int, device: str = "cpu"):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        T = self.seq_len
        starts = torch.randint(len(self.data) - T - 1, (self.batch_size,)).tolist()
        chunks = [torch.from_numpy(self.data[s:s + T + 1].astype(np.int64)) for s in starts]
        batch = torch.stack(chunks)  # (B, T+1)
        x, y = batch[:, :-1], batch[:, 1:]  # y is x shifted left by one
        return x.to(self.device), y.to(self.device)
