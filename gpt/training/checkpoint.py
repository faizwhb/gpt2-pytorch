"""Saving and loading training checkpoints.

A checkpoint is a dict with:
    model           model state_dict
    optimizer       optimizer state_dict (for resuming)
    step            last completed training step
    best_val_loss   lowest val loss seen so far
    model_config    asdict(GPTConfig), enough to rebuild the model for inference
    config          the full resolved experiment config (absent in checkpoints made before configs existed)
"""

import os
from dataclasses import asdict
from pathlib import Path

import torch

from gpt.config import Config, config_to_dict
from gpt.model import GPT, GPTConfig


def save_checkpoint(path: Path, model: GPT, optimizer, step: int, cfg: Config, best_val: float):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_val_loss": best_val,
        "model_config": asdict(cfg.model),
        "config": config_to_dict(cfg),
    }, tmp)
    os.replace(tmp, path)  # atomic: readers never see a half-written checkpoint


def load_checkpoint(path: Path, device: str = "cpu") -> dict:
    return torch.load(path, map_location=device)


def model_from_checkpoint(ckpt: dict) -> GPT:
    """Rebuild the model described by ckpt["model_config"] and load its weights."""
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    return model
