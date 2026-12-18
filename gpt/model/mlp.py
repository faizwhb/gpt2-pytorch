"""Position-wise feed-forward network: Linear -> activation -> Linear."""

import torch
import torch.nn as nn

from gpt.model.config import GPTConfig

ACTIVATION_LAYERS = {
    "gelu": lambda: nn.GELU(approximate="tanh"),  # GPT-2 used the tanh approximation
    "relu": nn.ReLU,
}


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        hidden = config.mlp_ratio * config.n_embd
        self.c_fc = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.act = ACTIVATION_LAYERS[config.activation]()
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.act(self.c_fc(x))))
