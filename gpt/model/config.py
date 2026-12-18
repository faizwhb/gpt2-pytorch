"""Architecture hyperparameters. The defaults reproduce GPT-2 small (124M)."""

from dataclasses import dataclass

ACTIVATIONS = ("gelu", "relu")  # implemented in gpt/model/mlp.py
POS_EMBEDDINGS = ("learned", "sinusoidal")  # implemented in gpt/model/embeddings.py


@dataclass
class GPTConfig:
    seq_len: int = 1024  # max context length
    vocab_size: int = 50257  # GPT-2 BPE vocab
    n_layer: int = 12  # number of transformer blocks (depth)
    n_head: int = 12  # attention heads per block
    n_embd: int = 768  # residual stream width
    mlp_ratio: int = 4  # MLP hidden width = mlp_ratio * n_embd
    activation: str = "gelu"  # MLP activation: "gelu" | "relu"
    dropout: float = 0.0
    bias: bool = True  # biases in Linear and LayerNorm layers (GPT-2 has them)
    tie_embeddings: bool = True  # output layer shares its weight with the token embedding
    pos_emb: str = "learned"  # "learned" (GPT-2: trainable table) | "sinusoidal" (fixed, original Transformer)

    def __post_init__(self):
        assert self.n_embd % self.n_head == 0, f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
        assert self.activation in ACTIVATIONS, f"activation must be one of {ACTIVATIONS}"
        assert self.pos_emb in POS_EMBEDDINGS, f"pos_emb must be one of {POS_EMBEDDINGS}"
        assert self.pos_emb != "sinusoidal" or self.n_embd % 2 == 0, "sinusoidal pos_emb needs an even n_embd"
