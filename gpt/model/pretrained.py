"""Load OpenAI's pretrained GPT-2 weights (via Hugging Face) into our GPT class.

If our implementation is architecturally identical to GPT-2, the converted model produces the same logits
as Hugging Face's GPT2LMHeadModel. scripts/check_hf_parity.py and tests/test_pretrained.py check exactly that.

Name mapping (HF -> ours):
    transformer.wte / wpe / ln_f       -> wte / wpe / ln_f
    transformer.h.{i}.<rest>           -> blocks.{i}.<rest>      (ln_1, attn.c_attn, attn.c_proj, ln_2, mlp.c_fc, mlp.c_proj)
    lm_head.weight                     -> tied to wte.weight in both
HF stores the four projection matrices as Conv1D with shape (in, out); nn.Linear uses (out, in), so they are transposed.
"""

import torch

from gpt.model.config import GPTConfig
from gpt.model.gpt import GPT

HF_MODELS = ("gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl")  # 124M, 355M, 774M, 1.5B
_CONV1D = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def config_from_hf(hf_config) -> GPTConfig:
    assert hf_config.activation_function == "gelu_new", "GPT-2 uses the tanh-approximated GELU ('gelu_new')"
    assert hf_config.layer_norm_epsilon == 1e-5, "nn.LayerNorm's default eps is 1e-5"
    return GPTConfig(seq_len=hf_config.n_positions, vocab_size=hf_config.vocab_size, n_layer=hf_config.n_layer,
                     n_head=hf_config.n_head, n_embd=hf_config.n_embd, dropout=0.0)


def convert_hf_state_dict(hf_sd: dict) -> dict:
    """Rename HF GPT2LMHeadModel parameters to ours and transpose the Conv1D weights."""
    sd = {}
    for key, value in hf_sd.items():
        if key.endswith((".attn.bias", ".attn.masked_bias")):  # causal-mask buffers in older HF versions
            continue
        new = key.removeprefix("transformer.").replace("h.", "blocks.", 1) if key.startswith("transformer.h.") \
            else key.removeprefix("transformer.")
        if new.endswith(_CONV1D):
            value = value.t()
        sd[new] = value.contiguous()
    return sd


def gpt_from_hf_model(hf_model) -> GPT:
    """Build our GPT from an already-loaded HF GPT2LMHeadModel."""
    model = GPT(config_from_hf(hf_model.config))
    sd = convert_hf_state_dict(hf_model.state_dict())
    expected, got = set(model.state_dict()), set(sd)
    if expected != got:
        raise ValueError(f"parameter names don't line up: missing {sorted(expected - got)[:5]}, "
                         f"unexpected {sorted(got - expected)[:5]}")
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if tensor.shape != sd[name].shape:
                raise ValueError(f"{name}: ours {tuple(tensor.shape)} vs HF {tuple(sd[name].shape)}")
    model.load_state_dict(sd)
    return model


def load_hf_gpt2(name: str = "gpt2") -> GPT:
    """Download (first time) and convert one of OpenAI's GPT-2 checkpoints: gpt2, gpt2-medium, gpt2-large, gpt2-xl."""
    from transformers import GPT2LMHeadModel

    return gpt_from_hf_model(GPT2LMHeadModel.from_pretrained(name)).eval()
