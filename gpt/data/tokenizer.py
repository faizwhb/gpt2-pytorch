"""The GPT-2 BPE tokenizer (from Hugging Face) and helpers for working with its tokens."""

import torch

TOKENIZER_NAME = "gpt2"
EOS_TEXT = "<|endoftext|>"


def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    tok.model_max_length = int(1e9)  # we only tokenize here, never feed whole docs to a model
    return tok


def _gpt2_byte_decoder() -> dict[str, int]:
    """GPT-2's printable-char -> byte map (inverse of bytes_to_unicode from the original GPT-2 code)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_byte_lengths(tokenizer) -> torch.Tensor:
    """(vocab_size,) tensor: number of UTF-8 bytes each token id decodes to.

    GPT-2 BPE is byte-level, so every token is an exact byte string. Its vocab stores those bytes with
    each byte mapped to a printable unicode char; the byte decoder undoes that mapping.
    Special tokens (<|endoftext|>) count as 1 byte, like a separator character.
    """
    byte_decoder = _gpt2_byte_decoder()
    special = set(tokenizer.all_special_ids)
    lengths = torch.zeros(len(tokenizer), dtype=torch.long)
    for tok_str, tok_id in tokenizer.get_vocab().items():
        lengths[tok_id] = 1 if tok_id in special else len(bytes(byte_decoder[c] for c in tok_str))
    return lengths
