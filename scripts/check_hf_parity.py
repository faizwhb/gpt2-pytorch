"""Check that our GPT implementation is exactly GPT-2: load OpenAI's weights into it and compare with Hugging Face.

Compares, on a few texts: the logits (max absolute difference), the top-1 predictions, and the loss;
then greedy generation from both models. Exits non-zero if anything disagrees.

Usage:
    python scripts/check_hf_parity.py                 # gpt2 (124M), downloads ~550 MB the first time
    python scripts/check_hf_parity.py --model gpt2-medium --device cuda
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpt.data import load_tokenizer  # noqa: E402
from gpt.model.pretrained import HF_MODELS, gpt_from_hf_model  # noqa: E402
from gpt.training.loss import lm_loss  # noqa: E402

TEXTS = [
    "Once upon a time, there was a little girl named Lily. She loved to play outside in the sun.",
    "The capital of France is Paris. The Eiffel Tower was completed in 1889 and is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
]
LOGIT_TOL = 1e-3  # fp32; the two implementations sum in a different order, so tiny differences are expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", choices=HF_MODELS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from transformers import GPT2LMHeadModel

    tok = load_tokenizer()
    hf = GPT2LMHeadModel.from_pretrained(args.model).to(args.device).eval()
    ours = gpt_from_hf_model(hf).to(args.device).eval()
    print(f"{args.model}: ours {ours.num_params() / 1e6:.2f}M params, HF {hf.num_parameters() / 1e6:.2f}M params\n")

    ok = True
    with torch.no_grad():
        for text in TEXTS:
            ids = torch.tensor([tok.encode(text)], device=args.device)
            a, b = ours(ids), hf(ids).logits
            diff = (a - b).abs().max().item()
            top1 = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
            loss_a, loss_b = lm_loss(a[:, :-1], ids[:, 1:]).item(), lm_loss(b[:, :-1], ids[:, 1:]).item()
            passed = diff < LOGIT_TOL and top1 == 1.0
            ok &= passed
            print(f"[{'PASS' if passed else 'FAIL'}] {text[:45]!r:50} {ids.shape[1]:3d} tokens | max |logit diff| {diff:.2e} "
                  f"| top-1 agree {top1:.0%} | loss ours {loss_a:.4f} / HF {loss_b:.4f}")

        prompt = torch.tensor([tok.encode("Once upon a time,")], device=args.device)
        ours_gen = ours.generate(prompt, max_new_tokens=30, top_k=1)[0].tolist()
        hf_gen = hf.generate(prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=30, do_sample=False,
                             pad_token_id=tok.eos_token_id)[0].tolist()
        same = ours_gen == hf_gen
        ok &= same
        print(f"\n[{'PASS' if same else 'FAIL'}] greedy generation identical for 30 tokens")
        print(f"  ours: {tok.decode(ours_gen)!r}")
        if not same:
            print(f"  HF:   {tok.decode(hf_gen)!r}")

    print(f"\n{'ALL CHECKS PASS: the implementation matches GPT-2' if ok else 'MISMATCH'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
