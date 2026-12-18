"""Inspect a trained model.

Usage:
    # walk through a random validation story, showing the model's next-token guesses vs. the ground truth
    python scripts/inference.py --mode walk --ckpt out/tiny/ckpt.pt
    python scripts/inference.py --mode walk --text "Once upon a time, there was a little dog."

    # free generation
    python scripts/inference.py --mode generate --prompt "Once upon a time"
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpt.data import random_story  # noqa: E402
from gpt.inference import GPTInference  # noqa: E402


def show(tok: str) -> str:
    return repr(tok)[1:-1]  # make spaces/newlines visible without quotes


def walk(inf: GPTInference, ids: list[int], top_k: int):
    preds, summary = inf.teacher_forced(ids, top_k=top_k)
    print(f"\nground truth:\n{inf.decode(ids)}\n")
    print(f"{'pos':>4} | {'prefix (last 25 chars)':>25} | {'target':<12} | {'p(target)':>9} | {'rank':>5} | top-{top_k} predictions")
    print("-" * 110)
    for p in preds:
        prefix = inf.decode(ids[:p.position + 1])[-25:]
        hit = "*" if p.target_rank == 1 else " "
        top = "  ".join(f"{show(t)!s}:{prob:.2f}" for t, prob in p.top)
        print(f"{p.position:>4} | {show(prefix):>25} | {show(p.target):<12} | {p.target_prob:>9.3f} | {p.target_rank:>4}{hit} | {top}")
    print("-" * 110)
    print("  ".join(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" for k, v in summary.items()))
    print("(* = ground-truth token was the model's top prediction)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="out/tiny/ckpt.pt", help="checkpoint path, or hf:gpt2 for OpenAI's GPT-2")
    parser.add_argument("--mode", choices=["walk", "generate"], default="walk")
    parser.add_argument("--text", default=None, help="walk: ground-truth text (default: random val story)")
    parser.add_argument("--data_dir", default="data/tinystories")
    parser.add_argument("--max_tokens", type=int, default=60, help="walk: max tokens of the story to show")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--num_samples", type=int, default=2)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    inf = GPTInference.from_checkpoint(args.ckpt, args.device)
    if args.mode == "walk":
        eos_id = inf.tokenizer.eos_token_id
        ids = inf.encode(args.text) if args.text else random_story(Path(args.data_dir) / "val.bin", eos_id, args.max_tokens, args.seed)
        walk(inf, ids, args.top_k)
    else:
        for i in range(args.num_samples):
            print(f"\n--- sample {i + 1} ---\n{inf.generate(args.prompt, args.max_new_tokens, args.temperature)}")
