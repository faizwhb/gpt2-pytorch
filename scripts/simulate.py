"""Simulate ground truth vs. prediction walks over one story.

Both walks start from the same true prompt (the first --prompt_tokens tokens of the story):
- teacher-forced: at every step the model sees the TRUE prefix and guesses the next token (what training measures)
- free-running:   the model continues from ITS OWN guesses (what generation does), so once it makes one
                  mistake it is predicting from a story that no longer matches the ground truth

Usage:
    python scripts/simulate.py                                  # random validation story, greedy
    python scripts/simulate.py --seed 0 --prompt_tokens 12 --steps 40
    python scripts/simulate.py --text "Once upon a time, there was a little dog named Max." --prompt_tokens 5
    python scripts/simulate.py --temperature 0.8 --top_k 50     # sample instead of greedy in the free-running walk
    python scripts/simulate.py --interactive                    # one step per Enter key
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpt.data import random_story  # noqa: E402
from gpt.inference import GPTInference, SimulationStep  # noqa: E402

TOK_W = 12  # column width for a token


def show(tok: str) -> str:
    """Token with spaces/newlines made visible, cut to the column width."""
    s = repr(tok)[1:-1]
    return s if len(s) <= TOK_W else s[:TOK_W - 1] + "…"


def mark(correct: bool) -> str:
    return "✓" if correct else "✗"


HEADER = (f"{'pos':>4} | {'truth':<{TOK_W}} || {'teacher-forced guess':<{TOK_W + 2}} {'p':>5} {'p(truth)':>8} "
          f"|| {'free-running guess':<{TOK_W + 2}} {'p':>5} {'p(truth)':>8}")


def row(s: SimulationStep) -> str:
    return (f"{s.position:>4} | {show(s.truth):<{TOK_W}} || "
            f"{show(s.forced_pred):<{TOK_W}} {mark(s.forced_correct)} {s.forced_pred_prob:>5.2f} {s.forced_truth_prob:>8.3f} || "
            f"{show(s.free_pred):<{TOK_W}} {mark(s.free_correct)} {s.free_pred_prob:>5.2f} {s.free_truth_prob:>8.3f}")


def print_table(steps: list[SimulationStep], interactive: bool):
    print(HEADER)
    print("-" * len(HEADER))
    for i, s in enumerate(steps):
        if not s.free_correct and not s.diverged:
            print(">>> free-running walk leaves the ground truth here; from now on it predicts from its own story")
        print(row(s))
        if interactive and i < len(steps) - 1:
            answer = input("[Enter] next step, [a] show all, [q] stop: ").strip().lower()
            if answer == "a":
                interactive = False
            elif answer == "q":
                break
    print("-" * len(HEADER))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="out/tiny/ckpt.pt", help="checkpoint path, or hf:gpt2 for OpenAI's GPT-2")
    parser.add_argument("--text", default=None, help="ground-truth text (default: random validation story)")
    parser.add_argument("--data_dir", default="data/tinystories")
    parser.add_argument("--max_tokens", type=int, default=120, help="max story length to load")
    parser.add_argument("--prompt_tokens", type=int, default=10, help="true tokens given to both walks before predicting")
    parser.add_argument("--steps", type=int, default=40, help="number of tokens to predict")
    parser.add_argument("--temperature", type=float, default=0.0, help="free-running walk: 0 = greedy, >0 = sample")
    parser.add_argument("--top_k", type=int, default=None, help="free-running walk: sample only from the top-k tokens")
    parser.add_argument("--seed", type=int, default=None, help="which random validation story to pick")
    parser.add_argument("--interactive", action="store_true", help="advance one step per Enter key")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    inf = GPTInference.from_checkpoint(args.ckpt, args.device)
    eos_id = inf.tokenizer.eos_token_id
    ids = inf.encode(args.text) if args.text else random_story(Path(args.data_dir) / "val.bin", eos_id, args.max_tokens, args.seed)

    steps, summary = inf.simulate(ids, args.prompt_tokens, args.steps, args.temperature, args.top_k)
    prompt_len = steps[0].position
    prompt = inf.decode(ids[:prompt_len])
    mode = "greedy" if args.temperature == 0 else f"sampling, temperature {args.temperature}, top-k {args.top_k}"

    print(f"\nprompt given to both walks ({prompt_len} tokens): {prompt!r}")
    print(f"free-running walk: {mode}\n")
    print_table(steps, args.interactive)

    print("\nGROUND TRUTH:")
    print(f"  {prompt}[{''.join(s.truth for s in steps)}]")
    print("TEACHER-FORCED GUESSES (each one made from the true prefix, so this is not a story the model would write):")
    print(f"  {prompt}[{''.join(s.forced_pred for s in steps)}]")
    print("FREE-RUNNING (the model continuing on its own):")
    print(f"  {prompt}[{''.join(s.free_pred for s in steps)}]")
    print("  ([...] = predicted part)\n")

    n = summary["steps"]
    print(f"teacher-forced: {summary['forced_top1_acc']:.0%} of {n} guesses correct | "
          f"loss {summary['forced_loss']:.3f} | ppl {summary['forced_ppl']:.2f}")
    print(f"free-running:   matched the ground truth for {summary['free_tokens_before_divergence']} tokens before diverging | "
          f"{summary['free_matches']:.0%} of positions match overall")
    print("columns: p = probability of the guessed token, p(truth) = probability given to the true token")


if __name__ == "__main__":
    main()
