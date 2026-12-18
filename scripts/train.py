"""Train a GPT-2-style model from a YAML config.

Usage:
    python scripts/train.py --config tiny                         # configs/tiny.yaml
    python scripts/train.py --config tiny train.max_steps=300 train.out_dir=out/debug
    python scripts/train.py --config tiny model.n_layer=8 model.n_embd=512 train.out_dir=out/tiny_8L
    python scripts/train.py --config tiny optim.name=sgd optim.lr=0.1 train.out_dir=out/tiny_sgd
    python scripts/train.py --config tiny train.init_from=resume  # continue from out_dir/ckpt.pt
    python scripts/train.py --config tiny --dry_run               # print the resolved config and model size, then exit

Overrides are section.key=value for the sections model / optim / train (see configs/tiny.yaml for every option).
The training loop itself is in gpt/training/trainer.py.
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpt.config import config_to_dict, load_config  # noqa: E402
from gpt.model import GPT  # noqa: E402
from gpt.training.trainer import TrainingError, train  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="tiny", help="config name in configs/ (e.g. tiny, gpt2) or a path to a YAML file")
    parser.add_argument("--dry_run", action="store_true", help="print the resolved config and model size, then exit")
    parser.add_argument("overrides", nargs="*", help="section.key=value, e.g. model.n_layer=8 optim.lr=3e-4")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    print(yaml.safe_dump(config_to_dict(cfg), sort_keys=False))
    if args.dry_run:
        tokens_per_step = cfg.train.batch_size * cfg.train.grad_accum_steps * cfg.model.seq_len
        print(f"model: {GPT(cfg.model).num_params() / 1e6:.2f}M params | tokens/step: {tokens_per_step:,}")
        return

    try:
        train(cfg)
    except TrainingError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
