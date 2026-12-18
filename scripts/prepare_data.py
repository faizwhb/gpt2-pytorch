"""Download and tokenize TinyStories V2 into data/tinystories/{train,val}.bin

Usage: python scripts/prepare_data.py [--out_dir data/tinystories] [--num_proc 8]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpt.data.prepare import prepare_tinystories  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="data/tinystories")
    parser.add_argument("--num_proc", type=int, default=8)
    args = parser.parse_args()
    prepare_tinystories(args.out_dir, args.num_proc)
