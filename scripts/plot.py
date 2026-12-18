"""Plot training curves from one or more runs' log.csv into a self-contained HTML page.

Usage:
    python scripts/plot.py                                   # every out/<run>/ that has a log.csv
    python scripts/plot.py out/tiny                          # one run
    python scripts/plot.py out/tiny out/tiny_8L --out out/compare.html
    python scripts/plot.py out/tiny --png artifacts/training_curves_tiny.png   # also a static image (needs Chrome)
Then open the HTML file in a browser.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpt.plotting import find_runs, write_png, write_report  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", help="run directories containing log.csv (default: all of out/*/)")
    parser.add_argument("--out", default="out/training_curves.html")
    parser.add_argument("--png", default=None, help="also save a static PNG of the report here (needs Chrome)")
    args = parser.parse_args()

    runs = [Path(r) for r in args.runs] or find_runs(Path("out"))
    path = write_report(runs, Path(args.out))
    print(f"wrote {path} ({len(runs)} run{'s' if len(runs) != 1 else ''}: {', '.join(r.name for r in runs)})")
    if args.png:
        print(f"wrote {write_png(path, Path(args.png))}")
