"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys

from .data import IntegrityError
from .pipeline import run_analysis


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the locked Honest Brainwaves analysis.")
    parser.add_argument("--data-dir", default="data", help="Dataset root (default: data)")
    parser.add_argument(
        "--output-dir",
        default="outputs/honest_brainwaves",
        help="Ignored output directory (default: outputs/honest_brainwaves)",
    )
    args = parser.parse_args()
    try:
        output = run_analysis(args.data_dir, args.output_dir)
    except Exception as exc:
        print(f"ANALYSIS FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Outputs: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
