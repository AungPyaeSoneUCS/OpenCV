"""Evaluate the full restoration + segmentation pipeline on a dataset.

Example
-------
``python scripts/evaluate.py --dataset data/synthetic --output data/outputs/evaluation``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import add_common_arguments, prepare  # noqa: E402
from src.evaluation.manuscript_evaluator import evaluate_dataset  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Compute restoration and segmentation metrics for a dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/synthetic"),
        help="Generated dataset directory.",
    )
    parser.add_argument(
        "--variant",
        default="proposed_hybrid",
        help="Variant name written into the report.",
    )
    add_common_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = build_parser().parse_args(argv)
    config = prepare(args.config, args.log_level)
    result = evaluate_dataset(
        args.dataset,
        config=config,
        output_dir=args.output,
        limit=args.limit,
        variant=args.variant,
    )
    summary = result["summary"]
    print(f"Evaluated {len(result['rows'])} samples")
    for key in (
        "psnr",
        "ssim",
        "fm",
        "pseudo_fm",
        "drd",
        "lines_f1@0.50",
        "clusters_f1@0.50",
        "glyphs_f1@0.50",
        "glyphs_f1@0.75",
    ):
        if key in summary:
            print(f"  {key:20s} {summary[key]:.4f}")
    if result["paths"]:
        print("Reports:")
        for name, path in result["paths"].items():
            print(f"  {name:16s} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
