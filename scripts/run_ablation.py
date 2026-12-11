"""Compare raw baselines against the proposed hybrid pipeline.

Example
-------
``python scripts/run_ablation.py --dataset data/synthetic --limit 5``

``python scripts/run_ablation.py --variants proposed_hybrid baseline_sauvola``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import add_common_arguments, prepare  # noqa: E402
from src.evaluation.ablation_runner import (  # noqa: E402
    format_ablation_table,
    run_ablation,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Run the configured restoration/segmentation ablations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/synthetic"),
        help="Generated dataset directory.",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Subset of variant names (default: all configured variants).",
    )
    add_common_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = build_parser().parse_args(argv)
    config = prepare(args.config, args.log_level)
    result = run_ablation(
        args.dataset,
        config=config,
        output_dir=args.output,
        limit=args.limit,
        variant_names=args.variants,
    )
    print(format_ablation_table(result))
    if result["paths"]:
        print("\nReports:")
        for name, path in result["paths"].items():
            print(f"  {name:16s} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
