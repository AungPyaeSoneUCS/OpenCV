"""Generate the reproducible synthetic Myanmar manuscript benchmark.

Example
-------
``python scripts/generate_dataset.py --count 12 --output data/synthetic``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import add_common_arguments, prepare  # noqa: E402
from src.synthetic_data.generator import generate_dataset  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Generate clean/degraded synthetic Myanmar manuscript pages.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--count", type=int, default=10, help="Number of samples.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--rotation",
        type=float,
        default=None,
        help="Fixed skew angle in degrees (default: sample uniformly from config).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate samples that already exist.",
    )
    add_common_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = build_parser().parse_args(argv)
    config = prepare(args.config, args.log_level)
    rows = generate_dataset(
        output_dir=args.output,
        count=args.count,
        seed=args.seed,
        config=config,
        overwrite=args.overwrite,
        rotation_degrees=args.rotation,
    )
    print(f"Generated/kept {len(rows)} samples in {args.output}")
    print(f"Manifest: {Path(args.output) / 'manifest.csv'}")
    for row in rows[:5]:
        print(f"  {row['sample_id']}  angle={row.get('angle', '?')}")
    if len(rows) > 5:
        print(f"  ... {len(rows) - 5} more")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
