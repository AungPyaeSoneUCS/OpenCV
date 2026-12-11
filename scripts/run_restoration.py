"""Run the restoration pipeline on an image or a synthetic dataset.

Examples
--------
``python scripts/run_restoration.py --input data/synthetic/sample_0001/degraded.png``

``python scripts/run_restoration.py --dataset data/synthetic --output data/outputs/restoration``
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import (  # noqa: E402
    add_common_arguments,
    numeric_summary,
    prepare,
    reference_for_geometry,
)
from src.evaluation.manuscript_evaluator import load_dataset_samples  # noqa: E402
from src.evaluation.restoration_metrics import (  # noqa: E402
    aggregate_metrics,
    evaluate_restoration,
)
from src.restoration.pipeline import RestorationPipeline  # noqa: E402
from src.utils.io_utils import load_image, save_image, save_json  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Restore degraded manuscript pages and export intermediates.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Single degraded image.")
    source.add_argument("--dataset", type=Path, help="Generated dataset directory.")
    add_common_arguments(parser)
    return parser


def _run_single(
    image_path: Path,
    output_dir: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    pipeline = RestorationPipeline(config)
    result = pipeline.run(load_image(image_path, grayscale=False))
    sample_output = output_dir / image_path.stem
    saved = result.save_debug(sample_output, prefix=image_path.stem)
    save_image(sample_output / f"{image_path.stem}_restored_gray.png", result.restored_gray)
    save_image(sample_output / f"{image_path.stem}_restored_binary.png", result.binary)
    summary = result.to_dict()
    summary["input"] = str(image_path)
    summary["artifacts"] = saved
    save_json(summary, sample_output / f"{image_path.stem}_restoration.json")
    return summary


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = build_parser().parse_args(argv)
    config = prepare(args.config, args.log_level)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    deskew_enabled = bool(
        config.get("restoration", {}).get("deskew", {}).get("enabled", True)
    )
    pseudo_tolerance = int(
        config.get("evaluation", {}).get("pseudo_fm_tolerance", 2)
    )
    drd_window = int(config.get("evaluation", {}).get("drd_window", 5))

    if args.input is not None:
        summary = _run_single(Path(args.input), output_dir, config)
        print(f"Restored {args.input} -> {output_dir}")
        print(f"Deskew angle: {summary['deskew_angle']:.2f} deg")
        print(f"Summary: {output_dir / Path(args.input).stem / 'restoration_summary.json'}")
        return 0

    samples = load_dataset_samples(args.dataset, limit=args.limit)
    rows: list[dict[str, Any]] = []
    for sample in samples:
        pipeline = RestorationPipeline(config)
        result = pipeline.run(sample.degraded)
        sample_output = output_dir / sample.sample_id
        result.save_debug(sample_output, prefix=sample.sample_id)
        save_image(sample_output / f"{sample.sample_id}_restored_gray.png", result.restored_gray)
        save_image(sample_output / f"{sample.sample_id}_restored_binary.png", result.binary)
        reference, reference_ink, geometry = reference_for_geometry(
            sample, deskew_enabled
        )
        metrics = evaluate_restoration(
            reference,
            result.restored_gray,
            reference_ink,
            result.binary,
            pseudo_tolerance=pseudo_tolerance,
            drd_window=drd_window,
        )
        row = {
            "sample_id": sample.sample_id,
            "target_geometry": geometry,
            "deskew_angle": result.deskew_angle,
            **{key: float(value) for key, value in metrics.items()},
        }
        rows.append(row)
        print(f"{sample.sample_id}: {numeric_summary(row, ['psnr', 'ssim', 'fm', 'pseudo_fm'])}")

    if rows:
        aggregate = aggregate_metrics(rows)
        _write_csv(output_dir / "restoration_metrics.csv", rows)
        save_json(
            {"sample_count": len(rows), "metrics": aggregate},
            output_dir / "restoration_summary.json",
        )
        print(f"Mean metrics: {numeric_summary(aggregate, ['psnr', 'ssim', 'fm', 'pseudo_fm', 'drd'])}")
    print(f"Artifacts: {output_dir}")
    return 0


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
