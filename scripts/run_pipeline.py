"""End-to-end CLI: generate -> restore -> segment -> evaluate -> export.

Examples
--------
``python scripts/run_pipeline.py --dataset data/synthetic --limit 3``

``python scripts/run_pipeline.py --generate-count 5 --dataset data/synthetic --limit 5``

``python scripts/run_pipeline.py --input my_page.png --output data/outputs/single``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import add_common_arguments, prepare  # noqa: E402
from src.evaluation.manuscript_evaluator import (  # noqa: E402
    evaluate_dataset,
    load_dataset_samples,
)
from src.restoration.pipeline import RestorationPipeline  # noqa: E402
from src.segmentation.pipeline import SegmentationPipeline  # noqa: E402
from src.synthetic_data.generator import generate_dataset  # noqa: E402
from src.utils.io_utils import load_image, save_json  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Run the complete manuscript restoration and segmentation workflow.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/synthetic"),
        help="Dataset directory used when --input is omitted.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional single degraded image to process instead of a dataset.",
    )
    parser.add_argument(
        "--generate-count",
        type=int,
        default=0,
        help="Generate this many synthetic samples before processing (0 = skip).",
    )
    parser.add_argument(
        "--rotation",
        type=float,
        default=None,
        help="Fixed skew angle used while generating a dataset.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate existing synthetic samples.",
    )
    parser.add_argument(
        "--no-artifacts",
        dest="artifacts",
        action="store_false",
        help="Skip per-sample overlay/glyph exports (metrics only).",
    )
    parser.set_defaults(artifacts=True)
    add_common_arguments(parser)
    return parser


def _export_sample_artifacts(
    sample: Any,
    config: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    restoration = RestorationPipeline(config).run(sample.degraded)
    segmentation = SegmentationPipeline(config).run(
        restoration.binary, restoration.restored_gray
    )
    restoration_dir = output_dir / sample.sample_id / "restoration"
    segmentation_dir = output_dir / sample.sample_id / "segmentation"
    restoration.save_debug(restoration_dir, prefix=sample.sample_id)
    segmentation.save_debug(segmentation_dir, prefix=sample.sample_id)
    segmentation.export_glyphs(
        segmentation_dir / "glyphs",
        image=restoration.restored_gray,
        export_clusters=True,
    )
    summary = {
        "sample_id": sample.sample_id,
        "deskew_angle": restoration.deskew_angle,
        "restoration": restoration.to_dict(),
        "segmentation": segmentation.to_dict(),
    }
    save_json(summary, output_dir / sample.sample_id / "run_summary.json")
    return summary


def _run_single(
    image_path: Path,
    config: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    restoration = RestorationPipeline(config).run(load_image(image_path, grayscale=False))
    segmentation = SegmentationPipeline(config).run(
        restoration.binary, restoration.restored_gray
    )
    restoration.save_debug(output_dir / "restoration", prefix=image_path.stem)
    segmentation.save_debug(output_dir / "segmentation", prefix=image_path.stem)
    segmentation.export_glyphs(
        output_dir / "segmentation" / "glyphs",
        image=restoration.restored_gray,
        export_clusters=True,
    )
    summary = {
        "input": str(image_path),
        "deskew_angle": restoration.deskew_angle,
        "restoration": restoration.to_dict(),
        "segmentation": segmentation.to_dict(),
    }
    save_json(summary, output_dir / "run_summary.json")
    return summary


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = build_parser().parse_args(argv)
    config = prepare(args.config, args.log_level)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.input is not None:
        summary = _run_single(Path(args.input), config, output_dir)
        segmentation = summary["segmentation"]
        print(
            f"Processed {args.input}: {segmentation['line_count']} lines, "
            f"{segmentation['glyph_count']} glyphs, {segmentation['cluster_count']} clusters"
        )
        print(f"Artifacts: {output_dir}")
        return 0

    if args.generate_count > 0:
        rows = generate_dataset(
            output_dir=args.dataset,
            count=args.generate_count,
            seed=int(config.get("project", {}).get("seed", 42)),
            config=config,
            overwrite=args.overwrite,
            rotation_degrees=args.rotation,
        )
        print(f"Synthetic dataset ready: {len(rows)} samples in {args.dataset}")

    result = evaluate_dataset(
        args.dataset,
        config=config,
        output_dir=output_dir / "evaluation",
        limit=args.limit,
        variant="proposed_hybrid",
    )
    summary = result["summary"]
    print(
        "Metrics: "
        f"PSNR {summary.get('psnr', float('nan')):.3f} | "
        f"SSIM {summary.get('ssim', float('nan')):.3f} | "
        f"FM {summary.get('fm', float('nan')):.3f} | "
        f"Line F1@0.5 {summary.get('lines_f1@0.50', float('nan')):.3f} | "
        f"Glyph F1@0.5 {summary.get('glyphs_f1@0.50', float('nan')):.3f}"
    )

    if args.artifacts:
        samples = load_dataset_samples(args.dataset, limit=args.limit)
        for sample in samples:
            _export_sample_artifacts(sample, config, output_dir / "artifacts")
            print(f"  exported {sample.sample_id}")
    print(f"Artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
