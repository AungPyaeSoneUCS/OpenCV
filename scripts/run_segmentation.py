"""Run the segmentation pipeline and export overlays, crops, and metrics.

Examples
--------
``python scripts/run_segmentation.py --input data/synthetic/sample_0001/degraded.png``

``python scripts/run_segmentation.py --dataset data/synthetic --limit 3``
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
)
from src.evaluation.manuscript_evaluator import load_dataset_samples  # noqa: E402
from src.evaluation.restoration_metrics import aggregate_metrics  # noqa: E402
from src.evaluation.segmentation_metrics import (  # noqa: E402
    evaluate_segmentation,
    flatten_segmentation_metrics,
)
from src.restoration.pipeline import RestorationPipeline  # noqa: E402
from src.segmentation.pipeline import SegmentationPipeline  # noqa: E402
from src.utils.io_utils import load_image, save_json  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Segment Myanmar manuscript pages into lines, zones, glyphs, and clusters.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Single degraded/restored image.")
    source.add_argument("--dataset", type=Path, help="Generated dataset directory.")
    parser.add_argument(
        "--no-restore",
        dest="restore",
        action="store_false",
        help="Treat the input as already restored (skip the restoration pipeline).",
    )
    parser.set_defaults(restore=True)
    add_common_arguments(parser)
    return parser


def _segment(
    image: Any,
    config: dict[str, Any],
    restore: bool,
) -> tuple[Any, Any, Any]:
    restoration = None
    source = image
    grayscale = None
    deskewed = False
    if restore:
        restoration = RestorationPipeline(config).run(image)
        source = restoration.binary
        grayscale = restoration.restored_gray
        deskewed = bool(
            config.get("restoration", {}).get("deskew", {}).get("enabled", True)
        )
    else:
        grayscale = image if getattr(image, "ndim", 2) == 2 else None
    segmentation = SegmentationPipeline(config).run(source, grayscale)
    return restoration, segmentation, deskewed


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


def _export(
    segmentation: Any,
    output_dir: Path,
    name: str,
    image: Any | None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = segmentation.save_debug(output_dir, prefix=name)
    glyphs = segmentation.export_glyphs(
        output_dir / "glyphs",
        image=image,
        export_clusters=True,
    )
    summary = segmentation.to_dict()
    summary["artifact_count"] = len(artifacts)
    summary["exported_glyphs"] = len(glyphs)
    save_json(summary, output_dir / f"{name}_segmentation.json")
    return summary


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = build_parser().parse_args(argv)
    config = prepare(args.config, args.log_level)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_cfg = config.get("evaluation", {})
    thresholds = tuple(
        float(value) for value in evaluation_cfg.get("iou_thresholds", [0.5, 0.75])
    )

    if args.input is not None:
        image = load_image(args.input, grayscale=False)
        restoration, segmentation, _ = _segment(image, config, args.restore)
        source = restoration.restored_gray if restoration is not None else image
        summary = _export(
            segmentation,
            output_dir / Path(args.input).stem,
            Path(args.input).stem,
            source,
        )
        print(
            f"Segmented {args.input}: {summary['line_count']} lines, "
            f"{summary['glyph_count']} glyphs, {summary['cluster_count']} clusters"
        )
        print(f"Artifacts: {output_dir / Path(args.input).stem}")
        return 0

    samples = load_dataset_samples(args.dataset, limit=args.limit)
    rows: list[dict[str, Any]] = []
    for sample in samples:
        restoration, segmentation, deskewed = _segment(
            sample.degraded, config, args.restore
        )
        source = restoration.restored_gray if restoration is not None else sample.degraded
        _export(segmentation, output_dir / sample.sample_id, sample.sample_id, source)
        metrics = evaluate_segmentation(
            segmentation,
            sample.ground_truth,
            thresholds=thresholds,
            over_segmentation_iou=float(
                evaluation_cfg.get("over_segmentation_iou", 0.30)
            ),
            under_segmentation_iou=float(
                evaluation_cfg.get("under_segmentation_iou", 0.30)
            ),
            geometry=str(evaluation_cfg.get("target_geometry", "auto")),
            was_deskewed=deskewed,
        )
        row: dict[str, Any] = {
            "sample_id": sample.sample_id,
            "line_count": len(segmentation.lines),
            "cluster_count": len(segmentation.clusters),
            "glyph_count": len(segmentation.glyphs),
            "patsint_splits": sum(
                1
                for glyph in segmentation.glyphs
                if glyph.get("split_method") == "patsint"
            ),
            "horizontal_splits": sum(
                1
                for glyph in segmentation.glyphs
                if glyph.get("split_method") == "vertical_valley"
            ),
        }
        row.update(flatten_segmentation_metrics(metrics))
        rows.append(row)
        print(
            f"{sample.sample_id}: {row['line_count']} lines, {row['glyph_count']} glyphs, "
            f"{row['cluster_count']} clusters | "
            f"{numeric_summary(row, ['lines_f1@0.50', 'clusters_f1@0.50', 'glyphs_f1@0.50'])}"
        )

    if rows:
        aggregate = aggregate_metrics(rows)
        _write_csv(output_dir / "segmentation_metrics.csv", rows)
        save_json(
            {"sample_count": len(rows), "metrics": aggregate},
            output_dir / "segmentation_summary.json",
        )
        print(
            "Mean: "
            + numeric_summary(
                aggregate,
                [
                    "lines_f1@0.50",
                    "clusters_f1@0.50",
                    "glyphs_f1@0.50",
                    "glyphs_f1@0.75",
                ],
            )
        )
    print(f"Artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
