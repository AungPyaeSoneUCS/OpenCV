"""Dataset-level evaluation for restoration and segmentation.

The evaluator loads the synthetic benchmark written by
:func:`src.synthetic_data.generator.generate_dataset`, runs the configured
pipeline on every degraded page, and compares the result with the matching
ground truth. It is shared by the evaluation CLI, the ablation runner, and the
test-suite so all three report identical numbers.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.evaluation.restoration_metrics import (
    aggregate_metrics,
    evaluate_restoration,
)
from src.evaluation.segmentation_metrics import (
    evaluate_segmentation,
    flatten_segmentation_metrics,
)
from src.restoration.pipeline import RestorationPipeline
from src.segmentation.pipeline import SegmentationPipeline
from src.utils.io_utils import (
    deep_merge,
    load_config,
    load_image,
    load_json,
    resolve_path,
    save_json,
)

logger = logging.getLogger(__name__)

STANDARD_IMAGES = {
    "degraded": "degraded.png",
    "clean": "clean.png",
    "clean_ink": "clean_ink.png",
    "clean_skewed": "clean_skewed.png",
    "clean_skewed_ink": "clean_skewed_ink.png",
}


@dataclass
class DatasetSample:
    """One loaded synthetic sample."""

    sample_id: str
    directory: Path
    degraded: np.ndarray
    clean: np.ndarray
    clean_ink: np.ndarray
    clean_skewed: np.ndarray
    clean_skewed_ink: np.ndarray
    ground_truth: dict[str, Any]
    metadata: dict[str, Any]
    source_rows: dict[str, Any] | None = None


def _manifest_rows(dataset_dir: Path) -> list[dict[str, Any]] | None:
    manifest_csv = dataset_dir / "manifest.csv"
    if manifest_csv.exists():
        try:
            import pandas as pd

            frame = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False)
            if "sample_id" in frame.columns:
                return frame.to_dict(orient="records")
        except (OSError, ValueError, ImportError) as error:
            logger.warning("Could not read manifest CSV (%s); scanning folders", error)
    manifest_json = dataset_dir / "manifest.json"
    if manifest_json.exists():
        try:
            payload = load_json(manifest_json)
            samples = payload.get("samples", [])
            if isinstance(samples, list):
                return [dict(item) for item in samples if isinstance(item, Mapping)]
        except (OSError, ValueError) as error:
            logger.warning("Could not read manifest JSON (%s); scanning folders", error)
    return None


def _sample_directories(dataset_dir: Path) -> list[Path]:
    directories = [
        path
        for path in sorted(dataset_dir.iterdir())
        if path.is_dir() and (path / "gt.json").exists()
    ]
    return directories


def _resolve_artifact(sample_dir: Path, row: Mapping[str, Any], key: str) -> Path | None:
    value = row.get(key)
    if value:
        candidate = Path(str(value))
        return candidate if candidate.is_absolute() else sample_dir / candidate
    fallback = sample_dir / STANDARD_IMAGES[key]
    return fallback if fallback.exists() else None


def _load_one(sample_dir: Path, row: Mapping[str, Any] | None) -> DatasetSample | None:
    row = dict(row or {})
    gt_path = _resolve_artifact(sample_dir, row, "ground_truth") or sample_dir / "gt.json"
    if not gt_path.exists():
        return None
    ground_truth = load_json(gt_path)
    metadata_path = _resolve_artifact(sample_dir, row, "metadata") or sample_dir / "metadata.json"
    metadata = load_json(metadata_path) if metadata_path.exists() else {}

    images: dict[str, np.ndarray] = {}
    for key in ("degraded", "clean", "clean_ink", "clean_skewed", "clean_skewed_ink"):
        path = _resolve_artifact(sample_dir, row, key)
        if path is None or not path.exists():
            logger.warning("Sample %s is missing %s", sample_dir.name, key)
            return None
        grayscale = key.endswith("_ink") or key == "degraded"
        images[key] = load_image(path, grayscale=grayscale)
    return DatasetSample(
        sample_id=str(row.get("sample_id") or ground_truth.get("sample_id") or sample_dir.name),
        directory=sample_dir,
        degraded=images["degraded"],
        clean=images["clean"],
        clean_ink=images["clean_ink"],
        clean_skewed=images["clean_skewed"],
        clean_skewed_ink=images["clean_skewed_ink"],
        ground_truth=ground_truth,
        metadata=metadata,
        source_rows=row,
    )


def load_dataset_samples(
    dataset_dir: str | Path,
    limit: int | None = None,
) -> list[DatasetSample]:
    """Load samples from a generated dataset directory.

    The function prefers ``manifest.csv``/``manifest.json`` and falls back to
    scanning subdirectories that contain ``gt.json``.

    Args:
        dataset_dir: Dataset root (the directory passed to
            :func:`generate_dataset`).
        limit: Optional maximum number of samples.

    Returns:
        Deterministically ordered samples.
    """
    root = resolve_path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    rows = _manifest_rows(root)
    if rows is None:
        samples = []
        for sample_dir in _sample_directories(root):
            sample = _load_one(sample_dir, None)
            if sample is not None:
                samples.append(sample)
    else:
        samples = []
        for row in rows:
            sample_id = str(row.get("sample_id", "")).strip()
            if not sample_id:
                continue
            sample_dir = root / sample_id
            sample = _load_one(sample_dir, row)
            if sample is not None:
                samples.append(sample)
    if limit is not None:
        samples = samples[: max(0, int(limit))]
    if not samples:
        raise ValueError(
            f"No valid samples found in {root}. Run scripts/generate_dataset.py first."
        )
    return samples


def _evaluation_config(
    config: Mapping[str, Any],
    restoration_overrides: Mapping[str, Any] | None,
    segmentation_overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if restoration_overrides:
        overrides["restoration"] = dict(restoration_overrides)
    if segmentation_overrides:
        overrides["segmentation"] = dict(segmentation_overrides)
    return deep_merge(config, overrides)


def _row_with_variant(
    row: Mapping[str, Any], variant: str
) -> dict[str, Any]:
    result = {"variant": variant}
    result.update({key: value for key, value in row.items() if key != "variant"})
    return result


def evaluate_sample(
    sample: DatasetSample,
    config: Mapping[str, Any] | None = None,
    restoration_overrides: Mapping[str, Any] | None = None,
    segmentation_overrides: Mapping[str, Any] | None = None,
    variant: str = "proposed_hybrid",
) -> dict[str, Any]:
    """Run restoration and segmentation on one sample and score both.

    Args:
        sample: Loaded synthetic sample.
        config: Full project configuration.
        restoration_overrides: Variant-specific restoration overrides.
        segmentation_overrides: Variant-specific segmentation overrides.
        variant: Variant name written into the result row.

    Returns:
        Flat dictionary with restoration and segmentation metrics.
    """
    base = dict(config) if config is not None else load_config()
    cfg = _evaluation_config(base, restoration_overrides, segmentation_overrides)
    evaluation_cfg = cfg.get("evaluation", {})
    thresholds = tuple(
        float(value) for value in evaluation_cfg.get("iou_thresholds", [0.5, 0.75])
    )
    pseudo_tolerance = int(evaluation_cfg.get("pseudo_fm_tolerance", 2))
    drd_window = int(evaluation_cfg.get("drd_window", 5))

    restoration = RestorationPipeline(cfg).run(sample.degraded)
    deskew_enabled = bool(
        cfg.get("restoration", {}).get("deskew", {}).get("enabled", True)
    )
    reference = sample.clean if deskew_enabled else sample.clean_skewed
    reference_ink = (
        sample.clean_ink if deskew_enabled else sample.clean_skewed_ink
    )
    restoration_metrics = evaluate_restoration(
        reference,
        restoration.restored_gray,
        reference_ink,
        restoration.binary,
        pseudo_tolerance=pseudo_tolerance,
        drd_window=drd_window,
    )

    segmentation = SegmentationPipeline(cfg).run(
        restoration.binary, restoration.restored_gray
    )
    segmentation_metrics = evaluate_segmentation(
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
        was_deskewed=deskew_enabled,
    )

    row: dict[str, Any] = {
        "variant": variant,
        "sample_id": sample.sample_id,
        "target_geometry": "canonical" if deskew_enabled else "degraded",
        "deskew_angle": float(restoration.deskew_angle),
        "predicted_skew": 0.0,
        "damage_coverage": float(
            restoration.damage.coverage if restoration.damage is not None else 0.0
        ),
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
        "restoration_seconds": float(restoration.timings.get("total", 0.0)),
        "segmentation_seconds": float(segmentation.timings.get("total", 0.0)),
    }
    if restoration.skew is not None:
        row["predicted_skew"] = float(restoration.skew.angle)
    row.update({key: float(value) for key, value in restoration_metrics.items()})
    row.update(flatten_segmentation_metrics(segmentation_metrics))
    return _row_with_variant(row, variant)


def evaluate_dataset(
    dataset_dir: str | Path,
    config: Mapping[str, Any] | None = None,
    output_dir: str | Path | None = None,
    limit: int | None = None,
    variant: str = "proposed_hybrid",
    restoration_overrides: Mapping[str, Any] | None = None,
    segmentation_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate every sample in a dataset and write CSV/JSON reports.

    Args:
        dataset_dir: Generated dataset root.
        config: Full project configuration.
        output_dir: Optional directory for ``metrics_per_sample.csv`` and
            ``metrics_summary.json``.
        limit: Optional sample cap.
        variant: Variant name used in the output rows.
        restoration_overrides: Optional restoration overrides.
        segmentation_overrides: Optional segmentation overrides.

    Returns:
        Mapping with ``rows``, ``summary``, and output ``paths``.
    """
    base = dict(config) if config is not None else load_config()
    samples = load_dataset_samples(dataset_dir, limit=limit)
    rows = [
        evaluate_sample(
            sample,
            base,
            restoration_overrides=restoration_overrides,
            segmentation_overrides=segmentation_overrides,
            variant=variant,
        )
        for sample in samples
    ]
    summary = aggregate_metrics(rows)

    paths: dict[str, str] = {}
    if output_dir is not None:
        destination = resolve_path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        per_sample = destination / "metrics_per_sample.csv"
        _write_csv(per_sample, rows)
        summary_payload = {
            "variant": variant,
            "sample_count": len(rows),
            "dataset": str(resolve_path(dataset_dir)),
            "metrics": summary,
        }
        summary_json = destination / "metrics_summary.json"
        save_json(summary_payload, summary_json)
        summary_csv = destination / "metrics_summary.csv"
        _write_csv(
            summary_csv,
            [{"variant": variant, "sample_count": len(rows), **summary}],
        )
        paths = {
            "per_sample_csv": str(per_sample),
            "summary_json": str(summary_json),
            "summary_csv": str(summary_csv),
        }
    logger.info(
        "Evaluated %d samples (line F1@0.5 %.3f, glyph F1@0.5 %.3f)",
        len(rows),
        summary.get("lines_f1@0.50", float("nan")),
        summary.get("glyphs_f1@0.50", float("nan")),
    )
    return {"rows": rows, "summary": summary, "paths": paths}


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
