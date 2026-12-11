"""Ablation runner for the restoration/segmentation thesis experiments.

The default configuration defines three variants:

* ``baseline_otsu`` - raw page, global Otsu threshold, plain CCA.
* ``baseline_sauvola`` - raw page, Sauvola threshold, plain CCA.
* ``proposed_hybrid`` - illumination correction, damage inpainting, deskew,
  Sauvola binarisation, artifact cleanup, touching-glyph splitting, Pat-sint
  splitting, and syllable clustering.

Every variant is evaluated on the same samples and ground truth. The runner
writes per-sample and aggregated CSV/JSON reports, including deltas against the
first variant, so the thesis tables can be regenerated with one command.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.evaluation.manuscript_evaluator import (
    evaluate_sample,
    load_dataset_samples,
)
from src.evaluation.restoration_metrics import aggregate_metrics
from src.utils.io_utils import load_config, resolve_path, save_json

logger = logging.getLogger(__name__)


def _variant_definitions(
    config: Mapping[str, Any],
    names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    variants = list(config.get("evaluation", {}).get("variants", []))
    if not variants:
        raise ValueError("No evaluation.variants are defined in the configuration")
    if names:
        wanted = {str(name) for name in names}
        variants = [
            variant
            for variant in variants
            if str(variant.get("name", "")) in wanted
        ]
        missing = wanted - {str(variant.get("name", "")) for variant in variants}
        if missing:
            raise ValueError(f"Unknown ablation variants: {sorted(missing)}")
    for variant in variants:
        if not variant.get("name"):
            raise ValueError("Every evaluation variant needs a name")
    return variants


def run_ablation(
    dataset_dir: str | Path,
    config: Mapping[str, Any] | None = None,
    output_dir: str | Path = "data/outputs/ablation",
    limit: int | None = None,
    variant_names: Sequence[str] | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Evaluate all configured ablation variants on a dataset.

    Args:
        dataset_dir: Generated dataset root.
        config: Full project configuration. Defaults to the project YAML.
        output_dir: Directory for CSV/JSON reports.
        limit: Optional maximum number of samples per variant.
        variant_names: Optional subset of variant names.
        write_outputs: Whether to write files (tests may disable this).

    Returns:
        Mapping with ``per_sample`` rows, ``summary`` rows, ``variants``
        payload, and written ``paths``.
    """
    base = dict(config) if config is not None else load_config()
    samples = load_dataset_samples(dataset_dir, limit=limit)
    variants = _variant_definitions(base, variant_names)

    per_sample: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    variant_payload: dict[str, Any] = {}

    for variant in variants:
        name = str(variant["name"])
        label = str(variant.get("label", name))
        restoration_overrides = variant.get("restoration", {})
        segmentation_overrides = variant.get("segmentation", {})
        variant_rows: list[dict[str, Any]] = []
        for index, sample in enumerate(samples, start=1):
            row = evaluate_sample(
                sample,
                base,
                restoration_overrides=restoration_overrides,
                segmentation_overrides=segmentation_overrides,
                variant=name,
            )
            row["variant_label"] = label
            variant_rows.append(row)
            per_sample.append(row)
            logger.info(
                "[%s] %d/%d %s (glyph F1@0.5 %.3f)",
                name,
                index,
                len(samples),
                sample.sample_id,
                row.get("glyphs_f1@0.50", float("nan")),
            )
        summary = aggregate_metrics(variant_rows)
        summary_rows.append(
            {
                "variant": name,
                "label": label,
                "sample_count": len(variant_rows),
                **summary,
            }
        )
        variant_payload[name] = {
            "label": label,
            "sample_count": len(variant_rows),
            "metrics": summary,
        }

    reference_name = str(variants[0]["name"])
    reference = variant_payload[reference_name]["metrics"]
    deltas: dict[str, dict[str, float]] = {}
    improvement_keys = {
        "psnr": 1.0,
        "ssim": 1.0,
        "fm": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "pseudo_fm": 1.0,
        "drd": -1.0,
        "lines_f1@0.50": 1.0,
        "lines_f1@0.75": 1.0,
        "clusters_f1@0.50": 1.0,
        "clusters_f1@0.75": 1.0,
        "glyphs_f1@0.50": 1.0,
        "glyphs_f1@0.75": 1.0,
        "lines_over_segmentation_rate": -1.0,
        "lines_under_segmentation_rate": -1.0,
        "clusters_over_segmentation_rate": -1.0,
        "clusters_under_segmentation_rate": -1.0,
        "glyphs_over_segmentation_rate": -1.0,
        "glyphs_under_segmentation_rate": -1.0,
    }
    for name, payload in variant_payload.items():
        metrics = payload["metrics"]
        deltas[name] = {
            key: float(
                metrics.get(key, 0.0) - reference.get(key, 0.0)
            )
            for key in improvement_keys
            if key in metrics and key in reference
        }

    paths: dict[str, str] = {}
    if write_outputs:
        destination = resolve_path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        per_sample_path = destination / "ablation_per_sample.csv"
        summary_csv = destination / "ablation_summary.csv"
        summary_json = destination / "ablation_summary.json"
        _write_csv(per_sample_path, per_sample)
        _write_csv(summary_csv, summary_rows)
        payload = {
            "dataset": str(resolve_path(dataset_dir)),
            "sample_count": len(samples),
            "reference_variant": reference_name,
            "variants": variant_payload,
            "delta_vs_reference": deltas,
        }
        save_json(payload, summary_json)
        paths = {
            "per_sample_csv": str(per_sample_path),
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
        }
        logger.info("Ablation reports written to %s", destination)

    return {
        "per_sample": per_sample,
        "summary": summary_rows,
        "variants": variant_payload,
        "delta_vs_reference": deltas,
        "reference_variant": reference_name,
        "paths": paths,
    }


def format_ablation_table(result: Mapping[str, Any]) -> str:
    """Render a compact plain-text table (useful for the CLI and README demos)."""
    rows = list(result.get("summary", []))
    if not rows:
        return ""
    columns = [
        ("variant", "variant", 18),
        ("psnr", "PSNR", 7),
        ("ssim", "SSIM", 7),
        ("fm", "FM", 7),
        ("pseudo_fm", "pseudo-FM", 10),
        ("drd", "DRD", 7),
        ("lines_f1@0.50", "Line F1", 8),
        ("clusters_f1@0.50", "Cluster F1", 10),
        ("glyphs_f1@0.50", "Glyph F1", 9),
    ]
    header = " ".join(f"{title:>{width}}" for _, title, width in columns)
    lines = [header, "-" * len(header)]
    for row in rows:
        cells = []
        for key, _, width in columns:
            value = row.get(key, "")
            if isinstance(value, (int, float, np.integer, np.floating)):
                cells.append(f"{float(value):>{width}.3f}")
            else:
                cells.append(f"{str(value):>{width}}")
        lines.append(" ".join(cells))
    return "\n".join(lines)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import csv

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
