"""End-to-end integration tests for dataset evaluation, ablation, and entry points."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.evaluation.ablation_runner import format_ablation_table, run_ablation
from src.evaluation.manuscript_evaluator import (
    evaluate_dataset,
    load_dataset_samples,
)
from src.utils.io_utils import load_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_all_entry_points_compile() -> None:
    """Every CLI script and the Streamlit app must be syntactically valid."""
    entry_points = sorted((PROJECT_ROOT / "scripts").glob("*.py"))
    app = PROJECT_ROOT / "app" / "streamlit_app.py"
    assert app.exists()
    for path in [app, *entry_points]:
        source = path.read_text(encoding="utf-8")
        compile(source, str(path), "exec")


def test_dataset_loader_and_limit(dataset_dir: Path) -> None:
    samples = load_dataset_samples(dataset_dir)
    assert len(samples) == 2
    assert [sample.sample_id for sample in samples] == [
        "sample_0001",
        "sample_0002",
    ]
    assert load_dataset_samples(dataset_dir, limit=1)[0].sample_id == "sample_0001"
    sample = samples[0]
    assert sample.degraded.ndim == 2
    assert sample.clean.ndim == 3
    assert sample.degraded.shape[:2] == sample.clean.shape[:2]
    assert sample.clean_ink.ndim == 2
    assert sample.ground_truth["line_count"] == len(sample.ground_truth["lines"])
    assert sample.metadata["sample_id"] == sample.sample_id


def test_evaluate_dataset_writes_reports(
    dataset_dir: Path, project_config: dict[str, Any], tmp_path: Path
) -> None:
    output = tmp_path / "evaluation"
    result = evaluate_dataset(
        dataset_dir,
        config=project_config,
        output_dir=output,
        limit=1,
        variant="proposed_hybrid",
    )
    assert len(result["rows"]) == 1
    row = result["rows"][0]
    assert row["variant"] == "proposed_hybrid"
    assert row["sample_id"] == "sample_0001"
    assert row["target_geometry"] == "canonical"
    for key in ("psnr", "ssim", "fm", "pseudo_fm", "drd"):
        assert key in row
    for key in (
        "lines_f1@0.50",
        "lines_f1@0.75",
        "clusters_f1@0.50",
        "glyphs_f1@0.50",
        "glyphs_f1@0.75",
    ):
        assert key in result["summary"]
        assert 0.0 <= result["summary"][key] <= 1.0
    assert result["summary"]["lines_f1@0.50"] >= 0.90
    assert result["summary"]["glyphs_f1@0.50"] >= 0.50

    for path in result["paths"].values():
        assert Path(path).exists()
    per_sample = pd.read_csv(result["paths"]["per_sample_csv"])
    assert len(per_sample) == 1
    assert per_sample.iloc[0]["sample_id"] == "sample_0001"
    summary_json = load_json(result["paths"]["summary_json"])
    assert summary_json["sample_count"] == 1
    assert summary_json["variant"] == "proposed_hybrid"
    assert summary_json["metrics"]["lines_f1@0.50"] >= 0.90


def test_run_ablation_all_variants(
    dataset_dir: Path, project_config: dict[str, Any], tmp_path: Path
) -> None:
    output = tmp_path / "ablation"
    result = run_ablation(
        dataset_dir,
        config=project_config,
        output_dir=output,
        limit=1,
        write_outputs=True,
    )
    expected = {"baseline_otsu", "baseline_sauvola", "proposed_hybrid"}
    assert set(result["variants"]) == expected
    assert len(result["per_sample"]) == 3
    assert len(result["summary"]) == 3
    assert result["reference_variant"] == "baseline_otsu"
    assert set(result["delta_vs_reference"]) == expected

    baseline = result["variants"]["baseline_otsu"]
    hybrid = result["variants"]["proposed_hybrid"]
    assert baseline["label"] == "Raw + Otsu + CCA"
    assert hybrid["sample_count"] == 1
    assert hybrid["metrics"]["lines_f1@0.50"] > baseline["metrics"]["lines_f1@0.50"]
    assert hybrid["metrics"]["psnr"] > baseline["metrics"]["psnr"]

    for path in result["paths"].values():
        assert Path(path).exists()
    payload = load_json(result["paths"]["summary_json"])
    assert payload["reference_variant"] == "baseline_otsu"
    assert set(payload["variants"]) == expected
    assert payload["sample_count"] == 1

    table = format_ablation_table(result)
    assert "baseline_otsu" in table
    assert "proposed_hybrid" in table
    assert "Line F1" in table


def test_ablation_without_writing(
    dataset_dir: Path, project_config: dict[str, Any]
) -> None:
    result = run_ablation(
        dataset_dir,
        config=project_config,
        limit=1,
        variant_names=["baseline_sauvola", "proposed_hybrid"],
        write_outputs=False,
    )
    assert result["paths"] == {}
    assert set(result["variants"]) == {"baseline_sauvola", "proposed_hybrid"}
    with pytest.raises(ValueError):
        run_ablation(
            dataset_dir,
            config=project_config,
            limit=1,
            variant_names=["does-not-exist"],
            write_outputs=False,
        )
