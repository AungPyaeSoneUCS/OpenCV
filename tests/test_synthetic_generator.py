"""Tests for the synthetic manuscript generator and dataset writer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.synthetic_data.generator import (
    SyntheticManuscriptGenerator,
    generate_dataset,
)
from src.utils.io_utils import load_json


def test_sample_shapes_and_dtypes(synthetic_sample: Any) -> None:
    sample = synthetic_sample
    assert sample.degraded.shape == (800, 1200, 3)
    assert sample.clean.shape == sample.degraded.shape
    assert sample.clean_skewed.shape == sample.degraded.shape
    assert sample.clean_ink.shape == (800, 1200)
    assert sample.clean_ink.dtype == np.uint8
    assert sample.damage_mask.shape == (800, 1200)
    assert sample.stain_mask.shape == (800, 1200)
    assert set(np.unique(sample.clean_ink)).issubset({0, 255})


def test_ground_truth_schema(synthetic_sample: Any) -> None:
    ground_truth = synthetic_sample.ground_truth
    assert ground_truth["line_count"] == len(ground_truth["lines"]) == 4
    assert ground_truth["cluster_count"] == len(ground_truth["clusters"])
    assert ground_truth["glyph_count"] == len(ground_truth["glyphs"])
    assert ground_truth["cluster_count"] > 0
    assert ground_truth["glyph_count"] > 0
    assert ground_truth["degraded"]["lines"]
    roles = {glyph["role"] for glyph in ground_truth["glyphs"]}
    assert "base" in roles
    assert "stacked_consonant" in roles
    for line in ground_truth["lines"]:
        assert set(line["zones"]) == {"upper", "middle", "lower"}
        assert line["bbox"][2] > 0 and line["bbox"][3] > 0


def test_degradation_metadata(synthetic_sample: Any) -> None:
    metadata = synthetic_sample.metadata
    angle = float(metadata["degradation"]["rotation_degrees"])
    assert abs(angle - 3.0) < 1e-6
    assert metadata["degradation"]["damage_pixels"] > 0
    assert metadata["degradation"]["stain_pixels"] > 0
    assert metadata["degradation"]["font_backend"].lower() in {
        "harfbuzz/freetype",
        "harfbuzz-freetype",
        "pillow",
    }
    assert metadata["annotation_counts"]["lines"] == 4


def test_generation_is_deterministic(project_config: dict[str, Any]) -> None:
    first = SyntheticManuscriptGenerator(project_config, seed=123).generate("same")
    second = SyntheticManuscriptGenerator(project_config, seed=123).generate("same")
    assert np.array_equal(first.degraded, second.degraded)
    assert np.array_equal(first.clean, second.clean)
    assert np.array_equal(first.damage_mask, second.damage_mask)
    assert first.ground_truth == second.ground_truth


def test_dataset_writer_keeps_existing_samples(
    project_config: dict[str, Any], dataset_dir: Path
) -> None:
    first_image = (dataset_dir / "sample_0001" / "degraded.png").read_bytes()
    rows = generate_dataset(
        dataset_dir,
        count=2,
        seed=42,
        config=project_config,
        overwrite=False,
    )
    assert len(rows) == 2
    assert (dataset_dir / "sample_0001" / "degraded.png").read_bytes() == first_image
    manifest_after = load_json(dataset_dir / "manifest.json")
    assert manifest_after["count"] == 2
    assert (dataset_dir / "manifest.csv").exists()


def test_dataset_writer_overwrites_when_requested(
    project_config: dict[str, Any], dataset_dir: Path
) -> None:
    rows = generate_dataset(
        dataset_dir,
        count=1,
        seed=7,
        config=project_config,
        overwrite=True,
    )
    assert len(rows) == 1
    metadata = load_json(dataset_dir / "sample_0001" / "metadata.json")
    assert int(metadata["seed"]) == 7
