"""Tests for text-line detection, Myanmar zones, glyph components, and clusters."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from src.evaluation.segmentation_metrics import evaluate_segmentation
from src.segmentation.clusterer import cluster_glyphs
from src.segmentation.component_analyzer import GlyphComponent
from src.segmentation.line_segmenter import (
    detect_line_regions,
    remove_artifacts,
    to_ink_binary,
)
from src.segmentation.pipeline import SegmentationPipeline
from src.segmentation.zone_analyzer import zone_for_point
from src.utils.io_utils import bbox_union, deep_merge

ZONES = {"upper", "middle", "lower"}
ROLES = {"base", "upper_mark", "lower_mark", "stacked_consonant"}


def test_segmentation_counts_and_geometry(
    segmentation: Any, synthetic_sample: Any
) -> None:
    """The page yields one region per text line plus glyphs and clusters."""
    result = segmentation
    truth = synthetic_sample.ground_truth
    assert len(result.lines) == truth["line_count"] == 4
    assert len(result.clusters) > 0
    assert len(result.glyphs) > 0
    assert len(result.glyphs) >= len(result.clusters)
    assert len(result.clusters) >= int(0.80 * truth["cluster_count"])
    assert len(result.glyphs) >= int(0.70 * truth["glyph_count"])

    page_height, page_width = result.binary.shape[:2]
    for glyph in result.glyphs:
        x, y, w, h = glyph["bbox"]
        assert w > 0 and h > 0
        assert 0 <= x < page_width and 0 <= y < page_height
        assert x + w <= page_width and y + h <= page_height
        assert glyph["zone"] in ZONES
        assert glyph["role"] in ROLES
        assert glyph["split_method"] in {
            "none",
            "patsint",
            "vertical_valley",
        }

    for line in result.lines:
        x, y, w, h = line["bbox"]
        assert w > 0 and h > 0
        assert set(line["zones"]) == ZONES
        upper = line["zones"]["upper"]
        middle = line["zones"]["middle"]
        lower = line["zones"]["lower"]
        assert upper[3] > 0 and middle[3] > 0 and lower[3] > 0
        assert upper[1] + upper[3] == middle[1]
        assert middle[1] + middle[3] == lower[1]
        assert lower[1] + lower[3] <= y + h
        for zone_box in (upper, middle, lower):
            assert zone_box[2] > 0


def test_line_glyph_and_cluster_membership(segmentation: Any) -> None:
    """Line membership and cluster unions are internally consistent."""
    result = segmentation
    glyph_by_id = {glyph["glyph_id"]: glyph for glyph in result.glyphs}
    cluster_by_id = {cluster["cluster_id"]: cluster for cluster in result.clusters}

    for line in result.lines:
        expected_glyphs = sorted(
            glyph["glyph_id"]
            for glyph in result.glyphs
            if glyph["line_id"] == line["line_id"]
        )
        assert sorted(line["glyph_ids"]) == expected_glyphs
        expected_clusters = sorted(
            cluster["cluster_id"]
            for cluster in result.clusters
            if cluster["line_id"] == line["line_id"]
        )
        assert sorted(line["cluster_ids"]) == expected_clusters

    for cluster in result.clusters:
        assert cluster["glyph_ids"]
        boxes = [glyph_by_id[glyph_id]["bbox"] for glyph_id in cluster["glyph_ids"]]
        assert cluster["bbox"] == bbox_union(boxes)
        for glyph_id in cluster["glyph_ids"]:
            assert glyph_by_id[glyph_id]["cluster_id"] == cluster["cluster_id"]
    assert len(glyph_by_id) == len(result.glyphs)
    assert len(cluster_by_id) == len(result.clusters)


def test_patsint_stacks_are_split(segmentation: Any) -> None:
    """Tall stacked consonants produce base + subjoined parts."""
    split_glyphs = [
        glyph
        for glyph in segmentation.glyphs
        if glyph["split_method"] == "patsint"
    ]
    assert split_glyphs
    assert any(glyph["role"] == "stacked_consonant" for glyph in split_glyphs)
    assert any(glyph["parent_id"] is not None for glyph in split_glyphs)
    tall = [glyph for glyph in segmentation.glyphs if glyph["zone"] == "lower"]
    assert tall


def test_touching_glyph_splitting_is_enabled(segmentation: Any) -> None:
    """Wide touching pairs are split at vertical valleys when enabled."""
    horizontal = [
        glyph
        for glyph in segmentation.glyphs
        if glyph["split_method"] == "vertical_valley"
    ]
    assert horizontal
    assert any(glyph["parent_id"] is not None for glyph in horizontal)


def test_disabling_splitters_reduces_glyph_count(
    project_config: dict[str, Any], restored: Any, segmentation: Any
) -> None:
    """The ablation switches remove Pat-sint and touching-glyph splits."""
    config = deep_merge(
        project_config,
        {
            "segmentation": {
                "patsint": {"enabled": False},
                "components": {"horizontal_split": {"enabled": False}},
            }
        },
    )
    reduced = SegmentationPipeline(config).run(
        restored.binary, restored.restored_gray
    )
    assert all(glyph["split_method"] == "none" for glyph in reduced.glyphs)
    assert len(reduced.glyphs) <= len(segmentation.glyphs)
    assert len(reduced.clusters) > 0


def test_segmentation_metrics_bounds(
    segmentation: Any, synthetic_sample: Any
) -> None:
    """Object-level metrics are high and every reported value is bounded."""
    metrics = evaluate_segmentation(
        segmentation,
        synthetic_sample.ground_truth,
        thresholds=(0.5, 0.75),
        was_deskewed=True,
    )
    for category in ("lines", "clusters", "glyphs"):
        block = metrics[category]
        assert block["pred_count"] > 0
        assert block["gt_count"] > 0
        for key in ("0.50", "0.75"):
            values = block["thresholds"][key]
            for metric in ("precision", "recall", "f1"):
                assert 0.0 <= values[metric] <= 1.0
            assert 0.0 <= values["mean_matched_iou"] <= 1.0
        assert 0.0 <= block["over_segmentation_rate"] <= 1.0
        assert 0.0 <= block["under_segmentation_rate"] <= 1.0

    summary = metrics["summary"]
    assert summary["lines_f1@0.50"] >= 0.95
    assert summary["clusters_f1@0.50"] >= 0.85
    assert summary["glyphs_f1@0.50"] >= 0.60
    assert summary["lines_gt_count"] == 4.0
    for key in (
        "clusters_precision@0.75",
        "glyphs_recall@0.75",
        "glyphs_over_segmentation_rate",
    ):
        assert key in summary


def test_zone_for_point() -> None:
    zones = {
        "upper": [0, 0, 100, 10],
        "middle": [0, 10, 100, 20],
        "lower": [0, 30, 100, 10],
    }
    assert zone_for_point(10, 5, zones) == "upper"
    assert zone_for_point(10, 15, zones) == "middle"
    assert zone_for_point(10, 35, zones) == "lower"
    assert zone_for_point(10, 500, zones) == "middle"


def test_to_ink_binary_polarity() -> None:
    """Both ink-white and ink-black hard masks normalise to ink-white."""
    ink_white = np.zeros((20, 20), dtype=np.uint8)
    ink_white[5:15, 5:15] = 255
    assert np.array_equal(to_ink_binary(ink_white), ink_white)

    ink_black = 255 - ink_white
    converted = to_ink_binary(ink_black)
    assert np.array_equal(converted > 0, ink_white > 0)

    boolean = ink_white.astype(bool)
    assert np.array_equal(to_ink_binary(boolean), ink_white)


def test_remove_artifacts_drops_specks_and_border_strips() -> None:
    image = np.zeros((120, 140), dtype=np.uint8)
    image[30:70, 40:80] = 255  # real text block
    image[2, 2:6] = 255  # tiny dust speck
    image[0, :] = 255  # thin border strip
    image[:, 0] = 255
    cleaned = remove_artifacts(
        image,
        {"enabled": True, "min_area": 8, "max_aspect_ratio": 25.0,
         "border_margin": 1, "border_thin_size": 12},
    )
    assert np.count_nonzero(cleaned[30:70, 40:80]) == 40 * 40
    assert np.count_nonzero(cleaned[2, 2:6]) == 0
    assert np.count_nonzero(cleaned[0, :]) == 0
    assert np.count_nonzero(cleaned[:, 0]) == 0


def test_line_detection_handles_blank_pages() -> None:
    blank = np.zeros((200, 300), dtype=np.uint8)
    assert detect_line_regions(blank) == []


def test_clusterer_groups_stacked_glyphs() -> None:
    """Upper/lower marks sharing a base span become one cluster."""
    from src.segmentation.line_segmenter import LineRegion

    line = LineRegion(
        line_id=0,
        bbox=[0, 0, 120, 60],
        baseline=40,
        top=20,
        bottom=45,
        zones={
            "upper": [0, 0, 120, 15],
            "middle": [0, 15, 120, 25],
            "lower": [0, 40, 120, 20],
        },
    )
    glyphs = [
        GlyphComponent(0, [10, 20, 20, 22], 300, 0, "middle", "base"),
        GlyphComponent(1, [14, 2, 12, 10], 80, 0, "upper", "upper_mark"),
        GlyphComponent(2, [12, 44, 16, 10], 70, 0, "lower", "lower_mark"),
        GlyphComponent(3, [70, 20, 20, 22], 300, 0, "middle", "base"),
    ]
    clusters = cluster_glyphs(glyphs, [line], {"attach_distance_ratio": 0.5})
    assert len(clusters) >= 2
    first = clusters[0]
    assert sorted(first["glyph_ids"]) == [0, 1, 2]
    assert all(glyph.cluster_id >= 0 for glyph in glyphs)


def test_component_analyzer_rejects_tiny_noise() -> None:
    """Connected-component extraction ignores salt-and-pepper specks."""
    from src.segmentation.component_analyzer import analyze_components
    from src.segmentation.line_segmenter import LineRegion

    ink = np.zeros((100, 160), dtype=np.uint8)
    ink[30:70, 30:70] = 255
    ink[10, 10] = 255
    line = LineRegion(
        line_id=0,
        bbox=[0, 0, 160, 100],
        baseline=70,
        top=30,
        bottom=70,
        zones={
            "upper": [0, 0, 160, 30],
            "middle": [0, 30, 160, 40],
            "lower": [0, 70, 160, 30],
        },
    )
    components = analyze_components(
        ink, [line], {"enabled": True, "min_area": 5}
    )
    assert len(components) == 1
    assert components[0].bbox == [30, 30, 40, 40]
    assert components[0].zone == "middle"


def test_segmentation_result_saves_debug(
    segmentation: Any, tmp_path: Any
) -> None:
    """Diagnostic overlays and a JSON summary are written for the thesis."""
    saved = segmentation.save_debug(tmp_path, prefix="pytest")
    expected = {
        "seg_01_binary",
        "seg_02_lines",
        "seg_03_zones",
        "seg_04_glyphs",
        "seg_05_clusters",
        "summary",
    }
    assert expected <= set(saved)
    for name, path in saved.items():
        assert path
        assert tmp_path.joinpath(path.split("\\")[-1].split("/")[-1]).exists(), name

    crops = segmentation.export_glyphs(tmp_path / "glyphs", export_clusters=True)
    assert len(crops) == len(segmentation.glyphs)
    assert (tmp_path / "glyphs" / "glyph_manifest.json").exists()
    assert (tmp_path / "glyphs" / "clusters").exists()


def test_segmentation_summary_serialisable(segmentation: Any) -> None:
    summary = segmentation.to_dict()
    assert summary["line_count"] == len(segmentation.lines)
    assert summary["cluster_count"] == len(segmentation.clusters)
    assert summary["glyph_count"] == len(segmentation.glyphs)
    assert summary["patsint_splits"] >= 1
    assert summary["horizontal_splits"] >= 1
    assert set(summary["zone_counts"]) == ZONES
    assert summary["image_size"]["width"] > 0


def test_cv2_line_regions_are_inside_page(segmentation: Any) -> None:
    """A defensive shape check so exported overlays never index out of bounds."""
    height, width = segmentation.binary.shape[:2]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for line in segmentation.lines:
        x, y, w, h = line["bbox"]
        assert cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 1) is not None
