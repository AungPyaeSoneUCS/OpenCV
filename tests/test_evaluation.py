"""Tests for IoU matching, object-level metrics, ground-truth selection, and reports."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.evaluation.segmentation_metrics import (
    bbox_iou,
    bbox_union_of,
    evaluate_boxes,
    evaluate_segmentation,
    flatten_segmentation_metrics,
    iou_matrix,
    match_boxes,
    select_ground_truth,
)


def test_bbox_iou_known_cases() -> None:
    assert bbox_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert bbox_iou([0, 0, 10, 10], [20, 20, 10, 10]) == 0.0
    assert bbox_iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(50.0 / 150.0)
    assert bbox_iou({"bbox": [0, 0, 10, 10]}, {"x": 0, "y": 0, "w": 5, "h": 10}) == pytest.approx(0.5)
    assert bbox_iou([0, 0, 0, 0], [0, 0, 10, 10]) == 0.0


def test_iou_matrix_shape_and_values() -> None:
    predicted = [[0, 0, 10, 10], [20, 20, 10, 10]]
    truth = [[0, 0, 10, 10], [40, 40, 5, 5]]
    matrix = iou_matrix(predicted, truth)
    assert matrix.shape == (2, 2)
    assert matrix[0, 0] == pytest.approx(1.0)
    assert matrix[0, 1] == 0.0
    assert matrix[1, 0] == 0.0
    assert matrix[1, 1] == 0.0


def test_greedy_matching_prefers_highest_iou() -> None:
    predicted = [[0, 0, 10, 10], [0, 0, 10, 10]]
    truth = [[0, 0, 10, 10]]
    matches = match_boxes(predicted, truth, threshold=0.5)
    assert len(matches) == 1
    assert matches[0].gt_index == 0
    assert matches[0].pred_index in {0, 1}
    assert match_boxes(predicted, truth, threshold=1.01) == []
    assert match_boxes([], truth) == []


def test_evaluate_boxes_perfect_and_empty() -> None:
    boxes = [{"bbox": [0, 0, 10, 10]}, {"bbox": [20, 20, 5, 5]}]
    perfect = evaluate_boxes(boxes, boxes)
    assert perfect["pred_count"] == perfect["gt_count"] == 2
    for threshold in ("0.50", "0.75"):
        values = perfect["thresholds"][threshold]
        assert values["tp"] == 2
        assert values["fp"] == values["fn"] == 0
        assert values["precision"] == values["recall"] == values["f1"] == 1.0
        assert values["mean_matched_iou"] == pytest.approx(1.0)
    assert perfect["precision"] == perfect["recall"] == perfect["f1"] == 1.0
    assert perfect["over_segmentation_count"] == 0
    assert perfect["under_segmentation_count"] == 0

    empty = evaluate_boxes([], boxes)
    assert empty["pred_count"] == 0
    assert empty["gt_count"] == 2
    assert empty["f1"] == 0.0
    assert all(
        values["f1"] == 0.0 for values in empty["thresholds"].values()
    )


def test_evaluate_boxes_partial_overlap() -> None:
    predicted = [{"bbox": [0, 0, 10, 10]}, {"bbox": [100, 100, 10, 10]}]
    truth = [{"bbox": [0, 0, 10, 10]}, {"bbox": [50, 50, 10, 10]}]
    result = evaluate_boxes(predicted, truth)
    values = result["thresholds"]["0.50"]
    assert values["tp"] == 1
    assert values["fp"] == 1
    assert values["fn"] == 1
    assert values["precision"] == pytest.approx(0.5)
    assert values["recall"] == pytest.approx(0.5)
    assert values["f1"] == pytest.approx(0.5)


def test_threshold_changes_f1() -> None:
    predicted = [{"bbox": [0, 0, 10, 10]}]
    truth = [{"bbox": [5, 0, 10, 10]}]
    result = evaluate_boxes(predicted, truth, thresholds=(0.3, 0.75))
    assert result["thresholds"]["0.30"]["f1"] == 1.0
    assert result["thresholds"]["0.75"]["f1"] == 0.0


def test_over_segmentation_detection() -> None:
    truth = [{"bbox": [0, 0, 20, 20]}]
    predicted = [
        {"bbox": [0, 0, 10, 20]},
        {"bbox": [10, 0, 10, 20]},
    ]
    result = evaluate_boxes(predicted, truth, over_segmentation_iou=0.30)
    assert result["over_segmentation_count"] == 1
    assert result["over_segmentation_rate"] == pytest.approx(1.0)
    assert result["under_segmentation_count"] == 0


def test_under_segmentation_detection() -> None:
    truth = [{"bbox": [0, 0, 10, 20]}, {"bbox": [10, 0, 10, 20]}]
    predicted = [{"bbox": [0, 0, 20, 20]}]
    result = evaluate_boxes(predicted, truth, under_segmentation_iou=0.30)
    assert result["under_segmentation_count"] == 1
    assert result["under_segmentation_rate"] == pytest.approx(1.0)
    assert result["over_segmentation_count"] == 0


def test_select_ground_truth_geometry(synthetic_sample: Any) -> None:
    truth = synthetic_sample.ground_truth
    canonical = select_ground_truth(truth, "canonical")
    degraded = select_ground_truth(truth, "degraded")
    auto_deskewed = select_ground_truth(truth, "auto", was_deskewed=True)
    auto_raw = select_ground_truth(truth, "auto", was_deskewed=False)

    assert set(canonical) == {"lines", "clusters", "glyphs"}
    assert canonical["lines"] == truth["lines"]
    assert degraded["lines"] == truth["degraded"]["lines"]
    assert auto_deskewed["lines"] == canonical["lines"]
    assert auto_raw["lines"] == degraded["lines"]
    assert degraded["lines"] != canonical["lines"]

    missing = {"lines": [{"bbox": [0, 0, 1, 1]}], "clusters": [], "glyphs": []}
    fallback = select_ground_truth(missing, "degraded")
    assert fallback["lines"] == missing["lines"]


def test_evaluate_segmentation_perfect_mapping() -> None:
    truth = {
        "lines": [{"bbox": [0, 0, 100, 20]}],
        "clusters": [{"bbox": [0, 0, 30, 20]}],
        "glyphs": [{"bbox": [0, 0, 10, 20]}],
    }
    segmentation = {
        "lines": [{"bbox": [0, 0, 100, 20], "line_id": 0}],
        "clusters": [{"bbox": [0, 0, 30, 20], "cluster_id": 0}],
        "glyphs": [{"bbox": [0, 0, 10, 20], "glyph_id": 0}],
    }
    result = evaluate_segmentation(segmentation, truth, was_deskewed=True)
    summary = result["summary"]
    for category in ("lines", "clusters", "glyphs"):
        assert summary[f"{category}_f1@0.50"] == 1.0
        assert summary[f"{category}_f1@0.75"] == 1.0
        assert summary[f"{category}_pred_count"] == 1.0
        assert summary[f"{category}_gt_count"] == 1.0
        assert result[category]["over_segmentation_count"] == 0
        assert result[category]["under_segmentation_count"] == 0


def test_evaluate_segmentation_degraded_geometry() -> None:
    truth_canonical = {"lines": [{"bbox": [0, 0, 10, 10]}], "clusters": [], "glyphs": []}
    truth_degraded = {"lines": [{"bbox": [5, 5, 10, 10]}], "clusters": [], "glyphs": []}
    ground_truth = {**truth_canonical, "degraded": truth_degraded}
    segmentation = {"lines": [{"bbox": [5, 5, 10, 10]}], "clusters": [], "glyphs": []}
    result = evaluate_segmentation(
        segmentation, ground_truth, geometry="degraded", was_deskewed=False
    )
    assert result["lines"]["f1"] == 1.0
    assert result["summary"]["clusters_f1@0.50"] == 1.0  # empty vs empty
    # Empty predictions against empty ground truth count as no error.
    assert result["glyphs"]["pred_count"] == 0


def test_flatten_segmentation_metrics() -> None:
    payload = evaluate_segmentation(
        {"lines": [{"bbox": [0, 0, 5, 5]}], "clusters": [], "glyphs": []},
        {"lines": [{"bbox": [0, 0, 5, 5]}], "clusters": [], "glyphs": []},
    )
    flat = flatten_segmentation_metrics(payload)
    assert all(isinstance(value, float) for value in flat.values())
    assert flat["lines_f1@0.50"] == 1.0
    assert flat == {key: float(value) for key, value in payload["summary"].items()}


def test_bbox_union_of_helpers() -> None:
    boxes = [{"bbox": [0, 0, 5, 5]}, [10, 10, 5, 5]]
    assert bbox_union_of(boxes) == [0, 0, 15, 15]
    assert bbox_union_of([]) == [0, 0, 0, 0]


def test_metric_values_are_numpy_serialisable() -> None:
    """Summary values are native floats so CSV/JSON writers never choke."""
    result = evaluate_boxes(
        [{"bbox": [0, 0, 10, 10]}], [{"bbox": [0, 0, 10, 10]}]
    )
    for value in result["thresholds"]["0.50"].values():
        assert isinstance(value, (int, float))
        assert np.isfinite(value)
