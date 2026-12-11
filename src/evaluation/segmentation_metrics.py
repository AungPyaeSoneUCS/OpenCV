"""Object-level segmentation metrics for lines, clusters, and glyphs.

All detectors are evaluated with the same protocol: predicted boxes are matched
one-to-one to ground-truth boxes at increasing IoU thresholds, and precision,
recall, and F1 are reported for each threshold. Over- and under-segmentation are
diagnosed separately because a detector can have a reasonable F1 while still
splitting one character into several pieces or merging several characters into
one box.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from src.utils.io_utils import bbox_from_any, bbox_union


@dataclass
class BoxMatch:
    """One matched prediction/ground-truth pair."""

    pred_index: int
    gt_index: int
    iou: float


def bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection-over-union of two ``[x, y, w, h]`` boxes.

    Args:
        box_a: First box.
        box_b: Second box.

    Returns:
        IoU in ``[0, 1]`` (``0`` when either box is empty).
    """
    ax, ay, aw, ah = (float(value) for value in bbox_from_any(box_a))
    bx, by, bw, bh = (float(value) for value in bbox_from_any(box_b))
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = aw * ah + bw * bh - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


def iou_matrix(
    predicted: Sequence[Sequence[float]],
    ground_truth: Sequence[Sequence[float]],
) -> np.ndarray:
    """Compute the full ``(predictions x ground-truth)`` IoU matrix."""
    matrix = np.zeros((len(predicted), len(ground_truth)), dtype=np.float64)
    for row, pred_box in enumerate(predicted):
        for column, gt_box in enumerate(ground_truth):
            matrix[row, column] = bbox_iou(pred_box, gt_box)
    return matrix


def match_boxes(
    predicted: Sequence[Sequence[float]],
    ground_truth: Sequence[Sequence[float]],
    threshold: float = 0.5,
) -> list[BoxMatch]:
    """Greedily match boxes in descending IoU order.

    Greedy matching is the standard protocol for document segmentation when no
    cost-based assignment is requested; it guarantees one-to-one matches while
    keeping the reported metric easy to reproduce.

    Args:
        predicted: Predicted boxes.
        ground_truth: Ground-truth boxes.
        threshold: Minimum IoU for a match.

    Returns:
        Matched pairs sorted by descending IoU.
    """
    if not predicted or not ground_truth:
        return []
    matrix = iou_matrix(predicted, ground_truth)
    working = matrix.copy()
    matches: list[BoxMatch] = []
    while working.size:
        flat = int(np.argmax(working))
        row, column = np.unravel_index(flat, working.shape)
        value = float(working[row, column])
        if value < threshold:
            break
        matches.append(BoxMatch(int(row), int(column), value))
        working[row, :] = -1.0
        working[:, column] = -1.0
    return matches


def _as_boxes(items: Sequence[Any]) -> list[list[int]]:
    boxes: list[list[int]] = []
    for item in items:
        try:
            box = bbox_from_any(item)
        except (ValueError, KeyError, TypeError):
            continue
        if box[2] > 0 and box[3] > 0:
            boxes.append(box)
    return boxes


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def _threshold_metrics(pred_count: int, gt_count: int, true_positive: int) -> dict[str, Any]:
    if pred_count == 0 and gt_count == 0:
        # Nothing to detect and nothing predicted: the detector is perfect for
        # this category. Reporting 0.0 here would wrongly penalise pages or
        # categories that legitimately contain no objects.
        precision = recall = f1 = 1.0
        return {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    false_positive = max(0, pred_count - true_positive)
    false_negative = max(0, gt_count - true_positive)
    precision = _safe_divide(true_positive, pred_count)
    recall = _safe_divide(true_positive, gt_count)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)
    return {
        "tp": int(true_positive),
        "fp": int(false_positive),
        "fn": int(false_negative),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def _over_under_segmentation(
    predicted: Sequence[Sequence[float]],
    ground_truth: Sequence[Sequence[float]],
    over_iou: float,
    under_iou: float,
) -> dict[str, Any]:
    """Count over-segmented GT boxes and under-segmented predictions.

    A ground-truth box is *over-segmented* when at least two predicted boxes
    overlap it with IoU >= ``over_iou``. A predicted box is *under-segmented*
    when it overlaps at least two ground-truth boxes with IoU >= ``under_iou``.
    """
    pred_count = len(predicted)
    gt_count = len(ground_truth)
    if pred_count == 0 or gt_count == 0:
        return {
            "over_segmentation_count": 0,
            "over_segmentation_rate": 0.0,
            "under_segmentation_count": 0,
            "under_segmentation_rate": 0.0,
        }
    matrix = iou_matrix(predicted, ground_truth)
    pred_hits = np.sum(matrix >= over_iou, axis=0)
    gt_hits = np.sum(matrix >= under_iou, axis=1)
    over_count = int(np.count_nonzero(pred_hits > 1))
    under_count = int(np.count_nonzero(gt_hits > 1))
    return {
        "over_segmentation_count": over_count,
        "over_segmentation_rate": _safe_divide(over_count, gt_count),
        "under_segmentation_count": under_count,
        "under_segmentation_rate": _safe_divide(under_count, pred_count),
    }


def evaluate_boxes(
    predicted: Sequence[Any],
    ground_truth: Sequence[Any],
    thresholds: Sequence[float] = (0.5, 0.75),
    over_segmentation_iou: float = 0.30,
    under_segmentation_iou: float = 0.30,
) -> dict[str, Any]:
    """Evaluate predicted boxes against ground-truth boxes.

    Args:
        predicted: Predicted box-like objects (dicts with ``bbox`` or sequences).
        ground_truth: Ground-truth box-like objects.
        thresholds: IoU thresholds to report.
        over_segmentation_iou: IoU used to detect multiple predictions per GT.
        under_segmentation_iou: IoU used to detect multiple GTs per prediction.

    Returns:
        Dictionary containing counts, per-threshold precision/recall/F1,
        matched-IoU statistics, and over/under-segmentation diagnostics.
    """
    pred_boxes = _as_boxes(predicted)
    gt_boxes = _as_boxes(ground_truth)
    result: dict[str, Any] = {
        "pred_count": len(pred_boxes),
        "gt_count": len(gt_boxes),
        "thresholds": {},
    }
    for threshold in thresholds:
        matches = match_boxes(pred_boxes, gt_boxes, threshold)
        metrics = _threshold_metrics(len(pred_boxes), len(gt_boxes), len(matches))
        metrics["mean_matched_iou"] = (
            float(np.mean([match.iou for match in matches])) if matches else 0.0
        )
        result["thresholds"][f"{float(threshold):.2f}"] = metrics
    result.update(
        _over_under_segmentation(
            pred_boxes, gt_boxes, over_segmentation_iou, under_segmentation_iou
        )
    )
    if result["thresholds"]:
        first = next(iter(result["thresholds"].values()))
        result["precision"] = first["precision"]
        result["recall"] = first["recall"]
        result["f1"] = first["f1"]
    else:
        result["precision"] = 0.0
        result["recall"] = 0.0
        result["f1"] = 0.0
    return result


def select_ground_truth(
    ground_truth: Mapping[str, Any],
    geometry: str = "auto",
    was_deskewed: bool = True,
) -> dict[str, Any]:
    """Select canonical or degraded-shear ground truth.

    Args:
        ground_truth: Ground-truth object produced by the synthetic generator.
        geometry: ``auto``, ``canonical``, or ``degraded``.
        was_deskewed: Used by ``auto``: deskewed pipelines are compared with the
            canonical annotations, raw pipelines with the rotated envelopes.

    Returns:
        Mapping with ``lines``, ``clusters``, and ``glyphs`` annotations.
    """
    key = str(geometry).lower()
    if key == "auto":
        key = "canonical" if was_deskewed else "degraded"
    if key == "degraded":
        degraded = ground_truth.get("degraded")
        if isinstance(degraded, Mapping) and degraded.get("lines"):
            return dict(degraded)
    return {
        "lines": list(ground_truth.get("lines", [])),
        "clusters": list(ground_truth.get("clusters", [])),
        "glyphs": list(ground_truth.get("glyphs", [])),
    }


def _segmentation_items(
    segmentation: Any, attribute: str
) -> list[Any]:
    if isinstance(segmentation, Mapping):
        return list(segmentation.get(attribute, []))
    return list(getattr(segmentation, attribute, []))


def evaluate_segmentation(
    segmentation: Any,
    ground_truth: Mapping[str, Any],
    thresholds: Sequence[float] = (0.5, 0.75),
    over_segmentation_iou: float = 0.30,
    under_segmentation_iou: float = 0.30,
    geometry: str = "auto",
    was_deskewed: bool = True,
) -> dict[str, Any]:
    """Evaluate line, cluster, and glyph segmentation for one page.

    Args:
        segmentation: ``SegmentationResult`` or a mapping with ``lines``,
            ``clusters``, and ``glyphs`` lists.
        ground_truth: Synthetic ground-truth mapping.
        thresholds: IoU thresholds.
        over_segmentation_iou: IoU for over-segmentation analysis.
        under_segmentation_iou: IoU for under-segmentation analysis.
        geometry: ``auto``, ``canonical``, or ``degraded``.
        was_deskewed: Whether the input to segmentation had been deskewed.

    Returns:
        Mapping with per-category metric dictionaries and a flat ``summary``
        dictionary suitable for CSV export.
    """
    truth = select_ground_truth(ground_truth, geometry, was_deskewed)
    result: dict[str, Any] = {}
    for category in ("lines", "clusters", "glyphs"):
        result[category] = evaluate_boxes(
            _segmentation_items(segmentation, category),
            truth.get(category, []),
            thresholds=thresholds,
            over_segmentation_iou=over_segmentation_iou,
            under_segmentation_iou=under_segmentation_iou,
        )

    summary: dict[str, float] = {}
    for category in ("lines", "clusters", "glyphs"):
        metrics = result[category]
        summary[f"{category}_pred_count"] = float(metrics["pred_count"])
        summary[f"{category}_gt_count"] = float(metrics["gt_count"])
        for threshold_key, values in metrics["thresholds"].items():
            summary[f"{category}_f1@{threshold_key}"] = float(values["f1"])
            summary[f"{category}_precision@{threshold_key}"] = float(
                values["precision"]
            )
            summary[f"{category}_recall@{threshold_key}"] = float(values["recall"])
        summary[f"{category}_over_segmentation_rate"] = float(
            metrics["over_segmentation_rate"]
        )
        summary[f"{category}_under_segmentation_rate"] = float(
            metrics["under_segmentation_rate"]
        )
    result["summary"] = summary
    return result


def flatten_segmentation_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Flatten :func:`evaluate_segmentation` output to numeric CSV columns."""
    flat = dict(metrics.get("summary", {}))
    for key, value in flat.items():
        flat[key] = float(value)
    return flat


def bbox_union_of(items: Sequence[Any]) -> list[int]:
    """Convenience wrapper returning the union of several box-like objects."""
    return bbox_union([bbox_from_any(item) for item in items])
