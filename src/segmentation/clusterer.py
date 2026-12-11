"""Structured syllable-cluster grouping.

Myanmar glyphs are not a simple left-to-right sequence: upper and lower marks
share the horizontal span of their base consonant, and adjacent base consonants
within a syllable are separated by very small gaps. Grouping therefore combines
horizontal proximity with vertical (stacked) overlap. The resulting clusters are
the units that a downstream recogniser would consume.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import numpy as np

from src.segmentation.component_analyzer import GlyphComponent
from src.segmentation.line_segmenter import LineRegion
from src.utils.io_utils import bbox_union

logger = logging.getLogger(__name__)


def _horizontal_gap(box_a: Sequence[int], box_b: Sequence[int]) -> int:
    ax, _, aw, _ = (int(v) for v in box_a)
    bx, _, bw, _ = (int(v) for v in box_b)
    return max(0, max(bx - (ax + aw), ax - (bx + bw)))


def _overlap_ratio(box_a: Sequence[int], box_b: Sequence[int]) -> float:
    ax, _, aw, _ = (int(v) for v in box_a)
    bx, _, bw, _ = (int(v) for v in box_b)
    overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    smallest = max(1, min(aw, bw))
    return overlap / float(smallest)


def cluster_glyphs(
    glyphs: Sequence[GlyphComponent],
    lines: Sequence[LineRegion],
    config: Mapping[str, Any] | None = None,
    image_width: int | None = None,
) -> list[dict[str, Any]]:
    """Group glyph components into syllable clusters per line.

    Args:
        glyphs: Glyph components after all splitting.
        lines: Text lines with zone geometry.
        config: ``segmentation.clustering`` mapping.
        image_width: Page width, used for the maximum-cluster-width guard.

    Returns:
        List of cluster dictionaries with ``cluster_id``, ``line_id``,
        ``bbox``, ``glyph_ids`` and ``zone``.
    """
    cfg = dict(config or {})
    if not cfg.get("enabled", True) or not glyphs:
        return []
    allowed_distance = float(cfg.get("attach_distance_ratio", 0.30))
    overlap_threshold = float(cfg.get("horizontal_overlap_ratio", 0.18))
    max_width_ratio = float(cfg.get("max_cluster_width_ratio", 0.28))
    width_limit = (
        max_width_ratio * float(image_width) if image_width else float("inf")
    )

    by_line: dict[int, list[GlyphComponent]] = {}
    for glyph in glyphs:
        by_line.setdefault(glyph.line_id, []).append(glyph)

    clusters: list[dict[str, Any]] = []
    for line in lines:
        line_glyphs = sorted(
            by_line.get(line.line_id, []),
            key=lambda glyph: (glyph.bbox[0] + glyph.bbox[2] / 2.0, glyph.bbox[1]),
        )
        if not line_glyphs:
            continue
        heights = np.array([glyph.bbox[3] for glyph in line_glyphs], dtype=np.float32)
        median_height = float(np.median(heights)) if heights.size else 1.0
        attach_distance = max(1.0, allowed_distance * median_height)

        groups: list[list[GlyphComponent]] = []
        current: list[GlyphComponent] = [line_glyphs[0]]
        for glyph in line_glyphs[1:]:
            current_box = bbox_union([item.bbox for item in current])
            gap = _horizontal_gap(current_box, glyph.bbox)
            overlap = _overlap_ratio(current_box, glyph.bbox)
            candidate_box = bbox_union([current_box, glyph.bbox])
            too_wide = candidate_box[2] > width_limit
            if not too_wide and (gap <= attach_distance or overlap >= overlap_threshold):
                current.append(glyph)
            else:
                groups.append(current)
                current = [glyph]
        groups.append(current)

        for group in groups:
            cluster_id = len(clusters)
            for glyph in group:
                glyph.cluster_id = cluster_id
            box = bbox_union([glyph.bbox for glyph in group])
            zones = sorted({glyph.zone for glyph in group})
            clusters.append(
                {
                    "cluster_id": cluster_id,
                    "line_id": line.line_id,
                    "bbox": [int(value) for value in box],
                    "glyph_ids": [glyph.component_id for glyph in group],
                    "zone": zones[0] if len(zones) == 1 else "mixed",
                    "text": "",
                }
            )
            line.cluster_ids.append(cluster_id)
    logger.debug("Formed %d syllable clusters", len(clusters))
    return clusters
