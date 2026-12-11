"""Pat-sint (stacked-consonant) splitting.

In Myanmar orthography a virama (U+1039) subjoins the following consonant below
the base, producing the characteristic Pat-sint stack (e.g. ``က္က``). In the
raster this often appears as one tall component whose lower part is a second
consonant. The splitter locates the low-ink transition band around the core
boundary and cuts horizontally, then re-validates the two parts with connected
components.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from src.segmentation.component_analyzer import GlyphComponent
from src.segmentation.line_segmenter import LineRegion
from src.segmentation.zone_analyzer import zone_for_point
from src.utils.io_utils import bbox_union

logger = logging.getLogger(__name__)


def _union_boxes(boxes: Sequence[Sequence[int]]) -> list[int]:
    """Return the axis-aligned union of integer ``[x, y, w, h]`` boxes."""
    return bbox_union([list(box) for box in boxes])


def _core_bottom(line: LineRegion) -> int:
    middle = line.zones.get("middle")
    if middle and len(middle) >= 4:
        return int(middle[1] + middle[3])
    _, y, _, h = line.bbox
    return int(y + h)


def _split_mask_at_row(
    mask: np.ndarray,
    row: int,
    cut_width: int,
) -> list[tuple[list[int], np.ndarray]]:
    """Cut a component mask at an absolute row and return absolute sub-parts."""
    cut = mask.copy()
    top = max(0, row - cut_width // 2)
    cut[top : top + cut_width, :] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cut, connectivity=8)
    parts: list[tuple[list[int], np.ndarray]] = []
    for label in range(1, count):
        px, py, pw, ph, area = (int(value) for value in stats[label])
        if area <= 0:
            continue
        part = (labels[py : py + ph, px : px + pw] == label).astype(np.uint8) * 255
        parts.append(([px, py, pw, ph], part))
    return parts


def _try_split(
    glyph: GlyphComponent,
    line: LineRegion,
    config: Mapping[str, Any],
    median_height: float,
) -> list[tuple[list[int], np.ndarray]]:
    cfg = dict(config or {})
    mask = glyph.mask
    if mask is None or mask.size == 0:
        return []
    height, width = mask.shape
    sensitivity = float(np.clip(cfg.get("sensitivity", 0.30), 0.0, 1.0))
    height_factor = float(cfg.get("height_factor", 1.35)) - 0.40 * sensitivity
    if height < height_factor * max(1.0, median_height):
        return []
    if width <= 1:
        return []
    aspect = width / float(height)
    if aspect > float(cfg.get("aspect_ratio", 1.45)):
        # Very wide components are handled by horizontal splitting instead.
        return []

    y0 = glyph.bbox[1]
    core_bottom = _core_bottom(line)
    line_height = max(1, line.bbox[3])
    band = max(2, int(float(cfg.get("transition_band_ratio", 0.16)) * line_height))
    low = max(y0 + 2, core_bottom - band)
    high = min(y0 + height - 2, core_bottom + band)
    if high - low < 2:
        return []

    row_profile = mask.astype(np.float32).sum(axis=1)
    smooth = gaussian_filter1d(row_profile, sigma=0.8)
    window = smooth[low - y0 : high - y0 + 1]
    if window.size == 0:
        return []
    cut_local = int(np.argmin(window))
    cut_row = low + cut_local
    cut_index = cut_row - y0
    peak = float(row_profile.max())
    if peak <= 0:
        return []
    valley_ratio = float(row_profile[cut_index]) / peak
    valley_limit = float(cfg.get("valley_limit", 0.50)) + 0.40 * sensitivity
    if valley_ratio > valley_limit:
        return []

    upper_ink = float(row_profile[:cut_index].sum())
    lower_ink = float(row_profile[cut_index + 1 :].sum())
    min_lower_ratio = float(cfg.get("min_lower_ink_ratio", 0.10))
    if upper_ink <= 0 or lower_ink < min_lower_ratio * upper_ink:
        return []

    cut_width = max(1, int(cfg.get("cut_width", 1)))
    parts = _split_mask_at_row(mask, cut_index, cut_width)
    min_area = max(4, int(cfg.get("min_part_area", 8)))
    parts = [(bbox, part) for bbox, part in parts if int(np.count_nonzero(part)) >= min_area]
    if len(parts) < 2:
        return []

    # A genuine Pat-sint stack contains a second consonant below the base, so the
    # lower part must be consonant-sized: tall, wide, and inky enough relative to
    # the upper part. Lower vowel marks and serifs are much thinner or shorter.
    min_height_ratio = float(cfg.get("lower_min_height_ratio", 0.50))
    min_width_ratio = float(cfg.get("lower_min_width_ratio", 0.45))
    min_area_ratio = float(cfg.get("lower_min_area_ratio", 0.30))
    upper = [item for item in parts if item[0][1] + item[0][3] <= cut_index + 1]
    lower = [item for item in parts if item[0][1] + item[0][3] > cut_index + 1]
    if not upper or not lower:
        return []
    upper_bbox = _union_boxes([item[0] for item in upper])
    lower_bbox = _union_boxes([item[0] for item in lower])
    upper_area = sum(int(np.count_nonzero(item[1])) for item in upper)
    lower_area = sum(int(np.count_nonzero(item[1])) for item in lower)
    if upper_bbox[3] <= 0 or upper_bbox[2] <= 0 or upper_area <= 0:
        return []
    height_ratio = lower_bbox[3] / float(upper_bbox[3])
    width_ratio = lower_bbox[2] / float(upper_bbox[2])
    area_ratio = lower_area / float(upper_area)
    if (
        height_ratio < min_height_ratio
        or width_ratio < min_width_ratio
        or area_ratio < min_area_ratio
    ):
        return []

    # Convert local part boxes to absolute page coordinates.
    absolute = [
        ([glyph.bbox[0] + bbox[0], glyph.bbox[1] + bbox[1], bbox[2], bbox[3]], part)
        for bbox, part in parts
    ]
    absolute.sort(key=lambda item: item[0][1])
    return absolute


def split_patsint(
    glyphs: Sequence[GlyphComponent],
    lines: Sequence[LineRegion],
    config: Mapping[str, Any] | None = None,
) -> list[GlyphComponent]:
    """Split tall stacked-consonant components into base + subjoined parts.

    Args:
        glyphs: Glyph components from :mod:`component_analyzer`.
        lines: Text lines with zone geometry.
        config: ``segmentation.patsint`` mapping.

    Returns:
        A new list of glyph components with sequential ids. Line ``glyph_ids``
        and ``cluster_ids`` are rebuilt by the caller.
    """
    cfg = dict(config or {})
    if not cfg.get("enabled", True) or not glyphs:
        return list(glyphs)
    heights = np.array([glyph.bbox[3] for glyph in glyphs], dtype=np.float32)
    median_height = float(np.median(heights)) if heights.size else 1.0
    line_map = {line.line_id: line for line in lines}

    result: list[GlyphComponent] = []
    split_count = 0
    for glyph in glyphs:
        line = line_map.get(glyph.line_id)
        parts: list[tuple[list[int], np.ndarray]] = []
        if line is not None and glyph.split_method == "none":
            parts = _try_split(glyph, line, cfg, median_height)
        if len(parts) < 2:
            result.append(glyph)
            continue
        split_count += 1
        for index, (bbox, part_mask) in enumerate(parts):
            if line is not None:
                zone = zone_for_point(
                    bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0, line.zones
                )
            else:
                zone = glyph.zone
            if index == 0:
                role = "base" if zone != "upper" else "upper_mark"
            else:
                role = "stacked_consonant"
                zone = "lower"
            result.append(
                GlyphComponent(
                    component_id=-1,
                    bbox=[int(value) for value in bbox],
                    area=int(np.count_nonzero(part_mask)),
                    line_id=glyph.line_id,
                    zone=zone,
                    role=role,
                    parent_id=glyph.component_id,
                    split_method="patsint",
                    mask=part_mask,
                )
            )
    for line in lines:
        line.glyph_ids = []
    for index, glyph in enumerate(result):
        glyph.component_id = index
        if glyph.line_id in line_map:
            line_map[glyph.line_id].glyph_ids.append(index)
    if split_count:
        logger.debug("Split %d Pat-sint stacks", split_count)
    return result
