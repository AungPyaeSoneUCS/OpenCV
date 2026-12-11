"""Three-zone Myanmar line geometry (upper marks, core, lower marks).

Myanmar stacks diacritics and subjoined consonants above and below the base
consonant. The three-zone model therefore splits every text line into an
``upper`` band, a dense ``middle``/core band, and a ``lower`` band. The core is
located from row-density around its peak and bounded by configuration ratios so
that a line with only base consonants still receives sensible zones.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

import numpy as np

from src.segmentation.line_segmenter import LineRegion, to_ink_binary

logger = logging.getLogger(__name__)


def _row_band(
    profile: np.ndarray,
    peak_index: int,
    peak_value: float,
    ratio: float,
    expansion_limit: int,
) -> tuple[int, int]:
    """Expand a peak row outwards while the profile stays above ``ratio*peak``."""
    threshold = max(1e-6, ratio * peak_value)
    top = peak_index
    while top - 1 >= 0 and profile[top - 1] >= threshold:
        if peak_index - (top - 1) > expansion_limit:
            break
        top -= 1
    bottom = peak_index
    while bottom + 1 < len(profile) and profile[bottom + 1] >= threshold:
        if (bottom + 1) - peak_index > expansion_limit:
            break
        bottom += 1
    return top, bottom


def analyze_line_zones(
    binary: np.ndarray,
    line: LineRegion,
    config: Mapping[str, Any] | None = None,
) -> LineRegion:
    """Compute the upper/middle/lower zones for a single text line.

    Args:
        binary: Binary ink image.
        line: Line region to update (modified in place and returned).
        config: ``segmentation.zones`` mapping.

    Returns:
        The updated line region with absolute zone boxes and a baseline.
    """
    cfg = dict(config or {})
    ink = to_ink_binary(binary)
    height, width = ink.shape[:2]
    x, y, w, h = (int(value) for value in line.bbox)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        line.zones = {}
        return line

    roi = ink[y0:y1, x0:x1]
    profile = np.count_nonzero(roi, axis=1).astype(np.float32)
    peak_value = float(profile.max()) if profile.size else 0.0
    if peak_value <= 0:
        third = max(1, (y1 - y0) // 3)
        core_top, core_bottom = y0 + third, y1 - third
    else:
        peak_index = int(np.argmax(profile))
        expansion = max(1, int(float(cfg.get("core_expansion", 0.55)) * (y1 - y0)))
        top_local, bottom_local = _row_band(
            profile,
            peak_index,
            peak_value,
            float(cfg.get("min_core_ratio", 0.18)),
            expansion,
        )
        core_top = y0 + top_local
        core_bottom = y0 + bottom_local + 1
        max_core = max(1, int(float(cfg.get("max_core_ratio", 0.62)) * (y1 - y0)))
        core_height = core_bottom - core_top
        if core_height > max_core:
            excess = core_height - max_core
            core_top += excess // 2
            core_bottom = core_top + max_core
        core_top = int(np.clip(core_top, y0 + 1, y1 - 1))
        core_bottom = int(np.clip(core_bottom, core_top + 1, y1))

    # Guarantee visible upper/lower bands even for a solid core.
    upper_floor = max(1, int(float(cfg.get("upper_min_ratio", 0.10)) * (y1 - y0)))
    lower_floor = max(1, int(float(cfg.get("lower_min_ratio", 0.11)) * (y1 - y0)))
    if core_top - y0 < upper_floor:
        core_top = min(y1 - 1, y0 + upper_floor)
    if y1 - core_bottom < lower_floor:
        core_bottom = max(core_top + 1, y1 - lower_floor)

    line.baseline = int(core_bottom)
    line.zones = {
        "upper": [x0, y0, x1 - x0, core_top - y0],
        "middle": [x0, core_top, x1 - x0, core_bottom - core_top],
        "lower": [x0, core_bottom, x1 - x0, y1 - core_bottom],
    }
    return line


def analyze_zones(
    binary: np.ndarray,
    lines: list[LineRegion],
    config: Mapping[str, Any] | None = None,
) -> list[LineRegion]:
    """Compute zones for every detected line.

    Args:
        binary: Binary ink image.
        lines: Line regions from :mod:`line_segmenter`.
        config: ``segmentation.zones`` mapping.

    Returns:
        The same list of updated line regions.
    """
    cfg = dict(config or {})
    if not cfg.get("enabled", True):
        return lines
    for line in lines:
        analyze_line_zones(binary, line, cfg)
    logger.debug("Analysed three-zone geometry for %d lines", len(lines))
    return lines


def zone_for_point(
    x: float,
    y: float,
    zones: Mapping[str, Any],
) -> str:
    """Return ``upper``/``middle``/``lower`` for a point inside a line's zones.

    Args:
        x: Point x coordinate (currently unused, kept for API symmetry).
        y: Point y coordinate.
        zones: Mapping of zone name to ``[x, y, w, h]`` boxes.

    Returns:
        The zone name, defaulting to ``middle`` when zones are missing.
    """
    del x
    for name in ("upper", "middle", "lower"):
        box = zones.get(name)
        if not box or len(box) < 4:
            continue
        top = float(box[1])
        bottom = top + float(box[3])
        if top <= y < bottom:
            return name
    return "middle"
