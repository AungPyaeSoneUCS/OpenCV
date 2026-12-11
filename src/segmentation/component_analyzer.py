"""Connected-component analysis and touching-glyph splitting.

Components are extracted from the restored binary image, filtered by area, and
assigned to the nearest text line and Myanmar zone. Wide components that are
almost certainly two touching glyphs are split at low-ink vertical valleys
(the classic projection-profile cut), which is then re-validated by connected
components so that only genuine separations are kept.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from src.segmentation.line_segmenter import LineRegion, to_ink_binary
from src.segmentation.zone_analyzer import zone_for_point

logger = logging.getLogger(__name__)


@dataclass
class GlyphComponent:
    """One (possibly split) glyph-level component."""

    component_id: int
    bbox: list[int]
    area: int
    line_id: int
    zone: str
    role: str
    parent_id: int | None = None
    split_method: str = "none"
    cluster_id: int = -1
    mask: np.ndarray | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Serialisable glyph record (excludes the raster mask)."""
        return {
            "glyph_id": int(self.component_id),
            "line_id": int(self.line_id),
            "cluster_id": int(self.cluster_id),
            "bbox": [int(value) for value in self.bbox],
            "area": int(self.area),
            "zone": self.zone,
            "role": self.role,
            "parent_id": None if self.parent_id is None else int(self.parent_id),
            "split_method": self.split_method,
        }


@dataclass
class _Seed:
    bbox: tuple[int, int, int, int]
    area: int
    mask: np.ndarray


def _bbox_overlap(box_a: Sequence[int], box_b: Sequence[int]) -> int:
    ax, ay, aw, ah = (int(v) for v in box_a)
    bx, by, bw, bh = (int(v) for v in box_b)
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0
    return (x1 - x0) * (y1 - y0)


def _extract_seeds(
    binary: np.ndarray,
    config: Mapping[str, Any],
) -> list[_Seed]:
    cfg = dict(config or {})
    height, width = binary.shape[:2]
    total = float(height * width)
    min_area = max(1, int(cfg.get("min_area", 5)))
    max_area = int(float(cfg.get("max_area_ratio", 0.20)) * total)
    min_width = max(1, int(cfg.get("min_width", 1)))
    min_height = max(1, int(cfg.get("min_height", 1)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    seeds: list[_Seed] = []
    for label in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[label])
        if area < min_area or area > max_area:
            continue
        if w < min_width or h < min_height:
            continue
        component = (labels[y : y + h, x : x + w] == label).astype(np.uint8) * 255
        seeds.append(_Seed(bbox=(x, y, w, h), area=area, mask=component))
    return seeds


def _assign_line(
    bbox: tuple[int, int, int, int],
    lines: Sequence[LineRegion],
) -> LineRegion | None:
    if not lines:
        return None
    scores = [_bbox_overlap(bbox, line.bbox) for line in lines]
    best = int(np.argmax(scores))
    if scores[best] > 0:
        return lines[best]
    # Fall back to the closest line centre.
    cx = bbox[0] + bbox[2] / 2.0
    cy = bbox[1] + bbox[3] / 2.0
    distances = []
    for line in lines:
        lx, ly, lw, lh = line.bbox
        distances.append((cx - (lx + lw / 2.0)) ** 2 + (cy - (ly + lh / 2.0)) ** 2)
    return lines[int(np.argmin(distances))]


def _zone_for_box(bbox: Sequence[int], zones: Mapping[str, Any]) -> str:
    if not zones:
        return "middle"
    cx = float(bbox[0]) + float(bbox[2]) / 2.0
    cy = float(bbox[1]) + float(bbox[3]) / 2.0
    overlaps = {}
    for name in ("upper", "middle", "lower"):
        box = zones.get(name)
        if box and len(box) >= 4:
            overlaps[name] = _bbox_overlap(bbox, box)
    if overlaps and max(overlaps.values()) > 0:
        return max(overlaps, key=overlaps.get)
    return zone_for_point(cx, cy, zones)


def _find_cut_columns(
    mask: np.ndarray,
    config: Mapping[str, Any],
) -> list[int]:
    cfg = dict(config or {})
    _, width = mask.shape
    projection = mask.astype(np.float32).sum(axis=0)
    projection = gaussian_filter1d(projection, sigma=0.8)
    min_part = max(2, int(float(cfg.get("min_part_width_ratio", 0.18)) * width))
    max_splits = max(0, int(cfg.get("max_splits", 2)))
    if max_splits == 0 or width < 2 * min_part:
        return []
    percentile = float(cfg.get("valley_percentile", 34))
    ceiling = float(np.percentile(projection, percentile))
    candidates = [
        column
        for column in range(min_part, width - min_part)
        if projection[column] <= ceiling
    ]
    if not candidates:
        # Always allow the single global minimum as a fallback.
        candidates = [int(np.argmin(projection[min_part : width - min_part])) + min_part]
    candidates.sort(key=lambda column: (projection[column], abs(column - width / 2.0)))
    cuts: list[int] = []
    for column in candidates:
        if all(abs(column - existing) >= min_part for existing in cuts):
            cuts.append(column)
        if len(cuts) >= max_splits:
            break
    return sorted(cuts)


def _split_wide_component(
    seed: _Seed,
    config: Mapping[str, Any],
    reference_width: float,
) -> list[tuple[list[int], np.ndarray, str]]:
    """Split a wide component at vertical valleys, returning absolute parts."""
    cfg = dict(config or {})
    if not cfg.get("enabled", True):
        return [[list(seed.bbox), seed.mask, "none"]]
    x, y, width, height = seed.bbox
    width_factor = float(cfg.get("width_factor", 1.85))
    height_factor = float(cfg.get("height_factor", 1.10))
    if width < width_factor * max(1.0, reference_width):
        return [[list(seed.bbox), seed.mask, "none"]]
    if width < height_factor * height:
        return [[list(seed.bbox), seed.mask, "none"]]

    cuts = _find_cut_columns(seed.mask, cfg)
    if not cuts:
        return [[list(seed.bbox), seed.mask, "none"]]

    cut_width = max(1, int(cfg.get("cut_width", 1)))
    cut_mask = seed.mask.copy()
    for column in cuts:
        left = max(0, column - cut_width // 2)
        cut_mask[:, left : left + cut_width] = 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(cut_mask, connectivity=8)
    min_part_area = max(4, int(cfg.get("min_part_area", 12)))
    parts: list[tuple[list[int], np.ndarray, str]] = []
    for label in range(1, count):
        px, py, pw, ph, area = (int(value) for value in stats[label])
        if area < min_part_area:
            continue
        part_mask = (labels[py : py + ph, px : px + pw] == label).astype(np.uint8) * 255
        parts.append(([x + px, y + py, pw, ph], part_mask, "vertical_valley"))
    if len(parts) < 2:
        return [[list(seed.bbox), seed.mask, "none"]]
    return parts


def _role_for(zone: str, split_method: str) -> str:
    if zone == "upper":
        return "upper_mark"
    if zone == "lower":
        return "stacked_consonant" if "patsint" in split_method else "lower_mark"
    return "base"


def analyze_components(
    binary: np.ndarray,
    lines: Sequence[LineRegion],
    config: Mapping[str, Any] | None = None,
) -> list[GlyphComponent]:
    """Extract, filter, assign, and horizontally split glyph components.

    Args:
        binary: Binary ink image.
        lines: Detected text lines with zones already filled.
        config: ``segmentation.components`` mapping.

    Returns:
        Ordered list of :class:`GlyphComponent` records.
    """
    cfg = dict(config or {})
    ink = to_ink_binary(binary)
    seeds = _extract_seeds(ink, cfg)
    if not seeds:
        return []
    widths = np.array([seed.bbox[2] for seed in seeds], dtype=np.float32)
    reference_width = float(np.median(widths)) if widths.size else 1.0

    split_cfg = dict(cfg.get("horizontal_split", {}))
    glyphs: list[GlyphComponent] = []
    for seed_index, seed in enumerate(seeds):
        line = _assign_line(seed.bbox, lines)
        if line is None:
            continue
        parts = _split_wide_component(seed, split_cfg, reference_width)
        for part_bbox, part_mask, split_method in parts:
            zone = _zone_for_box(part_bbox, line.zones)
            glyph = GlyphComponent(
                component_id=len(glyphs),
                bbox=[int(value) for value in part_bbox],
                area=int(part_mask.size and np.count_nonzero(part_mask)),
                line_id=line.line_id,
                zone=zone,
                role=_role_for(zone, split_method),
                parent_id=seed_index if split_method != "none" else None,
                split_method=split_method,
                mask=part_mask,
            )
            glyphs.append(glyph)
            line.glyph_ids.append(glyph.component_id)
    logger.debug(
        "Extracted %d glyph components (reference width %.1f)",
        len(glyphs),
        reference_width,
    )
    return glyphs
