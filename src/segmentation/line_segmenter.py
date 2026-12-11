"""Text-line segmentation from a horizontal projection profile.

The projection profile is smoothed (Savitzky-Golay or Gaussian), thresholded
relative to its peak, and contiguous ink bands are merged and expanded to the
midpoints between neighbouring lines. Expansion is important for Myanmar: the
dense band corresponds to the base-consonant core, while upper (above-core) and
lower (below-core) marks are sparse and fall below the threshold.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

logger = logging.getLogger(__name__)


@dataclass
class LineRegion:
    """One detected text line with its three Myanmar zones filled in later."""

    line_id: int
    bbox: list[int]
    baseline: int
    top: int
    bottom: int
    zones: dict[str, list[int]] = field(default_factory=dict)
    cluster_ids: list[int] = field(default_factory=list)
    glyph_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialisable line record (matches the synthetic GT schema)."""
        return {
            "line_id": self.line_id,
            "bbox": [int(value) for value in self.bbox],
            "baseline": int(self.baseline),
            "zones": {
                key: [int(value) for value in box] for key, box in self.zones.items()
            },
            "cluster_ids": list(self.cluster_ids),
            "glyph_ids": list(self.glyph_ids),
        }


def to_ink_binary(binary: np.ndarray) -> np.ndarray:
    """Return a foreground-white (ink=255) binary image from common inputs.

    Accepts a hard binary mask, a boolean mask, a grayscale image, or a BGR
    image. The polarity of a hard mask is inferred from its border: a bright
    border means the mask stores ink as zero (the convention used here).
    """
    array = np.asarray(binary)
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    if array.dtype == bool:
        return (array.astype(np.uint8) * 255)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    sample = array[:: max(1, array.shape[0] // 32), :: max(1, array.shape[1] // 32)]
    if np.unique(sample).size <= 4:
        ink = np.where(array > 127, 255, 0).astype(np.uint8)
        border = np.concatenate([ink[0, :], ink[-1, :], ink[:, 0], ink[:, -1]])
        if float(np.mean(border > 0)) > 0.5:
            ink = 255 - ink
        return ink
    _, ink = cv2.threshold(
        array, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return ink


def horizontal_projection(binary: np.ndarray) -> np.ndarray:
    """Number of ink pixels per image row."""
    return np.count_nonzero(binary, axis=1).astype(np.float32)


def remove_artifacts(
    binary: np.ndarray,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Remove speckle and thin border artefacts before analysis.

    Scanned pages often contain dust specks and a thin dark line along the
    rotation border. Such components are tiny in area or extremely elongated
    and touching the page edge; they have no textual meaning but can distort
    projection profiles and line bounding boxes.

    Args:
        binary: Binary ink image.
        config: ``segmentation.cleanup`` mapping.

    Returns:
        Cleaned binary ink image.
    """
    cfg = dict(config or {})
    if not cfg.get("enabled", True):
        return binary
    ink = np.where(binary > 0, 255, 0).astype(np.uint8)
    height, width = ink.shape[:2]
    min_area = max(1, int(cfg.get("min_area", 8)))
    max_aspect = float(cfg.get("max_aspect_ratio", 25.0))
    border_margin = max(0, int(cfg.get("border_margin", 1)))
    border_thin = max(1, int(cfg.get("border_thin_size", 6)))
    border_min_fill = float(cfg.get("border_min_fill_ratio", 0.12))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    cleaned = np.zeros_like(ink)
    for label in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[label])
        if area < min_area:
            continue
        aspect = max(w / max(1, h), h / max(1, w))
        fill_ratio = area / float(max(1, w * h))
        touches_border = (
            x <= border_margin
            or y <= border_margin
            or x + w >= width - border_margin
            or y + h >= height - border_margin
        )
        if touches_border and (
            min(w, h) <= border_thin or fill_ratio < border_min_fill
        ):
            # Thin strips and sparse L-shaped scan borders hug the page edge;
            # their bounding box may be large even though they contain few ink
            # pixels, so both the thickness and the fill ratio are checked.
            continue
        if aspect > max_aspect:
            continue
        cleaned[labels == label] = 255
    return cleaned


def smooth_profile(profile: np.ndarray, config: Mapping[str, Any]) -> np.ndarray:
    """Smooth a 1-D projection profile according to the configuration."""
    cfg = dict(config or {})
    method = str(cfg.get("smoothing", "savitzky_golay")).lower()
    if method in {"savitzky_golay", "savgol", "sg"}:
        window = int(cfg.get("savgol_window", 21))
        if window % 2 == 0:
            window += 1
        window = max(3, min(window, len(profile) if len(profile) % 2 == 1 else len(profile) - 1))
        poly = int(cfg.get("savgol_poly", 3))
        if window <= poly:
            window = poly + 1 if (poly + 1) % 2 == 1 else poly + 2
        if window >= 3 and window <= len(profile):
            return savgol_filter(profile, window_length=window, polyorder=poly)
        return profile
    sigma = float(cfg.get("gaussian_sigma", 2.0))
    return gaussian_filter1d(profile, sigma=max(1e-3, sigma))


def _contiguous_bands(active: np.ndarray) -> list[list[int]]:
    band_list: list[list[int]] = []
    index = 0
    length = len(active)
    while index < length:
        if active[index]:
            start = index
            while index < length and active[index]:
                index += 1
            band_list.append([start, index - 1])
        else:
            index += 1
    return band_list


def detect_line_regions(
    binary: np.ndarray,
    config: Mapping[str, Any] | None = None,
) -> list[LineRegion]:
    """Detect text-line regions in a binarised document.

    Args:
        binary: Binary image (ink may be 255, bool, or inverted).
        config: ``segmentation.line`` mapping.

    Returns:
        Ordered :class:`LineRegion` objects (empty when no text is found).
    """
    cfg = dict(config or {})
    ink = to_ink_binary(binary)
    height, width = ink.shape[:2]
    profile = horizontal_projection(ink)
    smoothed = smooth_profile(profile, cfg)
    peak = float(smoothed.max()) if smoothed.size else 0.0
    if peak <= 0.0:
        return []

    threshold_ratio = float(cfg.get("threshold_ratio", 0.055))
    threshold = max(1.0, threshold_ratio * peak)
    active = smoothed > threshold
    bands = _contiguous_bands(active)

    merge_gap = max(0, int(cfg.get("merge_gap", 2)))
    merged: list[list[int]] = []
    for band in bands:
        if merged and band[0] - merged[-1][1] - 1 <= merge_gap:
            merged[-1][1] = band[1]
        else:
            merged.append(band)

    min_height = max(1, int(float(cfg.get("min_line_height_ratio", 0.012)) * height))
    max_height = max(min_height, int(float(cfg.get("max_line_height_ratio", 0.32)) * height))
    bands = [
        band for band in merged if min_height <= band[1] - band[0] + 1 <= max_height
    ]
    if not bands:
        return []

    pad = max(0, int(cfg.get("pad", 2)))
    regions: list[LineRegion] = []
    for index, (band_top, band_bottom) in enumerate(bands):
        # Expand the dense band into the sparse mark regions up to the midpoint
        # between consecutive line bands.
        top = 0 if index == 0 else (bands[index - 1][1] + band_top) // 2
        bottom = (
            height - 1
            if index == len(bands) - 1
            else (band_bottom + bands[index + 1][0]) // 2
        )
        top = max(0, top - pad)
        bottom = min(height - 1, bottom + pad)
        roi = ink[top : bottom + 1]
        row_has_ink = np.flatnonzero(np.any(roi > 0, axis=1))
        col_has_ink = np.flatnonzero(np.any(roi > 0, axis=0))
        if row_has_ink.size == 0 or col_has_ink.size == 0:
            continue
        y0 = top + int(row_has_ink[0])
        y1 = top + int(row_has_ink[-1])
        x0 = int(col_has_ink[0])
        x1 = int(col_has_ink[-1])
        bbox = [x0, y0, x1 - x0 + 1, y1 - y0 + 1]
        if bbox[2] <= 0 or bbox[3] <= 0:
            continue
        regions.append(
            LineRegion(
                line_id=len(regions),
                bbox=bbox,
                baseline=int(band_bottom),
                top=int(band_top),
                bottom=int(band_bottom),
            )
        )

    logger.debug("Detected %d text lines (peak=%.1f, threshold=%.1f)", len(regions), peak, threshold)
    return regions
