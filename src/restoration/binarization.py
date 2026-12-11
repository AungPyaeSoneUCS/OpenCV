"""Adaptive binarisation for degraded historical documents.

Sauvola and Niblack are implemented with integral-image (box-filter) statistics,
making them fully vectorised. Wolf and Otsu are included as reference methods for
ablation tables. The output convention is foreground-white (ink = 255).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping

import cv2
import numpy as np

from src.restoration.preprocessing import to_grayscale

logger = logging.getLogger(__name__)


@dataclass
class BinarizationResult:
    """Binary image, per-pixel threshold map, and method metadata."""

    binary: np.ndarray
    threshold: np.ndarray
    method: str
    foreground_ratio: float
    removed_components: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialisable summary."""
        return {
            "method": self.method,
            "foreground_ratio": self.foreground_ratio,
            "removed_components": self.removed_components,
        }


def _odd_window(size: int, minimum: int = 3) -> int:
    value = max(minimum, int(size))
    if value % 2 == 0:
        value += 1
    return value


def _local_statistics(
    gray: np.ndarray, window_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute local mean, standard deviation, and mean of squares."""
    source = gray.astype(np.float32)
    mean = cv2.boxFilter(
        source,
        cv2.CV_32F,
        (window_size, window_size),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )
    mean_sq = cv2.boxFilter(
        source * source,
        cv2.CV_32F,
        (window_size, window_size),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )
    variance = np.maximum(mean_sq - mean * mean, 0.0)
    std = np.sqrt(variance)
    return mean, std, mean_sq


def sauvola_threshold(
    gray: np.ndarray,
    window_size: int = 41,
    k: float = 0.22,
    r: float = 128.0,
) -> np.ndarray:
    """Compute the Sauvola adaptive threshold map.

    ``T(x,y) = m(x,y) * (1 + k * (s(x,y)/R - 1))``.

    Args:
        gray: Grayscale image.
        window_size: Local window (forced odd).
        k: Sauvola sensitivity parameter.
        r: Dynamic range of the standard deviation.

    Returns:
        Float32 threshold image.
    """
    gray_u8 = to_grayscale(gray)
    window = _odd_window(window_size)
    mean, std, _ = _local_statistics(gray_u8, window)
    return mean * (1.0 + float(k) * (std / max(1e-6, float(r)) - 1.0))


def niblack_threshold(
    gray: np.ndarray,
    window_size: int = 41,
    k: float = -0.15,
) -> np.ndarray:
    """Compute the Niblack threshold map ``m + k*s``."""
    gray_u8 = to_grayscale(gray)
    window = _odd_window(window_size)
    mean, std, _ = _local_statistics(gray_u8, window)
    return mean + float(k) * std


def wolf_threshold(
    gray: np.ndarray,
    window_size: int = 41,
    k: float = 0.30,
    r: float = 128.0,
) -> np.ndarray:
    """Compute the Wolf-Jolion adaptive threshold map.

    ``T = (1-k)m + k*M + k*(s/R)*(m-M)``, where ``M`` is the global minimum
    intensity and ``R`` is the configured dynamic range.

    Args:
        gray: Grayscale image.
        window_size: Local window (forced odd).
        k: Wolf sensitivity parameter.
        r: Standard-deviation dynamic range.

    Returns:
        Float32 threshold image.
    """
    gray_u8 = to_grayscale(gray)
    window = _odd_window(window_size)
    mean, std, _ = _local_statistics(gray_u8, window)
    minimum = float(gray_u8.min())
    ratio = np.clip(std / max(1e-6, float(r)), 0.0, 1.0)
    return (1.0 - float(k)) * mean + float(k) * minimum + float(k) * ratio * (
        mean - minimum
    )


def otsu_threshold(
    gray: np.ndarray,
    blur_size: int = 3,
) -> tuple[np.ndarray, float]:
    """Global Otsu thresholding (reference baseline)."""
    gray_u8 = to_grayscale(gray)
    if blur_size and blur_size > 1:
        kernel = _odd_window(blur_size, 1)
        source = cv2.GaussianBlur(gray_u8, (kernel, kernel), 0)
    else:
        source = gray_u8
    threshold, _ = cv2.threshold(source, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return np.full_like(gray_u8, threshold, dtype=np.float32), float(threshold)


def cleanup_binary(
    binary: np.ndarray,
    min_area: int = 5,
    max_aspect_ratio: float = 60.0,
    median_size: int = 0,
    preserve_small_marks: bool = True,
) -> tuple[np.ndarray, int]:
    """Remove speckle components while retaining compact diacritic marks.

    Args:
        binary: Foreground-white binary image.
        min_area: Absolute minimum component area.
        max_aspect_ratio: Reject extremely elongated artefacts.
        median_size: Optional median-filter kernel size.
        preserve_small_marks: Keep compact components just below ``min_area``.

    Returns:
        Cleaned binary image and number of removed components.
    """
    source = np.where(binary > 0, 255, 0).astype(np.uint8)
    if median_size and median_size > 1:
        source = cv2.medianBlur(source, _odd_window(median_size, 3))
        source = np.where(source > 127, 255, 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(source, connectivity=8)
    cleaned = np.zeros_like(source)
    removed = 0
    effective_min = max(1, int(min_area))
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if width <= 0 or height <= 0:
            continue
        aspect = max(width / max(1, height), height / max(1, width))
        compact = 0.45 <= width / max(1, height) <= 2.2
        keep = area >= effective_min and aspect <= max_aspect_ratio
        if preserve_small_marks and not keep and compact:
            # Preserve compact components near the area threshold: these are
            # commonly Anusvara/Visarga or tone marks, not salt-and-pepper noise.
            mark_floor = max(3, effective_min - 2)
            keep = (
                area >= mark_floor
                and 2 <= width <= 16
                and 2 <= height <= 16
                and aspect <= 3.0
            )
        if keep:
            cleaned[labels == label] = 255
        else:
            removed += 1
    return cleaned, removed


def binarize(
    gray: np.ndarray,
    config: Mapping[str, Any] | None = None,
) -> BinarizationResult:
    """Binarise a document with the configured adaptive method.

    Args:
        gray: Grayscale image.
        config: ``restoration.binarization`` mapping.

    Returns:
        Structured binarisation result.

    Raises:
        ValueError: If the configured method is unknown.
    """
    cfg = dict(config or {})
    method = str(cfg.get("method", "sauvola")).lower()
    gray_u8 = to_grayscale(gray)

    if method == "sauvola":
        params = dict(cfg.get("sauvola", {}))
        threshold = sauvola_threshold(
            gray_u8,
            window_size=int(params.get("window_size", 41)),
            k=float(params.get("k", 0.22)),
            r=float(params.get("r", 128.0)),
        )
    elif method == "niblack":
        params = dict(cfg.get("niblack", {}))
        threshold = niblack_threshold(
            gray_u8,
            window_size=int(params.get("window_size", 41)),
            k=float(params.get("k", -0.15)),
        )
    elif method == "wolf":
        params = dict(cfg.get("wolf", {}))
        threshold = wolf_threshold(
            gray_u8,
            window_size=int(params.get("window_size", 41)),
            k=float(params.get("k", 0.30)),
            r=float(params.get("r", 128.0)),
        )
    elif method == "otsu":
        params = dict(cfg.get("otsu", {}))
        threshold, _ = otsu_threshold(
            gray_u8, blur_size=int(params.get("blur_size", 3))
        )
    else:
        raise ValueError(f"Unknown binarisation method: {method}")

    binary = np.where(gray_u8.astype(np.float32) < threshold, 255, 0).astype(np.uint8)
    removed = 0
    cleanup_cfg = dict(cfg.get("cleanup", {}))
    if cleanup_cfg.get("enabled", True):
        binary, removed = cleanup_binary(
            binary,
            min_area=int(cleanup_cfg.get("min_area", 5)),
            max_aspect_ratio=float(cleanup_cfg.get("max_aspect_ratio", 60.0)),
            median_size=int(cleanup_cfg.get("median_size", 0)),
            preserve_small_marks=bool(
                cleanup_cfg.get("preserve_small_marks", True)
            ),
        )
    foreground_ratio = float(np.count_nonzero(binary)) / float(binary.size)
    logger.debug("Binarised with %s; foreground=%.4f", method, foreground_ratio)
    return BinarizationResult(
        binary=binary,
        threshold=threshold.astype(np.float32),
        method=method,
        foreground_ratio=foreground_ratio,
        removed_components=removed,
    )
