"""Hybrid Hough-transform and projection-profile deskewing."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Mapping

import cv2
import numpy as np

from src.restoration.preprocessing import to_grayscale

logger = logging.getLogger(__name__)


@dataclass
class SkewEstimate:
    """Estimated deskew correction angle and diagnostics."""

    angle: float
    method: str
    confidence: float
    hough_angle: float
    projection_angle: float
    hough_lines: int
    projection_score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialisable diagnostics."""
        return {
            "angle": self.angle,
            "method": self.method,
            "confidence": self.confidence,
            "hough_angle": self.hough_angle,
            "projection_angle": self.projection_angle,
            "hough_lines": self.hough_lines,
            "projection_score": self.projection_score,
        }


@dataclass
class DeskewResult:
    """Deskewed image plus the estimate that produced it."""

    image: np.ndarray
    estimate: SkewEstimate

    @property
    def angle(self) -> float:
        """Applied correction angle in degrees."""
        return self.estimate.angle


def ensure_binary(gray: np.ndarray) -> np.ndarray:
    """Return a foreground-white binary image from grayscale or binary input."""
    image = np.asarray(gray)
    if image.ndim == 3:
        image = to_grayscale(image)
    if image.dtype == bool:
        return (image.astype(np.uint8) * 255)
    unique = np.unique(image[:: max(1, image.shape[0] // 32), :: max(1, image.shape[1] // 32)])
    if len(unique) <= 3 and float(unique.max()) <= 255:
        # Already a hard binary mask. Normalise polarity by checking the border.
        binary = np.where(image > 127, 255, 0).astype(np.uint8)
        border = np.concatenate(
            [binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]]
        )
        if float(np.mean(border > 0)) > 0.5:
            binary = 255 - binary
        return binary
    blur = cv2.GaussianBlur(image, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    if cumulative[-1] <= 0:
        return float(np.median(values))
    cutoff = cumulative[-1] * 0.5
    index = int(np.searchsorted(cumulative, cutoff, side="left"))
    return float(sorted_values[min(index, len(sorted_values) - 1)])


def estimate_skew_hough(
    binary: np.ndarray,
    config: Mapping[str, Any] | None = None,
) -> tuple[float, float, int]:
    """Estimate the deskew correction angle from near-horizontal Hough lines.

    Args:
        binary: Foreground-white binary image.
        config: ``restoration.deskew.hough`` mapping.

    Returns:
        ``(correction_angle, confidence, line_count)``.
    """
    cfg = dict(config or {})
    binary = ensure_binary(binary)
    max_angle = float(cfg.get("max_angle", 8.0))
    height, width = binary.shape[:2]
    edges = cv2.Canny(
        binary,
        int(cfg.get("canny_low", 50)),
        int(cfg.get("canny_high", 150)),
        apertureSize=3,
    )
    min_length = max(
        15,
        int(float(cfg.get("min_line_length_ratio", 0.22)) * width),
    )
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=int(cfg.get("threshold", 70)),
        minLineLength=min_length,
        maxLineGap=int(cfg.get("max_line_gap", 18)),
    )
    if lines is None:
        return 0.0, 0.0, 0
    line_array = np.asarray(lines)
    if line_array.ndim == 3:
        line_array = line_array[:, 0, :]
    angles: list[float] = []
    weights: list[float] = []
    for raw in line_array:
        x1, y1, x2, y2 = (int(value) for value in raw)
        dx, dy = x2 - x1, y2 - y1
        length = float(math.hypot(dx, dy))
        if length < min_length or abs(dx) < 2:
            continue
        angle = math.degrees(math.atan2(dy, dx))
        if abs(angle) <= max_angle:
            angles.append(angle)
            weights.append(length)
    if not angles:
        return 0.0, 0.0, 0
    angle_array = np.asarray(angles, dtype=np.float32)
    weight_array = np.asarray(weights, dtype=np.float32)
    correction = _weighted_median(angle_array, weight_array)
    median_absolute_deviation = float(
        np.median(np.abs(angle_array - np.median(angle_array)))
    )
    count = len(angles)
    minimum_lines = int(cfg.get("min_lines", 4))
    consistency = max(0.0, 1.0 - median_absolute_deviation / max(0.5, max_angle))
    confidence = float(
        np.clip(min(1.0, count / max(1, minimum_lines * 2)) * consistency, 0.0, 1.0)
    )
    return float(correction), confidence, count


def _projection_score(binary: np.ndarray, angle: float) -> float:
    height, width = binary.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        binary,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    profile = np.count_nonzero(rotated, axis=1).astype(np.float32)
    if not np.any(profile):
        return 0.0
    # Correcting the skew concentrates ink into narrow line bands, maximising
    # the variance of the horizontal projection profile.
    return float(np.var(profile))


def estimate_skew_projection(
    binary: np.ndarray,
    config: Mapping[str, Any] | None = None,
) -> tuple[float, float]:
    """Estimate deskew angle by maximising horizontal projection variance.

    Args:
        binary: Foreground-white binary image.
        config: ``restoration.deskew.projection`` mapping.

    Returns:
        ``(correction_angle, best_score)``.
    """
    cfg = dict(config or {})
    binary = ensure_binary(binary)
    max_angle = float(cfg.get("max_angle", 8.0))
    coarse_step = float(cfg.get("coarse_step", 0.5))
    fine_step = float(cfg.get("fine_step", 0.1))
    min_step = 0.05
    coarse_step = max(min_step, coarse_step)
    fine_step = max(min_step, min(fine_step, coarse_step))

    height, width = binary.shape[:2]
    max_width = int(cfg.get("downsample_max_width", 1200))
    scale = min(1.0, max_width / float(max(1, width)))
    if scale < 1.0:
        working = cv2.resize(
            binary,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        working = binary
    foreground_ratio = float(np.count_nonzero(working)) / float(working.size)
    if foreground_ratio < 0.0005:
        return 0.0, 0.0

    coarse_angles = np.arange(-max_angle, max_angle + coarse_step * 0.5, coarse_step)
    coarse_scores = [_projection_score(working, float(angle)) for angle in coarse_angles]
    if not coarse_scores:
        return 0.0, 0.0
    best_index = int(np.argmax(coarse_scores))
    best_angle = float(coarse_angles[best_index])
    fine_angles = np.arange(
        best_angle - coarse_step, best_angle + coarse_step + fine_step * 0.5, fine_step
    )
    fine_angles = fine_angles[np.abs(fine_angles) <= max_angle + 1e-6]
    fine_scores = [_projection_score(working, float(angle)) for angle in fine_angles]
    if fine_scores:
        fine_index = int(np.argmax(fine_scores))
        best_angle = float(fine_angles[fine_index])
        best_score = float(fine_scores[fine_index])
    else:
        best_score = float(coarse_scores[best_index])
    return best_angle, best_score


def estimate_skew(
    image: np.ndarray,
    config: Mapping[str, Any] | None = None,
    method: str = "hybrid",
) -> SkewEstimate:
    """Estimate the rotation needed to straighten text lines.

    Args:
        image: Grayscale or binary image.
        config: ``restoration.deskew`` mapping.
        method: ``hybrid``, ``hough``, or ``projection``.

    Returns:
        Structured skew estimate. The ``angle`` is a correction to apply with
        :func:`rotate_image`.
    """
    cfg = dict(config or {})
    binary = ensure_binary(image)
    hough_cfg = dict(cfg.get("hough", {}))
    hough_cfg["max_angle"] = float(cfg.get("max_angle", 8.0))
    projection_cfg = dict(cfg.get("projection", {}))
    projection_cfg["max_angle"] = float(cfg.get("max_angle", 8.0))

    hough_angle, hough_confidence, hough_lines = estimate_skew_hough(binary, hough_cfg)
    projection_angle, projection_score = estimate_skew_projection(binary, projection_cfg)
    method = method.lower()

    if method == "hough":
        angle = hough_angle
        selected = "hough"
        confidence = hough_confidence if hough_lines else 0.0
    elif method == "projection":
        angle = projection_angle
        selected = "projection"
        confidence = float(np.clip(projection_score / 1e6, 0.0, 1.0))
    elif method == "hybrid":
        min_lines = int(hough_cfg.get("min_lines", 4))
        if hough_lines >= min_lines and hough_confidence >= 0.15:
            if abs(hough_angle - projection_angle) <= 2.0:
                # Two independent estimators agree: use the projection optimum
                # (sub-degree accurate) and let Hough corroborate it. This avoids
                # biasing the correction towards Hough's coarser line quantisation.
                angle = projection_angle
                selected = "hybrid"
                confidence = float(
                    np.clip(
                        0.5 * hough_confidence
                        + 0.5 * min(1.0, hough_lines / (2 * min_lines)),
                        0.0,
                        1.0,
                    )
                )
            else:
                angle = projection_angle
                selected = "projection_fallback"
                confidence = 0.45
        else:
            angle = projection_angle
            selected = "projection"
            confidence = 0.35 if hough_lines else 0.5
    else:
        raise ValueError(f"Unknown deskew method: {method}")

    if abs(angle) < 0.05:
        angle = 0.0
    return SkewEstimate(
        angle=float(angle),
        method=selected,
        confidence=float(np.clip(confidence, 0.0, 1.0)),
        hough_angle=float(hough_angle),
        projection_angle=float(projection_angle),
        hough_lines=int(hough_lines),
        projection_score=float(projection_score),
    )


def rotate_image(
    image: np.ndarray,
    angle: float,
    border_mode: str = "replicate",
    border_value: int | tuple[int, int, int] = 245,
    interpolation: int | None = None,
) -> np.ndarray:
    """Rotate an image around its centre without changing canvas dimensions.

    Args:
        image: Input image.
        angle: OpenCV rotation angle in degrees (positive counter-clockwise).
        border_mode: ``replicate`` or ``constant``.
        border_value: Fill value for constant mode.
        interpolation: Optional OpenCV interpolation flag. Binary masks should
            use ``cv2.INTER_NEAREST``.

    Returns:
        Rotated image with the same shape.
    """
    if abs(float(angle)) < 1e-9:
        return image.copy()
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), float(angle), 1.0)
    mode = cv2.BORDER_REPLICATE if border_mode == "replicate" else cv2.BORDER_CONSTANT
    flag = cv2.INTER_LINEAR if interpolation is None else interpolation
    if interpolation is None and image.ndim == 2 and image.dtype == np.uint8:
        values = np.unique(image[::4, ::4])
        if len(values) <= 2 and set(int(value) for value in values).issubset({0, 255}):
            flag = cv2.INTER_NEAREST
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=flag,
        borderMode=mode,
        borderValue=border_value,
    )


def deskew_image(
    image: np.ndarray,
    config: Mapping[str, Any] | None = None,
    angle: float | None = None,
    method: str = "hybrid",
) -> DeskewResult:
    """Estimate and apply deskewing in one call.

    Args:
        image: Grayscale image (or binary mask).
        config: ``restoration.deskew`` mapping.
        angle: Optional known correction angle. If omitted, it is estimated.
        method: Estimation method.

    Returns:
        Deskewed image and estimate.
    """
    cfg = dict(config or {})
    estimate = estimate_skew(image, cfg, method=method)
    applied = float(estimate.angle if angle is None else angle)
    border_mode = str(cfg.get("border_mode", "replicate"))
    border_value = cfg.get("border_value", 245)
    if image.ndim == 2 and image.dtype == np.uint8 and set(np.unique(image)).issubset({0, 255}):
        border_value = 0
        rotated = rotate_image(
            image,
            applied,
            border_mode="constant",
            border_value=0,
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        rotated = rotate_image(
            image,
            applied,
            border_mode=border_mode,
            border_value=border_value,
        )
    estimate.angle = applied
    return DeskewResult(image=rotated, estimate=estimate)
