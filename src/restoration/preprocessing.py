"""Illumination normalisation and contrast enhancement.

The default method estimates the paper background with a large morphological
closing and divides it out. This flattens shadows, mould, and uneven aging while
retaining faint ink strokes better than global contrast stretching.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Return a contiguous 8-bit grayscale image."""
    if image is None or image.size == 0:
        raise ValueError("Empty image supplied")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(gray)


def estimate_background(
    gray: np.ndarray,
    method: str = "morphological",
    kernel_size: int = 61,
    gaussian_sigma: float = 38.0,
) -> np.ndarray:
    """Estimate the low-frequency paper background.

    Args:
        gray: 8-bit grayscale image.
        method: ``morphological``, ``gaussian``, or ``retinex``.
        kernel_size: Elliptical closing kernel (forced odd).
        gaussian_sigma: Smoothing scale for the Gaussian method.

    Returns:
        Float32 background image clipped to at least ``1``.

    Raises:
        ValueError: For an unknown method.
    """
    gray = to_grayscale(gray)
    method = method.lower()
    if method in {"morphological", "morphology", "closing"}:
        size = max(3, int(kernel_size))
        if size % 2 == 0:
            size += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        background = cv2.GaussianBlur(background, (0, 0), max(1.0, size / 6.0))
    elif method in {"gaussian", "blur"}:
        background = cv2.GaussianBlur(
            gray, (0, 0), sigmaX=max(1.0, float(gaussian_sigma))
        )
    elif method == "retinex":
        background = cv2.GaussianBlur(
            gray, (0, 0), sigmaX=max(1.0, float(gaussian_sigma))
        )
    else:
        raise ValueError(f"Unknown illumination method: {method}")
    return np.clip(background.astype(np.float32), 1.0, 255.0)


def normalize_illumination(
    gray: np.ndarray,
    method: str = "morphological",
    kernel_size: int = 61,
    gaussian_sigma: float = 38.0,
    retinex_sigma: float = 38.0,
    preserve_mean: bool = False,
    background_target: float | None = 235.0,
) -> np.ndarray:
    """Flatten uneven illumination using background division or Retinex.

    Background division maps the estimated paper level to ``1.0``. Multiplying
    by ``background_target`` then renders the paper a uniform light tone, which
    is the standard "background whitening" used before binarisation. This both
    removes shadows/stains and lifts the page towards the clean reference.

    Args:
        gray: Input grayscale image.
        method: ``morphological``, ``gaussian``, or ``retinex``.
        kernel_size: Morphological closing kernel size.
        gaussian_sigma: Background smoothing scale.
        retinex_sigma: Single-scale Retinex smoothing scale.
        preserve_mean: Rescale the result to the original mean brightness. When
            true this overrides ``background_target``.
        background_target: Target paper intensity for background division. If
            ``None``, the original mean is used (no whitening).

    Returns:
        8-bit illumination-normalised grayscale image.
    """
    gray_u8 = to_grayscale(gray)
    method = method.lower()
    source = gray_u8.astype(np.float32)
    if method == "retinex":
        log_source = np.log1p(source)
        blur = cv2.GaussianBlur(
            source, (0, 0), sigmaX=max(1.0, float(retinex_sigma))
        )
        log_blur = np.log1p(blur)
        retinex = log_source - log_blur
        retinex -= float(retinex.min())
        peak = float(retinex.max())
        if peak > 1e-6:
            retinex = retinex * (255.0 / peak)
        result = retinex.astype(np.float32)
    else:
        background = estimate_background(
            gray_u8,
            method=method,
            kernel_size=kernel_size,
            gaussian_sigma=gaussian_sigma,
        )
        if background_target is not None:
            scale = float(background_target)
        else:
            scale = float(source.mean())
        result = source / background * scale
    if preserve_mean:
        current = float(result.mean())
        if current > 1e-6:
            result *= float(source.mean()) / current
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] | list[int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalisation."""
    gray_u8 = to_grayscale(gray)
    tiles = (max(1, int(tile_grid_size[0])), max(1, int(tile_grid_size[1])))
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tiles)
    return clahe.apply(gray_u8)


def enhance_contrast(
    gray: np.ndarray,
    clahe_config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Optionally apply CLAHE according to a configuration mapping."""
    config = dict(clahe_config or {})
    if not config.get("enabled", False):
        return to_grayscale(gray)
    return apply_clahe(
        gray,
        clip_limit=float(config.get("clip_limit", 2.0)),
        tile_grid_size=config.get("tile_grid_size", (8, 8)),
    )


def normalize_document(
    gray: np.ndarray,
    config: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run illumination normalisation plus optional CLAHE.

    Args:
        gray: Input grayscale image.
        config: ``restoration.illumination`` mapping.

    Returns:
        Tuple of enhanced grayscale image and stage metadata.
    """
    cfg = dict(config or {})
    method = str(cfg.get("method", "morphological"))
    target = cfg.get("background_target", 235.0)
    normalized = normalize_illumination(
        gray,
        method=method,
        kernel_size=int(cfg.get("kernel_size", 61)),
        gaussian_sigma=float(cfg.get("gaussian_sigma", 38.0)),
        retinex_sigma=float(cfg.get("retinex_sigma", 38.0)),
        preserve_mean=bool(cfg.get("preserve_mean", False)),
        background_target=None if target is None else float(target),
    )
    enhanced = enhance_contrast(normalized, cfg.get("clahe", {}))
    return enhanced, {
        "method": method,
        "kernel_size": int(cfg.get("kernel_size", 61)),
        "background_target": None if target is None else float(target),
        "clahe": bool(cfg.get("clahe", {}).get("enabled", False)),
        "mean": float(enhanced.mean()),
    }
