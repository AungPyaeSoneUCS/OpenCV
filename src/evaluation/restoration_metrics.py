"""Restoration and binarisation quality metrics.

All metrics operate on registered images of identical size. PSNR/SSIM compare
continuous-tone images; FM, pseudo-FM, and DRD compare a predicted binary ink
map with the clean ground-truth ink mask.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.metrics import structural_similarity

from src.restoration.preprocessing import to_grayscale


def _resize_to_match(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if image.shape[:2] == reference.shape[:2]:
        return image
    return cv2.resize(
        image, (reference.shape[1], reference.shape[0]), interpolation=cv2.INTER_AREA
    )


def _float_image(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = to_grayscale(image)
    return np.clip(image.astype(np.float32), 0, 255)


def _binary(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 3:
        array = to_grayscale(array)
    if array.dtype == bool:
        return array
    return array > 127


def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB (higher is better).

    Args:
        reference: Clean reference image.
        test: Restored image, resized if necessary.

    Returns:
        PSNR in dB; ``inf`` for identical images.
    """
    ref = _float_image(reference)
    candidate = _float_image(_resize_to_match(test, reference))
    mse = float(np.mean((ref - candidate) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return float(20.0 * math.log10(255.0 / math.sqrt(mse)))


def ssim(reference: np.ndarray, test: np.ndarray) -> float:
    """Structural similarity index in ``[-1, 1]`` (higher is better)."""
    ref = _float_image(reference)
    candidate = _float_image(_resize_to_match(test, reference))
    min_side = min(ref.shape[:2])
    win_size = 7 if min_side >= 7 else max(3, min_side if min_side % 2 == 1 else min_side - 1)
    value = structural_similarity(
        ref,
        candidate,
        data_range=255.0,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
        win_size=win_size,
    )
    return float(value)


def binarization_fmeasure(
    predicted: np.ndarray, reference: np.ndarray
) -> dict[str, float]:
    """Pixel-level precision, recall, and F-measure.

    Args:
        predicted: Predicted binary ink map.
        reference: Ground-truth binary ink map.

    Returns:
        Dictionary with ``precision``, ``recall``, and ``fmeasure``.
    """
    pred = _binary(predicted)
    ref = _binary(reference)
    pred = _resize_to_match(pred.astype(np.uint8), ref.astype(np.uint8)) > 0
    true_positive = float(np.count_nonzero(pred & ref))
    pred_positive = float(np.count_nonzero(pred))
    ref_positive = float(np.count_nonzero(ref))
    precision = true_positive / pred_positive if pred_positive > 0 else 0.0
    recall = true_positive / ref_positive if ref_positive > 0 else 0.0
    fmeasure = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "fmeasure": float(fmeasure),
    }


def pseudo_fmeasure(
    predicted: np.ndarray,
    reference: np.ndarray,
    tolerance: int = 2,
) -> float:
    """Tolerance-aware F-measure using Euclidean distance transforms.

    A predicted foreground pixel counts as correct if it lies within
    ``tolerance`` pixels of ground-truth ink, and vice versa. This is the
    standard pseudo-FM used for document binarisation because slight stroke
    shifts should not be penalised as severely as missed text.

    Args:
        predicted: Predicted binary ink map.
        reference: Ground-truth binary ink map.
        tolerance: Match distance in pixels.

    Returns:
        Pseudo-F-measure in ``[0, 1]``.
    """
    pred = _binary(predicted)
    ref = _binary(reference)
    if pred.shape != ref.shape:
        pred = cv2.resize(
            pred.astype(np.uint8),
            (ref.shape[1], ref.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
    if not pred.any() and not ref.any():
        return 1.0
    if not pred.any() or not ref.any():
        return 0.0
    radius = max(0.0, float(tolerance))
    distance_to_ref = distance_transform_edt(~ref)
    distance_to_pred = distance_transform_edt(~pred)
    precision = float(np.mean(distance_to_ref[pred] <= radius))
    recall = float(np.mean(distance_to_pred[ref] <= radius))
    if precision + recall <= 0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def drd(
    predicted: np.ndarray,
    reference: np.ndarray,
    window: int = 5,
) -> float:
    """Distance Reciprocal Distortion (lower is better).

    Distortion pixels are weighted by their reciprocal squared distance to the
    nearest ground-truth ink pixel, so errors far from any character contribute
    little. The weighted error is normalised by the number of reference ink
    pixels, yielding a stable value in approximately ``[0, 1]``.

    Args:
        predicted: Predicted binary ink map.
        reference: Ground-truth binary ink map.
        window: Maximum distance (pixels) that contributes to the distortion.

    Returns:
        Normalised DRD score.
    """
    pred = _binary(predicted)
    ref = _binary(reference)
    if pred.shape != ref.shape:
        pred = cv2.resize(
            pred.astype(np.uint8),
            (ref.shape[1], ref.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
    if not ref.any():
        return 0.0 if not pred.any() else 1.0
    errors = np.logical_xor(pred, ref)
    distance_to_text = distance_transform_edt(~ref)
    radius = max(1.0, float(window))
    weights = np.zeros_like(distance_to_text, dtype=np.float32)
    valid = distance_to_text <= radius
    weights[valid] = 1.0 / (1.0 + distance_to_text[valid] ** 2)
    weighted_errors = float(np.sum(errors.astype(np.float32) * weights))
    return float(weighted_errors / max(1.0, float(np.count_nonzero(ref))))


def evaluate_restoration(
    clean: np.ndarray,
    restored: np.ndarray,
    clean_ink: np.ndarray,
    restored_binary: np.ndarray,
    pseudo_tolerance: int = 2,
    drd_window: int = 5,
) -> dict[str, float]:
    """Compute the complete restoration metric suite for one sample.

    Args:
        clean: Clean grayscale/RGB reference image.
        restored: Restored continuous-tone image.
        clean_ink: Ground-truth binary ink mask.
        restored_binary: Predicted binary ink mask.
        pseudo_tolerance: Tolerance for pseudo-FM.
        drd_window: DRD distance window.

    Returns:
        Mapping of metric names to values.
    """
    fm = binarization_fmeasure(restored_binary, clean_ink)
    return {
        "psnr": psnr(clean, restored),
        "ssim": ssim(clean, restored),
        "fm": fm["fmeasure"],
        "precision": fm["precision"],
        "recall": fm["recall"],
        "pseudo_fm": pseudo_fmeasure(restored_binary, clean_ink, pseudo_tolerance),
        "drd": drd(restored_binary, clean_ink, drd_window),
    }


def aggregate_metrics(rows: list[Mapping[str, Any]]) -> dict[str, float]:
    """Average numeric metric keys across rows, ignoring ``inf`` PSNR safely."""
    if not rows:
        return {}
    numeric_keys = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if isinstance(value, (int, float, np.integer, np.floating))
        }
    )
    result: dict[str, float] = {}
    for key in numeric_keys:
        values = []
        for row in rows:
            value = row.get(key)
            if isinstance(value, (int, float, np.integer, np.floating)):
                numeric = float(value)
                if math.isfinite(numeric):
                    values.append(numeric)
        if values:
            result[key] = float(np.mean(values))
    return result
