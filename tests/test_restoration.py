"""Tests for illumination correction, damage inpainting, deskewing, and binarisation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.evaluation.restoration_metrics import (
    aggregate_metrics,
    binarization_fmeasure,
    drd,
    evaluate_restoration,
    pseudo_fmeasure,
    psnr,
    ssim,
)
from src.restoration.binarization import binarize, sauvola_threshold
from src.restoration.deskew import estimate_skew, rotate_image
from src.restoration.inpainting import detect_damage_mask, inpaint_regions
from src.restoration.pipeline import RestorationPipeline
from src.restoration.preprocessing import normalize_illumination, to_grayscale
from src.utils.io_utils import deep_merge


def test_restoration_shapes_and_dtypes(restored: Any) -> None:
    """Every intermediate image keeps the page geometry and valid dtypes."""
    result = restored
    expected = result.original.shape[:2]
    assert expected == (800, 1200)
    for name in (
        "original",
        "grayscale",
        "illuminated",
        "inpainted",
        "deskewed",
        "binary",
    ):
        image = getattr(result, name)
        assert image.shape[:2] == expected, name
        assert image.dtype == np.uint8, name
    assert result.restored_gray.shape == expected
    assert set(np.unique(result.binary)).issubset({0, 255})
    assert set(result.stages) >= {
        "original",
        "grayscale",
        "illuminated",
        "inpainted",
        "deskewed",
        "binary",
        "damage_mask",
        "threshold",
    }
    assert result.timings["total"] >= result.timings["deskew"] >= 0.0


def test_restoration_recovers_skew(restored: Any) -> None:
    """The synthetic page is rotated by +3 degrees and must be undone."""
    assert abs(restored.deskew_angle + 3.0) < 0.75
    assert restored.skew is not None
    assert restored.skew.method in {"hybrid", "projection", "projection_fallback"}
    assert restored.skew.hough_lines > 0
    assert 0.0 <= restored.skew.confidence <= 1.0


def test_direct_skew_estimation(project_config: dict[str, Any], synthetic_sample: Any) -> None:
    """The deskew estimator alone also recovers the known degradation angle."""
    config = project_config["restoration"]["deskew"]
    estimate = estimate_skew(synthetic_sample.clean_skewed, config)
    assert abs(estimate.angle + 3.0) < 0.8
    rotated = rotate_image(synthetic_sample.clean, estimate.angle)
    assert rotated.shape == synthetic_sample.clean.shape
    unchanged = rotate_image(synthetic_sample.clean, 0.0)
    assert np.array_equal(unchanged, synthetic_sample.clean)


def test_restoration_improves_continuous_tone_quality(
    synthetic_sample: Any, restored: Any
) -> None:
    """Restored grayscale must beat the degraded page against the clean page."""
    clean = synthetic_sample.clean
    degraded_psnr = psnr(clean, synthetic_sample.degraded)
    degraded_ssim = ssim(clean, synthetic_sample.degraded)
    restored_psnr = psnr(clean, restored.restored_gray)
    restored_ssim = ssim(clean, restored.restored_gray)
    assert restored_psnr > degraded_psnr + 3.0
    assert restored_ssim > degraded_ssim + 0.02


def test_restoration_binary_quality_bounds(synthetic_sample: Any, restored: Any) -> None:
    """Binary ink maps should be accurate and inside the documented range."""
    metrics = evaluate_restoration(
        synthetic_sample.clean,
        restored.restored_gray,
        synthetic_sample.clean_ink,
        restored.binary,
    )
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["fm"] <= 1.0
    assert 0.0 <= metrics["pseudo_fm"] <= 1.0
    assert metrics["drd"] >= 0.0
    assert metrics["fm"] > 0.80
    assert metrics["pseudo_fm"] > 0.90
    assert metrics["drd"] < 0.35
    assert 0.0 < restored.binarization.foreground_ratio < 0.30


def test_damage_detection_reports_physical_damage(restored: Any) -> None:
    """Insect holes/tears are detected while stains are reported separately."""
    damage = restored.damage
    assert damage is not None
    assert damage.mask.shape == restored.grayscale.shape
    assert damage.component_count > 0
    assert np.count_nonzero(damage.mask) > 0
    assert 0.0 < damage.coverage < 1.0
    assert 0.0 <= damage.stain_coverage < 1.0
    assert set(np.unique(damage.mask)).issubset({0, 255})
    payload = damage.to_dict()
    assert payload["mask_pixels"] > 0
    assert set(payload) >= {"component_count", "coverage", "stain_coverage"}


def test_stage_switches_disable_processing(
    project_config: dict[str, Any], synthetic_sample: Any
) -> None:
    """Each restoration stage is independently switchable for ablations."""
    base = project_config

    illumination_off = deep_merge(
        base, {"restoration": {"illumination": {"enabled": False}}}
    )
    result = RestorationPipeline(illumination_off).run(synthetic_sample.degraded)
    assert np.array_equal(result.illuminated, result.grayscale)
    assert result.timings["illumination"] == 0.0

    inpainting_off = deep_merge(
        base, {"restoration": {"inpainting": {"enabled": False}}}
    )
    result = RestorationPipeline(inpainting_off).run(synthetic_sample.degraded)
    assert result.damage is None
    assert np.array_equal(result.inpainted, result.illuminated)
    assert result.timings["inpainting"] == 0.0

    deskew_off = deep_merge(base, {"restoration": {"deskew": {"enabled": False}}})
    result = RestorationPipeline(deskew_off).run(synthetic_sample.degraded)
    assert result.skew is None
    assert result.deskew_angle == 0.0
    assert np.array_equal(result.deskewed, result.inpainted)
    assert np.array_equal(result.restored_gray, result.inpainted)
    assert result.timings["deskew"] == 0.0

    binarization_off = deep_merge(
        base, {"restoration": {"binarization": {"enabled": False}}}
    )
    result = RestorationPipeline(binarization_off).run(synthetic_sample.degraded)
    assert result.binarization is None
    assert set(np.unique(result.binary)).issubset({0, 255})


@pytest.mark.parametrize("method", ["sauvola", "niblack", "wolf", "otsu"])
def test_binarization_methods(restored: Any, method: str) -> None:
    """All documented binarisation methods produce a valid ink map."""
    result = binarize(restored.deskewed, {"method": method})
    assert result.method == method
    assert result.binary.shape == restored.deskewed.shape
    assert result.binary.dtype == np.uint8
    assert set(np.unique(result.binary)).issubset({0, 255})
    assert 0.0 < result.foreground_ratio < 0.50
    assert result.threshold.shape == restored.deskewed.shape
    assert result.threshold.dtype == np.float32
    assert result.removed_components >= 0


def test_sauvola_threshold_is_local(restored: Any) -> None:
    """The Sauvola threshold map varies with local noise, unlike global Otsu."""
    threshold = sauvola_threshold(restored.deskewed, window_size=41, k=0.22)
    assert threshold.shape == restored.deskewed.shape
    assert float(threshold.std()) > 0.0


def test_binarization_rejects_unknown_method(restored: Any) -> None:
    with pytest.raises(ValueError):
        binarize(restored.deskewed, {"method": "definitely-not-a-method"})


def test_inpainting_helpers(restored: Any) -> None:
    """Inpainting leaves empty masks untouched and validates method names."""
    image = restored.illuminated
    untouched = inpaint_regions(image, np.zeros_like(image), method="telea")
    assert np.array_equal(untouched, image)
    with pytest.raises(ValueError):
        inpaint_regions(image, np.full_like(image, 255), method="unknown")

    detection = detect_damage_mask(image)
    assert detection.mask.shape == image.shape
    restored_image = inpaint_regions(image, detection.mask, method="ns", radius=3)
    assert restored_image.shape == image.shape
    assert restored_image.dtype == np.uint8


def test_illumination_normalisation_reduces_gradient() -> None:
    """Background division should flatten a strong synthetic left-right shadow."""
    height, width = 160, 240
    gradient = np.linspace(90, 210, width, dtype=np.float32)[None, :]
    image = np.repeat(gradient, height, axis=0).astype(np.uint8)
    image[70:90, 30:200] = 25

    normalized = normalize_illumination(
        image,
        method="gaussian",
        gaussian_sigma=45.0,
        background_target=235.0,
    )
    assert normalized.dtype == np.uint8
    background = normalized.copy()
    background[65:95, :] = 0
    left = float(background[:, :40].mean())
    right = float(background[:, -40:].mean())
    assert abs(right - left) < 35.0


def test_grayscale_conversion() -> None:
    color = np.zeros((5, 6, 3), dtype=np.uint8)
    color[..., 1] = 255
    gray = to_grayscale(color)
    assert gray.shape == (5, 6)
    assert gray.dtype == np.uint8
    assert int(gray[0, 0]) > 140
    with pytest.raises(ValueError):
        to_grayscale(np.zeros((0, 0), dtype=np.uint8))


def test_metric_identities_and_bounds() -> None:
    reference = np.zeros((32, 32), dtype=np.uint8)
    reference[8:24, 10:20] = 255
    predicted = reference.copy()

    assert psnr(reference, predicted) == float("inf")
    assert abs(ssim(reference, predicted) - 1.0) < 1e-6
    perfect = binarization_fmeasure(predicted, reference)
    assert perfect == {"precision": 1.0, "recall": 1.0, "fmeasure": 1.0}
    assert pseudo_fmeasure(predicted, reference) == 1.0
    assert drd(predicted, reference) == 0.0
    inverted = 255 - predicted
    assert binarization_fmeasure(inverted, reference)["fmeasure"] == 0.0

    disjoint = np.zeros_like(reference)
    disjoint[:4, :4] = 255
    assert pseudo_fmeasure(disjoint, reference, tolerance=2) == 0.0

    shifted = np.zeros_like(reference)
    shifted[8:24, 14:24] = 255
    shifted_metrics = binarization_fmeasure(shifted, reference)
    assert 0.0 < shifted_metrics["fmeasure"] < 1.0
    assert 0.0 < pseudo_fmeasure(shifted, reference, tolerance=2) < 1.0
    assert drd(shifted, reference) > 0.0


def test_metric_bounds_on_constant_images() -> None:
    white = np.full((20, 20), 255, dtype=np.uint8)
    black = np.zeros((20, 20), dtype=np.uint8)
    # The worst possible MSE gives 20*log10(255/255) = 0 dB.
    assert psnr(white, black) == pytest.approx(0.0)
    assert -1.0 <= ssim(white, black) <= 1.0
    empty_scores = binarization_fmeasure(black, white)
    assert empty_scores == {"precision": 0.0, "recall": 0.0, "fmeasure": 0.0}


def test_aggregate_metrics_skips_infinite_psnr() -> None:
    rows = [
        {"psnr": float("inf"), "ssim": 0.8, "f1": 0.5},
        {"psnr": 20.0, "ssim": 0.6, "f1": 0.7},
    ]
    summary = aggregate_metrics(rows)
    assert summary["psnr"] == pytest.approx(20.0)
    assert summary["ssim"] == pytest.approx(0.7)
    assert summary["f1"] == pytest.approx(0.6)
    assert aggregate_metrics([]) == {}
