"""Detection of insect holes, tears, and stains plus OpenCV inpainting.

The detector exploits two complementary properties of manuscript damage:

* **Physical damage** (insect holes, tears) is either a thick, high-contrast
  dark blob or a bright streak. Text strokes are high-contrast too, but thin,
  so a distance-transform *thickness* gate separates them cleanly.
* **Stains** are broad but low-contrast. They are reported for diagnostics but
  are deliberately *not* inpainted by default, because inpainting a large stain
  would erase any ink that lies on top of it. Illumination normalisation is the
  correct stage for suppressing stains.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping

import cv2
import numpy as np

from src.restoration.preprocessing import estimate_background, to_grayscale

logger = logging.getLogger(__name__)


@dataclass
class DamageMaskResult:
    """Combined damage mask and its component masks."""

    mask: np.ndarray
    dark_mask: np.ndarray
    bright_mask: np.ndarray
    stain_mask: np.ndarray
    component_count: int = 0
    coverage: float = 0.0
    stain_coverage: float = 0.0
    components: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialisable diagnostics."""
        return {
            "component_count": self.component_count,
            "coverage": self.coverage,
            "stain_coverage": self.stain_coverage,
            "mask_pixels": int(np.count_nonzero(self.mask)),
            "stain_pixels": int(np.count_nonzero(self.stain_mask)),
        }


def _filter_components(
    mask: np.ndarray,
    residual: np.ndarray,
    min_area: int,
    max_area: int,
    min_solidity: float,
    max_aspect_ratio: float,
    min_fill_ratio: float,
    min_thickness: float = 0.0,
    min_mean_residual: float = 0.0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Filter a residual mask by shape, contrast, and stroke thickness.

    Args:
        mask: Binary candidate mask (255 = candidate).
        residual: Signed residual magnitude used for contrast gating.
        min_area: Minimum component area in pixels.
        max_area: Maximum component area in pixels.
        min_solidity: Minimum contour-area / convex-hull-area.
        max_aspect_ratio: Maximum major/minor bounding-box ratio.
        min_fill_ratio: Minimum component area / bounding-box area.
        min_thickness: Minimum maximum inscribed radius in pixels. This is the
            key text/damage discriminator: text strokes are thin.
        min_mean_residual: Minimum mean residual inside the component.

    Returns:
        Filtered mask and per-component diagnostic records.
    """
    source = np.where(mask > 0, 255, 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(source, connectivity=8)
    output = np.zeros_like(source)
    records: list[dict[str, Any]] = []
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        if area < min_area or area > max_area or width <= 1 or height <= 1:
            continue
        aspect = max(width / max(1, height), height / max(1, width))
        if aspect > max_aspect_ratio:
            continue
        component_mask = labels[y : y + height, x : x + width] == label
        component = component_mask.astype(np.uint8)
        moments = cv2.moments(component, binaryImage=True)
        if moments["m00"] <= 0:
            continue
        fill_ratio = area / float(max(1, width * height))
        if fill_ratio < min_fill_ratio:
            continue
        contours, _ = cv2.findContours(
            component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        contour_area = float(cv2.contourArea(contour))
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        solidity = contour_area / max(1.0, hull_area)
        if solidity < min_solidity:
            continue
        thickness = float(cv2.distanceTransform(component, cv2.DIST_L2, 5).max())
        if thickness < min_thickness:
            continue
        mean_residual = float(residual[labels == label].mean()) if residual is not None else 0.0
        if mean_residual < min_mean_residual:
            continue
        output[labels == label] = 255
        records.append(
            {
                "bbox": [x, y, width, height],
                "area": area,
                "solidity": float(solidity),
                "fill_ratio": float(fill_ratio),
                "aspect_ratio": float(aspect),
                "thickness": float(thickness),
                "mean_residual": float(mean_residual),
            }
        )
    return output, records


def detect_damage_mask(
    image: np.ndarray,
    config: Mapping[str, Any] | None = None,
    extra_mask: np.ndarray | None = None,
) -> DamageMaskResult:
    """Detect physical damage and broad stains in a document image.

    Dark insect holes are found as *thick*, high-contrast components; bright
    tears as high-contrast bright streaks. Thin text strokes are rejected by the
    thickness gate. Broad low-contrast discolouration is returned separately as
    a stain mask and is only merged into the inpainting mask when
    ``include_stains`` is explicitly enabled.

    Args:
        image: BGR or grayscale document image.
        config: ``restoration.inpainting.detection`` mapping.
        extra_mask: Optional externally supplied mask to merge.

    Returns:
        Structured mask result.
    """
    cfg = dict(config or {})
    gray = to_grayscale(image)
    height, width = gray.shape[:2]
    total = float(height * width)

    background = estimate_background(
        gray,
        method="morphological",
        kernel_size=int(cfg.get("background_kernel", 31)),
        gaussian_sigma=float(cfg.get("background_sigma", 25.0)),
    )
    dark_residual = np.clip(background - gray.astype(np.float32), 0.0, 255.0)
    bright_residual = np.clip(gray.astype(np.float32) - background, 0.0, 255.0)

    dark_raw = np.where(
        dark_residual > float(cfg.get("dark_delta", 90)), 255, 0
    ).astype(np.uint8)
    bright_raw = np.where(
        bright_residual > float(cfg.get("bright_delta", 30)), 255, 0
    ).astype(np.uint8)

    opening_size = max(1, int(cfg.get("opening_kernel", 3)))
    if opening_size > 1:
        opening = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (opening_size, opening_size)
        )
        dark_raw = cv2.morphologyEx(dark_raw, cv2.MORPH_OPEN, opening)
        bright_raw = cv2.morphologyEx(bright_raw, cv2.MORPH_OPEN, opening)

    max_area = int(float(cfg.get("max_area_ratio", 0.05)) * total)
    min_area = max(4, int(cfg.get("min_area", 60)))
    min_solidity = float(cfg.get("min_solidity", 0.40))
    max_aspect = float(cfg.get("max_aspect_ratio", 6.0))

    dark_mask, dark_records = _filter_components(
        dark_raw,
        dark_residual,
        min_area=min_area,
        max_area=max_area,
        min_solidity=min_solidity,
        max_aspect_ratio=max_aspect,
        min_fill_ratio=float(cfg.get("min_fill_ratio", 0.30)),
        min_thickness=float(cfg.get("dark_min_thickness", 6.5)),
        min_mean_residual=float(cfg.get("dark_min_contrast", 145.0)),
    )
    bright_mask, bright_records = _filter_components(
        bright_raw,
        bright_residual,
        min_area=max(8, int(cfg.get("bright_min_area", 18))),
        max_area=max_area,
        min_solidity=float(cfg.get("bright_min_solidity", 0.20)),
        max_aspect_ratio=float(cfg.get("bright_max_aspect_ratio", 20.0)),
        min_fill_ratio=float(cfg.get("bright_min_fill_ratio", 0.08)),
        min_thickness=0.0,
        min_mean_residual=float(cfg.get("bright_min_contrast", 30.0)),
    )

    stain_mask = np.zeros((height, width), dtype=np.uint8)
    stain_records: list[dict[str, Any]] = []
    if cfg.get("report_stains", True):
        smoothed = cv2.GaussianBlur(gray, (0, 0), sigmaX=10.0, sigmaY=10.0)
        stain_background = estimate_background(
            gray, method="gaussian", gaussian_sigma=65.0
        )
        stain_residual = np.clip(
            stain_background - smoothed.astype(np.float32), 0, 255
        )
        stain_raw = np.where(
            stain_residual > float(cfg.get("stain_delta", 13)), 255, 0
        ).astype(np.uint8)
        stain_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        stain_raw = cv2.morphologyEx(stain_raw, cv2.MORPH_CLOSE, stain_kernel)
        stain_raw = cv2.morphologyEx(stain_raw, cv2.MORPH_OPEN, stain_kernel)
        stain_min_area = max(
            int(cfg.get("stain_min_area", 500)),
            int(float(cfg.get("stain_min_area_ratio", 0.006)) * total),
        )
        stain_mask, stain_records = _filter_components(
            stain_raw,
            stain_residual,
            min_area=stain_min_area,
            max_area=int(total * 0.35),
            min_solidity=float(cfg.get("stain_min_solidity", 0.30)),
            max_aspect_ratio=float(cfg.get("stain_max_aspect_ratio", 8.0)),
            min_fill_ratio=float(cfg.get("stain_min_fill_ratio", 0.10)),
        )

    combined = cv2.bitwise_or(dark_mask, bright_mask)
    if bool(cfg.get("include_stains", False)):
        combined = cv2.bitwise_or(combined, stain_mask)
    if extra_mask is not None:
        external = np.where(extra_mask > 0, 255, 0).astype(np.uint8)
        if external.shape[:2] != combined.shape[:2]:
            external = cv2.resize(
                external, (width, height), interpolation=cv2.INTER_NEAREST
            )
        combined = cv2.bitwise_or(combined, external)

    dilate_size = max(1, int(cfg.get("dilate_kernel", 7)))
    if dilate_size > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate_size, dilate_size)
        )
        combined = cv2.dilate(combined, kernel, iterations=1)
        dark_mask = cv2.dilate(dark_mask, kernel, iterations=1)
        bright_mask = cv2.dilate(bright_mask, kernel, iterations=1)

    coverage = float(np.count_nonzero(combined)) / max(1.0, total)
    stain_coverage = float(np.count_nonzero(stain_mask)) / max(1.0, total)
    records = dark_records + bright_records
    logger.debug(
        "Damage mask: %d components, coverage=%.4f, stains=%.4f",
        len(records),
        coverage,
        stain_coverage,
    )
    return DamageMaskResult(
        mask=combined,
        dark_mask=dark_mask,
        bright_mask=bright_mask,
        stain_mask=stain_mask,
        component_count=len(records),
        coverage=coverage,
        stain_coverage=stain_coverage,
        components=records + stain_records,
    )


def inpaint_regions(
    image: np.ndarray,
    mask: np.ndarray,
    method: str = "telea",
    radius: int = 4,
) -> np.ndarray:
    """Inpaint masked regions with Telea or Navier-Stokes.

    Args:
        image: Grayscale or BGR image.
        mask: Binary mask (non-zero pixels are restored).
        method: ``telea`` or ``ns``.
        radius: Inpainting neighbourhood radius.

    Returns:
        Restored image with the same shape/dtype.

    Raises:
        ValueError: For unknown methods.
    """
    if image is None or image.size == 0:
        raise ValueError("Empty image supplied")
    binary_mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    if not np.any(binary_mask):
        return image.copy()
    method_key = method.lower()
    if method_key == "telea":
        flag = cv2.INPAINT_TELEA
    elif method_key in {"ns", "navier-stokes", "navier_stokes"}:
        flag = cv2.INPAINT_NS
    else:
        raise ValueError(f"Unknown inpainting method: {method}")
    return cv2.inpaint(image, binary_mask, max(1, int(radius)), flag)


def inpaint_document(
    image: np.ndarray,
    config: Mapping[str, Any] | None = None,
    extra_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, DamageMaskResult]:
    """Detect anomalies and inpaint them in one call.

    Args:
        image: BGR or grayscale image.
        config: ``restoration.inpainting`` mapping.
        extra_mask: Optional pre-computed mask.

    Returns:
        Tuple of restored image and damage detection result.
    """
    cfg = dict(config or {})
    detection = detect_damage_mask(image, cfg.get("detection", {}), extra_mask=extra_mask)
    restored = inpaint_regions(
        image,
        detection.mask,
        method=str(cfg.get("method", "telea")),
        radius=int(cfg.get("radius", 4)),
    )
    return restored, detection
