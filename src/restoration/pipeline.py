"""Configurable end-to-end manuscript restoration pipeline."""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from src.restoration.binarization import BinarizationResult, binarize
from src.restoration.deskew import (
    DeskewResult,
    SkewEstimate,
    deskew_image,
    estimate_skew,
    rotate_image,
)
from src.restoration.inpainting import DamageMaskResult, detect_damage_mask, inpaint_regions
from src.restoration.preprocessing import normalize_document, to_grayscale
from src.utils.io_utils import load_config, save_image, save_json
from src.utils.viz_utils import side_by_side, to_bgr

logger = logging.getLogger(__name__)


@dataclass
class RestorationResult:
    """All intermediate images and diagnostics from one restoration run."""

    original: np.ndarray
    grayscale: np.ndarray
    illuminated: np.ndarray
    inpainted: np.ndarray
    deskewed: np.ndarray
    binary: np.ndarray
    damage: DamageMaskResult | None
    skew: SkewEstimate | None
    binarization: BinarizationResult | None
    stages: dict[str, np.ndarray] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def restored_gray(self) -> np.ndarray:
        """Final restored grayscale image used for restoration metrics."""
        return self.deskewed

    @property
    def deskew_angle(self) -> float:
        """Applied skew correction in degrees."""
        return 0.0 if self.skew is None else float(self.skew.angle)

    def to_dict(self) -> dict[str, Any]:
        """Serialisable run summary."""
        return {
            "deskew_angle": self.deskew_angle,
            "skew": None if self.skew is None else self.skew.to_dict(),
            "damage": None if self.damage is None else self.damage.to_dict(),
            "binarization": None
            if self.binarization is None
            else self.binarization.to_dict(),
            "timings_seconds": self.timings,
            "image_size": {
                "width": int(self.grayscale.shape[1]),
                "height": int(self.grayscale.shape[0]),
            },
        }

    def save_debug(self, directory: str | Path, prefix: str = "") -> dict[str, str]:
        """Write all restoration intermediates for thesis figures.

        Args:
            directory: Destination directory.
            prefix: Optional filename prefix.

        Returns:
            Mapping of artifact name to saved path.
        """
        tab = f"{prefix}_" if prefix else ""
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        artifacts: dict[str, np.ndarray] = {
            "01_original": self.original,
            "02_grayscale": self.grayscale,
            "03_illumination": self.illuminated,
            "04_inpainted": self.inpainted,
            "05_deskewed": self.deskewed,
            "06_binary": self.binary,
        }
        if self.damage is not None:
            artifacts["04a_damage_mask"] = self.damage.mask
            artifacts["04b_stain_mask"] = self.damage.stain_mask
        saved: dict[str, str] = {}
        for name, image in artifacts.items():
            path = destination / f"{tab}{name}.png"
            save_image(path, image)
            saved[name] = str(path)
        if self.binarization is not None:
            threshold = cv2.normalize(
                self.binarization.threshold, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)
            path = destination / f"{tab}06a_threshold_map.png"
            save_image(path, threshold)
            saved["threshold_map"] = str(path)
        comparison = side_by_side(
            [self.original, self.inpainted, self.binary],
            titles=["Original", "Restored (grayscale)", "Binarised"],
        )
        path = destination / f"{tab}00_restoration_comparison.png"
        save_image(path, comparison)
        saved["comparison"] = str(path)
        save_json(self.to_dict(), destination / f"{tab}restoration_summary.json")
        return saved


class RestorationPipeline:
    """Run illumination correction, inpainting, deskewing, and binarisation.

    Args:
        config: Full project configuration or a compatible mapping.
    """

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config = copy.deepcopy(dict(config)) if config is not None else load_config()
        self.cfg = self.config.get("restoration", {})

    def run(self, image: np.ndarray) -> RestorationResult:
        """Restore one document image.

        Args:
            image: BGR or grayscale document.

        Returns:
            Structured restoration result with intermediates.
        """
        timings: dict[str, float] = {}
        original = image.copy()
        total_start = time.perf_counter()

        start = time.perf_counter()
        gray = to_grayscale(image)
        timings["grayscale"] = time.perf_counter() - start

        illuminated = gray.copy()
        illumination_cfg = self.cfg.get("illumination", {})
        if illumination_cfg.get("enabled", True):
            start = time.perf_counter()
            illuminated, _ = normalize_document(gray, illumination_cfg)
            timings["illumination"] = time.perf_counter() - start
        else:
            timings["illumination"] = 0.0

        working = illuminated.copy()
        inpainted = illuminated.copy()
        damage: DamageMaskResult | None = None
        inpainting_cfg = self.cfg.get("inpainting", {})
        if inpainting_cfg.get("enabled", True):
            start = time.perf_counter()
            damage = detect_damage_mask(
                working, inpainting_cfg.get("detection", {})
            )
            working = inpaint_regions(
                working,
                damage.mask,
                method=str(inpainting_cfg.get("method", "telea")),
                radius=int(inpainting_cfg.get("radius", 4)),
            )
            timings["inpainting"] = time.perf_counter() - start
        else:
            timings["inpainting"] = 0.0
        inpainted = working.copy()

        deskewed = working.copy()
        skew: SkewEstimate | None = None
        deskew_cfg = self.cfg.get("deskew", {})
        if deskew_cfg.get("enabled", True):
            start = time.perf_counter()
            skew = estimate_skew(
                working,
                deskew_cfg,
                method=str(deskew_cfg.get("method", "hybrid")),
            )
            if abs(skew.angle) > 1e-9:
                deskewed = rotate_image(
                    working,
                    skew.angle,
                    border_mode=str(deskew_cfg.get("border_mode", "replicate")),
                    border_value=int(deskew_cfg.get("border_value", 245)),
                )
                if damage is not None:
                    damage.mask = rotate_image(
                        damage.mask,
                        skew.angle,
                        border_mode="constant",
                        border_value=0,
                        interpolation=cv2.INTER_NEAREST,
                    )
                    damage.stain_mask = rotate_image(
                        damage.stain_mask,
                        skew.angle,
                        border_mode="constant",
                        border_value=0,
                        interpolation=cv2.INTER_NEAREST,
                    )
            timings["deskew"] = time.perf_counter() - start
        else:
            timings["deskew"] = 0.0

        start = time.perf_counter()
        binarization: BinarizationResult | None = None
        binarization_cfg = self.cfg.get("binarization", {})
        if binarization_cfg.get("enabled", True):
            binarization = binarize(deskewed, binarization_cfg)
            binary = binarization.binary
        else:
            _, binary = cv2.threshold(
                deskewed, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
        timings["binarization"] = time.perf_counter() - start
        timings["total"] = time.perf_counter() - total_start

        stages = {
            "original": original,
            "grayscale": gray,
            "illuminated": illuminated,
            "inpainted": inpainted,
            "deskewed": deskewed,
            "binary": binary,
        }
        if damage is not None:
            stages["damage_mask"] = damage.mask
        if binarization is not None:
            stages["threshold"] = binarization.threshold

        logger.info(
            "Restoration complete in %.2fs (deskew %.2f°, damage %.2f%%)",
            timings["total"],
            deskewed is not None and skew is not None and skew.angle or 0.0,
            100.0 * (damage.coverage if damage is not None else 0.0),
        )
        return RestorationResult(
            original=original,
            grayscale=gray,
            illuminated=illuminated,
            inpainted=inpainted,
            deskewed=deskewed,
            binary=binary,
            damage=damage,
            skew=skew,
            binarization=binarization,
            stages=stages,
            timings=timings,
        )

    def run_deskew(self, image: np.ndarray) -> DeskewResult:
        """Estimate and apply only deskewing (utility for experiments)."""
        return deskew_image(
            image,
            self.cfg.get("deskew", {}),
            method=str(self.cfg.get("deskew", {}).get("method", "hybrid")),
        )
