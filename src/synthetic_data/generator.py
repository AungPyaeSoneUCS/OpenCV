"""Synthetic Pe-sa / Parabaik benchmark generator.

The generator produces a clean ground-truth page, a configurable physically
degraded version, binary damage/stain masks, and JSON bounding boxes for text
lines, syllable clusters, and individual base/stacked glyphs.

All stochastic operations use ``numpy.random.default_rng(seed)``. Given the
same configuration and seed, outputs are byte-for-byte reproducible.
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from src.synthetic_data.typography import (
    GlyphPlacement,
    ShapedTextRenderer,
    resolve_font_path,
)
from src.utils.io_utils import (
    bbox_clip,
    bbox_union,
    load_config,
    load_json,
    save_image,
    save_json,
)
from src.utils.viz_utils import overlay_glyphs, overlay_lines, overlay_zones, to_bgr

logger = logging.getLogger(__name__)

LOWER_MARK_CHARS = set("ုူှွ")
UPPER_MARK_CHARS = set("ိီဲံ်")


def _rgb_to_bgr(rgb: Sequence[int]) -> np.ndarray:
    """Convert an RGB triple to a float32 BGR vector in ``[0, 255]``."""
    return np.asarray(list(rgb)[::-1], dtype=np.float32)


def _low_frequency_field(
    rng: np.random.Generator,
    height: int,
    width: int,
    sigma: float,
    grid: int = 32,
) -> np.ndarray:
    """Generate a zero-mean, unit-scale smooth random field."""
    small_h = max(3, height // max(8, grid * 2))
    small_w = max(3, width // max(8, grid * 2))
    noise = rng.normal(0.0, 1.0, (small_h, small_w)).astype(np.float32)
    field = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    field = cv2.GaussianBlur(field, (0, 0), sigmaX=max(1.0, sigma), sigmaY=max(1.0, sigma))
    std = float(field.std())
    if std > 1e-6:
        field = (field - float(field.mean())) / std
    return np.clip(field, -2.5, 2.5).astype(np.float32)


def _soft_ellipse_mask(
    height: int,
    width: int,
    center_x: float,
    center_y: float,
    radius_x: float,
    radius_y: float,
    angle: float = 0.0,
    feather: float = 2.0,
) -> np.ndarray:
    """Return a feathered elliptical mask in ``[0, 1]``."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    theta = np.deg2rad(angle)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    dx = xx - center_x
    dy = yy - center_y
    xr = dx * cos_t + dy * sin_t
    yr = -dx * sin_t + dy * cos_t
    distance = (xr / max(1.0, radius_x)) ** 2 + (yr / max(1.0, radius_y)) ** 2
    mask = np.clip(1.0 - distance, 0.0, 1.0)
    if feather > 0:
        mask = gaussian_filter(mask, sigma=feather)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def _transform_bbox(
    box: Sequence[float],
    matrix: np.ndarray,
    width: int,
    height: int,
) -> list[int]:
    """Rotate an ``[x, y, w, h]`` box and return its axis-aligned envelope."""
    x, y, w, h = (float(value) for value in box)
    points = np.asarray(
        [[x, y, 1.0], [x + w, y, 1.0], [x + w, y + h, 1.0], [x, y + h, 1.0]],
        dtype=np.float32,
    )
    transformed = points @ matrix.T
    x0, y0 = transformed[:, 0].min(), transformed[:, 1].min()
    x1, y1 = transformed[:, 0].max(), transformed[:, 1].max()
    return bbox_clip([x0, y0, x1 - x0, y1 - y0], width, height)


@dataclass
class SyntheticSample:
    """In-memory synthetic sample and its annotations."""

    sample_id: str
    clean: np.ndarray
    clean_ink: np.ndarray
    clean_skewed: np.ndarray
    clean_skewed_ink: np.ndarray
    degraded: np.ndarray
    damage_mask: np.ndarray
    stain_mask: np.ndarray
    ground_truth: dict[str, Any]
    metadata: dict[str, Any]

    @property
    def width(self) -> int:
        """Page width in pixels."""
        return int(self.degraded.shape[1])

    @property
    def height(self) -> int:
        """Page height in pixels."""
        return int(self.degraded.shape[0])

    def save(self, output_root: str | Path) -> dict[str, str]:
        """Write all images, JSON annotations, and a GT preview.

        Args:
            output_root: Dataset root directory.

        Returns:
            Mapping from artifact name to relative path, suitable for a manifest.
        """
        root = Path(output_root).resolve() / self.sample_id
        root.mkdir(parents=True, exist_ok=True)
        paths = {
            "clean": root / "clean.png",
            "clean_ink": root / "clean_ink.png",
            "clean_skewed": root / "clean_skewed.png",
            "clean_skewed_ink": root / "clean_skewed_ink.png",
            "degraded": root / "degraded.png",
            "damage_mask": root / "damage_mask.png",
            "stain_mask": root / "stain_mask.png",
            "ground_truth": root / "gt.json",
            "metadata": root / "metadata.json",
            "gt_preview": root / "gt_preview.png",
        }
        save_image(paths["clean"], self.clean)
        save_image(paths["clean_ink"], self.clean_ink)
        save_image(paths["clean_skewed"], self.clean_skewed)
        save_image(paths["clean_skewed_ink"], self.clean_skewed_ink)
        save_image(paths["degraded"], self.degraded)
        save_image(paths["damage_mask"], self.damage_mask)
        save_image(paths["stain_mask"], self.stain_mask)
        save_json(self.ground_truth, paths["ground_truth"])
        save_json(self.metadata, paths["metadata"])

        preview = to_bgr(self.degraded)
        preview = overlay_lines(preview, self.ground_truth["lines"], thickness=1)
        for line in self.ground_truth["lines"]:
            preview = overlay_zones(preview, line, alpha=0.10, thickness=1)
        preview = overlay_glyphs(
            preview, self.ground_truth["glyphs"], thickness=1, color_by_zone=False
        )
        save_image(paths["gt_preview"], preview)

        result = {key: str(value.relative_to(root)) for key, value in paths.items()}
        result["sample_id"] = self.sample_id
        result["angle"] = str(self.metadata["degradation"]["rotation_degrees"])
        return result


class SyntheticManuscriptGenerator:
    """Generate reproducible degraded Myanmar manuscript pages.

    Args:
        config: Full project configuration (or a compatible mapping).
        seed: Random seed. Defaults to ``project.seed``.
        font_path: Optional font override.
    """

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        seed: int | None = None,
        font_path: str | Path | None = None,
    ) -> None:
        self.config = copy.deepcopy(dict(config)) if config is not None else load_config()
        self.seed = int(
            seed if seed is not None else self.config.get("project", {}).get("seed", 42)
        )
        synthetic = self.config.get("synthetic", {})
        self.page = synthetic.get("page", {})
        self.zones_cfg = synthetic.get("zones", {})
        self.degradation_cfg = synthetic.get("degradation", {})
        self.font_size = int(self.page.get("font_size", 46))
        self._font_path = Path(font_path) if font_path is not None else resolve_font_path(
            self.config
        )
        self.renderer = ShapedTextRenderer(self._font_path, self.font_size)
        self.rng = np.random.default_rng(self.seed)
        self._width = int(self.page.get("width", 1800))
        self._height = int(self.page.get("height", 1250))

    # ------------------------------------------------------------------
    # Text layout and clean ground truth
    # ------------------------------------------------------------------
    def _line_tokens(self) -> list[list[str]]:
        lines = self.config.get("synthetic", {}).get("text", {}).get("lines", [])
        if not lines:
            lines = [
                ["မြန်", "မာ", "ရှေး", "ဟောင်း", "စာ", "ပေ", "လက်", "ရာ"],
                ["က္က", "မ္မ", "န္တ", "ပ္ပ", "တ္တ", "သ္သ", "ပစ္စည်း"],
            ]
        result: list[list[str]] = []
        for line in lines:
            if isinstance(line, str):
                tokens = [token for token in line.split() if token]
            else:
                tokens = [str(token) for token in line if str(token)]
            if tokens:
                result.append(tokens)
        return result

    def _layout_clean(self) -> tuple[np.ndarray, dict[str, Any]]:
        width, height = self._width, self._height
        alpha = np.zeros((height, width), dtype=np.float32)
        margin_left = int(self.page.get("margin_left", 140))
        margin_right = int(self.page.get("margin_right", 140))
        margin_top = int(self.page.get("margin_top", 100))
        line_spacing = int(self.page.get("line_spacing", 150))
        token_gap = float(self.page.get("token_gap", 14))
        line_jitter = int(self.page.get("line_jitter", 5))
        token_jitter = int(self.page.get("token_jitter", 2))
        core_top_offset = float(self.zones_cfg.get("core_top_offset", -0.44))
        core_bottom_offset = float(self.zones_cfg.get("core_bottom_offset", 0.10))

        lines_json: list[dict[str, Any]] = []
        clusters_json: list[dict[str, Any]] = []
        glyphs_json: list[dict[str, Any]] = []
        glyph_counter = 0
        cluster_counter = 0

        lines = self._line_tokens()
        for line_index, tokens in enumerate(lines):
            baseline = int(round(margin_top + self.font_size + line_index * line_spacing))
            if baseline - self.font_size * 1.2 > height - 40:
                logger.warning("Page height exhausted at line %d", line_index)
                break
            x = float(margin_left + self.rng.integers(0, max(1, line_jitter + 1)))
            line_cluster_ids: list[int] = []
            line_glyph_boxes: list[list[int]] = []
            line_text_tokens: list[str] = []
            for token in tokens:
                advance = self.renderer.measure_token(token)
                if x + advance > width - margin_right:
                    logger.debug("Token %r dropped from line %d (page width)", token, line_index)
                    break
                render = self.renderer.render_token(token, alpha, x, baseline)
                clipped_clusters = [
                    bbox_clip(glyph.bbox, width, height) for glyph in render.glyphs
                ]
                clipped_clusters = [box for box in clipped_clusters if box[2] > 0 and box[3] > 0]
                if not clipped_clusters:
                    x += advance + token_gap
                    continue
                cluster_box = bbox_union(clipped_clusters)
                cluster_id = cluster_counter
                cluster_counter += 1
                line_cluster_ids.append(cluster_id)
                line_text_tokens.append(token)

                glyph_records: list[dict[str, Any]] = []
                for glyph in render.glyphs:
                    gbox = bbox_clip(glyph.bbox, width, height)
                    if gbox[2] <= 0 or gbox[3] <= 0:
                        continue
                    center_y = gbox[1] + gbox[3] / 2.0
                    core_top = baseline + core_top_offset * self.font_size
                    core_bottom = baseline + core_bottom_offset * self.font_size
                    if center_y < core_top:
                        zone = "upper"
                    elif center_y > core_bottom:
                        zone = "lower"
                    else:
                        zone = "middle"
                    role = self._glyph_role(token, zone)
                    glyph_records.append(
                        {
                            "glyph_id": glyph_counter,
                            "line_id": line_index,
                            "cluster_id": cluster_id,
                            "bbox": gbox,
                            "zone": zone,
                            "role": role,
                            "char": glyph.char,
                            "token": token,
                            "glyph_index": glyph.glyph_id,
                        }
                    )
                    glyph_counter += 1
                    line_glyph_boxes.append(gbox)
                glyphs_json.extend(glyph_records)
                zones = sorted({record["zone"] for record in glyph_records})
                clusters_json.append(
                    {
                        "cluster_id": cluster_id,
                        "line_id": line_index,
                        "bbox": cluster_box,
                        "text": token,
                        "zone": zones[0] if len(zones) == 1 else "mixed",
                        "glyph_ids": [record["glyph_id"] for record in glyph_records],
                    }
                )
                x += advance + token_gap + float(
                    self.rng.integers(0, max(1, token_jitter + 1))
                )

            if not line_glyph_boxes:
                continue
            line_box = bbox_union(line_glyph_boxes)
            if line_box[2] <= 0 or line_box[3] <= 0:
                continue
            core_top = int(
                np.clip(
                    round(baseline + core_top_offset * self.font_size),
                    line_box[1],
                    line_box[1] + line_box[3],
                )
            )
            core_bottom = int(
                np.clip(
                    round(baseline + core_bottom_offset * self.font_size),
                    core_top,
                    line_box[1] + line_box[3],
                )
            )
            lx, ly, lw, lh = line_box
            zones = {
                "upper": [lx, ly, lw, max(0, core_top - ly)],
                "middle": [lx, core_top, lw, max(0, core_bottom - core_top)],
                "lower": [lx, core_bottom, lw, max(0, ly + lh - core_bottom)],
            }
            lines_json.append(
                {
                    "line_id": len(lines_json),
                    "bbox": line_box,
                    "text": " ".join(line_text_tokens),
                    "baseline": baseline,
                    "zones": zones,
                    "cluster_ids": line_cluster_ids,
                }
            )

        if not lines_json:
            raise RuntimeError("No text lines were rendered; check font/text configuration")

        ground_truth = {
            "sample_id": "",
            "width": width,
            "height": height,
            "font": str(self._font_path),
            "font_size": self.font_size,
            "line_count": len(lines_json),
            "cluster_count": len(clusters_json),
            "glyph_count": len(glyphs_json),
            "lines": lines_json,
            "clusters": clusters_json,
            "glyphs": glyphs_json,
        }
        return alpha, ground_truth

    @staticmethod
    def _glyph_role(token: str, zone: str) -> str:
        """Assign a script-aware role from token composition and glyph zone."""
        if zone == "upper":
            return "upper_mark"
        if zone == "lower":
            if "\u1039" in token:  # Myanmar virama -> subjoined consonant
                return "stacked_consonant"
            return "lower_mark"
        if any(char in LOWER_MARK_CHARS for char in token) and zone == "middle":
            return "base"
        if any(char in UPPER_MARK_CHARS for char in token) and zone == "upper":
            return "upper_mark"
        return "base"

    def _clean_ground_truth(self, ground_truth: dict[str, Any]) -> dict[str, Any]:
        """Attach line/cluster/glyph indices and sample placeholders."""
        result = copy.deepcopy(ground_truth)
        result["sample_id"] = "pending"
        return result

    # ------------------------------------------------------------------
    # Degradation engine
    # ------------------------------------------------------------------
    def _aged_paper(self) -> np.ndarray:
        height, width = self._height, self._width
        rng = self.rng
        paper_bgr = _rgb_to_bgr(self.page.get("paper_rgb", [232, 216, 176]))
        paper = np.ones((height, width, 3), dtype=np.float32) * paper_bgr[None, None, :]

        illumination = self.degradation_cfg.get("illumination", {})
        if illumination.get("enabled", True):
            field = _low_frequency_field(
                rng,
                height,
                width,
                sigma=float(illumination.get("field_sigma", 110)),
            )
            shading = 1.0 + float(illumination.get("strength", 0.28)) * field
            gradient = float(illumination.get("horizontal_gradient", 0.16))
            shading += np.linspace(-gradient, gradient, width, dtype=np.float32)[None, :]
            vignette = float(illumination.get("vignette", 0.12))
            yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
            nx = (xx - width / 2.0) / (width / 2.0)
            ny = (yy - height / 2.0) / (height / 2.0)
            radial = np.sqrt(nx**2 + ny**2)
            shading *= 1.0 - vignette * np.clip(radial - 0.35, 0.0, 1.0)
            paper *= np.clip(shading, 0.55, 1.35)[..., None]

        yellowing = self.degradation_cfg.get("yellowing", {})
        if yellowing.get("enabled", True):
            strength = float(yellowing.get("strength", 0.30))
            tint = np.linspace(-0.5, 0.5, width, dtype=np.float32)
            paper[:, :, 0] *= 1.0 - 0.24 * strength * (1.0 + tint)[None, :]  # B
            paper[:, :, 1] *= 1.0 - 0.07 * strength
            paper[:, :, 2] *= 1.0 + 0.05 * strength  # R
            edge = float(yellowing.get("edge_darkening", 0.18))
            if edge > 0:
                yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
                distance = np.minimum.reduce([xx, yy, width - 1 - xx, height - 1 - yy])
                border = np.clip(1.0 - distance / max(8.0, min(width, height) * 0.07), 0.0, 1.0)
                paper *= (1.0 - edge * border)[..., None]

        grain_cfg = self.degradation_cfg.get("palm_grain", {})
        if grain_cfg.get("enabled", True):
            amplitude = float(grain_cfg.get("amplitude", 6.0))
            frequency = float(
                rng.uniform(
                    grain_cfg.get("frequency_min", 0.06),
                    grain_cfg.get("frequency_max", 0.22),
                )
            )
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            y = np.arange(height, dtype=np.float32)[:, None]
            stripes = np.sin(2.0 * np.pi * frequency * y + phase)
            wobble = _low_frequency_field(rng, height, width, sigma=8.0, grid=48)
            grain = amplitude * (0.62 * stripes + 0.38 * wobble)
            noise = gaussian_filter(
                rng.normal(0.0, float(grain_cfg.get("noise_sigma", 2.0)), (height, width)),
                sigma=1.0,
            )
            paper += (grain + noise)[..., None]
        return np.clip(paper, 0, 255).astype(np.float32)

    def _degrade(
        self,
        alpha: np.ndarray,
        clean: np.ndarray,
        ground_truth: dict[str, Any],
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, Any],
    ]:
        height, width = alpha.shape
        rng = self.rng
        paper = self._aged_paper()
        ink_bgr = _rgb_to_bgr(self.page.get("ink_rgb", [38, 31, 25]))
        illumination_cfg = self.degradation_cfg.get("illumination", {})

        fade_cfg = self.degradation_cfg.get("faded_ink", {})
        ink_alpha = alpha.copy()
        if fade_cfg.get("enabled", True):
            fade_field = _low_frequency_field(rng, height, width, sigma=75.0)
            normalized = np.clip((fade_field + 2.0) / 4.0, 0.0, 1.0)
            strength = float(fade_cfg.get("strength", 0.42))
            ink_alpha *= 1.0 - strength * (1.0 - normalized)
            blur_sigma = float(fade_cfg.get("absorption_blur", 0.55))
            if blur_sigma > 0:
                ink_alpha = cv2.GaussianBlur(ink_alpha, (0, 0), blur_sigma)
        ink_alpha = np.clip(ink_alpha, 0.0, 1.0)
        image = paper * (1.0 - ink_alpha[..., None]) + ink_bgr[None, None, :] * ink_alpha[
            ..., None
        ]

        bleed_cfg = self.degradation_cfg.get("bleed_through", {})
        if bleed_cfg.get("enabled", True):
            ghost = cv2.flip(alpha, 1)
            tx = float(bleed_cfg.get("offset_x", 7))
            ty = float(bleed_cfg.get("offset_y", 3))
            matrix = np.float32([[1.0, 0.0, tx], [0.0, 1.0, ty]])
            ghost = cv2.warpAffine(
                ghost,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            ghost = cv2.GaussianBlur(
                ghost, (0, 0), sigmaX=float(bleed_cfg.get("blur_sigma", 1.4))
            )
            ghost *= float(bleed_cfg.get("strength", 0.13))
            ghost_color = np.asarray([72.0, 58.0, 42.0], dtype=np.float32)
            image = image * (1.0 - ghost[..., None]) + ghost_color * ghost[..., None]

        stain_mask_float = np.zeros((height, width), dtype=np.float32)
        stains_cfg = self.degradation_cfg.get("stains", {})
        if stains_cfg.get("enabled", True):
            colors = stains_cfg.get("colors", [[116, 84, 45]])
            for _ in range(int(stains_cfg.get("count", 3))):
                cx = float(rng.uniform(0.08, 0.92) * width)
                cy = float(rng.uniform(0.08, 0.92) * height)
                radius = float(
                    rng.uniform(
                        stains_cfg.get("min_sigma", 35),
                        stains_cfg.get("max_sigma", 110),
                    )
                )
                radius_x = radius * float(rng.uniform(0.8, 1.8))
                radius_y = radius * float(rng.uniform(0.45, 1.0))
                blob = _soft_ellipse_mask(
                    height,
                    width,
                    cx,
                    cy,
                    radius_x,
                    radius_y,
                    angle=float(rng.uniform(0.0, 180.0)),
                    feather=max(3.0, radius * 0.22),
                )
                blob *= float(rng.uniform(0.35, 1.0)) * float(
                    stains_cfg.get("max_alpha", 0.20)
                )
                color = _rgb_to_bgr(colors[int(rng.integers(0, len(colors)))])
                image = image * (1.0 - blob[..., None]) + color * blob[..., None]
                stain_mask_float = np.maximum(stain_mask_float, blob)

        damage_mask = np.zeros((height, width), dtype=np.uint8)
        physical = self.degradation_cfg.get("physical_damage", {})
        if physical.get("enabled", True):
            hole_count = int(physical.get("insect_holes", 4))
            hole_min = int(physical.get("hole_min_radius", 5))
            hole_max = int(physical.get("hole_max_radius", 17))
            for _ in range(hole_count):
                cx = float(rng.uniform(0.05, 0.95) * width)
                cy = float(rng.uniform(0.05, 0.95) * height)
                radius = float(rng.uniform(hole_min, hole_max))
                points = 12
                angles = np.linspace(0.0, 2.0 * np.pi, points, endpoint=False)
                radii = radius * rng.uniform(0.65, 1.35, points)
                polygon = np.stack(
                    [cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=1
                ).astype(np.int32)
                hole = np.zeros((height, width), dtype=np.uint8)
                cv2.fillPoly(hole, [polygon], 255)
                hole = cv2.GaussianBlur(hole, (0, 0), 1.1)
                alpha_hole = hole.astype(np.float32) / 255.0
                image = image * (1.0 - alpha_hole[..., None]) + np.asarray(
                    [28.0, 22.0, 18.0], dtype=np.float32
                ) * alpha_hole[..., None]
                damage_mask = np.maximum(damage_mask, hole)

            tear_count = int(physical.get("tears", 2))
            tear_width = int(physical.get("tear_width", 3))
            for _ in range(tear_count):
                tear = np.zeros((height, width), dtype=np.uint8)
                side = int(rng.integers(0, 4))
                if side == 0:
                    point = np.array([0.0, rng.uniform(0.1, 0.9) * height])
                    direction = np.array([1.0, rng.uniform(-0.45, 0.45)])
                elif side == 1:
                    point = np.array([width - 1.0, rng.uniform(0.1, 0.9) * height])
                    direction = np.array([-1.0, rng.uniform(-0.45, 0.45)])
                elif side == 2:
                    point = np.array([rng.uniform(0.1, 0.9) * width, 0.0])
                    direction = np.array([rng.uniform(-0.45, 0.45), 1.0])
                else:
                    point = np.array([rng.uniform(0.1, 0.9) * width, height - 1.0])
                    direction = np.array([rng.uniform(-0.45, 0.45), -1.0])
                direction = direction / np.linalg.norm(direction)
                points = [point.copy()]
                length = float(rng.uniform(0.12, 0.35) * min(width, height))
                steps = max(4, int(length / 9))
                for _step in range(steps):
                    point = point + direction * 9.0 + rng.normal(0.0, 2.0, 2)
                    points.append(point.copy())
                poly = np.asarray(points, dtype=np.int32)
                cv2.polylines(tear, [poly], False, 255, tear_width, cv2.LINE_AA)
                tear = cv2.GaussianBlur(tear, (0, 0), 0.6)
                alpha_tear = tear.astype(np.float32) / 255.0
                tear_color = np.asarray(
                    [float(physical.get("tear_brightness", 245))] * 3, dtype=np.float32
                )
                image = image * (1.0 - alpha_tear[..., None]) + tear_color * alpha_tear[
                    ..., None
                ]
                damage_mask = np.maximum(damage_mask, tear)

            probability = float(physical.get("salt_pepper_probability", 0.0018))
            if probability > 0:
                random_map = rng.random((height, width))
                image[random_map < probability / 2.0] = 0.0
                image[random_map > 1.0 - probability / 2.0] = 255.0

            blur_sigma = float(physical.get("blur_sigma", 0.35))
            if blur_sigma > 0:
                image = cv2.GaussianBlur(image, (0, 0), blur_sigma)

        rotate_cfg = self.degradation_cfg.get("skew", {})
        if rotate_cfg.get("enabled", True):
            angle = float(
                rng.uniform(
                    float(rotate_cfg.get("min_angle", -8.0)),
                    float(rotate_cfg.get("max_angle", 8.0)),
                )
            )
        else:
            angle = 0.0

        clean_ink = np.where(alpha >= 0.18, 255, 0).astype(np.uint8)
        clean_skewed, clean_skewed_ink, damage_skewed, stain_skewed = self._rotate_images(
            angle, clean, clean_ink, damage_mask, stain_mask_float
        )
        degraded = self._rotate(
            image.astype(np.uint8),
            angle,
            border_mode=str(rotate_cfg.get("border_mode", "constant")),
            border_value=tuple(
                float(value)
                for value in _rgb_to_bgr(self.page.get("paper_rgb", [232, 216, 176]))
            ),
            interpolation=cv2.INTER_LINEAR,
        )

        metadata = {
            "seed": self.seed,
            "degradation": {
                "rotation_degrees": angle,
                "font_backend": self.renderer.backend,
                "font_metrics": self.renderer.metrics(),
                "illumination": bool(illumination_cfg.get("enabled", True)),
                "faded_ink": bool(fade_cfg.get("enabled", True)),
                "bleed_through": bool(bleed_cfg.get("enabled", True)),
                "stains": bool(stains_cfg.get("enabled", True)),
                "physical_damage": bool(physical.get("enabled", True)),
                "damage_pixels": int(np.count_nonzero(damage_skewed)),
                "stain_pixels": int(np.count_nonzero(stain_skewed)),
            },
        }
        return (
            degraded,
            clean_skewed,
            clean_skewed_ink,
            damage_skewed,
            stain_skewed,
            metadata,
        )

    def _rotate(
        self,
        image: np.ndarray,
        angle: float,
        border_mode: str = "constant",
        border_value: Any = 255,
        interpolation: int = cv2.INTER_LINEAR,
    ) -> np.ndarray:
        if abs(angle) < 1e-9:
            return image.copy()
        height, width = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
        mode = cv2.BORDER_REPLICATE if border_mode == "replicate" else cv2.BORDER_CONSTANT
        if isinstance(border_value, np.ndarray):
            border_value = tuple(float(value) for value in border_value.tolist())
        return cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=interpolation,
            borderMode=mode,
            borderValue=border_value,
        )

    def _rotate_images(
        self,
        angle: float,
        clean: np.ndarray,
        clean_ink: np.ndarray,
        damage_mask: np.ndarray,
        stain_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        height, width = clean.shape[:2]
        stain_u8 = (np.clip(stain_mask * 3.0, 0, 1) * 255).astype(np.uint8)
        if abs(angle) < 1e-9:
            return clean.copy(), clean_ink.copy(), damage_mask.copy(), stain_u8
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
        border_clean = tuple(
            float(value)
            for value in _rgb_to_bgr(self.page.get("paper_rgb", [232, 216, 176]))
        )
        clean_skewed = cv2.warpAffine(
            clean,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_clean,
        )
        clean_skewed_ink = cv2.warpAffine(
            clean_ink,
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        damage_skewed = cv2.warpAffine(
            damage_mask,
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        stain_skewed = cv2.warpAffine(
            stain_u8,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return clean_skewed, clean_skewed_ink, damage_skewed, stain_skewed

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate(self, sample_id: str, rotation_degrees: float | None = None) -> SyntheticSample:
        """Generate one clean/degraded sample with ground truth.

        Args:
            sample_id: Directory-safe identifier.
            rotation_degrees: Optional override for the skew angle (positive is
                counter-clockwise in OpenCV convention).

        Returns:
            In-memory sample ready to save.
        """
        if rotation_degrees is not None:
            self.degradation_cfg = copy.deepcopy(self.degradation_cfg)
            skew = self.degradation_cfg.setdefault("skew", {})
            skew["min_angle"] = float(rotation_degrees)
            skew["max_angle"] = float(rotation_degrees)

        alpha, ground_truth = self._layout_clean()
        paper_bgr = _rgb_to_bgr(self.page.get("paper_rgb", [232, 216, 176]))
        ink_bgr = _rgb_to_bgr(self.page.get("ink_rgb", [38, 31, 25]))
        clean = paper_bgr[None, None, :] * (1.0 - alpha[..., None]) + ink_bgr[
            None, None, :
        ] * alpha[..., None]
        clean = np.clip(clean, 0, 255).astype(np.uint8)
        clean_ink = np.where(alpha >= 0.18, 255, 0).astype(np.uint8)

        (
            degraded,
            clean_skewed,
            clean_skewed_ink,
            damage_mask,
            stain_mask,
            metadata,
        ) = self._degrade(alpha, clean, ground_truth)

        metadata["sample_id"] = sample_id
        metadata["image_size"] = {"width": self._width, "height": self._height}
        metadata["annotation_counts"] = {
            "lines": int(ground_truth["line_count"]),
            "clusters": int(ground_truth["cluster_count"]),
            "glyphs": int(ground_truth["glyph_count"]),
        }
        ground_truth["sample_id"] = sample_id
        ground_truth["degraded"] = self._transform_gt(ground_truth, metadata)
        ground_truth["rotation_degrees"] = metadata["degradation"][
            "rotation_degrees"
        ]

        return SyntheticSample(
            sample_id=sample_id,
            clean=clean,
            clean_ink=clean_ink,
            clean_skewed=clean_skewed,
            clean_skewed_ink=clean_skewed_ink,
            degraded=degraded,
            damage_mask=damage_mask,
            stain_mask=stain_mask,
            ground_truth=ground_truth,
            metadata=metadata,
        )

    def _transform_gt(
        self, ground_truth: dict[str, Any], metadata: dict[str, Any]
    ) -> dict[str, Any]:
        angle = float(metadata["degradation"]["rotation_degrees"])
        matrix = cv2.getRotationMatrix2D(
            (self._width / 2.0, self._height / 2.0), angle, 1.0
        )
        result: dict[str, Any] = {
            "lines": [],
            "clusters": [],
            "glyphs": [],
        }
        for line in ground_truth["lines"]:
            zones = {
                key: _transform_bbox(value, matrix, self._width, self._height)
                for key, value in line["zones"].items()
            }
            result["lines"].append(
                {
                    **line,
                    "bbox": _transform_bbox(
                        line["bbox"], matrix, self._width, self._height
                    ),
                    "zones": zones,
                }
            )
        for cluster in ground_truth["clusters"]:
            result["clusters"].append(
                {
                    **cluster,
                    "bbox": _transform_bbox(
                        cluster["bbox"], matrix, self._width, self._height
                    ),
                }
            )
        for glyph in ground_truth["glyphs"]:
            result["glyphs"].append(
                {
                    **glyph,
                    "bbox": _transform_bbox(
                        glyph["bbox"], matrix, self._width, self._height
                    ),
                }
            )
        return result


def generate_dataset(
    output_dir: str | Path,
    count: int = 10,
    seed: int = 42,
    config: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    rotation_degrees: float | None = None,
) -> list[dict[str, str]]:
    """Generate a synthetic dataset and manifest.

    Args:
        output_dir: Dataset root.
        count: Number of samples.
        seed: Base seed; sample ``i`` uses ``seed + i``.
        config: Optional configuration mapping.
        overwrite: Whether to replace existing sample directories.
        rotation_degrees: Optional fixed skew angle for controlled studies.

    Returns:
        Manifest rows.
    """
    import pandas as pd

    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    existing_rows: dict[str, dict[str, Any]] = {}
    manifest_csv = root / "manifest.csv"
    if manifest_csv.exists() and not overwrite:
        try:
            existing_frame = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False)
            if "sample_id" in existing_frame.columns:
                existing_rows = {
                    str(row["sample_id"]): row
                    for row in existing_frame.to_dict(orient="records")
                }
        except (OSError, ValueError):
            logger.warning("Could not read existing manifest %s; rebuilding it", manifest_csv)
    rows: list[dict[str, str]] = []
    for index in range(int(count)):
        sample_id = f"sample_{index + 1:04d}"
        sample_dir = root / sample_id
        if sample_dir.exists() and not overwrite:
            required = [
                sample_dir / "degraded.png",
                sample_dir / "gt.json",
                sample_dir / "metadata.json",
            ]
            if all(path.exists() for path in required):
                if sample_id in existing_rows:
                    rows.append(existing_rows[sample_id])
                    logger.info("Keeping existing sample %s", sample_id)
                    continue
                metadata = load_json(sample_dir / "metadata.json")
                angle = metadata.get("degradation", {}).get("rotation_degrees", "")
                rows.append(
                    {
                        "sample_id": sample_id,
                        "clean": "clean.png",
                        "clean_ink": "clean_ink.png",
                        "clean_skewed": "clean_skewed.png",
                        "clean_skewed_ink": "clean_skewed_ink.png",
                        "degraded": "degraded.png",
                        "damage_mask": "damage_mask.png",
                        "stain_mask": "stain_mask.png",
                        "ground_truth": "gt.json",
                        "metadata": "metadata.json",
                        "gt_preview": "gt_preview.png",
                        "angle": str(angle),
                    }
                )
                logger.info("Keeping existing sample %s", sample_id)
                continue
        generator = SyntheticManuscriptGenerator(
            config=config, seed=seed + index
        )
        sample = generator.generate(sample_id, rotation_degrees=rotation_degrees)
        rows.append(sample.save(root))
    manifest = pd.DataFrame(rows)
    if "sample_id" in manifest.columns:
        columns = ["sample_id"] + [
            column for column in manifest.columns if column != "sample_id"
        ]
        manifest = manifest[columns]
    manifest.to_csv(root / "manifest.csv", index=False, encoding="utf-8")
    save_json(
        {"samples": rows, "count": len(rows), "seed": seed},
        root / "manifest.json",
    )
    logger.info("Generated %d synthetic samples in %s", len(rows), root)
    return rows
