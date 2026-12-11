"""Myanmar Unicode shaping and rasterisation for synthetic benchmark images.

HarfBuzz + FreeType are used when installed. This is important for Myanmar:
virama-stacked consonants (Pat-sint), Kinzi, and reordered medials are produced
by OpenType substitutions, not by naive one-codepoint-at-a-time drawing.
Pillow remains a dependency for image handling and a clearly reported fallback.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

try:  # pragma: no cover - availability depends on the local environment
    import freetype
    import uharfbuzz as hb

    _HAS_SHAPING = True
except Exception:  # pragma: no cover
    freetype = None  # type: ignore[assignment]
    hb = None  # type: ignore[assignment]
    _HAS_SHAPING = False


@dataclass
class GlyphPlacement:
    """One rasterised glyph placed in page coordinates."""

    glyph_id: int
    cluster: int
    bbox: tuple[int, int, int, int]
    char: str
    token: str
    advance: float


@dataclass
class TokenRender:
    """Result of shaping and rasterising one syllable token."""

    text: str
    bbox: tuple[int, int, int, int]
    advance: float
    glyphs: list[GlyphPlacement] = field(default_factory=list)


def resolve_font_path(config: Mapping[str, Any]) -> Path:
    """Locate a usable Myanmar Unicode font.

    The configured path is checked first, followed by platform font locations.
    Environment variables such as ``%WINDIR%`` are expanded.

    Args:
        config: Full project configuration.

    Returns:
        Existing font path.

    Raises:
        FileNotFoundError: If no font can be found.
    """
    project = config.get("project", {})
    configured = project.get("font_path", "assets/fonts/Pyidaungsu-Regular.ttf")
    candidates: list[str] = [str(configured)]
    candidates.extend(str(item) for item in project.get("font_fallback_paths", []))

    for candidate in candidates:
        expanded = os.path.expandvars(os.path.expanduser(candidate))
        path = Path(expanded)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        if path.exists() and path.suffix.lower() in {".ttf", ".otf", ".ttc"}:
            return path.resolve()

    download_url = project.get(
        "font_download_url",
        "https://github.com/google/fonts/tree/main/ofl/pyidaungsu",
    )
    raise FileNotFoundError(
        "No Myanmar Unicode font found. Place Pyidaungsu-Regular.ttf in "
        f"assets/fonts/ (searched {len(candidates)} locations). "
        f"Download: {download_url}"
    )


class ShapedTextRenderer:
    """Shape and rasterise Myanmar tokens deterministically.

    Args:
        font_path: Path to a Unicode Myanmar font.
        font_size: Font size in pixels.
    """

    def __init__(self, font_path: str | Path, font_size: int = 46) -> None:
        self.font_path = Path(font_path)
        self.font_size = int(font_size)
        if not self.font_path.exists():
            raise FileNotFoundError(f"Font not found: {self.font_path}")
        self.backend = "harfbuzz-freetype" if _HAS_SHAPING else "pillow-basic"
        self._advance_cache: dict[str, float] = {}
        self._ft_face: Any = None
        self._hb_font: Any = None
        self._pil_font: ImageFont.FreeTypeFont | None = None

        if _HAS_SHAPING:
            try:
                self._ft_face = freetype.Face(str(self.font_path))
                self._ft_face.set_pixel_sizes(0, self.font_size)
                blob = hb.Blob.from_file_path(str(self.font_path))
                hb_face = hb.Face(blob)
                self._hb_font = hb.Font(hb_face)
                self._hb_font.scale = (self.font_size * 64, self.font_size * 64)
            except Exception as exc:  # pragma: no cover - malformed font
                logger.warning("HarfBuzz/FreeType failed (%s); using Pillow", exc)
                self.backend = "pillow-basic"
                self._ft_face = None
                self._hb_font = None

        if self.backend == "pillow-basic":
            self._pil_font = ImageFont.truetype(str(self.font_path), self.font_size)
            try:
                from PIL import features

                if not features.check("raqm"):
                    logger.warning(
                        "Pillow has no Raqm complex-text layout; synthetic boxes "
                        "will be approximate. Install uharfbuzz + freetype-py for "
                        "correct Myanmar shaping."
                    )
            except Exception:
                pass
        else:
            logger.info(
                "Typography backend: HarfBuzz/FreeType (%s, %d px)",
                self.font_path.name,
                self.font_size,
            )

    def _shape(self, text: str) -> Any:
        if self._hb_font is None:
            raise RuntimeError("HarfBuzz backend is not initialised")
        buffer = hb.Buffer()
        buffer.add_str(text)
        buffer.direction = "ltr"
        buffer.script = "Mymr"
        buffer.language = "my"
        buffer.cluster_level = hb.BufferClusterLevel.MONOTONE_CHARACTERS
        hb.shape(self._hb_font, buffer)
        return buffer

    def measure_token(self, text: str) -> float:
        """Return the horizontal advance of a shaped token in pixels."""
        if text in self._advance_cache:
            return self._advance_cache[text]
        if self.backend == "harfbuzz-freetype":
            buffer = self._shape(text)
            advance = sum(pos.x_advance for pos in buffer.glyph_positions) / 64.0
        else:
            assert self._pil_font is not None
            advance = float(self._pil_font.getlength(text))
        self._advance_cache[text] = advance
        return advance

    def metrics(self) -> dict[str, float | str]:
        """Expose basic font metrics for dataset metadata."""
        if self.backend == "harfbuzz-freetype" and self._ft_face is not None:
            return {
                "backend": self.backend,
                "font": str(self.font_path),
                "font_size": self.font_size,
                "ascender": float(self._ft_face.ascender),
                "descender": float(self._ft_face.descender),
                "height": float(self._ft_face.height),
            }
        return {
            "backend": self.backend,
            "font": str(self.font_path),
            "font_size": self.font_size,
        }

    def render_token(
        self,
        token: str,
        canvas: np.ndarray,
        x: float,
        baseline_y: float,
    ) -> TokenRender:
        """Shape, rasterise, and place a token on an alpha canvas.

        Args:
            token: Myanmar syllable/word token.
            canvas: ``(H, W)`` float32 or uint8 alpha canvas. Modified in place
                using maximum compositing.
            x: Left pen position in pixels.
            baseline_y: Baseline row in pixels.

        Returns:
            Token render metadata including exact rasterised glyph boxes.
        """
        if canvas.ndim != 2:
            raise ValueError("Alpha canvas must be 2-D")
        if self.backend == "harfbuzz-freetype":
            return self._render_harfbuzz(token, canvas, x, baseline_y)
        return self._render_pillow(token, canvas, x, baseline_y)

    def _render_harfbuzz(
        self, token: str, canvas: np.ndarray, x: float, baseline_y: float
    ) -> TokenRender:
        assert self._ft_face is not None
        buffer = self._shape(token)
        height, width = canvas.shape
        pen_x = 0.0
        glyphs: list[GlyphPlacement] = []
        boxes: list[tuple[int, int, int, int]] = []

        for glyph_index, (info, position) in enumerate(
            zip(buffer.glyph_infos, buffer.glyph_positions)
        ):
            self._ft_face.load_glyph(
                info.codepoint,
                freetype.FT_LOAD_RENDER | freetype.FT_LOAD_TARGET_NORMAL,
            )
            slot = self._ft_face.glyph
            bitmap = slot.bitmap
            left = x + pen_x + position.x_offset / 64.0 + slot.bitmap_left
            top = baseline_y - position.y_offset / 64.0 - slot.bitmap_top
            advance_x = position.x_advance / 64.0
            next_cluster = (
                buffer.glyph_infos[glyph_index + 1].cluster
                if glyph_index + 1 < len(buffer.glyph_infos)
                else len(token)
            )
            cluster_start = max(0, min(len(token), int(info.cluster)))
            cluster_end = max(cluster_start, min(len(token), int(next_cluster)))
            char = token[cluster_start:cluster_end]

            if bitmap.width > 0 and bitmap.rows > 0:
                coverage = self._bitmap_to_array(bitmap)
                y0 = int(round(top))
                x0 = int(round(left))
                y1 = y0 + coverage.shape[0]
                x1 = x0 + coverage.shape[1]
                clipped_y0, clipped_x0 = max(0, y0), max(0, x0)
                clipped_y1, clipped_x1 = min(height, y1), min(width, x1)
                if clipped_x1 > clipped_x0 and clipped_y1 > clipped_y0:
                    source = coverage[
                        clipped_y0 - y0 : clipped_y1 - y0,
                        clipped_x0 - x0 : clipped_x1 - x0,
                    ]
                    roi = canvas[
                        clipped_y0:clipped_y1, clipped_x0:clipped_x1
                    ]
                    self._composite(roi, source)
                bbox = (x0, y0, int(bitmap.width), int(bitmap.rows))
                boxes.append(bbox)
                glyphs.append(
                    GlyphPlacement(
                        glyph_id=int(info.codepoint),
                        cluster=cluster_start,
                        bbox=bbox,
                        char=char,
                        token=token,
                        advance=advance_x,
                    )
                )
            pen_x += advance_x

        if boxes:
            x0 = min(box[0] for box in boxes)
            y0 = min(box[1] for box in boxes)
            x1 = max(box[0] + box[2] for box in boxes)
            y1 = max(box[1] + box[3] for box in boxes)
            bbox = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
        else:
            bbox = (int(round(x)), int(round(baseline_y)), 0, 0)
        relative_right = bbox[2] + (bbox[0] - x)
        return TokenRender(
            text=token,
            bbox=bbox,
            advance=float(max(pen_x, relative_right, 0.0)),
            glyphs=glyphs,
        )

    @staticmethod
    def _composite(roi: np.ndarray, source: np.ndarray) -> None:
        """Maximum-composite an 8-bit coverage patch into a float or uint8 ROI."""
        if np.issubdtype(roi.dtype, np.floating):
            values = source.astype(roi.dtype) / 255.0
        else:
            values = source.astype(roi.dtype)
        np.maximum(roi, values, out=roi)

    @staticmethod
    def _bitmap_to_array(bitmap: Any) -> np.ndarray:
        """Convert a FreeType bitmap (including negative pitch) to 2-D uint8."""
        rows, width, pitch = int(bitmap.rows), int(bitmap.width), int(bitmap.pitch)
        if rows <= 0 or width <= 0:
            return np.zeros((0, 0), dtype=np.uint8)
        raw = bitmap.buffer
        buffer = (
            np.frombuffer(raw, dtype=np.uint8)
            if isinstance(raw, (bytes, bytearray, memoryview))
            else np.asarray(raw, dtype=np.uint8)
        )
        if pitch < 0:
            stride = abs(pitch)
            pixels = buffer.reshape(rows, stride)[:, ::-1][:, :width]
        else:
            pixels = buffer.reshape(rows, pitch)[:, :width]
        return pixels.copy()

    def _render_pillow(
        self, token: str, canvas: np.ndarray, x: float, baseline_y: float
    ) -> TokenRender:
        assert self._pil_font is not None
        advance = self.measure_token(token)
        pad = self.font_size * 2
        probe_width = max(16, int(np.ceil(advance)) + pad * 2)
        probe_height = self.font_size * 4
        probe = Image.new("L", (probe_width, probe_height), 0)
        drawer = ImageDraw.Draw(probe)
        anchor_y = self.font_size * 2
        drawer.text(
            (pad, anchor_y),
            token,
            font=self._pil_font,
            fill=255,
            anchor="ls",
        )
        array = np.asarray(probe, dtype=np.uint8)
        ys, xs = np.nonzero(array)
        if len(xs) == 0:
            return TokenRender(token, (int(x), int(baseline_y), 0, 0), advance, [])
        sx0, sx1 = int(xs.min()), int(xs.max()) + 1
        sy0, sy1 = int(ys.min()), int(ys.max()) + 1
        crop = array[sy0:sy1, sx0:sx1]
        target_x = int(round(x + sx0 - pad))
        target_y = int(round(baseline_y + sy0 - anchor_y))
        height, width = canvas.shape
        y0, x0 = max(0, target_y), max(0, target_x)
        y1 = min(height, target_y + crop.shape[0])
        x1 = min(width, target_x + crop.shape[1])
        if x1 > x0 and y1 > y0:
            roi = canvas[y0:y1, x0:x1]
            self._composite(
                roi,
                crop[y0 - target_y : y1 - target_y, x0 - target_x : x1 - target_x],
            )
        bbox = (target_x, target_y, crop.shape[1], crop.shape[0])
        glyph = GlyphPlacement(
            glyph_id=-1,
            cluster=0,
            bbox=bbox,
            char=token,
            token=token,
            advance=advance,
        )
        return TokenRender(token, bbox, advance, [glyph])
