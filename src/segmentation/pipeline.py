"""End-to-end Myanmar manuscript segmentation pipeline.

Stages: text-line detection -> three-zone geometry -> connected-component
analysis -> touching-glyph splitting -> Pat-sint splitting -> syllable-cluster
grouping. Every stage exports diagnostics so the thesis figures and the
Streamlit app can show exactly what happened.
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from src.segmentation.clusterer import cluster_glyphs
from src.segmentation.component_analyzer import GlyphComponent, analyze_components
from src.segmentation.line_segmenter import (
    LineRegion,
    detect_line_regions,
    remove_artifacts,
    to_ink_binary,
)
from src.segmentation.patsint_splitter import split_patsint
from src.segmentation.zone_analyzer import analyze_zones
from src.utils.io_utils import load_config, save_image, save_json
from src.utils.viz_utils import (
    overlay_clusters,
    overlay_glyphs,
    overlay_lines,
    overlay_zones,
    to_bgr,
)

logger = logging.getLogger(__name__)


@dataclass
class SegmentationResult:
    """All segmentation outputs and diagnostics for one page."""

    binary: np.ndarray
    grayscale: np.ndarray | None
    lines: list[dict[str, Any]]
    clusters: list[dict[str, Any]]
    glyphs: list[dict[str, Any]]
    line_regions: list[LineRegion] = field(default_factory=list, repr=False)
    glyph_components: list[GlyphComponent] = field(default_factory=list, repr=False)
    stages: dict[str, np.ndarray] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialisable summary of the segmentation run."""
        return {
            "line_count": len(self.lines),
            "cluster_count": len(self.clusters),
            "glyph_count": len(self.glyphs),
            "zone_counts": {
                zone: sum(1 for glyph in self.glyphs if glyph["zone"] == zone)
                for zone in ("upper", "middle", "lower")
            },
            "patsint_splits": sum(
                1 for glyph in self.glyphs if glyph.get("split_method") == "patsint"
            ),
            "horizontal_splits": sum(
                1
                for glyph in self.glyphs
                if glyph.get("split_method") == "vertical_valley"
            ),
            "timings_seconds": self.timings,
            "image_size": {
                "width": int(self.binary.shape[1]),
                "height": int(self.binary.shape[0]),
            },
        }

    def save_debug(self, directory: str | Path, prefix: str = "") -> dict[str, str]:
        """Write segmentation overlays and a JSON summary.

        Args:
            directory: Destination directory.
            prefix: Optional filename prefix.

        Returns:
            Mapping of artifact name to saved path.
        """
        tab = f"{prefix}_" if prefix else ""
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        saved: dict[str, str] = {}

        def _save(name: str, image: np.ndarray) -> None:
            path = destination / f"{tab}{name}.png"
            save_image(path, image)
            saved[name] = str(path)

        _save("seg_01_binary", self.binary)
        line_overlay = overlay_lines(self.binary, self.line_regions, show_ids=True)
        _save("seg_02_lines", line_overlay)
        zone_overlay = self.binary
        for line in self.line_regions:
            zone_overlay = overlay_zones(zone_overlay, line, alpha=0.12, thickness=1)
        _save("seg_03_zones", zone_overlay)
        _save(
            "seg_04_glyphs",
            overlay_glyphs(self.binary, self.glyphs, thickness=1, color_by_zone=True),
        )
        _save(
            "seg_05_clusters",
            overlay_clusters(self.binary, self.clusters, draw_ids=True),
        )
        save_json(self.to_dict(), destination / f"{tab}segmentation_summary.json")
        saved["summary"] = str(destination / f"{tab}segmentation_summary.json")
        return saved

    def export_glyphs(
        self,
        directory: str | Path,
        image: np.ndarray | None = None,
        padding: int = 2,
        export_clusters: bool = False,
    ) -> list[dict[str, Any]]:
        """Crop every segmented glyph (and optionally cluster) to image files.

        Args:
            directory: Destination directory.
            image: Source image for crops. Defaults to the grayscale/binary
                reconstruction of the segmented page.
            padding: Extra pixels around each box.
            export_clusters: Also export grouped cluster crops.

        Returns:
            Manifest rows with ``glyph_id``, ``bbox``, ``zone``, ``role`` and
            ``path``.
        """
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        if image is None:
            source = self.grayscale if self.grayscale is not None else self.binary
        else:
            source = image
        canvas = to_bgr(source)
        height, width = canvas.shape[:2]
        manifest: list[dict[str, Any]] = []
        for glyph in self.glyphs:
            x, y, w, h = (int(value) for value in glyph["bbox"])
            x0 = max(0, x - padding)
            y0 = max(0, y - padding)
            x1 = min(width, x + w + padding)
            y1 = min(height, y + h + padding)
            if x1 <= x0 or y1 <= y0:
                continue
            crop = canvas[y0:y1, x0:x1]
            path = destination / f"glyph_{int(glyph['glyph_id']):04d}.png"
            save_image(path, crop)
            manifest.append(
                {
                    "glyph_id": int(glyph["glyph_id"]),
                    "line_id": int(glyph["line_id"]),
                    "cluster_id": int(glyph.get("cluster_id", -1)),
                    "bbox": [int(value) for value in glyph["bbox"]],
                    "zone": str(glyph["zone"]),
                    "role": str(glyph["role"]),
                    "path": str(path),
                }
            )
        if export_clusters:
            cluster_dir = destination / "clusters"
            cluster_dir.mkdir(parents=True, exist_ok=True)
            for cluster in self.clusters:
                x, y, w, h = (int(value) for value in cluster["bbox"])
                x0 = max(0, x - padding)
                y0 = max(0, y - padding)
                x1 = min(width, x + w + padding)
                y1 = min(height, y + h + padding)
                if x1 <= x0 or y1 <= y0:
                    continue
                path = cluster_dir / f"cluster_{int(cluster['cluster_id']):04d}.png"
                save_image(path, canvas[y0:y1, x0:x1])
                cluster["path"] = str(path)
        save_json(
            {"glyphs": manifest, "count": len(manifest)},
            destination / "glyph_manifest.json",
        )
        return manifest


class SegmentationPipeline:
    """Run the full Myanmar segmentation stack on a restored binary image.

    Args:
        config: Full project configuration or a compatible mapping.
    """

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config = copy.deepcopy(dict(config)) if config is not None else load_config()
        self.cfg = self.config.get("segmentation", {})

    def run(
        self,
        binary: np.ndarray,
        grayscale: np.ndarray | None = None,
    ) -> SegmentationResult:
        """Segment one binarised manuscript page.

        Args:
            binary: Restored binary image (ink = 255, background = 0).
            grayscale: Optional restored grayscale image for glyph crops.

        Returns:
            Structured segmentation result.
        """
        timings: dict[str, float] = {}
        total_start = time.perf_counter()
        ink = remove_artifacts(
            to_ink_binary(binary), self.cfg.get("cleanup", {})
        )

        start = time.perf_counter()
        line_cfg = dict(self.cfg.get("line", {}))
        lines = detect_line_regions(ink, line_cfg)
        timings["lines"] = time.perf_counter() - start

        start = time.perf_counter()
        if lines:
            analyze_zones(ink, lines, self.cfg.get("zones", {}))
        timings["zones"] = time.perf_counter() - start

        start = time.perf_counter()
        glyphs: list[GlyphComponent] = []
        if lines:
            glyphs = analyze_components(ink, lines, self.cfg.get("components", {}))
        timings["components"] = time.perf_counter() - start

        start = time.perf_counter()
        if glyphs:
            glyphs = split_patsint(glyphs, lines, self.cfg.get("patsint", {}))
        timings["patsint"] = time.perf_counter() - start

        start = time.perf_counter()
        clusters: list[dict[str, Any]] = []
        if glyphs:
            clusters = cluster_glyphs(
                glyphs,
                lines,
                self.cfg.get("clustering", {}),
                image_width=int(ink.shape[1]),
            )
        timings["clustering"] = time.perf_counter() - start
        timings["total"] = time.perf_counter() - total_start

        line_dicts = [line.to_dict() for line in lines]
        glyph_dicts = [glyph.to_dict() for glyph in glyphs]
        stages = {
            "binary": ink,
            "line_overlay": overlay_lines(ink, lines, show_ids=True),
            "glyph_overlay": overlay_glyphs(ink, glyph_dicts, color_by_zone=True),
            "cluster_overlay": overlay_clusters(ink, clusters),
        }
        logger.info(
            "Segmentation: %d lines, %d glyphs, %d clusters in %.2fs",
            len(lines),
            len(glyphs),
            len(clusters),
            timings["total"],
        )
        return SegmentationResult(
            binary=ink,
            grayscale=grayscale,
            lines=line_dicts,
            clusters=clusters,
            glyphs=glyph_dicts,
            line_regions=lines,
            glyph_components=glyphs,
            stages=stages,
            timings=timings,
        )


def segment_document(
    binary: np.ndarray,
    grayscale: np.ndarray | None = None,
    config: Mapping[str, Any] | None = None,
) -> SegmentationResult:
    """Convenience wrapper around :class:`SegmentationPipeline`."""
    return SegmentationPipeline(config).run(binary, grayscale)
