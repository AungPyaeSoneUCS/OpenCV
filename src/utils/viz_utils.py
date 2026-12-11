"""Visualisation helpers for thesis figures and interactive inspection."""

from __future__ import annotations

import io
from typing import Any, Iterable, Mapping, Sequence

import cv2
import matplotlib
import numpy as np

from src.utils.io_utils import bbox_from_any, save_image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be selected first)


ZONE_COLORS: dict[str, tuple[int, int, int]] = {
    "upper": (60, 70, 235),     # BGR: red-ish
    "middle": (70, 190, 70),    # green
    "core": (70, 190, 70),
    "lower": (235, 150, 40),    # blue-ish
    "mixed": (190, 90, 190),
}

ROLE_COLORS: dict[str, tuple[int, int, int]] = {
    "base": (40, 200, 40),
    "upper_mark": (50, 60, 235),
    "lower_mark": (235, 145, 40),
    "stacked_consonant": (220, 40, 220),
    "unknown": (160, 160, 160),
}


def to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert grayscale or BGR input to a writable 3-channel BGR image."""
    array = np.asarray(image)
    if array.ndim == 2:
        array = cv2.cvtColor(_as_uint8(array), cv2.COLOR_GRAY2BGR)
    elif array.ndim == 3 and array.shape[2] == 1:
        array = cv2.cvtColor(array[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif array.ndim == 3 and array.shape[2] == 4:
        array = cv2.cvtColor(array, cv2.COLOR_BGRA2BGR)
    elif array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Unsupported image shape for visualisation: {array.shape}")
    return np.ascontiguousarray(_as_uint8(array).copy())


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert BGR/grayscale input to RGB for Streamlit/Matplotlib display."""
    bgr = to_bgr(image)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _as_uint8(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.dtype == np.uint8:
        return array
    array = np.nan_to_num(array.astype(np.float32))
    low, high = float(array.min()), float(array.max())
    if high <= low:
        return np.clip(array, 0, 255).astype(np.uint8)
    if low >= 0.0 and high <= 255.0:
        return np.clip(array, 0, 255).astype(np.uint8)
    return np.clip((array - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)


def _draw_box(
    image: np.ndarray,
    box: Sequence[float],
    color: tuple[int, int, int],
    thickness: int = 2,
    label: str | None = None,
) -> None:
    x, y, w, h = bbox_from_any(box)
    height, width = image.shape[:2]
    if w <= 0 or h <= 0:
        return
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width - 1, x + w), min(height - 1, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    cv2.rectangle(image, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)
    if label:
        font_scale = 0.38 if height > 1000 else 0.32
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        top = max(0, y0 - text_h - baseline - 2)
        right = min(width - 1, x0 + text_w + 5)
        cv2.rectangle(image, (x0, top), (right, y0), color, -1)
        cv2.putText(
            image,
            label,
            (x0 + 2, y0 - baseline - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def draw_boxes(
    image: np.ndarray,
    boxes: Iterable[Any],
    color: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
    labels: Sequence[str] | None = None,
    label_prefix: str = "",
) -> np.ndarray:
    """Draw axis-aligned boxes on a copy of an image.

    Args:
        image: Grayscale or BGR image.
        boxes: Objects/dicts/lists containing ``[x, y, w, h]``.
        color: BGR colour.
        thickness: Line thickness.
        labels: Optional labels, one per box.
        label_prefix: Prefix appended before labels.

    Returns:
        BGR overlay image.
    """
    canvas = to_bgr(image)
    box_list = list(boxes)
    for index, box in enumerate(box_list):
        label = None
        if labels is not None and index < len(labels):
            label = f"{label_prefix}{labels[index]}"
        _draw_box(canvas, bbox_from_any(box), color, thickness, label)
    return canvas


def overlay_lines(
    image: np.ndarray,
    lines: Iterable[Any],
    color: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
    show_ids: bool = True,
) -> np.ndarray:
    """Overlay segmented text-line bounding boxes."""
    canvas = to_bgr(image)
    for index, line in enumerate(lines):
        box = bbox_from_any(line)
        _draw_box(canvas, box, color, thickness, f"L{index}" if show_ids else None)
    return canvas


def _get_mapping_or_attr(item: Any, key: str) -> Any:
    if isinstance(item, Mapping):
        return item.get(key)
    return getattr(item, key, None)


def _zone_boxes(line: Any) -> dict[str, list[int]]:
    zones = _get_mapping_or_attr(line, "zones")
    if zones is None:
        return {}
    result: dict[str, list[int]] = {}
    if isinstance(zones, Mapping):
        for key, value in zones.items():
            if key in {"upper", "middle", "core", "lower"}:
                try:
                    result["middle" if key == "core" else key] = bbox_from_any(value)
                except (ValueError, KeyError, TypeError):
                    continue
    else:
        for key in ("upper", "middle", "core", "lower"):
            value = getattr(zones, key, None)
            if value is not None:
                try:
                    result["middle" if key == "core" else key] = bbox_from_any(value)
                except (ValueError, KeyError, TypeError):
                    continue
    return result


def overlay_zones(
    image: np.ndarray,
    line: Any,
    alpha: float = 0.16,
    thickness: int = 1,
) -> np.ndarray:
    """Draw the Myanmar upper/middle/lower zone bands for one text line."""
    canvas = to_bgr(image)
    zones = _zone_boxes(line)
    if not zones:
        return canvas
    overlay = canvas.copy()
    for zone_name, box in zones.items():
        color = ZONE_COLORS.get(zone_name, (200, 200, 200))
        x, y, w, h = box
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    canvas = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0)
    for zone_name, box in zones.items():
        color = ZONE_COLORS.get(zone_name, (200, 200, 200))
        _draw_box(canvas, box, color, thickness, zone_name)
    return canvas


def overlay_glyphs(
    image: np.ndarray,
    glyphs: Iterable[Any],
    draw_ids: bool = False,
    thickness: int = 1,
    color_by_zone: bool = True,
) -> np.ndarray:
    """Draw character/component boxes coloured by detected role or zone."""
    canvas = to_bgr(image)
    for index, glyph in enumerate(glyphs):
        role = str(_get_mapping_or_attr(glyph, "role") or "unknown")
        zone = str(_get_mapping_or_attr(glyph, "zone") or "unknown")
        if color_by_zone and zone in ZONE_COLORS:
            color = ZONE_COLORS[zone]
        else:
            color = ROLE_COLORS.get(role, ROLE_COLORS["unknown"])
        label = f"G{index}" if draw_ids else None
        _draw_box(canvas, bbox_from_any(glyph), color, thickness, label)
    return canvas


def overlay_clusters(
    image: np.ndarray,
    clusters: Iterable[Any],
    draw_ids: bool = True,
    thickness: int = 2,
) -> np.ndarray:
    """Draw syllable-cluster grouping boxes in a distinct colour."""
    canvas = to_bgr(image)
    for index, cluster in enumerate(clusters):
        _draw_box(
            canvas,
            bbox_from_any(cluster),
            (255, 140, 0),
            thickness,
            f"S{index}" if draw_ids else None,
        )
    return canvas


def add_caption(image: np.ndarray, caption: str, height: int = 32) -> np.ndarray:
    """Add a white caption bar above an image."""
    canvas = to_bgr(image)
    bar = np.full((height, canvas.shape[1], 3), 250, dtype=np.uint8)
    font_scale = max(0.42, min(0.7, canvas.shape[1] / 1400.0))
    (text_w, text_h), baseline = cv2.getTextSize(
        caption, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
    )
    x = max(6, (canvas.shape[1] - text_w) // 2)
    y = max(text_h + 2, (height + text_h) // 2 - 2)
    cv2.putText(
        bar,
        caption,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([bar, canvas])


def resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
    """Resize an image to a target height while preserving aspect ratio."""
    canvas = to_bgr(image)
    if canvas.shape[0] == height:
        return canvas
    scale = height / float(canvas.shape[0])
    width = max(1, int(round(canvas.shape[1] * scale)))
    return cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)


def side_by_side(
    images: Sequence[np.ndarray],
    titles: Sequence[str] | None = None,
    gap: int = 10,
    target_height: int | None = None,
) -> np.ndarray:
    """Compose a horizontal comparison figure with optional captions."""
    if not images:
        raise ValueError("At least one image is required")
    height = target_height or max(to_bgr(image).shape[0] for image in images)
    panels = []
    for index, image in enumerate(images):
        panel = resize_to_height(image, height)
        if titles is not None and index < len(titles):
            panel = add_caption(panel, titles[index])
        panels.append(panel)
    max_height = max(panel.shape[0] for panel in panels)
    padded = []
    for panel in panels:
        if panel.shape[0] < max_height:
            pad = np.full(
                (max_height - panel.shape[0], panel.shape[1], 3), 255, np.uint8
            )
            panel = np.vstack([panel, pad])
        padded.append(panel)
        padded.append(np.full((max_height, gap, 3), 255, np.uint8))
    return np.hstack(padded[:-1])


def make_grid(
    images: Sequence[np.ndarray],
    columns: int = 4,
    cell_size: int = 120,
    gap: int = 8,
    captions: Sequence[str] | None = None,
) -> np.ndarray:
    """Arrange arbitrary-size images in a labelled grid (useful for glyph crops)."""
    if not images:
        return np.full((cell_size, cell_size, 3), 255, np.uint8)
    panels: list[np.ndarray] = []
    for index, image in enumerate(images):
        canvas = to_bgr(image)
        h, w = canvas.shape[:2]
        scale = min(cell_size / max(1, h), cell_size / max(1, w))
        resized = cv2.resize(
            canvas,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        cell = np.full((cell_size, cell_size, 3), 255, np.uint8)
        y = (cell_size - resized.shape[0]) // 2
        x = (cell_size - resized.shape[1]) // 2
        cell[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        if captions is not None and index < len(captions):
            cv2.putText(
                cell,
                captions[index][:18],
                (3, cell_size - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (40, 40, 40),
                1,
                cv2.LINE_AA,
            )
        panels.append(cell)
    rows: list[np.ndarray] = []
    for start in range(0, len(panels), columns):
        row = panels[start : start + columns]
        while len(row) < columns:
            row.append(np.full((cell_size, cell_size, 3), 255, np.uint8))
        rows.append(np.hstack([panel for panel in row]))
    width = max(row.shape[1] for row in rows)
    normalised = []
    for row in rows:
        if row.shape[1] < width:
            row = np.hstack(
                [row, np.full((row.shape[0], width - row.shape[1], 3), 255, np.uint8)]
            )
        normalised.append(row)
    if len(normalised) == 1:
        return normalised[0]
    separated = []
    for row in normalised:
        separated.extend([row, np.full((gap, width, 3), 255, np.uint8)])
    return np.vstack(separated[:-1])


def save_comparison(
    path: str,
    images: Sequence[np.ndarray],
    titles: Sequence[str] | None = None,
    target_height: int | None = None,
) -> str:
    """Create and save a side-by-side comparison figure."""
    figure = side_by_side(images, titles=titles, target_height=target_height)
    return str(save_image(path, figure))


def plot_projection(
    profile: np.ndarray,
    title: str = "Horizontal projection profile",
    threshold: float | None = None,
    figsize: tuple[float, float] = (7.0, 2.8),
) -> np.ndarray:
    """Render a projection profile as a BGR figure for reports/UI."""
    figure, axis = plt.subplots(figsize=figsize, dpi=130)
    rows = np.arange(len(profile))
    axis.plot(profile, rows, color="#1f4e79", linewidth=1.1)
    axis.fill_betweenx(rows, 0, profile, color="#9dc3e6", alpha=0.38)
    if threshold is not None:
        axis.axvline(threshold, color="#c00000", linestyle="--", linewidth=0.9,
                     label="threshold")
        axis.legend(loc="lower right", fontsize=7)
    axis.invert_yaxis()
    axis.set_xlabel("Foreground pixels")
    axis.set_ylabel("Row")
    axis.set_title(title, fontsize=10)
    axis.grid(alpha=0.18, linewidth=0.5)
    figure.tight_layout()
    return _figure_to_bgr(figure)


def _figure_to_bgr(figure: plt.Figure) -> np.ndarray:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=figure.dpi, bbox_inches="tight")
    plt.close(figure)
    buffer.seek(0)
    data = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Could not convert Matplotlib figure to image")
    return image
