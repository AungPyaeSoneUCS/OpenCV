"""Filesystem, configuration, and reproducibility helpers.

The module deliberately uses ``numpy.fromfile`` + ``cv2.imdecode`` for image IO
so that Unicode paths on Windows (common with Myanmar filenames) work reliably.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default_config.yaml"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two mappings without mutating either input.

    Args:
        base: Lower-priority mapping.
        override: Higher-priority mapping.

    Returns:
        A new recursively merged dictionary.
    """
    result: dict[str, Any] = dict(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], Mapping)
            and isinstance(value, Mapping)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the project root and expand environment vars.

    Args:
        path: Absolute path, project-relative path, or path containing ``~`` or
            environment variables.

    Returns:
        An absolute :class:`pathlib.Path`.
    """
    raw = os.path.expandvars(os.path.expanduser(str(path)))
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate.resolve()
    return (PROJECT_ROOT / candidate).resolve()


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if necessary.

    Args:
        path: Directory path.

    Returns:
        The resolved directory path.
    """
    directory = resolve_path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    return data


def load_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load and recursively validate the project configuration.

    The default YAML is always loaded first, allowing small experiment-specific
    YAML files to override only the keys they need.

    Args:
        path: Optional YAML file with overrides.
        overrides: Optional in-memory overrides (highest priority).

    Returns:
        Merged configuration dictionary.

    Raises:
        FileNotFoundError: If the default or requested config is missing.
    """
    if not DEFAULT_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Default configuration not found: {DEFAULT_CONFIG_PATH}")
    config = _read_yaml(DEFAULT_CONFIG_PATH)
    if path is not None:
        config_path = resolve_path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration not found: {config_path}")
        if config_path != DEFAULT_CONFIG_PATH.resolve():
            config = deep_merge(config, _read_yaml(config_path))
    if overrides:
        config = deep_merge(config, overrides)
    return config


def save_yaml(data: Mapping[str, Any], path: str | Path) -> Path:
    """Write a mapping to a UTF-8 YAML file.

    Args:
        data: Serializable mapping.
        path: Destination path.

    Returns:
        Destination path.
    """
    destination = resolve_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(data), handle, allow_unicode=True, sort_keys=False)
    return destination


def load_image(path: str | Path, grayscale: bool = False) -> np.ndarray:
    """Load an image from a potentially Unicode path.

    Args:
        path: Image path.
        grayscale: If true, return a 2-D ``uint8`` image.

    Returns:
        BGR image (H, W, 3) or grayscale image (H, W), both ``uint8``.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If OpenCV cannot decode the file.
    """
    image_path = resolve_path(path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    data = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(data, flag)
    if image is None:
        raise ValueError(f"OpenCV could not decode image: {image_path}")
    return image


def save_image(path: str | Path, image: np.ndarray, quality: int = 95) -> Path:
    """Save a ``uint8`` image to a potentially Unicode path.

    Args:
        path: Destination path. The extension selects the encoder.
        image: Grayscale, BGR, BGRA, or RGB-like array. Floating point arrays
            are first scaled to ``[0, 255]``.
        quality: JPEG/WebP quality in ``[0, 100]``.

    Returns:
        Resolved destination path.

    Raises:
        ValueError: If the image is empty or the extension is unsupported.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot save an empty image")
    destination = resolve_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    array = image
    if array.dtype != np.uint8:
        array = normalize_to_uint8(array)
    if array.ndim not in (2, 3):
        raise ValueError(f"Unsupported image shape: {array.shape}")
    suffix = destination.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
        raise ValueError(f"Unsupported image extension: {suffix}")
    params: list[int] = []
    if suffix in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    success, encoded = cv2.imencode(suffix, array, params)
    if not success:
        raise ValueError(f"OpenCV could not encode image: {destination}")
    encoded.tofile(str(destination))
    return destination


def normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    """Scale a floating point image to ``uint8`` while preserving constants.

    Args:
        image: Input array.

    Returns:
        ``uint8`` array. Constant arrays map to their clipped integer value.
    """
    array = np.asarray(image, dtype=np.float32)
    if array.size == 0:
        return array.astype(np.uint8)
    low = float(np.nanmin(array))
    high = float(np.nanmax(array))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.clip(np.nan_to_num(array), 0, 255).astype(np.uint8)
    return np.clip((array - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)


def save_json(data: Mapping[str, Any] | Sequence[Any], path: str | Path) -> Path:
    """Write JSON with Unicode preserved (important for Myanmar labels)."""
    destination = resolve_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    return destination


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a UTF-8 JSON object."""
    source = resolve_path(path)
    if not source.exists():
        raise FileNotFoundError(f"JSON not found: {source}")
    with source.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {source}")
    return data


def list_images(directory: str | Path) -> list[Path]:
    """Return supported image files in deterministic name order."""
    root = resolve_path(directory)
    if not root.exists():
        return []
    return sorted(
        (path for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda item: str(item).lower(),
    )


def iter_images(directory: str | Path) -> Iterator[Path]:
    """Yield supported image paths from a directory."""
    yield from list_images(directory)


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and OpenCV random generators.

    Args:
        seed: Deterministic seed shared by all generators.
    """
    random.seed(int(seed))
    np.random.seed(int(seed))
    cv2.setRNGSeed(int(seed))


def setup_logging(level: str = "INFO") -> None:
    """Configure concise console logging once."""
    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """Measure wall-clock time of a block.

    Yields:
        Dictionary that receives a ``seconds`` key on exit.
    """
    record: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield record
    finally:
        record["seconds"] = time.perf_counter() - start


def bbox_union(boxes: Iterable[Sequence[float]]) -> list[int]:
    """Return the integer axis-aligned union of ``[x, y, w, h]`` boxes."""
    box_list = [tuple(float(value) for value in box) for box in boxes]
    if not box_list:
        return [0, 0, 0, 0]
    x0 = min(box[0] for box in box_list)
    y0 = min(box[1] for box in box_list)
    x1 = max(box[0] + box[2] for box in box_list)
    y1 = max(box[1] + box[3] for box in box_list)
    return [int(round(x0)), int(round(y0)), int(round(x1 - x0)), int(round(y1 - y0))]


def bbox_clip(
    box: Sequence[float], width: int, height: int
) -> list[int]:
    """Clip an ``[x, y, w, h]`` box to an image, returning integer coordinates."""
    x, y, w, h = (float(value) for value in box)
    x0 = int(np.floor(max(0.0, x)))
    y0 = int(np.floor(max(0.0, y)))
    x1 = int(np.ceil(min(float(width), x + max(0.0, w))))
    y1 = int(np.ceil(min(float(height), y + max(0.0, h))))
    return [x0, y0, max(0, x1 - x0), max(0, y1 - y0)]


def bbox_from_any(value: Any) -> list[int]:
    """Normalise a box from a mapping, list, object, or Numpy array.

    Accepted keys/attributes: ``bbox``, ``box``, or explicit ``x/y/w/h``.
    """
    if isinstance(value, Mapping):
        if "bbox" in value:
            return [int(round(float(item))) for item in value["bbox"][:4]]
        if "box" in value:
            return [int(round(float(item))) for item in value["box"][:4]]
        return [
            int(round(float(value["x"]))),
            int(round(float(value["y"]))),
            int(round(float(value["w"]))),
            int(round(float(value["h"]))),
        ]
    if hasattr(value, "bbox"):
        return [int(round(float(item))) for item in getattr(value, "bbox")[:4]]
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size < 4:
        raise ValueError(f"Cannot interpret bounding box: {value!r}")
    return [int(round(item)) for item in array[:4]]
