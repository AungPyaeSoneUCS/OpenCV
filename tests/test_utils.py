"""Tests for configuration, filesystem, bounding-box, and visualisation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.utils.io_utils import (
    bbox_clip,
    bbox_from_any,
    bbox_union,
    deep_merge,
    ensure_dir,
    load_image,
    load_json,
    normalize_to_uint8,
    resolve_path,
    save_image,
    save_json,
)
from src.utils.viz_utils import make_grid, side_by_side, to_bgr, to_rgb


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    override = {"a": {"c": 9}, "e": 4}
    merged = deep_merge(base, override)
    assert merged == {"a": {"b": 1, "c": 9}, "d": 3, "e": 4}
    assert base == {"a": {"b": 1, "c": 2}, "d": 3}


def test_bbox_helpers() -> None:
    assert bbox_union([[0, 0, 5, 5], [10, 10, 5, 5]]) == [0, 0, 15, 15]
    assert bbox_union([]) == [0, 0, 0, 0]
    assert bbox_clip([-2, -3, 20, 20], width=10, height=10) == [0, 0, 10, 10]
    assert bbox_from_any({"bbox": [1, 2, 3, 4]}) == [1, 2, 3, 4]
    assert bbox_from_any({"x": 1, "y": 2, "w": 3, "h": 4}) == [1, 2, 3, 4]


def test_normalize_to_uint8_constant_image() -> None:
    constant = np.full((4, 4), 17.5, dtype=np.float32)
    result = normalize_to_uint8(constant)
    assert result.dtype == np.uint8
    assert np.all(result == 17)


def test_image_and_json_roundtrip(tmp_path: Path) -> None:
    image = np.zeros((12, 10, 3), dtype=np.uint8)
    image[:, :, 1] = 200
    image_path = tmp_path / "nested" / "image.png"
    save_image(image_path, image)
    loaded = load_image(image_path)
    assert loaded.shape == image.shape
    assert np.array_equal(loaded, image)

    payload = {"မြန်မာ": [1, 2, 3], "nested": {"ok": True}}
    json_path = tmp_path / "data" / "gt.json"
    save_json(payload, json_path)
    assert load_json(json_path) == payload


def test_resolve_and_ensure_dir(tmp_path: Path) -> None:
    directory = ensure_dir(tmp_path / "a" / "b")
    assert directory.exists()
    assert resolve_path(tmp_path).is_absolute()


def test_visualisation_shapes() -> None:
    gray = np.zeros((40, 60), dtype=np.uint8)
    color = np.zeros((40, 80, 3), dtype=np.uint8)
    assert to_bgr(gray).shape == (40, 60, 3)
    assert to_rgb(color).shape == (40, 80, 3)
    comparison = side_by_side([gray, color], titles=["gray", "color"])
    assert comparison.ndim == 3 and comparison.shape[2] == 3
    grid = make_grid([gray, gray, gray], columns=2, cell_size=32)
    assert grid.ndim == 3
    assert grid.shape[0] >= 2 * 32
    assert grid.shape[1] >= 2 * 32


def test_save_image_rejects_empty(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_image(tmp_path / "empty.png", np.zeros((0, 0), dtype=np.uint8))
