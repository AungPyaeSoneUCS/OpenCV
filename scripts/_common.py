"""Shared helpers for the command-line entry points.

The module is intentionally free of third-party side effects: it only puts the
project root on ``sys.path`` and exposes small argparse/config helpers so the
individual scripts stay readable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io_utils import load_config, setup_logging  # noqa: E402


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add ``--config``, ``--output``, ``--limit``, and ``--log-level``."""
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML file merged over configs/default_config.yaml.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/outputs"),
        help="Output directory (default: data/outputs).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most this many dataset samples.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console logging level.",
    )


def prepare(config_path: Path | None, log_level: str) -> dict[str, Any]:
    """Load the configuration and configure logging."""
    setup_logging(log_level)
    return load_config(config_path)


def reference_for_geometry(
    sample: Any,
    deskew_enabled: bool,
) -> tuple[Any, Any, str]:
    """Return ``(reference_image, reference_ink, geometry)`` for a sample.

    Deskewed pipelines are compared with the canonical page; raw pipelines with
    the rotated (sheared) page that preserves the original skew.
    """
    if deskew_enabled:
        return sample.clean, sample.clean_ink, "canonical"
    return sample.clean_skewed, sample.clean_skewed_ink, "degraded"


def numeric_summary(row: Mapping[str, Any], keys: list[str]) -> str:
    """Format selected numeric metrics for a one-line console report."""
    parts = []
    for key in keys:
        value = row.get(key)
        if isinstance(value, (int, float)):
            parts.append(f"{key}={float(value):.3f}")
    return " ".join(parts)
