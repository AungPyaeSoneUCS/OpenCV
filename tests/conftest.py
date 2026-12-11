"""Shared pytest fixtures for the Myanmar manuscript project."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.restoration.pipeline import RestorationPipeline  # noqa: E402
from src.segmentation.pipeline import SegmentationPipeline  # noqa: E402
from src.synthetic_data.generator import (  # noqa: E402
    SyntheticManuscriptGenerator,
    generate_dataset,
)
from src.utils.io_utils import deep_merge, load_config, seed_everything  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _seed() -> None:
    """Keep every test deterministic."""
    seed_everything(42)


@pytest.fixture(scope="session")
def project_config() -> dict[str, Any]:
    """A compact but full-featured configuration used by the test-suite.

    The page is large enough to contain four text lines, including several
    Pat-sint stacks, while remaining fast to process.
    """
    base = load_config()
    return deep_merge(
        base,
        {
            "project": {"seed": 42},
            "synthetic": {
                "seed": 42,
                "page": {
                    "width": 1200,
                    "height": 800,
                    "font_size": 34,
                    "line_spacing": 105,
                    "margin_top": 60,
                    "margin_left": 80,
                    "margin_right": 80,
                    "token_gap": 14,
                },
                "text": {
                    "lines": [
                        [
                            "မြန်",
                            "မာ",
                            "ရှေး",
                            "ဟောင်း",
                            "စာ",
                            "ပေ",
                            "လက်",
                            "ရာ",
                            "များ",
                        ],
                        ["က္က", "မ္မ", "န္တ", "ပ္ပ", "တ္တ", "သ္သ", "ပစ္စည်း"],
                        ["သင်္ချာ", "ပညာ", "နှင့်", "ဗေဒင်", "ကျမ်း", "များ"],
                        ["ကိ", "ကီ", "ကွ", "ကှ", "ခြ", "ငြ", "ပြ", "ဖတ်", "ရန်"],
                    ]
                },
                "degradation": {
                    "skew": {"min_angle": 3.0, "max_angle": 3.0},
                    "stains": {"count": 2},
                    "physical_damage": {
                        "insect_holes": 2,
                        "tears": 1,
                    },
                },
            },
            "restoration": {
                "illumination": {"kernel_size": 51, "gaussian_sigma": 30.0},
            },
            "segmentation": {"line": {"savgol_window": 19}},
        },
    )


@pytest.fixture(scope="session")
def synthetic_sample(project_config: dict[str, Any]) -> Any:
    """One deterministic clean/degraded sample with ground truth."""
    generator = SyntheticManuscriptGenerator(project_config, seed=42)
    return generator.generate("pytest_sample")


@pytest.fixture(scope="session")
def restored(project_config: dict[str, Any], synthetic_sample: Any) -> Any:
    """The full restoration result for the test sample."""
    return RestorationPipeline(project_config).run(synthetic_sample.degraded)


@pytest.fixture(scope="session")
def segmentation(project_config: dict[str, Any], restored: Any) -> Any:
    """The full segmentation result for the restored test sample."""
    return SegmentationPipeline(project_config).run(
        restored.binary, restored.restored_gray
    )


@pytest.fixture(scope="session")
def dataset_dir(project_config: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A two-sample synthetic dataset generated once per test session."""
    root = tmp_path_factory.mktemp("dataset")
    generate_dataset(
        root,
        count=2,
        seed=42,
        config=project_config,
        overwrite=True,
    )
    return root
