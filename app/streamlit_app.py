"""Interactive Streamlit defence application.

Run from the project root::

    streamlit run app/streamlit_app.py

The app is organised as five tabs: original vs restored, Otsu vs Sauvola,
line/three-zone overlay, character/Pat-sint boxes, and exported glyphs with the
full metric report. Every processing parameter mirrors the YAML configuration,
so the interactive results are identical to the CLI results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.evaluation.restoration_metrics import (
    binarization_fmeasure,
    evaluate_restoration,
    pseudo_fmeasure,
)
from src.evaluation.segmentation_metrics import evaluate_segmentation
from src.restoration.binarization import binarize
from src.restoration.pipeline import RestorationPipeline
from src.segmentation.pipeline import SegmentationPipeline
from src.synthetic_data.generator import generate_dataset
from src.utils.io_utils import (
    deep_merge,
    load_config,
    load_image,
    load_json,
    resolve_path,
)
from src.utils.viz_utils import (
    make_grid,
    overlay_clusters,
    overlay_glyphs,
    overlay_lines,
    overlay_zones,
    to_bgr,
    to_rgb,
)

st.set_page_config(
    page_title="Myanmar Manuscript Restoration & Segmentation",
    page_icon="📜",
    layout="wide",
)

DEFAULT_DATASET = "data/synthetic"
DATA_OUTPUT = "data/outputs/app"


# ---------------------------------------------------------------------------
# Cached data access and processing
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def discover_samples(dataset_dir: str) -> list[str]:
    """Return sample ids that contain a degraded page, in name order."""
    root = Path(dataset_dir)
    if not root.exists():
        return []
    return sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and (path / "degraded.png").exists()
    )


@st.cache_data(show_spinner=False)
def load_sample_bundle(dataset_dir: str, sample_id: str) -> dict[str, Any] | None:
    """Load one sample and its ground truth from disk."""
    root = Path(dataset_dir) / sample_id
    try:
        return {
            "sample_id": sample_id,
            "degraded_bytes": (root / "degraded.png").read_bytes(),
            "clean": load_image(root / "clean.png", grayscale=False),
            "clean_ink": load_image(root / "clean_ink.png", grayscale=True),
            "clean_skewed": load_image(root / "clean_skewed.png", grayscale=False),
            "clean_skewed_ink": load_image(
                root / "clean_skewed_ink.png", grayscale=True
            ),
            "ground_truth": load_json(root / "gt.json"),
            "metadata": load_json(root / "metadata.json")
            if (root / "metadata.json").exists()
            else {},
        }
    except FileNotFoundError:
        return None


def _decode_image(data: bytes) -> np.ndarray:
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file could not be decoded as an image.")
    return image


@st.cache_data(show_spinner="Running restoration and segmentation…", max_entries=8)
def analyse(image_bytes: bytes, overrides_json: str) -> dict[str, Any]:
    """Run both pipelines and build every overlay used by the tabs."""
    image = _decode_image(image_bytes)
    overrides = json.loads(overrides_json)
    config = deep_merge(load_config(), overrides)
    restoration = RestorationPipeline(config).run(image)
    segmentation = SegmentationPipeline(config).run(
        restoration.binary, restoration.restored_gray
    )

    binary_cfg = dict(config.get("restoration", {}).get("binarization", {}))
    otsu = binarize(restoration.deskewed, deep_merge(binary_cfg, {"method": "otsu"}))
    sauvola = binarize(
        restoration.deskewed, deep_merge(binary_cfg, {"method": "sauvola"})
    )

    line_overlay = overlay_lines(
        restoration.binary, segmentation.line_regions, show_ids=True
    )
    zone_overlay = to_bgr(restoration.binary)
    for line in segmentation.line_regions:
        zone_overlay = overlay_zones(zone_overlay, line, alpha=0.12, thickness=1)
    glyph_overlay = overlay_glyphs(
        restoration.binary, segmentation.glyphs, color_by_zone=True
    )
    cluster_overlay = overlay_clusters(
        restoration.binary, segmentation.clusters, draw_ids=True
    )
    patsint_glyphs = [
        glyph
        for glyph in segmentation.glyphs
        if glyph.get("split_method") == "patsint"
    ]
    patsint_overlay = overlay_glyphs(
        restoration.binary, patsint_glyphs, color_by_zone=False, thickness=2
    )
    return {
        "restoration": restoration,
        "segmentation": segmentation,
        "otsu": otsu,
        "sauvola": sauvola,
        "line_overlay": line_overlay,
        "zone_overlay": zone_overlay,
        "glyph_overlay": glyph_overlay,
        "cluster_overlay": cluster_overlay,
        "patsint_overlay": patsint_overlay,
    }


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
def _settings_sidebar(config: dict[str, Any]) -> dict[str, Any]:
    st.sidebar.header("Data")
    dataset_dir = st.sidebar.text_input("Dataset directory", DEFAULT_DATASET)
    upload = st.sidebar.file_uploader(
        "…or upload a manuscript page",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
    )
    sample_ids = discover_samples(dataset_dir)
    sample_id = None
    if sample_ids and upload is None:
        sample_id = st.sidebar.selectbox("Synthetic sample", sample_ids)
    if not sample_ids and upload is None:
        st.sidebar.info(
            "No synthetic samples found. Generate one below or point the "
            "directory at an existing dataset."
        )
        if st.sidebar.button("Generate one demo sample"):
            generate_dataset(
                dataset_dir,
                count=1,
                seed=int(config.get("project", {}).get("seed", 42)),
                config=config,
                overwrite=False,
            )
            discover_samples.clear()
            st.rerun()

    st.sidebar.header("Restoration")
    illumination = st.sidebar.checkbox("Illumination correction", value=True)
    clahe = st.sidebar.checkbox("CLAHE contrast enhancement", value=False)
    inpainting = st.sidebar.checkbox("Damage inpainting", value=True)
    deskew = st.sidebar.checkbox("Deskew", value=True)
    method = st.sidebar.selectbox(
        "Binarisation method",
        ["sauvola", "niblack", "wolf", "otsu"],
        index=0,
    )
    cleanup = st.sidebar.checkbox("Binary cleanup", value=True)

    st.sidebar.header("Segmentation")
    line = st.sidebar.checkbox("Text-line detection", value=True)
    zones = st.sidebar.checkbox("Three-zone geometry", value=True)
    components = st.sidebar.checkbox("Connected components", value=True)
    horizontal_split = st.sidebar.checkbox("Touching-glyph splitting", value=True)
    patsint = st.sidebar.checkbox("Pat-sint splitting", value=True)
    clustering = st.sidebar.checkbox("Syllable clustering", value=True)

    overrides = {
        "restoration": {
            "illumination": {
                "enabled": illumination,
                "clahe": {"enabled": clahe},
            },
            "inpainting": {"enabled": inpainting},
            "deskew": {"enabled": deskew},
            "binarization": {
                "method": method,
                "cleanup": {"enabled": cleanup},
            },
        },
        "segmentation": {
            "line": {"enabled": line},
            "zones": {"enabled": zones},
            "components": {
                "enabled": components,
                "horizontal_split": {"enabled": horizontal_split},
            },
            "patsint": {"enabled": patsint},
            "clustering": {"enabled": clustering},
        },
    }
    return {
        "dataset_dir": dataset_dir,
        "sample_id": sample_id,
        "upload": upload,
        "overrides": overrides,
        "deskew": deskew,
    }


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def _image_panel(image: np.ndarray, caption: str) -> None:
    st.image(to_rgb(image), caption=caption, use_container_width=True)


def _show_metrics(title: str, metrics: dict[str, Any]) -> None:
    st.subheader(title)
    rows = []
    for key, value in metrics.items():
        if isinstance(value, dict):
            for inner_key, inner_value in value.items():
                if isinstance(inner_value, (int, float)):
                    rows.append({"metric": f"{key}.{inner_key}", "value": float(inner_value)})
        elif isinstance(value, (int, float)):
            rows.append({"metric": key, "value": float(value)})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info("No numeric metrics available.")


def _glyph_crops(
    image: np.ndarray,
    glyphs: list[dict[str, Any]],
    limit: int,
    columns: int,
) -> np.ndarray:
    canvas = to_bgr(image)
    height, width = canvas.shape[:2]
    crops: list[np.ndarray] = []
    captions: list[str] = []
    for glyph in glyphs[:limit]:
        x, y, w, h = (int(value) for value in glyph["bbox"])
        x0, y0 = max(0, x - 2), max(0, y - 2)
        x1, y1 = min(width, x + w + 2), min(height, y + h + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        crops.append(canvas[y0:y1, x0:x1])
        captions.append(f"{glyph['role'][:3]} {glyph['zone'][:3]}")
    return make_grid(
        crops,
        columns=max(1, int(columns)),
        cell_size=84,
        gap=6,
        captions=captions,
    )


def _zone_table(segmentation: Any) -> pd.DataFrame:
    rows = []
    for line in segmentation.lines:
        zones = line.get("zones", {})
        rows.append(
            {
                "line": line["line_id"],
                "bbox": tuple(line["bbox"]),
                "baseline": line.get("baseline", 0),
                "upper_h": zones.get("upper", [0, 0, 0, 0])[3],
                "middle_h": zones.get("middle", [0, 0, 0, 0])[3],
                "lower_h": zones.get("lower", [0, 0, 0, 0])[3],
            }
        )
    return pd.DataFrame(rows)


def _role_table(segmentation: Any) -> pd.DataFrame:
    if not segmentation.glyphs:
        return pd.DataFrame(columns=["role", "zone", "count"])
    frame = pd.DataFrame(segmentation.glyphs)
    table = (
        frame.groupby(["role", "zone"])
        .size()
        .reset_index(name="count")
        .sort_values(["role", "zone"])
    )
    return table


def _segment_metrics(
    analysis: dict[str, Any],
    bundle: dict[str, Any] | None,
    deskew_enabled: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if bundle is None or not bundle.get("ground_truth"):
        return None, None
    reference = bundle["clean"] if deskew_enabled else bundle["clean_skewed"]
    reference_ink = (
        bundle["clean_ink"] if deskew_enabled else bundle["clean_skewed_ink"]
    )
    restoration_metrics = evaluate_restoration(
        reference,
        analysis["restoration"].restored_gray,
        reference_ink,
        analysis["restoration"].binary,
    )
    segmentation_metrics = evaluate_segmentation(
        analysis["segmentation"],
        bundle["ground_truth"],
        geometry="auto",
        was_deskewed=deskew_enabled,
    )
    return restoration_metrics, segmentation_metrics


def _binarization_rows(
    analysis: dict[str, Any],
    bundle: dict[str, Any] | None,
    deskew_enabled: bool,
) -> pd.DataFrame:
    rows = []
    reference_ink = None
    if bundle is not None:
        reference_ink = (
            bundle["clean_ink"] if deskew_enabled else bundle["clean_skewed_ink"]
        )
    for name in ("otsu", "sauvola"):
        result = analysis[name]
        row: dict[str, Any] = {
            "method": name,
            "foreground_ratio": result.foreground_ratio,
            "removed_components": result.removed_components,
        }
        if reference_ink is not None:
            fm = binarization_fmeasure(result.binary, reference_ink)
            row.update(
                {
                    "precision": fm["precision"],
                    "recall": fm["recall"],
                    "fm": fm["fmeasure"],
                    "pseudo_fm": pseudo_fmeasure(result.binary, reference_ink),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def main() -> None:
    """Render the Streamlit application."""
    config = load_config()
    settings = _settings_sidebar(config)
    overrides_json = json.dumps(settings["overrides"], sort_keys=True)

    upload = settings["upload"]
    bundle: dict[str, Any] | None = None
    image_bytes: bytes | None = None
    source_name = "upload"

    if upload is not None:
        image_bytes = upload.getvalue()
        source_name = Path(upload.name).stem
    elif settings["sample_id"]:
        bundle = load_sample_bundle(settings["dataset_dir"], settings["sample_id"])
        if bundle is not None:
            image_bytes = bundle["degraded_bytes"]
            source_name = settings["sample_id"]

    if image_bytes is None:
        st.title("Myanmar Manuscript Restoration & Stacked-Character Segmentation")
        st.info(
            "Select a synthetic sample in the sidebar, upload a manuscript image, "
            "or generate a demo sample. The project README contains the full "
            "reproduction commands."
        )
        return

    st.title("Myanmar Manuscript Restoration & Stacked-Character Segmentation")
    st.caption(
        "Hybrid OpenCV pipeline for degraded Myanmar historical manuscripts. "
        f"Source: **{source_name}**"
    )
    analysis = analyse(image_bytes, overrides_json)
    restoration = analysis["restoration"]
    segmentation = analysis["segmentation"]
    restoration_metrics, segmentation_metrics = _segment_metrics(
        analysis, bundle, bool(settings["deskew"])
    )

    tabs = st.tabs(
        [
            "Original vs Restored",
            "Otsu vs Sauvola",
            "Lines & 3 Zones",
            "Characters & Pat-sint",
            "Glyphs & Metrics",
        ]
    )

    with tabs[0]:
        st.subheader("Original degraded page vs restored page")
        left, middle, right = st.columns(3)
        with left:
            _image_panel(restoration.original, "Original (degraded input)")
        with middle:
            _image_panel(restoration.restored_gray, "Restored grayscale")
        with right:
            _image_panel(restoration.binary, "Restored binary ink map")
        if bundle is not None:
            reference = bundle["clean"] if settings["deskew"] else bundle["clean_skewed"]
            st.subheader("Clean reference (ground truth)")
            _image_panel(reference, "Clean synthetic page used for scoring")
        if restoration_metrics is not None:
            _show_metrics("Restoration metrics", restoration_metrics)
        else:
            st.info("Ground-truth metrics are available for synthetic samples only.")

    with tabs[1]:
        st.subheader("Global Otsu vs adaptive Sauvola on the restored page")
        left, right = st.columns(2)
        with left:
            _image_panel(analysis["otsu"].binary, "Otsu (global threshold)")
        with right:
            _image_panel(analysis["sauvola"].binary, "Sauvola (adaptive threshold)")
        st.dataframe(
            _binarization_rows(analysis, bundle, bool(settings["deskew"])),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Both methods receive the same restored grayscale page, isolating the "
            "binarisation method. The ablation report additionally compares raw "
            "Otsu/Sauvola without illumination correction."
        )

    with tabs[2]:
        st.subheader("Detected text lines")
        left, right = st.columns(2)
        with left:
            _image_panel(analysis["line_overlay"], "Line boxes")
        with right:
            _image_panel(analysis["zone_overlay"], "Upper / middle / lower zones")
        st.dataframe(
            _zone_table(segmentation),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            f"Detected {len(segmentation.lines)} lines. Zones are estimated from "
            "the row-density profile and the Myanmar core-band geometry."
        )

    with tabs[3]:
        st.subheader("Characters, syllable clusters, and Pat-sint splits")
        left, right = st.columns(2)
        with left:
            _image_panel(analysis["glyph_overlay"], "Glyph boxes coloured by zone")
        with right:
            _image_panel(
                analysis["patsint_overlay"],
                "Pat-sint split parts (stacked consonants)",
            )
        st.dataframe(_role_table(segmentation), hide_index=True, use_container_width=True)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "lines": len(segmentation.lines),
                        "glyphs": len(segmentation.glyphs),
                        "clusters": len(segmentation.clusters),
                        "patsint_splits": sum(
                            1
                            for glyph in segmentation.glyphs
                            if glyph.get("split_method") == "patsint"
                        ),
                        "horizontal_splits": sum(
                            1
                            for glyph in segmentation.glyphs
                            if glyph.get("split_method") == "vertical_valley"
                        ),
                    }
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.subheader("Syllable clusters")
        _image_panel(analysis["cluster_overlay"], "Grouped syllable clusters")

    with tabs[4]:
        st.subheader("Exported glyph crops")
        max_glyphs = st.slider(
            "Maximum glyphs in grid", min_value=12, max_value=240, value=96, step=12
        )
        columns = int(config.get("app", {}).get("glyph_grid_columns", 8))
        grid = _glyph_crops(
            restoration.restored_gray,
            segmentation.glyphs,
            limit=max_glyphs,
            columns=columns,
        )
        st.image(to_rgb(grid), use_container_width=True)
        if st.button("Export glyph crops to disk"):
            destination = resolve_path(DATA_OUTPUT) / source_name / "glyphs"
            manifest = segmentation.export_glyphs(
                destination,
                image=restoration.restored_gray,
                export_clusters=True,
            )
            st.success(f"Exported {len(manifest)} glyph crops to {destination}")

        st.subheader("Metric report")
        if restoration_metrics is not None:
            _show_metrics("Restoration", restoration_metrics)
        if segmentation_metrics is not None:
            flat = segmentation_metrics["summary"]
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "category": category,
                            "F1@0.50": flat.get(f"{category}_f1@0.50", 0.0),
                            "F1@0.75": flat.get(f"{category}_f1@0.75", 0.0),
                            "precision@0.50": flat.get(
                                f"{category}_precision@0.50", 0.0
                            ),
                            "recall@0.50": flat.get(f"{category}_recall@0.50", 0.0),
                            "over-segmentation": flat.get(
                                f"{category}_over_segmentation_rate", 0.0
                            ),
                            "under-segmentation": flat.get(
                                f"{category}_under_segmentation_rate", 0.0
                            ),
                        }
                        for category in ("lines", "clusters", "glyphs")
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        elif bundle is None:
            st.info(
                "Upload an image to inspect the pipeline; export a synthetic "
                "dataset to obtain ground-truth metrics."
            )
        else:
            st.warning("Ground-truth annotations are missing for this sample.")


if __name__ == "__main__":
    main()
