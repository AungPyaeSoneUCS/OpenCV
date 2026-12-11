# Hybrid OpenCV-Based Image Restoration and Stacked-Character Segmentation for Degraded Myanmar Historical Manuscripts

A reproducible Master's-level computer-vision project for restoring degraded Myanmar
manuscript pages and segmenting their text lines, three-zone geometry, characters,
Pat-sint (stacked-consonant) pieces, and structured syllable clusters.

The project is deliberately **end-to-end and deterministic**:

1. generate a synthetic benchmark with exact ground truth,
2. restore the page (illumination, damage inpainting, deskew, binarisation),
3. segment lines, zones, glyph components, Pat-sint stacks, and syllable clusters,
4. score restoration and segmentation with formal metrics,
5. compare raw baselines against the full hybrid pipeline,
6. inspect every stage interactively in a five-tab Streamlit application.

Every parameter lives in [`configs/default_config.yaml`](configs/default_config.yaml);
nothing is hidden in code. The default random seed is **42**, and synthetic samples
`i` use `seed + i` so every table can be regenerated exactly.

---

## Table of contents

- [Highlights](#highlights)
- [Example results](#example-results)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Myanmar font setup](#myanmar-font-setup)
- [Quick start](#quick-start)
- [Command-line reference](#command-line-reference)
- [How the pipeline works](#how-the-pipeline-works)
- [Dataset format](#dataset-format)
- [Configuration and ablation switches](#configuration-and-ablation-switches)
- [Evaluation protocol](#evaluation-protocol)
- [Streamlit defence application](#streamlit-defence-application)
- [Tests](#tests)
- [Reproducibility](#reproducibility)
- [Results and discussion](#results-and-discussion)
- [Limitations and honest notes](#limitations-and-honest-notes)
- [Troubleshooting](#troubleshooting)
- [License and font attribution](#license-and-font-attribution)

---

## Highlights

- **Correct Myanmar shaping.** Synthetic pages are typeset with HarfBuzz + FreeType so
  Pat-sint stacks, Kinzi, medials, and vowel signs are shaped as real Myanmar text rather
  than concatenated isolated glyphs. Pillow is retained only as a visual fallback.
- **Four independently switchable restoration stages**: illumination correction, damage
  detection/inpainting, hybrid deskew, and adaptive binarisation.
- **Myanmar-aware segmentation**:
  - horizontal-projection line detection with sparse upper-mark merging,
  - three-zone line geometry (`upper`, `middle`, `lower`),
  - connected-component analysis with artifact cleanup,
  - vertical-valley splitting of touching glyphs,
  - conservative Pat-sint splitting validated by lower-part shape,
  - syllable-cluster grouping by horizontal proximity and vertical overlap.
- **Formal evaluation**: PSNR, SSIM, FM, pseudo-FM, DRD, IoU@0.50/@0.75, precision,
  recall, F1, and over-/under-segmentation rates for lines, clusters, and glyphs.
- **Three-variant ablation**: `Raw + Otsu + CCA`, `Raw + Sauvola + CCA`, and the full
  proposed hybrid.
- **Defence-ready Streamlit app** with the required five tabs and glyph export.
- **66 passing tests** covering utilities, generation, restoration, segmentation,
  metrics, dataset evaluation, ablation, and every entry point.

---

## Example results

The following numbers come from a fresh run on **4 synthetic pages at the production
resolution (1800 × 1250, seed 42)**. They are illustrative; re-running the commands below
reproduces them deterministically on the same software stack.

Full hybrid restoration (mean over 4 pages):

| Metric | Value |
|---|---:|
| PSNR | **20.25 dB** |
| SSIM | **0.847** |
| FM | **0.903** |
| Pseudo-FM | **0.987** |
| DRD | **0.137** |

Full hybrid segmentation (mean over 4 pages):

| Category | F1@0.50 | F1@0.75 |
|---|---:|---:|
| Lines | **0.879** | 0.814 |
| Syllable clusters | **0.920** | 0.853 |
| Glyph components | **0.738** | 0.592 |

Ablation (same 4 pages):

| Variant | PSNR | SSIM | FM | Pseudo-FM | DRD | Line F1 | Cluster F1 | Glyph F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw + Otsu + CCA | 13.95 | 0.844 | 0.114 | 0.169 | 0.275 | 0.000 | 0.000 | 0.000 |
| Raw + Sauvola + CCA | 13.95 | 0.844 | 0.837 | 0.896 | 0.111 | 0.440 | 0.586 | 0.742 |
| **Proposed Hybrid** | **20.25** | **0.847** | **0.903** | **0.987** | 0.137 | **0.879** | **0.920** | 0.738 |

> **Why does raw Otsu score zero segmentation here?** The synthetic pages contain strong
> illumination gradients. A single global Otsu threshold labels large background regions
> as ink (foreground ratio ≈ 0.42), so artifact cleanup removes the real text together
> with the noise. This is an intentional, honest baseline weakness and exactly why
> illumination correction plus adaptive binarisation matters.
>
> **Why is glyph F1 not dramatically higher?** Ground-truth glyphs are typographic
> clusters produced by HarfBuzz, whereas the segmenter returns connected components and
> deliberately split Pat-sint pieces. The mapping is often one-to-many, so a correct split
> can lower component-level IoU even though the line and syllable-cluster structure is
> substantially better. See [Limitations](#limitations-and-honest-notes).

---

## Project structure

```text
myanmar-manuscript-cv/
├── configs/
│   └── default_config.yaml        # every parameter and the ablation variants
├── assets/
│   └── fonts/                     # place Pyidaungsu-Regular.ttf here
├── data/
│   ├── raw/                       # optional real manuscript images
│   ├── synthetic/                 # generated benchmark (gitignored samples)
│   └── outputs/                   # reports, overlays, glyph crops
├── src/
│   ├── utils/
│   │   ├── io_utils.py            # config, Unicode-safe image IO, bboxes, seeding
│   │   └── viz_utils.py           # overlays, grids, comparisons, profile plots
│   ├── synthetic_data/
│   │   ├── typography.py          # HarfBuzz/FreeType shaping and rendering
│   │   └── generator.py           # clean page, degradation, ground truth, dataset
│   ├── restoration/
│   │   ├── preprocessing.py       # illumination normalisation and CLAHE
│   │   ├── inpainting.py          # damage/stain detection and inpainting
│   │   ├── deskew.py              # hybrid Hough + projection deskew
│   │   ├── binarization.py        # Sauvola, Niblack, Wolf, Otsu, cleanup
│   │   └── pipeline.py            # configurable restoration orchestration
│   ├── segmentation/
│   │   ├── line_segmenter.py      # projection profile and artifact cleanup
│   │   ├── zone_analyzer.py       # upper/middle/lower Myanmar zones
│   │   ├── component_analyzer.py  # CCA and touching-glyph splitting
│   │   ├── patsint_splitter.py    # stacked-consonant splitting
│   │   ├── clusterer.py           # structured syllable grouping
│   │   └── pipeline.py            # segmentation orchestration and export
│   └── evaluation/
│       ├── restoration_metrics.py # PSNR, SSIM, FM, pseudo-FM, DRD
│       ├── segmentation_metrics.py# IoU matching and object-level metrics
│       ├── manuscript_evaluator.py# dataset-level orchestration and reports
│       └── ablation_runner.py     # three-variant ablation and delta tables
├── app/
│   └── streamlit_app.py           # five-tab defence application
├── scripts/
│   ├── generate_dataset.py
│   ├── run_restoration.py
│   ├── run_segmentation.py
│   ├── evaluate.py
│   ├── run_ablation.py
│   ├── run_pipeline.py
│   └── _common.py
├── tests/                         # 66 pytest tests
├── requirements.txt
├── pyproject.toml
└── README.md
```

Image convention: **OpenCV BGR** everywhere internally. Conversion to RGB happens only at
the display boundary (Streamlit/Matplotlib). Binary images use **ink = 255,
background = 0**.

---

## Installation

Python **3.10+** is required. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS/Linux the activation command is:

```bash
source .venv/bin/activate
```

If PowerShell blocks activation, run once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Core dependencies: OpenCV (`opencv-python`), NumPy, SciPy, scikit-image, Pillow,
Matplotlib, pandas, Streamlit, PyYAML, tqdm, `uharfbuzz`, `freetype-py`, and pytest.

Optionally install the package in editable mode:

```powershell
python -m pip install -e .
```

---

## Myanmar font setup

The generator needs a Unicode-compliant Myanmar TrueType font. The preferred location is:

```text
assets/fonts/Pyidaungsu-Regular.ttf
```

Download it (SIL Open Font License) with PowerShell:

```powershell
Invoke-WebRequest `
  -Uri "https://github.com/google/fonts/raw/main/ofl/pyidaungsu/Pyidaungsu-Regular.ttf" `
  -OutFile "assets/fonts/Pyidaungsu-Regular.ttf"
```

or with curl:

```bash
curl -L -o assets/fonts/Pyidaungsu-Regular.ttf \
  https://github.com/google/fonts/raw/main/ofl/pyidaungsu/Pyidaungsu-Regular.ttf
```

The resolver in `configs/default_config.yaml` also checks these fallbacks:

- `assets/fonts/Pyidaungsu.ttf`
- `assets/fonts/NotoSansMyanmar-Regular.ttf`
- `%WINDIR%/Fonts/Pyidaungsu.ttf`
- `%WINDIR%/Fonts/Pyidaungsu-2.5.3_Regular.ttf`
- `%WINDIR%/Fonts/NotoSansMyanmar-Regular.ttf`
- `%WINDIR%/Fonts/mmrtext.ttf`
- `/usr/share/fonts/truetype/noto/NotoSansMyanmar-Regular.ttf`
- `/usr/share/fonts/truetype/padauk/Padauk-Regular.ttf`
- `/System/Library/Fonts/Supplemental/NotoSansMyanmar.ttc`

On Windows, if Pyidaungsu is installed system-wide, generation works without copying
anything into `assets/fonts/`. Font files are intentionally **not committed** to this
repository; see [`assets/fonts/README.md`](assets/fonts/README.md).

**Backend selection.** The generator uses HarfBuzz + FreeType when both packages are
available. This performs proper Myanmar shaping (Pat-sint, Kinzi, medials, reordered
vowels). If those packages cannot be loaded, Pillow's basic text layout is used as a
visual fallback; some stacked forms will then be less faithful. The chosen backend is
recorded in every `metadata.json` as `degradation.font_backend`.

---

## Quick start

Run all commands from the project root.

### 1. Generate a benchmark

```powershell
python scripts/generate_dataset.py --count 12 --output data/synthetic --seed 42
```

This writes `sample_0001 … sample_0012`, a CSV/JSON manifest, clean/degraded images,
damage/stain masks, ground truth, metadata, and a ground-truth preview.

### 2. Restore, segment, and score in one command

```powershell
python scripts/run_pipeline.py --dataset data/synthetic --output data/outputs/pipeline
```

Or generate and process in one go:

```powershell
python scripts/run_pipeline.py --generate-count 12 --dataset data/synthetic `
  --output data/outputs/pipeline --limit 12
```

Artifacts include restoration intermediates, segmentation overlays, glyph crops, and
`evaluation/metrics_per_sample.csv` + `metrics_summary.json`.

### 3. Run the ablation

```powershell
python scripts/run_ablation.py --dataset data/synthetic --limit 12 `
  --output data/outputs/ablation
```

### 4. Launch the Streamlit app

```powershell
streamlit run app/streamlit_app.py
```

Then open the URL printed by Streamlit (normally <http://localhost:8501>).

---

## Command-line reference

All scripts accept:

| Argument | Meaning |
|---|---|
| `--config PATH` | Optional YAML merged over `configs/default_config.yaml`. |
| `--output DIR` | Output directory (default `data/outputs`). |
| `--limit N` | Process at most `N` dataset samples. |
| `--log-level` | `DEBUG`, `INFO`, `WARNING`, or `ERROR`. |

### Generate the synthetic dataset

```powershell
python scripts/generate_dataset.py --count 12 --output data/synthetic --seed 42
```

| Argument | Meaning |
|---|---|
| `--count` | Number of samples. |
| `--seed` | Base seed; sample `i` uses `seed + i`. |
| `--rotation` | Optional fixed skew angle for controlled studies. |
| `--overwrite` | Regenerate existing samples instead of keeping them. |

### Restore images or a dataset

```powershell
# Single image
python scripts/run_restoration.py --input data/raw/page.jpg `
  --output data/outputs/restoration

# Dataset (with restoration metrics)
python scripts/run_restoration.py --dataset data/synthetic --limit 5 `
  --output data/outputs/restoration
```

Outputs: `01_original`, `02_grayscale`, `03_illumination`, `04_inpainted`,
`04a_damage_mask`, `04b_stain_mask`, `05_deskewed`, `06_binary`, a threshold map,
a comparison figure, a JSON summary, and per-sample metric rows.

### Segment images or a dataset

```powershell
# Restore + segment a single degraded image
python scripts/run_segmentation.py --input data/raw/page.jpg `
  --output data/outputs/segmentation

# Segment an already restored binary/grayscale image
python scripts/run_segmentation.py --input restored.png --no-restore `
  --output data/outputs/segmentation

# Dataset with exported glyphs and object-level metrics
python scripts/run_segmentation.py --dataset data/synthetic --limit 5 `
  --output data/outputs/segmentation
```

Outputs: line overlay, three-zone overlay, glyph overlay, cluster overlay, glyph crops,
cluster crops, `glyph_manifest.json`, a segmentation summary, and per-sample metrics.

### Evaluate the full pipeline

```powershell
python scripts/evaluate.py --dataset data/synthetic --limit 12 `
  --output data/outputs/evaluation
```

Writes:

- `metrics_per_sample.csv`
- `metrics_summary.csv`
- `metrics_summary.json`

### Run the ablation

```powershell
# All three configured variants
python scripts/run_ablation.py --dataset data/synthetic --limit 12 `
  --output data/outputs/ablation

# A subset
python scripts/run_ablation.py --dataset data/synthetic --limit 5 `
  --variants baseline_sauvola proposed_hybrid `
  --output data/outputs/ablation
```

Writes per-sample rows, a summary CSV/JSON, deltas against the reference variant, and a
plain-text table suitable for a thesis slide.

### End-to-end pipeline

```powershell
python scripts/run_pipeline.py --dataset data/synthetic --limit 12 `
  --output data/outputs/pipeline

python scripts/run_pipeline.py --generate-count 12 --dataset data/synthetic `
  --limit 12 --overwrite --output data/outputs/pipeline

python scripts/run_pipeline.py --input data/raw/page.jpg `
  --output data/outputs/single
```

`--no-artifacts` skips the per-sample overlay/glyph exports and computes metrics only.

---

## How the pipeline works

### 1. Synthetic benchmark with exact ground truth

`src/synthetic_data/typography.py` shapes each configured token as a whole string with
HarfBuzz + FreeType. Rendering token-by-token (rather than character-by-character) is
essential for Myanmar because shaping reorders vowels, forms medials, and composes
Pat-sint stacks. `generator.py` then:

- lays out lines with configurable margins, font size, spacing, and jitter,
- records line, cluster, and glyph boxes plus three-zone geometry,
- renders an aged palm-leaf-like paper and faded ink,
- applies illumination gradients, yellowing, palm grain, bleed-through, stains,
- punches insect holes, adds tears and salt-and-pepper damage,
- rotates the page by a configured skew angle,
- saves both canonical and degraded-coordinate ground truth.

### 2. Restoration

`RestorationPipeline` runs four stages, each independently switchable:

1. **Illumination correction** (`preprocessing.py`). Estimates the paper background with
   a large morphological closing and divides it out, whitening the paper to
   `background_target` (default 235). This flattens shadows, gradients, and mould.
   Optional CLAHE is disabled by default because it amplifies noise on faded ink.
2. **Damage detection and inpainting** (`inpainting.py`). Dark insect holes are found as
   **thick** high-contrast blobs; text is high-contrast but thin, so a
   distance-transform thickness gate separates them. Bright tears are found as
   high-contrast streaks. Broad low-contrast stains are reported in `stain_mask` but are
   **not** inpainted by default, because inpainting a large stain would erase ink lying
   on top of it. Illumination correction is the correct stage for stains.
3. **Deskew** (`deskew.py`). A hybrid estimator combines Hough line angles with the
   sub-degree optimum of the horizontal projection variance. When Hough has enough
   consistent lines and agrees with the projection optimum within 2°, the projection
   angle is used and Hough corroborates it.
4. **Binarisation** (`binarization.py`). Sauvola is the default; Niblack, Wolf, and Otsu
   are available as references. Output is foreground-white. Binary cleanup removes
   speckle while preserving compact diacritic marks.

Every intermediate is exported by `RestorationResult.save_debug`, and `to_dict` records
the estimated angle, damage coverage, binarisation statistics, and timings.

### 3. Segmentation

`SegmentationPipeline` performs:

1. **Artifact cleanup** (`line_segmenter.remove_artifacts`). Removes tiny specks, thin
   border strips, sparse L-shaped scan borders, and extremely elongated components before
   projection analysis.
2. **Text-line detection**. Smooths the horizontal projection profile (Savitzky–Golay by
   default), thresholds it relative to its peak, merges small gaps caused by sparse upper
   marks, filters implausible band heights, and expands each band to the midpoint between
   neighbours.
3. **Three-zone geometry** (`zone_analyzer.py`). Locates the dense core from the row
   density profile and derives `upper`, `middle`, and `lower` bands with configurable
   floors so even base-only lines receive sensible geometry.
4. **Connected components** (`component_analyzer.py`). Extracts glyph candidates, assigns
   each to the nearest line and to a zone by maximum overlap.
5. **Touching-glyph splitting**. Wide components that are likely two touching glyphs are
   cut at low-ink vertical valleys, then re-validated with connected components so only
   genuine separations survive.
6. **Pat-sint splitting** (`patsint_splitter.py`). Tall components near the core boundary
   are cut horizontally at the low-ink transition band, but only if the lower part looks
   consonant-sized: height ≥ 50% of the upper part, width ≥ 45%, area ≥ 30%. This keeps
   vowel marks and serifs intact.
7. **Syllable clustering** (`clusterer.py`). Groups glyphs per line using horizontal
   proximity plus vertical overlap, with a maximum cluster-width guard. Upper/lower marks
   sharing a base span therefore join the same syllable cluster.

All stages export overlays and a JSON summary, and `export_glyphs` writes per-glyph and
per-cluster crops plus a manifest.

### 4. Evaluation

`manuscript_evaluator.py` loads a generated dataset, runs restoration and segmentation on
each degraded page, scores the result against the matching ground truth, and writes CSV
and JSON reports. `ablation_runner.py` repeats this for every configured variant and
computes deltas against the reference variant.

---

## Dataset format

Each generated sample directory contains:

```text
sample_0001/
├── clean.png                 # canonical clean page (BGR)
├── clean_ink.png             # canonical clean ink mask (ink = 255)
├── clean_skewed.png          # clean page with the same skew as the degraded page
├── clean_skewed_ink.png      # skewed clean ink mask
├── degraded.png              # degraded input page
├── damage_mask.png           # physical damage mask
├── stain_mask.png            # broad stain mask (diagnostic only)
├── gt.json                   # lines, zones, clusters, glyphs, degraded geometry
├── metadata.json             # seed, angle, degradation statistics, backend
└── gt_preview.png            # ground-truth overlay preview
```

The dataset root also contains `manifest.csv` and `manifest.json`.

`gt.json` includes both coordinate systems:

- `lines`, `clusters`, `glyphs`: canonical (unrotated) annotations,
- `degraded.lines`, `degraded.clusters`, `degraded.glyphs`: annotations transformed by
  the same rotation as the degraded page.

The evaluator chooses geometry automatically:

- **deskew enabled** → score against canonical ground truth,
- **deskew disabled** → score against degraded-coordinate ground truth.

This keeps raw baselines and the hybrid pipeline comparable without an unfair rotation
penalty.

---

## Configuration and ablation switches

Everything is controlled by [`configs/default_config.yaml`](configs/default_config.yaml).
Small experiment-specific YAML files can override only the keys they need:

```yaml
# configs/illumination_only.yaml
restoration:
  inpainting:
    enabled: false
  deskew:
    enabled: false
  binarization:
    method: "sauvola"
```

```powershell
python scripts/evaluate.py --dataset data/synthetic `
  --config configs/illumination_only.yaml --output data/outputs/illumination_only
```

### Restoration stage toggles

```yaml
restoration:
  illumination:
    enabled: true
    method: "morphological"      # morphological | gaussian | retinex
    background_target: 235.0
    clahe:
      enabled: false
  inpainting:
    enabled: true
    method: "telea"              # telea | ns
    detection:
      include_stains: false      # stains reported, not inpainted
  deskew:
    enabled: true
    method: "hybrid"             # hybrid | hough | projection
  binarization:
    enabled: true
    method: "sauvola"            # sauvola | niblack | wolf | otsu
```

### Segmentation toggles

```yaml
segmentation:
  cleanup:
    enabled: true
  line:
    enabled: true
    merge_gap: 4                 # merge sparse upper marks into the line band
  zones:
    enabled: true
  components:
    enabled: true
    horizontal_split:
      enabled: true
  patsint:
    enabled: true
  clustering:
    enabled: true
```

### Ablation variants

The config defines exactly the three required variants:

| Name | Label | What changes |
|---|---|---|
| `baseline_otsu` | Raw + Otsu + CCA | no illumination, no inpainting, no deskew, global Otsu, plain CCA |
| `baseline_sauvola` | Raw + Sauvola + CCA | no illumination, no inpainting, no deskew, adaptive Sauvola, plain CCA |
| `proposed_hybrid` | Full Hybrid | illumination + inpainting + deskew + Sauvola + cleanup + touching/Patsint splitting + clustering |

Edit or extend `evaluation.variants` to add further experiments; the runner validates
names and fails clearly on unknown variants.

---

## Evaluation protocol

### Restoration metrics

| Metric | Direction | Meaning |
|---|---|---|
| **PSNR** | higher | Pixel fidelity in dB; `inf` for identical images. |
| **SSIM** | higher | Structural similarity in `[-1, 1]`. |
| **FM** | higher | Pixel-level F-measure between predicted ink and clean ink. |
| **Pseudo-FM** | higher | Tolerance-aware F-measure using Euclidean distance transforms. |
| **DRD** | lower | Distance Reciprocal Distortion, weighting errors near text. |

FM, pseudo-FM, and DRD compare the predicted binary ink map with `clean_ink.png`.

### Segmentation metrics

Predicted boxes are matched one-to-one to ground-truth boxes by greedy descending IoU.
Precision, recall, and F1 are reported at **IoU ≥ 0.50** and **IoU ≥ 0.75** for three
categories: lines, syllable clusters, and glyph components.

- **Over-segmentation**: one ground-truth box receives at least two predictions with
  IoU ≥ 0.30.
- **Under-segmentation**: one prediction overlaps at least two ground-truth boxes with
  IoU ≥ 0.30.

When both the prediction set and the ground-truth set are empty, F1 is defined as `1.0`
because there is nothing to detect and nothing was falsely detected. This prevents empty
categories from being unfairly penalised in summary tables.

---

## Streamlit defence application

```powershell
streamlit run app/streamlit_app.py
```

The app reads `configs/default_config.yaml`, lists samples in `data/synthetic`, and also
accepts an uploaded manuscript page. The sidebar exposes every restoration and
segmentation switch (illumination, CLAHE, inpainting, deskew, binarisation method,
cleanup, lines, zones, components, touching splitting, Pat-sint splitting, clustering).

The five required tabs are:

1. **Original vs Restored** — degraded input, restored grayscale, binary ink map, clean
   synthetic reference, and restoration metrics.
2. **Otsu vs Sauvola** — the same restored page binarised both ways, with precision,
   recall, FM, pseudo-FM, foreground ratio, and removed-component counts.
3. **Lines & 3 Zones** — line boxes, upper/middle/lower overlays, and a per-line zone
   table.
4. **Characters & Pat-sint** — glyph boxes coloured by zone, Pat-sint split parts,
   role/zone counts, and split statistics.
5. **Glyphs & Metrics** — an exported glyph grid, a button to write crops to
   `data/outputs/app/<source>/glyphs`, and the full restoration/segmentation metric
   report.

If no dataset exists, the sidebar offers a **Generate one demo sample** button, so the app
is usable immediately after installing the font.

---

## Tests

Run the complete suite from the project root:

```powershell
python -m pytest -q
```

The suite contains **66 tests** and runs end-to-end on generated synthetic samples:

- `tests/test_utils.py` — configuration merging, bounding boxes, Unicode-safe image/JSON
  IO, visualisation shapes.
- `tests/test_synthetic_generator.py` — sample shapes, GT schema, degradation metadata,
  determinism, manifest reuse/overwrite.
- `tests/test_restoration.py` — intermediate shapes, skew recovery, PSNR/SSIM improvement,
  metric bounds, stage toggles, all binarisation methods, damage detection, illumination
  normalisation.
- `tests/test_segmentation.py` — line/cluster/glyph counts, three-zone geometry,
  line/cluster membership, Pat-sint and touching-glyph splits, splitter toggles, metric
  bounds, artifact cleanup, cluster grouping, debug/glyph exports.
- `tests/test_evaluation.py` — IoU cases, greedy matching, perfect/empty/partial metrics,
  threshold effects, over-/under-segmentation, ground-truth geometry selection,
  `evaluate_segmentation`, flattening.
- `tests/test_integration.py` — every entry point compiles, dataset loading, dataset
  evaluation reports, all three ablation variants, no-write ablation mode.

Expected result:

```text
..................................................................       [100%]
66 passed
```

Tests use a compact 1200 × 800, four-line configuration for speed while production uses
1800 × 1250 and seven lines.

---

## Reproducibility

- Default seed: **42**.
- Synthetic sample `i` uses seed `seed + i`.
- Python, NumPy, and OpenCV random generators are seeded together via
  `src.utils.io_utils.seed_everything`.
- Every report records the dataset path, variant, sample count, and configuration-derived
  metrics.
- Ground truth stores both canonical and degraded coordinates, so changing deskew does
  not silently change the reference.

To regenerate the example tables exactly, delete generated samples and re-run:

```powershell
python scripts/generate_dataset.py --count 4 --output data/synthetic --seed 42 --overwrite
python scripts/evaluate.py --dataset data/synthetic --output data/outputs/evaluation
python scripts/run_ablation.py --dataset data/synthetic --output data/outputs/ablation
```

Minor numerical differences can occur across OpenCV/scikit-image versions, CPU
architectures, and font files.

---

## Results and discussion

### What improves

- **Illumination correction + adaptive binarisation** raises PSNR from about 13.95 dB on
  the raw page to about 20.25 dB and FM from 0.84 to 0.90 in the ablation. The raw Otsu
  baseline collapses completely because a global threshold cannot separate ink from a
  shaded background.
- **Deskew** is recovered to sub-degree accuracy when the hybrid estimators agree
  (the synthetic ground-truth angle is recovered within about 0.6° in the example run).
- **Line F1** rises from 0.44 (raw Sauvola) to 0.88, and **cluster F1** from 0.59 to 0.92.
  Merging sparse upper marks into the line band was essential for Myanmar: without it,
  upper diacritics can form a spurious extra “line”.
- **Pat-sint splitting** produces explicit base + stacked-consonant parts, which is the
  representation a downstream recogniser needs. The lower-part shape constraint prevents
  splitting ordinary vowel marks.

### Why glyph F1 is flat

Component-level glyph F1 is roughly 0.74 for both raw Sauvola and the hybrid. This does
not mean component segmentation failed; it reflects a **representation mismatch**:

- ground-truth “glyphs” are HarfBuzz typographic clusters, not necessarily connected
  components,
- the hybrid intentionally splits touching glyphs and Pat-sint stacks, creating a
  one-to-many relationship with the reference,
- a correct split can therefore reduce IoU even while line and syllable structure improve.

For a thesis, report glyph F1 together with line F1, cluster F1, and the Pat-sint split
counts, and explain this mapping explicitly. If component-level IoU is the primary target,
the evaluation should use component-level annotations rather than typographic clusters.

### Ablation interpretation

- `baseline_otsu` is a deliberately weak reference under uneven illumination.
- `baseline_sauvola` is much stronger because it adapts locally, but without deskew it
  still misses lines and clusters.
- `proposed_hybrid` combines illumination, inpainting, deskew, adaptive binarisation,
  Myanmar-aware splitting, and clustering. It dominates the object-level line and cluster
  metrics and is the recommended configuration.

---

## Limitations and honest notes

- **Synthetic-to-real gap.** The benchmark is synthetic. Real palm-leaf and paper
  manuscripts add fibre texture, show-through, variable ink chemistry, creases, and
  irregular handwriting that the generator only approximates. A real-page evaluation
  requires manual or semi-manual ground truth.
- **Stains are not inpainted.** Broad low-contrast stains are detected and reported but
  deliberately left to illumination correction. Inpainting them would remove ink on top.
- **Damage detection is conservative.** The thickness and contrast gates are tuned to
  avoid erasing text; some subtle damage will be missed rather than risk destroying a
  stroke.
- **Pat-sint splitting is conservative.** Small or unusually shaped stacks may remain
  unsplit. This is preferable to splitting vowel marks, but it caps recall on highly
  degraded stacks.
- **Glyph evaluation mismatch.** As discussed above, typographic-cluster ground truth
  does not map one-to-one to connected components.
- **Parameter sensitivity.** Sauvola window/`k`, damage thresholds, and split factors are
  tuned for the configured synthetic resolution. Re-tune them for a new scanner or script
  style, and document the tuning protocol.
- **No OCR.** This project segments and restores; it does not recognise text. The cluster
  and glyph crops are intended as input to a downstream recogniser.
- **Timing** is measured on the current machine and is not a controlled benchmark.

---

## Troubleshooting

**`FileNotFoundError: No usable Myanmar font found`**
Install a Myanmar Unicode font or copy `Pyidaungsu-Regular.ttf` to
`assets/fonts/Pyidaungsu-Regular.ttf`. On Windows, installing Pyidaungsu system-wide is
enough because `%WINDIR%/Fonts` is in the fallback list.

**Myanmar text renders as boxes or with broken stacks**
The HarfBuzz/FreeType backend is unavailable, or the selected font lacks the required
OpenType features. Install `uharfbuzz` and `freetype-py`, and prefer Pyidaungsu or Noto
Sans Myanmar. Check `metadata.json → degradation.font_backend`.

**`streamlit: command not found`**
Activate the virtual environment, or run `python -m streamlit run app/streamlit_app.py`.

**PowerShell refuses to activate the venv**
Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then reactivate.

**Evaluation reports no valid samples**
The dataset manifest or sample folders are missing. Re-run
`python scripts/generate_dataset.py --count 4 --output data/synthetic`.

**Raw Otsu baseline reports zero lines**
This is expected on strongly shaded pages; see [Results and discussion](#results-and-discussion).
It is not a bug in the evaluation.

**Tests fail after changing segmentation parameters**
Run `python -m pytest -q` and inspect the failing fixture. The test configuration is
compact on purpose; production parameters can differ, but the documented invariants
(non-empty detections, metric bounds, shapes) should continue to hold.

---

## License and font attribution

Project source code is provided for academic use as part of the thesis project. Third-party
dependencies retain their own licenses.

The recommended Myanmar fonts are distributed under the **SIL Open Font License**:

- Pyidaungsu: <https://github.com/google/fonts/tree/main/ofl/pyidaungsu>
- Noto Sans Myanmar: <https://fonts.google.com/noto/specimen/Noto+Sans+Myanmar>
- Padauk: <https://software.sil.org/padauk/>

Font files are not committed to this repository. Download them separately and comply
with their licenses.

---

## Suggested thesis workflow

1. Install dependencies and the Myanmar font.
2. Generate a benchmark (`--count 12`, seed 42).
3. Run `run_restoration.py` to produce restoration figures.
4. Run `run_segmentation.py` to produce line/zone/glyph/cluster overlays and crops.
5. Run `evaluate.py` for the main quantitative table.
6. Run `run_ablation.py` for the comparison table.
7. Launch the Streamlit app for the defence demonstration.
8. Report metrics with the evaluation protocol, geometry-selection rule, and the
   limitations above.
