<h1 align="center">Indoor Fire and Smoke Detection</h1>

<p align="center">
  Newer YOLO models, data leakage analysis, and cross-dataset tests extending Sozol, Mondal, and Thamrin (2025).
</p>

<p align="center">
  <img alt="Course" src="https://img.shields.io/badge/Course-NNDL-3776ab">
  <img alt="Models" src="https://img.shields.io/badge/Models-YOLOv5s%20%7C%20YOLOv8n%20%7C%20YOLO11n%20%7C%20YOLO26-ff4b4b">
  <img alt="Runs" src="https://img.shields.io/badge/Runs-R1--R18-1c3c3c">
  <img alt="Platforms" src="https://img.shields.io/badge/Runs%20on-Kaggle%20%7C%20Colab%20%7C%20Laptop-4285f4">
</p>

## Contents

- [Overview](#overview)
- [How it works](#how-it-works)
- [Results](#results)
- [Datasets](#datasets)
- [Project structure](#project-structure)
- [Setup and usage](#setup-and-usage)
- [Design decisions](#design-decisions)
- [Known limits](#known-limits)

## Overview

This is an NNDL course project extending Sozol, Mondal, and Thamrin (2025), *Indoor fire and smoke detection based on optimized YOLOv5*, PLOS ONE 20(4): e0322052. It compares newer YOLO detectors under a clean split, measures the impact of near-copy data leakage, and tests cross-dataset generalization.

- Evaluates **YOLOv5s**, **YOLOv8n**, **YOLO11n**, **YOLO26n**, and **YOLO26s (640 px)** across 18 configured training runs (`R1`–`R18`).
- Maps classes consistently across datasets (`0 = fire`, `1 = smoke`) and re-splits **Home-fire** so near-copies stay in a single split (`d1720a08`).
- Tests cross-dataset generalization on **D-Fire** and test-only **Zenodo Indoor Fire Smoke**.
- Includes representation and denoising experiments (autoencoder, sparse autoencoder, PCA, t-SNE, denoising autoencoder) plus **EigenCAM** explainability.
- Ships with a demo app in [`app/`](app/README.md) supporting photos, webcam, and video using the trained weights.

## How it works

The pipeline is organized into five notebooks backed by shared utilities in `src/fsd_utils.py`.

| Notebook | Contents |
| --- | --- |
| `01_data_audit` | Downloads the datasets, maps classes (`0 = fire`, `1 = smoke`), splits Home-fire again |
| `02_leakage_check` | Near-copy check, leakage in the published split, clean test lists |
| `03_train_detector` | Every training run (`R1`–`R18`), set in the settings cell |
| `04_autoencoders_dimred` | Autoencoder, sparse autoencoder, PCA, t-SNE, denoising autoencoder |
| `05_eval_xai` | One evaluator for every model, leakage comparison, denoiser test, EigenCAM |

```mermaid
flowchart TD
    A["01_data_audit<br/>Download, map classes,<br/>re-split Home-fire"] --> B["02_leakage_check<br/>Near-copy check &<br/>clean test lists"]
    B --> C["03_train_detector<br/>Training runs R1-R18"]
    B --> D["04_autoencoders_dimred<br/>AE, sparse AE, PCA,<br/>t-SNE, denoising AE"]
    C --> E["05_eval_xai<br/>Unified evaluation, leakage<br/>check, denoiser test, EigenCAM"]
    D --> E
    E --> F["app/<br/>Photo, webcam & video demo"]
```

**Step 1: prepare and audit data.** `01_data_audit` downloads the datasets, standardizes labels (`0 = fire`, `1 = smoke`), and re-splits Home-fire so near-copy images do not leak across splits. `02_leakage_check` checks for near-copies, quantifies leakage in the published split, and writes clean test lists.

**Step 2: train models and representation learners.** `03_train_detector` handles all 18 runs (`R1`–`R18`) via its settings cell. `04_autoencoders_dimred` runs the autoencoder, sparse autoencoder, PCA, t-SNE, and denoising autoencoder experiments.

**Step 3: evaluate and explain.** `05_eval_xai` scores every model through one evaluator, compares clean vs. leaked splits, tests the denoiser, and generates EigenCAM visualizations.

## Results

### Main results (mAP50, %)

| Model | Training data | Home-fire | D-Fire | Zenodo |
| --- | --- | --- | --- | --- |
| YOLOv5s | Home-fire | 69.3 | 16.1 | 23.9 |
| YOLOv8n | Home-fire | 70.2 | 14.2 | 24.2 |
| YOLO11n | Home-fire | 69.2 | 14.9 | 23.9 |
| YOLO26n | Home-fire | 73.6 | 18.5 | 27.1 |
| YOLO26n | Home-fire + D-Fire | 71.5 | 57.9 | 32.1 |
| YOLO26s, 640 px | Home-fire + D-Fire | 77.9 | 63.4 | 29.0 |

### Data leakage impact (mAP50, % on Home-fire)

Training on Home-fire's published split—where **65%** of the test photos have a near-copy in training—sharply inflated scores. Controlled leakage checks confirmed the effect by planting test photos directly in training:

| Setup | YOLO26n | YOLOv5s |
| --- | --- | --- |
| Clean split (no near-copies across splits) | 73.6 | 69.3 |
| Published split (65% near-copies in train) | 85.3 | 81.6 |
| Clean split + 25% test photos planted in train | 88.7 | — |
| Clean split + 50% test photos planted in train | 92.1 | — |

## Datasets

- **Home-fire** (main; Peng and Kim 2025, CC BY-NC 4.0): [PengBo0/Home-fire-dataset](https://github.com/PengBo0/Home-fire-dataset). Re-split so near-copies stay in one split (split ID `d1720a08`).
- **D-Fire**: [gaiasd/DFireDataset](https://github.com/gaiasd/DFireDataset) (Kaggle copy: [smoke-fire-detection-yolo](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo)). Uses 3,000 training and 600 validation photos (seed `42`), plus the full test split for testing.
- **Zenodo Indoor Fire Smoke** (Putra 2025, CC BY 4.0, test only): [zenodo.org/records/15826133](https://zenodo.org/records/15826133).
- **Indoor FS** (base paper's dataset): restricted. To use it, place the files in `data/raw/ifiresmoke` and set `MAIN_DATASET = "ifiresmoke"` in `src/fsd_utils.py`.

## Project structure

```text
.
├── app/                     # Demo app for photos, webcam, and video (see app/README.md)
├── data/
│   └── raw/
│       └── ifiresmoke/      # Optional location for the restricted Indoor FS dataset
├── notebooks/               # Generated notebooks (01_data_audit through 05_eval_xai)
├── src/
│   ├── fsd_utils.py         # Shared code embedded into every notebook
│   └── build_notebooks.py   # Rebuilds notebooks after editing fsd_utils.py
├── RUNS.md                  # Run order and settings
└── SETUP.md                 # Environment setup instructions
```

## Setup and usage

- **Environment setup:** see [SETUP.md](SETUP.md).
- **Run order and settings:** see [RUNS.md](RUNS.md).
- **Demo app:** see [app/README.md](app/README.md) for running inference on photos, webcam, and video with the trained weights.
- **Editing shared code:** each notebook embeds `src/fsd_utils.py` so it can run standalone on Kaggle, Colab, or a laptop. After changing `src/fsd_utils.py`, rebuild the notebooks:

  ```bash
  python src/build_notebooks.py notebooks
  ```

## Design decisions

| Decision | Why | Cost |
| --- | --- | --- |
| Embed `src/fsd_utils.py` into every notebook | Lets each notebook run standalone on Kaggle, Colab, or a laptop without extra import setup | Requires running `python src/build_notebooks.py notebooks` after edits |
| Re-split Home-fire (`d1720a08`) | Keeps near-copy images inside a single split to prevent inflated test scores | Scores are lower than on the published split, where 65% of test images have near-copies in train |
| Single evaluator in `05_eval_xai` | Keeps comparisons consistent across all models, leakage tests, and the denoiser test | All runs go through the final notebook for final comparison |
| Hold out Zenodo Indoor Fire Smoke as test only | Provides an unseen cross-dataset benchmark | Cannot be used to adapt training |

## Known limits

- **Indoor FS** (the base paper's dataset) is restricted and cannot be downloaded automatically.
- Home-fire's published split has heavy near-copy leakage (65% of test photos have a near-copy in training), so results are not directly comparable to numbers reported on that split without re-splitting.
- Models trained only on Home-fire drop sharply when tested on D-Fire (14.2–18.5 mAP50) and Zenodo (23.9–27.1 mAP50).
