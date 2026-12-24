# Indoor Fire and Smoke Detection

<p align="center">
  Newer YOLO models, data leakage analysis, and cross-dataset evaluation extending Sozol, Mondal, and Thamrin (2025).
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

This NNDL course project extends Sozol, Mondal, and Thamrin (2025), *Indoor fire and smoke detection based on optimized YOLOv5*, published in PLOS ONE, 20(4), e0322052.

The project evaluates newer YOLO detectors, investigates near-duplicate data leakage, and measures how well models generalize across different fire and smoke datasets.

The main contributions include:

- Comparing **YOLOv5s**, **YOLOv8n**, **YOLO11n**, **YOLO26n**, and **YOLO26s** across 18 configured training runs (`R1`–`R18`).
- Standardizing class labels across datasets (`0 = fire`, `1 = smoke`).
- Re-splitting the **Home-fire** dataset to keep near-duplicate images within the same split (`d1720a08`).
- Measuring the effect of near-duplicate leakage through controlled experiments.
- Evaluating cross-dataset generalization on **D-Fire** and **Zenodo Indoor Fire Smoke**.
- Exploring image representations through autoencoders, sparse autoencoders, PCA, and t-SNE.
- Testing denoising autoencoders and using **EigenCAM** for visual explanations.
- Providing a demo application for image, webcam, and video inference using trained weights.

## How it works

The workflow consists of five notebooks supported by shared utilities in `src/fsd_utils.py`.

| Notebook | Purpose |
| --- | --- |
| `01_data_audit` | Downloads datasets, standardizes class labels, and re-splits Home-fire |
| `02_leakage_check` | Identifies near-duplicates, measures leakage, and prepares clean test lists |
| `03_train_detector` | Runs all configured detector experiments (`R1`–`R18`) |
| `04_autoencoders_dimred` | Runs autoencoder, sparse autoencoder, PCA, t-SNE, and denoising experiments |
| `05_eval_xai` | Evaluates models, compares leakage results, tests denoising, and generates EigenCAM visualizations |

### Workflow

```mermaid
flowchart TD
    A["01_data_audit<br/>Download datasets, map classes,<br/>re-split Home-fire"] --> B["02_leakage_check<br/>Near-duplicate analysis<br/>and clean test lists"]
    B --> C["03_train_detector<br/>Training runs R1-R18"]
    B --> D["04_autoencoders_dimred<br/>AE, sparse AE, PCA,<br/>t-SNE, denoising AE"]
    C --> E["05_eval_xai<br/>Unified evaluation,<br/>leakage analysis, EigenCAM"]
    D --> E
    E --> F["app/<br/>Photo, webcam, and video demo"]
```

### Step 1: Prepare and audit the datasets

`01_data_audit` downloads the datasets, maps their labels to a consistent format (`0 = fire`, `1 = smoke`), and creates a new Home-fire split. Near-duplicate images are grouped so that copies do not appear across training, validation, and test sets.

`02_leakage_check` analyzes the published split, identifies near-duplicates, and prepares clean test lists for evaluation.

### Step 2: Train detectors and representation models

`03_train_detector` manages all 18 configured training runs through its settings cell.

`04_autoencoders_dimred` explores image representations using autoencoders, sparse autoencoders, PCA, and t-SNE. It also evaluates a denoising autoencoder.

### Step 3: Evaluate and explain

`05_eval_xai` uses a shared evaluator to compare detector performance across datasets and experiments. It also evaluates the effect of data leakage, tests denoising performance, and generates EigenCAM visualizations.

## Results

The following results report **mAP@0.5 (mAP50)** as a percentage.

### Main detector results

| Model | Training data | Home-fire | D-Fire | Zenodo |
| --- | --- | ---: | ---: | ---: |
| YOLOv5s | Home-fire | 69.3 | 16.1 | 23.9 |
| YOLOv8n | Home-fire | 70.2 | 14.2 | 24.2 |
| YOLO11n | Home-fire | 69.2 | 14.9 | 23.9 |
| YOLO26n | Home-fire | 73.6 | 18.5 | 27.1 |
| YOLO26n | Home-fire + D-Fire | 71.5 | 57.9 | 32.1 |
| YOLO26s, 640 px | Home-fire + D-Fire | 77.9 | 63.4 | 29.0 |

### Additional experiments

| Configuration | Training data | Home-fire | D-Fire | Zenodo |
| --- | --- | ---: | ---: | ---: |
| YOLOv5s, paper settings | Home-fire | 67.9 | 14.4 | 22.1 |
| YOLO26n, second seed | Home-fire | 73.2 | 19.7 | 30.0 |
| YOLO26n, no augmentation | Home-fire | 60.7 | 12.6 | 24.8 |
| YOLO26n + CBAM | Home-fire | 69.4 | 17.7 | 27.4 |
| YOLO26n, 640 px | Home-fire | 76.9 | 17.4 | 27.6 |
| YOLO26n, fine-tuned | D-Fire fine-tuning | 39.2 | 52.7 | 22.7 |
| YOLO11n, fine-tuned | D-Fire fine-tuning | 40.1 | 49.4 | 19.3 |
| YOLO26n + CBAM | Home-fire + D-Fire | 70.2 | 56.6 | 30.0 |
| YOLO26n, 640 px | Home-fire + D-Fire | 74.6 | 61.2 | 32.4 |

The fine-tuned configurations start from models previously trained on Home-fire. The combined-data configurations train on Home-fire and D-Fire together.

### Data leakage analysis

Near-duplicate images can inflate evaluation scores when visually similar images appear in both training and test sets.

In the published Home-fire split, **849 of 1,300 test photos (65.3%)** have a near-copy in the training or validation sets. Of these, 718 have a near-copy in training and 131 in validation.

The following comparison shows the effect on Home-fire mAP50:

| Split | YOLO26n | YOLO26n (seed 1) | YOLOv5s |
| --- | ---: | ---: | ---: |
| Clean split | 73.6 | 73.2 | 69.3 |
| Published split | 93.7 | 93.9 | 93.1 |

Controlled experiments further tested the effect by deliberately placing test photos into the training data:

| Test photos added to training | YOLO26n mAP50 |
| --- | ---: |
| 25% | 88.7 |
| 50% | 92.1 |

These experiments show that near-duplicate leakage can substantially inflate reported detection performance. Results from the published split should therefore not be compared directly with results from the regrouped split.

## Datasets

### Home-fire

- **Role:** Main training and evaluation dataset.
- **Source:** [PengBo0/Home-fire-dataset](https://github.com/PengBo0/Home-fire-dataset)
- **Reference:** Peng and Kim (2025).
- **License:** CC BY-NC 4.0.
- **Size:** 6,500 images.
- **Published split:** 3,900 training, 1,300 validation, and 1,300 test images.
- **Our split:** Regrouped to keep near-duplicate images within the same split.
- **Split ID:** `d1720a08`.

### D-Fire

- **Role:** Cross-dataset evaluation and combined training.
- **Source:** [gaiasd/DFireDataset](https://github.com/gaiasd/DFireDataset)
- **Kaggle copy:** [Smoke and Fire Detection YOLO](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo)
- **Training and validation subset:** 3,000 training and 600 validation images, selected with seed `42`.
- **Testing:** The full official test split of 4,306 images.

The D-Fire test split was not regrouped. Its near-duplicate overlap with the sampled training and validation data is therefore a limitation when interpreting cross-dataset results.

### Zenodo Indoor Fire Smoke

- **Role:** Test-only cross-dataset evaluation.
- **Source:** [Zenodo record 15826133](https://zenodo.org/records/15826133)
- **Reference:** Putra (2025).
- **License:** CC BY 4.0.
- **Size:** 5,000 images.

Zenodo is held out from training and used only for evaluation.

### Indoor FS

Indoor FS is the dataset used in the base paper. It is restricted and was not available for this project, so the original experiments could not be reproduced on the exact same dataset. Home-fire was used as the main publicly accessible indoor dataset instead.

To use Indoor FS, place the dataset files in `data/raw/ifiresmoke` and set:

```python
MAIN_DATASET = "ifiresmoke"
```

in `src/fsd_utils.py`.

## Project structure

```text
.
├── app/                     # Demo app for photos, webcam, and video
│   └── README.md             # Demo setup and usage
├── data/
│   └── raw/
│       └── ifiresmoke/      # Optional restricted Indoor FS dataset
├── notebooks/               # Generated notebooks (01_data_audit to 05_eval_xai)
├── src/
│   ├── fsd_utils.py         # Shared utilities embedded into notebooks
│   └── build_notebooks.py   # Rebuilds notebooks after shared-code changes
├── RUNS.md                  # Training run order and settings
└── SETUP.md                 # Environment setup instructions
```

## Setup and usage

- **Environment setup:** Follow [SETUP.md](SETUP.md).
- **Training run order and settings:** See [RUNS.md](RUNS.md).
- **Demo application:** Follow [app/README.md](app/README.md) to run inference on photos, webcam input, and video.
- **Editing shared utilities:** Each notebook embeds `src/fsd_utils.py`, allowing it to run independently on Kaggle, Colab, or a local machine.

After modifying `src/fsd_utils.py`, rebuild the notebooks:

```bash
python src/build_notebooks.py notebooks
```

## Design decisions

| Decision | Reason | Trade-off |
| --- | --- | --- |
| Embed `src/fsd_utils.py` into each notebook | Allows notebooks to run independently on Kaggle, Colab, and local machines | Notebooks must be rebuilt after shared-code changes |
| Re-split Home-fire (`d1720a08`) | Keeps near-duplicate images within a single split and reduces leakage | Produces lower scores than the published split |
| Use one evaluator in `05_eval_xai` | Keeps model, leakage, and denoising comparisons consistent | Final comparisons depend on the evaluation notebook |
| Hold out Zenodo for testing | Provides an unseen cross-dataset benchmark | Zenodo cannot be used for training or model adaptation |

## Known limits

- The base paper's Indoor FS dataset was restricted, so its exact experiments and reported results could not be reproduced.
- The published Home-fire split contains substantial near-duplicate overlap. Its scores are not directly comparable to results from the regrouped split.
- D-Fire was not re-split. Its test set contains near-duplicate overlap with images in the sampled training and validation data.
- Home-fire-trained models show a substantial performance drop when evaluated on D-Fire and Zenodo, indicating limited cross-dataset generalization.
- Each configuration was trained once, except YOLO26n, which was repeated with a second seed. Seed variation is therefore estimated from only one additional run.
- Bootstrap intervals were computed for F1 and recall, not mAP.
- The denoising experiments and EigenCAM visualizations provide supporting analysis, but do not establish that the detector is reliable in every real-world environment.
- The demo's video mode is demonstrated but was not quantitatively evaluated using labelled fire videos.
- Harmless flames, such as candles and lighters, were not tested.
- This is an academic course project, not a certified fire alarm system.


## Authors

**Ishfak Akbar Nahian**  
[ishfakakbar24@gmail.com](mailto:ishfakakbar24@gmail.com)

**Ishrak Saleh Chowdhury**  
[ischy2003@gmail.com](mailto:ischy2003@gmail.com)

**Shakif Niaz**  
[shakifniaz@gmail.com](mailto:shakifniaz@gmail.com)

Department of Software Engineering  
Metropolitan University, Sylhet, Bangladesh
