# Indoor fire and smoke detection: newer YOLO models, data leakage and cross-dataset tests

NNDL course project extending Sozol, Mondal and Thamrin (2025), *Indoor fire and smoke detection based on optimized YOLOv5*, PLOS ONE 20(4): e0322052.

| Notebook | Contents |
|---|---|
| 01_data_audit | Downloads the datasets, maps classes (0 = fire, 1 = smoke), splits Home-fire again |
| 02_leakage_check | Near-copy check, leakage in the published split, clean test lists |
| 03_train_detector | Every training run (R1–R18), set in the settings cell |
| 04_autoencoders_dimred | Autoencoder, sparse autoencoder, PCA, t-SNE, denoising autoencoder |
| 05_eval_xai | One evaluator for every model, leakage comparison, denoiser test, EigenCAM |

Shared code is in src/fsd_utils.py. Each notebook embeds it, so it runs on Kaggle, Colab or a laptop. After changing it, run
python src/build_notebooks.py notebooks. Run order and settings: [RUNS.md](RUNS.md). Setup: [SETUP.md](SETUP.md).

The demo app (photos, webcam and video, with the trained weights) is in [app/](app/README.md).

## Main results (mAP50, %)

| Model | Training data | Home-fire | D-Fire | Zenodo |
|---|---|---|---|---|
| YOLOv5s | Home-fire | 69.3 | 16.1 | 23.9 |
| YOLOv8n | Home-fire | 70.2 | 14.2 | 24.2 |
| YOLO11n | Home-fire | 69.2 | 14.9 | 23.9 |
| YOLO26n | Home-fire | 73.6 | 18.5 | 27.1 |
| YOLO26n | Home-fire + D-Fire | 71.5 | 57.9 | 32.1 |
| YOLO26s, 640 px | Home-fire + D-Fire | 77.9 | 63.4 | 29.0 |

Training on Home-fire's published split, where 65% of the test photos have a near-copy in training, raised YOLO26n from 73.6 to 85.3
and YOLOv5s from 69.3 to 81.6. Planting 25% and 50% of our test photos in training raised YOLO26n to 88.7 and 92.1.

## Datasets

- **Home-fire** (main; Peng and Kim 2025, CC BY-NC 4.0): https://github.com/PengBo0/Home-fire-dataset. Split again so near-copies stay in one split (split ID d1720a08).
- **D-Fire**: https://github.com/gaiasd/DFireDataset, Kaggle copy https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo. 3,000 training and 600 validation photos (seed 42); the full test split for testing.
- **Zenodo Indoor Fire Smoke** (Putra 2025, CC BY 4.0, test only): https://zenodo.org/records/15826133
- **Indoor FS** (the base paper's dataset) is restricted. To use it, set MAIN_DATASET = "ifiresmoke" in src/fsd_utils.py and put it in data/raw/ifiresmoke.
