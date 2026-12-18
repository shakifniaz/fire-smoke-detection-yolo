# Indoor fire and smoke detection: old vs new YOLO, cross-domain tests and explainability

NNDL course project. Extends Sozol, Mondal and Thamrin (2025), *Indoor fire and smoke detection based on optimized YOLOv5*,
PLOS ONE 20(4): e0322052.

**Question:** do newer YOLO models (YOLO11n, YOLO26n) trained on indoor fire and smoke images beat the paper's older models
(YOLOv5s, YOLOv8n), keep working on other datasets (a second indoor set and D-Fire), and why do they fail when they fail?

| Part | Where |
|---|---|
| Dataset download, class mapping (0 = fire, 1 = smoke), audit | `notebooks/01_data_audit.ipynb` |
| Data leakage check (leakage in the published split, pHash near-copies, clean test lists) | `notebooks/02_leakage_check.ipynb` |
| Detector training: YOLOv5s, YOLOv8n, YOLO11n, YOLO26n, YOLO26n + CBAM attention, augmentation ablation, fine-tuning, mixed data | `notebooks/03_train_detector.ipynb` |
| Autoencoder, sparse autoencoder, denoising autoencoder, PCA, t-SNE | `notebooks/04_autoencoders_dimred.ipynb` |
| Shared evaluator on all test sets, generalization gap, denoising robustness, AE error vs misses, EigenCAM | `notebooks/05_eval_xai.ipynb` |
| Shared code (embedded in every notebook) | `src/fsd_utils.py` |

Each notebook is self-contained: it writes `fsd_utils.py` next to itself and downloads the data it needs, so the same file runs
on Kaggle, Colab or a laptop. To change shared code, edit `src/fsd_utils.py` and run `python src/build_notebooks.py notebooks`.

## Run order

See [RUNS.md](RUNS.md) for the full run sheet with who runs what, and [SETUP.md](SETUP.md) for installing on the laptops.

1. `01_data_audit` and `02_leakage_check` (CPU is fine).
2. `03_train_detector` once per run (R1 to R10), first with `SMOKE_TEST = True` to measure time.
3. `04_autoencoders_dimred`.
4. `05_eval_xai` with all run zips placed in `incoming/`.

Every notebook ends by writing a zip to `results/`. Put those zips in the shared Drive folder.

## Fair-comparison rules

- Same splits (check that the printed split ID matches), image size 416, SGD with lr0 0.01, patience 100, seed 42 and COCO-pretrained weights for every model.
- Confidence thresholds are chosen on validation data only, never on a test set.
- The D-Fire test set is never used for training, fine-tuning or threshold selection.
- All models are scored by the same evaluator (`fsd_utils.evaluate`), including YOLOv5s from the original repository.
- Paper-reported numbers are kept separate from our own results.

## Datasets

- **Home-fire** (main indoor dataset; Peng and Kim 2025, [paper](https://doi.org/10.1109/access.2025.3566907), CC BY-NC 4.0): https://github.com/PengBo0/Home-fire-dataset,
  Kaggle version https://www.kaggle.com/datasets/pengbo00/home-fire-dataset. 6,500 photos taken from videos. The published split has
  near-copies of the same scene in training and test, so we group near-copies (perceptual hash) and split again at about the same sizes.
- **Zenodo Indoor Fire Smoke** (Putra 2025, CC BY 4.0, a second, independent indoor dataset, test only): https://zenodo.org/records/15826133
- **D-Fire** (external dataset): https://github.com/gaiasd/DFireDataset, Kaggle version https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo.
  We use a fixed random subset of 3,000 training and 600 validation images (seed 42) for fine-tuning and mixed training, and the full D-Fire test split for testing.
- **IFireSmoke** (the base paper's dataset) is available from its authors on request, so it is not the default. To use it, set
  `MAIN_DATASET = "ifiresmoke"` in `src/fsd_utils.py`, rebuild the notebooks, and put your copy in `data/raw/ifiresmoke`. Don't share it without permission.
