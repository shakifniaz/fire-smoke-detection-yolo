# Run sheet

Roles: **A** = data and leakage, Kaggle account. **B** = RTX 5070 laptop owner, runs the YOLO26n line.
**C** = Shakif, Kaggle account (no local runs), older models, autoencoders and evaluation.

All runs use notebook `03_train_detector.ipynb`; only the settings cell changes. Hours are estimates; the smoke test replaces them.

| Run | Settings to change | Who / where | When | Est. time |
|---|---|---|---|---|
| Audit | notebook 01 | C, Kaggle | Sun night | 15 min |
| Leakage | notebook 02 | C, Kaggle | Sun night | 10 min |
| Smoke test | `SMOKE_TEST = True`, MODEL `yolo26n` | B, 5070 laptop | Sun night | 5 min |
| Smoke test | `SMOKE_TEST = True`, MODEL `yolov5s` | A, Kaggle | Sun night | 5 min |
| R4 | `RUN = "y26n_ifs"`, `MODEL = "yolo26n"` | B, 5070 laptop | Sun overnight | ~0.5 h |
| R5 | `RUN = "y26n_cbam_ifs"`, `MODEL = "yolo26n-cbam"` | B, 5070 laptop | Sun overnight, after R4 | ~0.6 h |
| R1 | `RUN = "y5s_ifs"`, `MODEL = "yolov5s"` | A, Kaggle (commit) | Sun overnight | ~1.5 h |
| R2 | `RUN = "y8n_ifs"`, `MODEL = "yolov8n"` | C, Kaggle (commit) | Sun overnight | ~1 h |
| R3 | `RUN = "y11n_ifs"`, `MODEL = "yolo11n"` | C, Kaggle (second commit) | Sun overnight | ~1 h |
| R6 | `RUN = "y26n_noaug_ifs"`, `MODEL = "yolo26n"`, `AUGMENT = False` | B, 5070 laptop | Mon | ~0.5 h |
| R7 | `RUN = "y26n_ft_dfire"`, `MODEL = "yolo26n"`, `DATA_NAME = "dfire_ft"`, `FINETUNE_FROM = RUNS/"y26n_ifs"/"weights"/"best.pt"`, `FREEZE = 10`, `EPOCHS = 30` | B, 5070 laptop | Mon | ~0.3 h |
| R7b | `RUN = "y11n_ft_dfire"`, `MODEL = "yolo11n"`, `DATA_NAME = "dfire_ft"`, `FINETUNE_FROM` = R3 best.pt, `FREEZE = 10`, `EPOCHS = 30` | A, Kaggle | Mon | ~0.5 h |
| AE | notebook 04 | C, Kaggle | Mon | ~40 min |
| R8 | `RUN = "y26n_mixed"`, `MODEL = "yolo26n"`, `DATA_NAME = "mixed"`, `FIRE_AUG = True`, `EPOCHS` = half of R4 | B, 5070 laptop | Mon night | ~1 h |
| R10 "ours" | `RUN = "y26n_cbam_mixed"`, `MODEL = "yolo26n-cbam"`, `DATA_NAME = "mixed"`, `FIRE_AUG = True`, `EPOCHS` = same as R8 | B, 5070 laptop | Tue morning | ~1.1 h |
| R9 (optional) | `RUN = "y5s_paperhyp_ifs"`, `MODEL = "yolov5s"`, `PAPER_HYP = True` | A, Kaggle | Mon | ~1.5 h |
| Eval | notebook 05 with every zip in `incoming/` | C, Kaggle | Tue | ~1 h |

On Kaggle, `FINETUNE_FROM` must point at an uploaded best.pt: upload the run zip as a private Kaggle dataset, attach it with
Add Input, and use its path, e.g. `Path("/kaggle/input/<dataset>/y11n_ifs/weights/best.pt")`.

**Same settings everywhere:** keep `EPOCHS`, `IMGSZ` and `BATCH` identical across R1 to R6 once the smoke test fixes them.

**Notebook 05 on Kaggle:** upload all run zips plus `leakage.zip` and `ae.zip` as one private Kaggle dataset (Datasets → New Dataset), then attach it with Add Input. The notebook unpacks them.

**After every run:** upload `results/<RUN>.zip` to the project chat.
