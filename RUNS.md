# Run sheet

**A** = Shakif, Kaggle. **B** = Google Colab with a G4 GPU. **C** = RTX 5070 laptop, or Kaggle.

All detector runs use 03_train_detector.ipynb. Only the settings cell changes. Start from the original notebook each time, so old
settings don't carry over.

| Run | Who | Settings to change |
|---|---|---|
| Audit | A | notebook 01, nothing to change |
| Leakage | A | notebook 02, nothing to change |
| R2 | A | RUN = "y8n_indoor", MODEL = "yolov8n" |
| R3 | A | RUN = "y11n_indoor", MODEL = "yolo11n" |
| R7b | A | RUN = "y11n_ft_dfire", MODEL = "yolo11n", DATA_NAME = "dfire_ft", EPOCHS = 30, FREEZE = 10, FINETUNE_FROM = "y11n_indoor" |
| R4 | B | nothing, these are the default settings (y26n_indoor) |
| R5 | B | RUN = "y26n_cbam_indoor", MODEL = "yolo26n-cbam" |
| R7 | B | RUN = "y26n_ft_dfire", DATA_NAME = "dfire_ft", EPOCHS = 30, FREEZE = 10, FINETUNE_FROM = "y26n_indoor" |
| R8 | B | RUN = "y26n_mixed", DATA_NAME = "mixed", EPOCHS = 50, FIRE_AUG = True |
| R10 "ours" | B | RUN = "y26n_cbam_mixed", MODEL = "yolo26n-cbam", DATA_NAME = "mixed", EPOCHS = 50, FIRE_AUG = True |
| R1 | C | RUN = "y5s_indoor", MODEL = "yolov5s" |
| R6 | C | RUN = "y26n_noaug_indoor", AUGMENT = False |
| R9 (optional) | C | RUN = "y5s_paperhyp_indoor", MODEL = "yolov5s", PAPER_HYP = True |
| R11 | B or C | RUN = "y26n_mixed_640", DATA_NAME = "mixed", IMGSZ = 640, FIRE_AUG = True |
| R12 | B or C | RUN = "y26s_mixed_640", MODEL = "yolo26s", DATA_NAME = "mixed", IMGSZ = 640, FIRE_AUG = True |
| R13 (leakage test) | A | RUN = "y26n_indoor_published", DATA_NAME = "indoor_published" |
| R14 (leakage test) | A | RUN = "y5s_indoor_published", MODEL = "yolov5s", DATA_NAME = "indoor_published" |
| R15 (R4 repeated) | A | RUN = "y26n_indoor_seed1", SEED = 1 |
| R16 (R13 repeated) | A | RUN = "y26n_indoor_published_seed1", DATA_NAME = "indoor_published", SEED = 1 |
| R17 (leakage test) | A | RUN = "y26n_indoor_planted25", DATA_NAME = "indoor_planted25" |
| R18 (leakage test) | A | RUN = "y26n_indoor_planted50", DATA_NAME = "indoor_planted50" |
| Autoencoders | A | notebook 04, nothing to change |
| Final evaluation | A | notebook 05, with every zip attached |

## Before a long run

1. Set SMOKE_TEST = True and run the notebook. It trains for 1 epoch and prints the expected time.
2. Compare the **split ID** printed under "Prepare data" with the others. It must be the same for everyone.
3. Set SMOKE_TEST = False and run it again.

## Rules

- Keep EPOCHS, IMGSZ and BATCH the same across R1 to R6 and R9.
- R13, R14 and R16 to R18 have leaked photos on purpose. Never compare their indoor scores with normal runs; notebook 05 does the fair comparison.
- Put results/<RUN>.zip in the shared Drive folder after every run.
- **R7b on Kaggle:** upload the R3 zip as a private Kaggle dataset and attach it with **Add Input**. The notebook finds its best.pt by the run name.
- **Notebook 05 on Kaggle:** upload all run zips plus leakage.zip and ae.zip as one private Kaggle dataset, then attach it with **Add Input**.
