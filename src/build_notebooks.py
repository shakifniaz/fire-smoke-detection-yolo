"""Builds the project notebooks. Each notebook embeds fsd_utils.py so it runs on its own."""
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "notebooks"
OUT.mkdir(parents=True, exist_ok=True)
UTILS = (HERE / "fsd_utils.py").read_text(encoding="utf-8")


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


SETUP_MD = """
**How to run**
- **Kaggle:** Settings → Accelerator **GPU T4 x2 or P100**, Internet **On**. For long runs use **Save Version → Save & Run All (Commit)** so it keeps running with the browser closed; results appear under the version's **Output** tab.
- **Colab:** Runtime → Change runtime type → pick a GPU, then Run all. Allow Google Drive when asked: runs and results are saved in
  the Drive folder `fire-smoke-detection`. Keep the tab open while it trains.
- **Laptop:** open this folder in VS Code, pick the **Python (fire)** kernel, Run All.
- The datasets download by themselves. On Kaggle, attaching `home-fire-dataset` and `smoke-fire-detection-yolo` with **Add Input** is faster.
- When it finishes, put the zip named at the end of the notebook in the shared Drive folder.
"""

INSTALL = """
# Install anything missing (fast if already installed)
import importlib.metadata, importlib.util, subprocess, sys
for pkg, mod in [("imagehash", "imagehash"), ("albumentations", "albumentations"),
                 ("kagglehub", "kagglehub"), ("opencv-python", "cv2"),
                 ("scikit-learn", "sklearn"), ("pandas", "pandas"), ("matplotlib", "matplotlib"), ("seaborn", "seaborn")]:
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg])
# One fixed Ultralytics version for the whole team, installed before anything imports it
ULTRALYTICS = "8.4.247"
try:
    have = importlib.metadata.version("ultralytics")
except importlib.metadata.PackageNotFoundError:
    have = None
if have != ULTRALYTICS:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS}"], check=True)
"""

WRITE_UTILS = "%%writefile fsd_utils.py\n" + UTILS

IMPORT = """
import sys
if "google.colab" in sys.modules:   # Colab: save runs and results to Google Drive
    from google.colab import drive
    drive.mount("/content/drive")
import importlib, fsd_utils
importlib.reload(fsd_utils)
from fsd_utils import *
import pandas as pd, matplotlib.pyplot as plt
print(device_info())
"""


def header(title, body):
    return [md(f"# {title}\n\n{body.strip()}\n\n{SETUP_MD}"), code(INSTALL),
            md("Shared helper code (same in every notebook; nothing to edit here)."), code(WRITE_UTILS), code(IMPORT)]


def save(name, cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, OUT / name)
    print("wrote", OUT / name)


# ======================================================================================
# 01 data audit
# ======================================================================================
save("01_data_audit.ipynb", header("01 · Download and audit the datasets", """
Downloads **Home-fire** (the main indoor dataset, Peng and Kim 2025), **D-Fire** (external dataset, Kaggle version
linked from its GitHub README) and the **Zenodo Indoor Fire Smoke** dataset (Putra 2025, a second, independent indoor set used
only for testing), maps them to one class order (**0 = fire, 1 = smoke**), builds the D-Fire subsets used for
fine-tuning and mixed training, splits Home-fire again so that near-copies stay together, and writes the audit tables and figures for the report.

Run time: about 10 to 20 minutes, mostly downloading. GPU not needed.
""") + [
    md("## 1. Download and build the processed datasets"),
    code("""
yamls = prepare_all()
"""),
    md("## 2. Record dataset versions (for the reproducibility appendix)"),
    code("""
AUD = RESULTS / "data_audit"; AUD.mkdir(parents=True, exist_ok=True)
prep = json.loads((PROC / "indoor" / "done.json").read_text())
info = {"downloaded": time.strftime("%Y-%m-%d %H:%M"), "main_dataset": MAIN_NAME, "main_source": HOMEFIRE_KAGGLE if MAIN_DATASET == "homefire" else "from the authors",
        "main_photos_before": prep["before"], "main_photos_after": prep["after"], "split_id": prep["split_id"], "near_copy_groups": prep["groups"],
        "zenodo_source": ZENODO_URL, "dfire_source": DFIRE_KAGGLE,
        "dfire_train_subset": DFIRE_TRAIN_SUB, "dfire_val_subset": DFIRE_VAL_SUB, "seed": SEED, "device": device_info()}
(AUD / "dataset_versions.json").write_text(json.dumps(info, indent=2, default=str))
info
"""),
    md("## 3. Counts per split and class\n\nHome-fire is published as 3,900 training, 1,300 validation and 1,300 test photos. We keep all photos and about the same sizes, but split them again so that near-copies are never in two splits."),
    code("""
rows = []
for ds, splits in [("indoor", ["train", "val", "test"]), ("dfire", ["train_sub", "val_sub", "test"]), ("zen", ["test"])]:
    if not (PROC / ds / splits[-1] / "images").exists(): continue
    for s in splits:
        rows.append({"dataset": ds, "split": s, **split_stats(PROC / ds / s)})
stats = pd.DataFrame(rows)
stats.to_csv(AUD / "split_stats.csv", index=False)
tot = stats[stats.dataset == "indoor"][["images", "fire_boxes", "smoke_boxes"]].sum()
print(MAIN_NAME, "totals:", {k: int(v) for k, v in tot.items()}, "| published split:", prep["before"])
stats
"""),
    md("## 4. Label overlays (check that boxes and classes look right)"),
    code("""
import cv2, random
def draw(img_path, ax):
    im = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    for c, x1, y1, x2, y2 in gt_boxes(img_path):
        col = (255, 60, 0) if int(c) == 0 else (0, 180, 255)
        cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        cv2.putText(im, CLASSES[int(c)], (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    ax.imshow(im); ax.axis("off"); ax.set_title(img_path.name[:28], fontsize=7)

for ds, s in [("indoor", "train"), ("dfire", "test"), ("zen", "test")]:
    if not (PROC / ds / s / "images").exists(): continue
    imgs = list_images(PROC / ds / s / "images")
    random.Random(0).shuffle(imgs)
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    for p, ax in zip(imgs[:12], axes.ravel()):
        draw(p, ax)
    fig.suptitle(f"{ds} {s}: orange = fire, blue = smoke"); fig.tight_layout()
    fig.savefig(AUD / f"overlay_{ds}_{s}.png", dpi=110); plt.show()
"""),
    md("## 5. Box size distribution: indoor vs D-Fire\n\nSmall boxes (distant smoke) are a likely reason for cross-domain drops."),
    code("""
def areas(folder):
    out = {0: [], 1: []}
    for lab in (folder / "labels").glob("*.txt"):
        for c, _, _, w, h in read_labels(lab):
            out[int(c)].append(w * h * 100)
    return out
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, c in zip(axes, [0, 1]):
    for ds, s in [("indoor", "test"), ("dfire", "test"), ("zen", "test")]:
        if not (PROC / ds / s / "labels").exists(): continue
        a = areas(PROC / ds / s)[c]
        ax.hist(np.log10(np.array(a) + 1e-3), bins=40, alpha=0.5, density=True, label=f"{ds} (n={len(a)})")
    ax.set_title(f"{CLASSES[c]} box area, log10(% of image)"); ax.legend()
fig.tight_layout(); fig.savefig(AUD / "box_area_hist.png", dpi=110); plt.show()
"""),
    md("## 6. Package results\n\nPut `data_audit.zip` in the shared Drive folder."),
    code("""
zip_folder(AUD, RESULTS / "data_audit.zip")
"""),
])

# ======================================================================================
# 02 leakage
# ======================================================================================
save("02_leakage_check.ipynb", header("02 · Data leakage check", """
Looks for the same or nearly the same image in more than one split, which inflates test scores:

1. **Perceptual hash (pHash)** near-copies (Hamming distance ≤ 10 of 64 bits), inside the main dataset and across datasets.
2. **Roboflow filename check:** Roboflow exports name files `original_jpg.rf.<hash>.jpg`; the same original in two splits is leakage.
3. Shows how much leakage the published split had, and checks that our new split has none left.
4. Writes **clean test lists** (leaked images removed). Notebook 05 scores every model on both the full and the clean test set.

Run time: about 10 minutes on CPU. Run notebook 01 first in the same session (or let this notebook download the data again).
""") + [
    code("""
yamls = prepare_all()
LEAK = RESULTS / "leakage"; LEAK.mkdir(parents=True, exist_ok=True)
HAMMING = NEAR_COPY_BITS
groups = {"indoor_train": PROC/"indoor"/"train", "indoor_val": PROC/"indoor"/"val", "indoor_test": PROC/"indoor"/"test",
          "dfire_train_sub": PROC/"dfire"/"train_sub", "dfire_val_sub": PROC/"dfire"/"val_sub", "dfire_test": PROC/"dfire"/"test"}
if (PROC / "zen" / "test" / "images").exists():
    groups["zen_test"] = PROC / "zen" / "test"
"""),
    md("## 1. Hash every image"),
    code("""
from tqdm.auto import tqdm
recs, hashes = [], []
for g, folder in groups.items():
    ps = list_images(folder / "images")
    hashes.append(image_hashes(ps))
    recs += [{"group": g, "name": p.name} for p in ps]
    print(g, len(ps))
H = np.concatenate(hashes)  # N x 8 bytes
G = np.array([r["group"] for r in recs]); NAMES = np.array([r["name"] for r in recs])
print(len(recs), "images hashed")
"""),
    md("## 2. Leakage in the published split\n\nPublished test photos that had a near-copy in the published training or validation photos. Our preparation step fixes this by splitting the photos again in groups."),
    code("""
prep = json.loads((PROC / "indoor" / "done.json").read_text())
gone = pd.DataFrame(prep["published_leaks"], columns=["test_image", "copy_in", "copy", "bits"])
gone.to_csv(LEAK / "published_split_leaks.csv", index=False)
n = prep["before"]["test"]
before_after = pd.DataFrame([{"split": "published", **prep["before"], "leaked test photos": len(gone), "leaked %": round(100 * len(gone) / n, 1)}])
before_after.to_csv(LEAK / "published_split_summary.csv", index=False)
print(MAIN_NAME, "| groups:", prep["groups"], "| largest group:", prep["largest_group"], "| new split:", prep["after"], "| split ID:", prep["split_id"])
before_after
"""),
    md("## 3. Near-copy pairs that remain across groups"),
    code("""
pairs = []
for i in tqdm(range(0, len(H), 256)):
    d = hamming(H[i:i+256], H)  # chunk x N hamming distances
    a, b = np.nonzero(d <= HAMMING)
    for x, y in zip(a + i, b):
        if x < y and G[x] != G[y]:
            pairs.append((G[x], NAMES[x], G[y], NAMES[y], int(d[x - i, y])))
pairs = pd.DataFrame(pairs, columns=["group_a", "name_a", "group_b", "name_b", "hamming"])
pairs.to_csv(LEAK / "near_duplicate_pairs.csv", index=False)
summary = pairs.groupby(["group_a", "group_b"]).size().rename("pairs").reset_index()
summary
"""),
    md("## 4. Roboflow source-image check"),
    code("""
base = pd.DataFrame({"group": G, "name": NAMES})
base["source"] = [source_name(n) for n in NAMES]
indoor = base[base.group.str.startswith("indoor") & base.source.notna()]
multi = indoor.groupby("source").group.nunique()
leaky_sources = set(multi[multi > 1].index)
print(f"Roboflow-named photos in the main dataset: {len(indoor)} | source images appearing in more than one split: {len(leaky_sources)}")
rf_leaks = indoor[indoor.source.isin(leaky_sources)].sort_values("source")
rf_leaks.to_csv(LEAK / "roboflow_same_source.csv", index=False)
rf_leaks.head(20)
"""),
    md("## 5. Leakage table and clean test lists\n\nA test image is removed from the clean list if it has a near-duplicate or the same Roboflow source in any training or validation group (the main dataset or the D-Fire subsets, because the mixed and fine-tuned models train on those)."),
    code("""
train_like = {"indoor_train", "indoor_val", "dfire_train_sub", "dfire_val_sub"}
def leaked(test_group):
    bad = set()
    for _, r in pairs.iterrows():
        if r.group_a == test_group and r.group_b in train_like: bad.add(r.name_a)
        if r.group_b == test_group and r.group_a in train_like: bad.add(r.name_b)
    if test_group == "indoor_test":
        t = base[(base.group == "indoor_test") & base.source.isin(leaky_sources)]
        bad |= set(t.name)
    return bad
table = []
for tg in [g for g in ["indoor_test", "dfire_test", "zen_test"] if g in groups]:
    names = set(base[base.group == tg].name)
    bad = leaked(tg)
    (LEAK / f"{tg}_clean.txt").write_text("\\n".join(sorted(names - bad)))
    table.append({"test set": tg, "images": len(names), "leaked": len(bad), "leaked %": round(100 * len(bad) / max(len(names), 1), 1), "clean": len(names - bad)})
table = pd.DataFrame(table); table.to_csv(LEAK / "leakage_table.csv", index=False)
table
"""),
    md("## 6. Examples of leaked pairs (for the report)"),
    code("""
import cv2
ex = pairs[pairs.group_a.str.contains("test") | pairs.group_b.str.contains("test")].head(6)
if len(ex):
    fig, axes = plt.subplots(len(ex), 2, figsize=(7, 3 * len(ex)), squeeze=False)
    for k, (_, r) in enumerate(ex.iterrows()):
        for j, (g, n) in enumerate([(r.group_a, r.name_a), (r.group_b, r.name_b)]):
            im = cv2.cvtColor(cv2.imread(str(groups[g] / "images" / n)), cv2.COLOR_BGR2RGB)
            axes[k, j].imshow(im); axes[k, j].axis("off"); axes[k, j].set_title(f"{g}\\n{n[:30]} (d={r.hamming})", fontsize=7)
    fig.tight_layout(); fig.savefig(LEAK / "leaked_examples.png", dpi=110); plt.show()
else:
    print("No near-duplicate pairs touch a test set.")
"""),
    code("""
zip_folder(LEAK, RESULTS / "leakage.zip")
"""),
])

# ======================================================================================
# 03 training
# ======================================================================================
save("03_train_detector.ipynb", header("03 · Train a detector", """
One notebook for every detector run. **Only edit the settings cell**, then Run All.

| Run | RUN | MODEL | DATA | other settings |
|---|---|---|---|---|
| R1 | `y5s_indoor` | `yolov5s` | `indoor` | |
| R2 | `y8n_indoor` | `yolov8n` | `indoor` | |
| R3 | `y11n_indoor` | `yolo11n` | `indoor` | |
| R4 | `y26n_indoor` | `yolo26n` | `indoor` | |
| R5 | `y26n_cbam_indoor` | `yolo26n-cbam` | `indoor` | |
| R6 | `y26n_noaug_indoor` | `yolo26n` | `indoor` | `AUGMENT = False` |
| R7 | `y26n_ft_dfire` | `yolo26n` | `dfire_ft` | `FINETUNE_FROM = "y26n_indoor"`, `FREEZE = 10`, `EPOCHS = 30` |
| R7b | `y11n_ft_dfire` | `yolo11n` | `dfire_ft` | `FINETUNE_FROM = "y11n_indoor"`, `FREEZE = 10`, `EPOCHS = 30` |
| R8 | `y26n_mixed` | `yolo26n` | `mixed` | `FIRE_AUG = True`, `EPOCHS = 50` |
| R9 | `y5s_paperhyp_indoor` | `yolov5s` | `indoor` | `PAPER_HYP = True` |
| R10 "ours" | `y26n_cbam_mixed` | `yolo26n-cbam` | `mixed` | `FIRE_AUG = True`, `EPOCHS = 50` |

`indoor` is the main indoor dataset (Home-fire). For R7 and R7b, the notebook finds the earlier `best.pt` by its run name: on Colab
in your Drive, on a laptop in `runs/`, and on Kaggle in the results you attach with **Add Input**.

**Smoke test first:** set `SMOKE_TEST = True` to run 1 epoch and print the projected time for the full run.

YOLOv5s uses the **original YOLOv5 repository** (as in the paper). The other models use the **Ultralytics** package.
All runs: image size 416, SGD with lr0 0.01, patience 100, seed 42, COCO-pretrained starting weights.
""") + [
    md("## Settings (edit this cell only)"),
    code("""
RUN = "y26n_indoor"          # unique run name, see the table above
MODEL = "yolo26n"         # yolov5s | yolov8n | yolo11n | yolo26n | yolo26n-cbam
DATA_NAME = "indoor"         # indoor | dfire_ft | mixed
EPOCHS = 100
IMGSZ = 416
BATCH = 16                # use 8 on a GPU with 4 GB
AUGMENT = True            # False = augmentation ablation (R6)
FIRE_AUG = False          # True = extra blur / noise / low light / haze augmentation (R8)
FINETUNE_FROM = None      # run name (or path to a best.pt) to start from (R7, R7b)
FREEZE = None             # 10 freezes the backbone while fine-tuning
PAPER_HYP = False         # YOLOv5 only: the paper's GA-tuned hyperparameters (R9)
SMOKE_TEST = False        # True = 1 epoch, prints projected time
SEED = 42
"""),
    md("## Prepare data"),
    code("""
if FINETUNE_FROM:
    FINETUNE_FROM = find_weights(FINETUNE_FROM)   # checked first, so a wrong name fails before the downloads
need_dfire = True   # D-Fire is also needed for the quick cross-domain check at the end
yamls = prepare_all(need_dfire=need_dfire)
data_yaml = yamls[DATA_NAME]
epochs = 1 if SMOKE_TEST else EPOCHS
run_name = RUN + ("_smoketest" if SMOKE_TEST else "")
import torch
device = 0 if torch.cuda.is_available() else "cpu"
print("device:", device_info().get("gpu"), "| data:", data_yaml)
"""),
    md("## Train"),
    code("""
seed_everything(SEED)
t0 = time.time()
run_dir = RUNS / run_name
if MODEL == "yolov5s":
    setup_yolov5()
    hyp = yolov5_hyp(paper=PAPER_HYP, augment=AUGMENT)
    cmd = [sys.executable, str(YOLOV5_DIR / "train.py"), "--img", str(IMGSZ), "--batch", str(BATCH), "--epochs", str(epochs),
           "--data", str(data_yaml), "--weights", str(FINETUNE_FROM or "yolov5s.pt"), "--optimizer", "SGD", "--hyp", str(hyp),
           "--patience", "100", "--seed", str(SEED), "--project", str(RUNS), "--name", run_name, "--exist-ok",
           "--workers", str(default_workers()), "--device", str(device)]
    if FREEZE:
        cmd += ["--freeze", str(FREEZE)]
    print(" ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(YOLOV5_DIR))
    for line in proc.stdout:
        if "it/s" not in line and "s/it" not in line:   # skip progress-bar spam
            print(line, end="")
    assert proc.wait() == 0, "YOLOv5 training failed, see the log above"
else:
    from ultralytics import YOLO
    register_cbam()
    start = FINETUNE_FROM or {"yolov8n": "yolov8n.pt", "yolo11n": "yolo11n.pt", "yolo26n": "yolo26n.pt"}.get(MODEL)
    if start is None and MODEL == "yolo26n-cbam":
        start = build_cbam_init()
    args = dict(data=str(data_yaml), epochs=epochs, imgsz=IMGSZ, batch=BATCH, optimizer="SGD", lr0=0.01, patience=100,
                seed=SEED, deterministic=True, project=str(RUNS), name=run_name, exist_ok=True,
                workers=default_workers(), device=device, plots=True)
    if FREEZE:
        args["freeze"] = FREEZE
    if not AUGMENT:
        args.update(NO_AUG)
    if FIRE_AUG:
        args["augmentations"] = fire_augmentations()
    YOLO(str(start)).train(**args)
minutes = (time.time() - t0) / 60
settings = dict(run=run_name, model=MODEL, data=DATA_NAME, main_dataset=MAIN_DATASET, split_id=split_id(), epochs=epochs, imgsz=IMGSZ, batch=BATCH, augment=AUGMENT,
                fire_aug=FIRE_AUG, finetune_from=str(FINETUNE_FROM), freeze=FREEZE, paper_hyp=PAPER_HYP, seed=SEED,
                optimizer="SGD", lr0=0.01, train_minutes=round(minutes, 1), **{f"env_{k}": v for k, v in device_info().items()})
(run_dir / "fsd_meta.json").write_text(json.dumps(settings, indent=2, default=str))
print(f"Training took {minutes:.1f} min")
if SMOKE_TEST:
    print(f"Projected time for {EPOCHS} epochs: about {minutes * EPOCHS / 60:.1f} h (first epoch includes setup, so this is an upper bound)")
"""),
    md("## Quick evaluation with the shared evaluator\n\nConfidence threshold is chosen on the **validation** set (max F1), then applied unchanged to the test sets. Notebook 05 does the full evaluation."),
    code("""
best = run_dir / "weights" / "best.pt"
det = Detector(best, imgsz=IMGSZ)
sets = test_sets()
val_key = "dfire_val" if DATA_NAME == "dfire_ft" else "indoor_val"
val_preds = run_predictions(det, sets[val_key] + (sets["dfire_val"] if DATA_NAME == "mixed" else []))
thr = evaluate(val_preds)["metrics"]["conf_thr"]
rows = []
for key in ["indoor_test", "dfire_test", "zen_test"]:
    if sets.get(key):
        m = evaluate(run_predictions(det, sets[key]), conf_thr=thr)["metrics"]
        rows.append({"run": run_name, "test": key, **m})
ms = det.time_per_image(sets["indoor_test"])
quick = pd.DataFrame(rows); quick["ms_per_img"] = round(ms, 2)
quick.to_csv(run_dir / "quick_eval.csv", index=False)
quick[["run", "test", "conf_thr", "P", "R", "mAP50", "mAP50_95", "fire_R", "smoke_R", "ms_per_img"]].round(3)
"""),
    md("## Save and package\n\nPut the zip printed below in the shared Drive folder. Kaggle: version → **Output** tab → download. Colab: it is already in your own Drive, in `fire-smoke-detection/results`."),
    code("""
row = dict(settings)
for r in rows:
    row.update({f"{r['test'].replace('_test', '')}_{k}": v for k, v in r.items() if k in ("mAP50", "mAP50_95", "P", "R", "smoke_R", "fire_R")})
row["ms_per_img"] = round(ms, 2)
log_experiment(row)
shutil.copy2(RESULTS / "experiment_log.csv", run_dir / "experiment_log_row.csv")
zip_folder(run_dir, RESULTS / f"{run_name}.zip")
"""),
])

# ======================================================================================
# 04 autoencoders
# ======================================================================================
save("04_autoencoders_dimred.ipynb", header("04 · Autoencoders and dimensionality reduction", """
- **Autoencoder (AE):** trained only on the main indoor training images. Its reconstruction error is a **domain-shift score**:
  indoor test images should reconstruct well, D-Fire images worse.
- **Sparse autoencoder (SAE):** same network with an L1 penalty on a ReLU code, giving sparser, more selective features.
- **Denoising autoencoder (DAE):** learns to undo noise, blur and darkening. Notebook 05 uses it to test whether denoising
  restores YOLO26n's detections on degraded images.
- **Dimensionality reduction:** PCA vs AE at the same 128-dim bottleneck, then t-SNE maps of the codes.

Run time: about 30 to 40 minutes on a T4 or the RTX 3050 Ti.
""") + [
    md("## Settings"),
    code("""
IMG = 128          # autoencoder input size
LATENT = 128       # bottleneck size (also the PCA size)
EPOCHS = 30
BATCH = 64
L1 = 1e-3          # sparsity weight for the sparse autoencoder
DAE_EPOCHS = 25
DAE_CROP = 128
"""),
    code("""
import torch, torch.nn as nn, torch.nn.functional as Fnn
yamls = prepare_all()
AE_DIR = RESULTS / "ae"; AE_DIR.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
seed_everything()
sets = test_sets()
train_p = list_images(PROC / "indoor" / "train" / "images")
X_tr = load_images(train_p, IMG); X_va = load_images(sets["indoor_val"], IMG)
X_te = load_images(sets["indoor_test"], IMG); X_df = load_images(sets["dfire_test"], IMG)
print(X_tr.shape, X_va.shape, X_te.shape, X_df.shape)
to_t = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).float().div(255)
ConvAE, DenoisingAE = torch_models()
"""),
    md("## 1. Train the autoencoder and the sparse autoencoder"),
    code("""
def train_ae(sparse):
    m = ConvAE(LATENT, IMG, sparse=sparse).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    hist = []
    for ep in range(EPOCHS):
        m.train(); perm = np.random.permutation(len(X_tr)); tot = 0
        for i in range(0, len(perm), BATCH):
            x = to_t(X_tr[perm[i:i+BATCH]]).to(dev)
            xh, z = m(x)
            loss = Fnn.mse_loss(xh, x) + (L1 * z.abs().mean() if sparse else 0)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(x)
        m.eval()
        with torch.no_grad():
            vl = np.mean([Fnn.mse_loss(m(to_t(X_va[i:i+BATCH]).to(dev))[0], to_t(X_va[i:i+BATCH]).to(dev)).item() for i in range(0, len(X_va), BATCH)])
        hist.append((tot / len(perm), vl))
        print(f"{'SAE' if sparse else 'AE'} epoch {ep+1}/{EPOCHS} train {hist[-1][0]:.5f} val {vl:.5f}")
    torch.save(m.state_dict(), AE_DIR / f"{'sae' if sparse else 'ae'}.pt")
    return m, hist

ae, h_ae = train_ae(False)
sae, h_sae = train_ae(True)
plt.plot([h[1] for h in h_ae], label="AE val"); plt.plot([h[1] for h in h_sae], label="SAE val"); plt.yscale("log"); plt.legend(); plt.xlabel("epoch"); plt.ylabel("MSE")
plt.savefig(AE_DIR / "ae_loss.png", dpi=110); plt.show()
"""),
    md("## 2. Codes and per-image reconstruction error"),
    code("""
def codes_and_err(m, X):
    Z, E = [], []
    with torch.no_grad():
        for i in range(0, len(X), BATCH):
            x = to_t(X[i:i+BATCH]).to(dev); xh, z = m(x)
            Z.append(z.cpu().numpy()); E.append(((xh - x) ** 2).mean((1, 2, 3)).cpu().numpy())
    return np.concatenate(Z), np.concatenate(E)
out = {}
for name, m in [("ae", ae), ("sae", sae)]:
    m.eval()
    for key, X in [("indoor_test", X_te), ("dfire_test", X_df)]:
        out[(name, key)] = codes_and_err(m, X)
err = pd.concat([pd.DataFrame({"image": [p.name for p in sets[k]], "dataset": k, "ae_err": out[("ae", k)][1], "sae_err": out[("sae", k)][1]})
                 for k in ["indoor_test", "dfire_test"]])
err.to_csv(AE_DIR / "recon_error_per_image.csv", index=False)
"""),
    md("## 3. PCA vs autoencoders at the same bottleneck size"),
    code("""
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
flat = lambda X: X.reshape(len(X), -1).astype(np.float32) / 255
pca = PCA(min(LATENT, len(X_tr) - 1), svd_solver="randomized", random_state=SEED).fit(flat(X_tr))
def pca_err(X):
    F = flat(X); return ((pca.inverse_transform(pca.transform(F)) - F) ** 2).mean(1)
pe = {"indoor_test": pca_err(X_te), "dfire_test": pca_err(X_df)}
rows = []
for name, e_in, e_out in [("PCA", pe["indoor_test"], pe["dfire_test"]),
                          ("Autoencoder", out[("ae", "indoor_test")][1], out[("ae", "dfire_test")][1]),
                          ("Sparse autoencoder", out[("sae", "indoor_test")][1], out[("sae", "dfire_test")][1])]:
    auc = roc_auc_score(np.r_[np.zeros(len(e_in)), np.ones(len(e_out))], np.r_[e_in, e_out])
    rows.append({"method": name, "latent_dim": LATENT, "MSE_indoor_test": e_in.mean(), "MSE_dfire_test": e_out.mean(),
                 "shift_ratio": e_out.mean() / e_in.mean(), "AUROC_indoor_vs_dfire": auc})
for name in ["ae", "sae"]:
    z = out[(name, "indoor_test")][0]
    rows[1 if name == "ae" else 2]["pct_codes_near_zero"] = float((np.abs(z) < 1e-3).mean() * 100)
comp = pd.DataFrame(rows); comp.to_csv(AE_DIR / "pca_vs_ae.csv", index=False)
print("PCA explained variance with", LATENT, "components:", round(pca.explained_variance_ratio_.sum(), 3))
comp.round(4)
"""),
    code("""
fig, ax = plt.subplots(figsize=(7, 4))
for k, c in [("indoor_test", "tab:blue"), ("dfire_test", "tab:red")]:
    ax.hist(out[("ae", k)][1], bins=50, alpha=0.55, density=True, color=c, label=k)
ax.set_xlabel("autoencoder reconstruction MSE"); ax.set_title("Domain shift seen by the indoor-trained autoencoder"); ax.legend()
fig.savefig(AE_DIR / "recon_error_hist.png", dpi=110); plt.show()
n = 6
fig, axes = plt.subplots(4, n, figsize=(2 * n, 8))
with torch.no_grad():
    for r, (X, lab) in enumerate([(X_te, "indoor"), (X_df, "D-Fire")]):
        idx = np.random.RandomState(0).choice(len(X), n, replace=False)
        rec = ae(to_t(X[idx]).to(dev))[0].permute(0, 2, 3, 1).cpu().numpy()
        for j in range(n):
            axes[2*r, j].imshow(X[idx[j]]); axes[2*r+1, j].imshow(rec[j])
            axes[2*r, j].set_title(f"{lab} input", fontsize=7); axes[2*r+1, j].set_title("AE output", fontsize=7)
for a in axes.ravel(): a.axis("off")
fig.tight_layout(); fig.savefig(AE_DIR / "recon_examples.png", dpi=110); plt.show()
"""),
    md("## 4. t-SNE maps of the codes"),
    code("""
from sklearn.manifold import TSNE
def content(p):
    c = set(read_labels(label_for(p))[:, 0].astype(int).tolist())
    return "both" if c == {0, 1} else "fire" if c == {0} else "smoke" if c == {1} else "none"
rng = np.random.RandomState(SEED)
i_in = rng.choice(len(X_te), min(800, len(X_te)), replace=False); i_out = rng.choice(len(X_df), min(800, len(X_df)), replace=False)
dom = np.r_[["indoor"] * len(i_in), ["D-Fire"] * len(i_out)]
cont = np.r_[[content(sets["indoor_test"][i]) for i in i_in], [content(sets["dfire_test"][i]) for i in i_out]]
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
feats = {"PCA": np.r_[pca.transform(flat(X_te[i_in])), pca.transform(flat(X_df[i_out]))],
         "Autoencoder": np.r_[out[("ae", "indoor_test")][0][i_in], out[("ae", "dfire_test")][0][i_out]],
         "Sparse AE": np.r_[out[("sae", "indoor_test")][0][i_in], out[("sae", "dfire_test")][0][i_out]]}
for j, (name, Fz) in enumerate(feats.items()):
    Fz = PCA(min(50, Fz.shape[1], len(Fz) - 1), random_state=SEED).fit_transform(Fz)
    T = TSNE(2, perplexity=min(30, (len(Fz) - 1) / 3), random_state=SEED, init="pca").fit_transform(Fz)
    for lab in ["indoor", "D-Fire"]:
        axes[0, j].scatter(*T[dom == lab].T, s=4, label=lab)
    for lab in ["fire", "smoke", "both", "none"]:
        axes[1, j].scatter(*T[cont == lab].T, s=4, label=lab)
    axes[0, j].set_title(f"{name}: coloured by dataset"); axes[1, j].set_title(f"{name}: coloured by content")
    axes[0, j].legend(markerscale=3); axes[1, j].legend(markerscale=3)
fig.tight_layout(); fig.savefig(AE_DIR / "tsne.png", dpi=110); plt.show()
"""),
    md("## 5. Denoising autoencoder"),
    code("""
X_tr416 = load_images(train_p, 416)
dae = DenoisingAE().to(dev); opt = torch.optim.Adam(dae.parameters(), 1e-3)
rng = np.random.default_rng(SEED)
def batch_pairs(n):
    idx = rng.integers(0, len(X_tr416), n); clean, noisy = [], []
    for i in idx:
        y0, x0 = rng.integers(0, 416 - DAE_CROP, 2); c = X_tr416[i, y0:y0+DAE_CROP, x0:x0+DAE_CROP]
        clean.append(c); noisy.append(corrupt(c, rng.choice(["noise", "blur", "dark", "mixed"]), rng))
    return to_t(np.stack(noisy)).to(dev), to_t(np.stack(clean)).to(dev)
steps = max(1, len(X_tr416) // BATCH)
for ep in range(DAE_EPOCHS):
    dae.train(); tot = 0
    for _ in range(steps):
        xn, xc = batch_pairs(BATCH); loss = Fnn.l1_loss(dae(xn), xc)
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
    print(f"DAE epoch {ep+1}/{DAE_EPOCHS} L1 {tot/steps:.4f}")
torch.save(dae.state_dict(), AE_DIR / "dae.pt")
"""),
    code("""
def psnr(a, b): return 10 * np.log10(1.0 / (np.mean((a.astype(np.float32)/255 - b.astype(np.float32)/255) ** 2) + 1e-12))
X_te416 = load_images(sets["indoor_test"][:200], 416); rng2 = np.random.default_rng(1)
res = []; dae.eval()
for kind in ["noise", "blur", "dark", "mixed"]:
    noisy = np.stack([corrupt(x, kind, rng2) for x in X_te416])
    with torch.no_grad():
        den = np.concatenate([dae(to_t(noisy[i:i+8]).to(dev)).clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy() for i in range(0, len(noisy), 8)])
    res.append({"corruption": kind, "PSNR_corrupted": np.mean([psnr(a, b) for a, b in zip(noisy, X_te416)]),
                "PSNR_denoised": np.mean([psnr(a, b) for a, b in zip(den, X_te416)])})
    if kind == "mixed":
        fig, axes = plt.subplots(3, 4, figsize=(12, 9))
        for j in range(4):
            for r, (im, t) in enumerate([(X_te416[j], "clean"), (noisy[j], "corrupted"), (den[j], "denoised")]):
                axes[r, j].imshow(im); axes[r, j].set_title(t, fontsize=8); axes[r, j].axis("off")
        fig.tight_layout(); fig.savefig(AE_DIR / "dae_examples.png", dpi=110); plt.show()
dres = pd.DataFrame(res); dres.to_csv(AE_DIR / "dae_psnr.csv", index=False); dres.round(2)
"""),
    code("""
zip_folder(AE_DIR, RESULTS / "ae.zip")
"""),
])

# ======================================================================================
# 05 evaluation and XAI
# ======================================================================================
save("05_eval_xai.ipynb", header("05 · Full evaluation, robustness and explainability", """
Scores every trained model with **one shared evaluator** on:
indoor test, indoor *clean* test (leaked images removed), the Zenodo indoor set (a second, independent indoor dataset)
and the D-Fire test set. The confidence threshold for each model is picked
on its own validation data, never on a test set.

Then: denoising-autoencoder robustness test, autoencoder error vs detector misses, and EigenCAM heatmaps.

**Before running:** put the run zips from notebook 03 (and `leakage.zip`, `ae.zip`) into a folder named `incoming` next to this
notebook (laptop) or attach them as a Kaggle dataset. The notebook unpacks them.
""") + [
    md("## Settings"),
    code("""
INCOMING = [WORK / "incoming"] + ([Path("/kaggle/input")] if IS_KAGGLE else [])
MAIN_MODEL = "y26n_indoor"          # model used for the robustness and AE-vs-detector analyses
CAM_MODELS = ["y5s_indoor", "y26n_indoor", "y26n_cbam_indoor", "y26n_cbam_mixed"]
IMGSZ = 416
"""),
    code("""
yamls = prepare_all()
EV = RESULTS / "eval"; EV.mkdir(parents=True, exist_ok=True)
for root in INCOMING:
    if not root.exists(): continue
    for z in root.rglob("*.zip"):
        dest = RUNS if z.stem not in ("leakage", "ae", "data_audit") else RESULTS
        with zipfile.ZipFile(z) as zf: zf.extractall(dest)
        print("unpacked", z.name, "->", dest)
    for b in root.rglob("best.pt"):        # already-unpacked run folders (e.g. Kaggle datasets)
        tgt = RUNS / b.parent.parent.name
        if not tgt.exists(): shutil.copytree(b.parent.parent, tgt)
    for mark, name in [("leakage_table.csv", "leakage"), ("dae.pt", "ae")]:   # Kaggle unpacks uploaded zips by itself
        for f in root.rglob(mark): shutil.copytree(f.parent, RESULTS / name, dirs_exist_ok=True)
models = {p.parent.parent.name: p for p in sorted(RUNS.glob("*/weights/best.pt")) if "smoketest" not in str(p)}
print("models found:", list(models))
sets = test_sets(); print({k: len(v) for k, v in sets.items()})
"""),
    md("## 1. Every model on every test set"),
    code("""
import pickle
rows, PRED = [], {}
for run, w in models.items():
    meta = json.loads((w.parent.parent / "fsd_meta.json").read_text()) if (w.parent.parent / "fsd_meta.json").exists() else {}
    if meta.get("split_id") != split_id():
        print(f"WARNING: {run} was trained on a different split ({meta.get('split_id')}, here {split_id()}), so its indoor scores are not comparable.")
    det = Detector(w, imgsz=IMGSZ)
    data = meta.get("data", "indoor")
    val = sets["dfire_val"] if data == "dfire_ft" else sets["indoor_val"] + (sets["dfire_val"] if data == "mixed" else [])
    thr = evaluate(run_predictions(det, val))["metrics"]["conf_thr"]
    ms = det.time_per_image(sets["indoor_test"])
    for key in ["indoor_test", "indoor_test_clean", "dfire_test", "dfire_test_clean", "zen_test", "zen_test_clean"]:
        if not sets.get(key): continue
        base_key = key.replace("_clean", "")
        if (run, base_key) not in PRED:
            PRED[(run, base_key)] = run_predictions(det, sets[base_key])
        preds = {p: v for p, v in PRED[(run, base_key)].items() if Path(p) in set(sets[key])}
        ev = evaluate(preds, conf_thr=thr)
        rows.append({"run": run, "model": meta.get("model"), "train_data": data, "test": key, "ms_per_img": round(ms, 2), **ev["metrics"]})
        if key in ("indoor_test", "dfire_test", "zen_test"):
            pd.DataFrame(ev["per_image"]).to_csv(EV / f"per_image_{run}_{key}.csv", index=False)
    print("done", run)
M = pd.DataFrame(rows); M.to_csv(EV / "metrics_all.csv", index=False)
with open(EV / "predictions.pkl", "wb") as f: pickle.dump(PRED, f)
M[["run", "test", "conf_thr", "P", "R", "F1", "mAP50", "mAP50_95", "fire_R", "smoke_P", "smoke_R", "ms_per_img"]].round(3)
"""),
    md("## 2. Generalization gap (indoor test minus D-Fire test)"),
    code("""
piv = M[M.test.isin(["indoor_test", "dfire_test", "zen_test"])].pivot_table(index="run", columns="test", values=["mAP50", "smoke_R"])
for other in ["dfire_test", "zen_test"]:
    if ("mAP50", other) in piv.columns:
        piv[("gap_" + other, "mAP50")] = piv[("mAP50", "indoor_test")] - piv[("mAP50", other)]
        piv[("gap_" + other, "smoke_R")] = piv[("smoke_R", "indoor_test")] - piv[("smoke_R", other)]
piv.to_csv(EV / "generalization_gap.csv"); piv.round(3)
"""),
    md("## 3. Denoising-autoencoder robustness test"),
    code("""
dae_w = RESULTS / "ae" / "dae.pt"
if MAIN_MODEL in models and dae_w.exists():
    det = Detector(models[MAIN_MODEL], imgsz=IMGSZ)
    thr = evaluate(run_predictions(det, sets["indoor_val"]))["metrics"]["conf_thr"]
    src = sets["indoor_test"]
    cor = corrupt_folder(src, DATA / "robust" / "corrupted")
    den = denoise_folder(dae_w, cor, DATA / "robust" / "denoised")
    rob = []
    for name, paths in [("clean", src), ("corrupted", cor), ("corrupted + DAE", den)]:
        m = evaluate(run_predictions(det, paths), conf_thr=thr)["metrics"]
        rob.append({"input": name, **{k: m[k] for k in ["mAP50", "P", "R", "fire_R", "smoke_R", "smoke_P"]}})
    rob = pd.DataFrame(rob); rob.to_csv(EV / "dae_robustness.csv", index=False); display(rob.round(3))
else:
    print("Skipped: need", MAIN_MODEL, "weights and results/ae/dae.pt")
"""),
    md("## 4. Does autoencoder error predict detector misses?"),
    code("""
from scipy.stats import spearmanr
ae_csv = RESULTS / "ae" / "recon_error_per_image.csv"
if ae_csv.exists() and MAIN_MODEL in models:
    err = pd.read_csv(ae_csv)
    parts = []
    for key in ["indoor_test", "dfire_test"]:
        pi = pd.read_csv(EV / f"per_image_{MAIN_MODEL}_{key}.csv"); pi["image"] = pi.image.map(lambda s: Path(s).name); pi["dataset"] = key
        parts.append(pi)
    J = pd.concat(parts).merge(err, on=["image", "dataset"])
    J = J[(J.n_fire + J.n_smoke) > 0].copy()
    J["recall"] = (J.hit_fire + J.hit_smoke) / (J.n_fire + J.n_smoke)
    rho, pval = spearmanr(J.ae_err, J.recall)
    J["err_quartile"] = pd.qcut(J.ae_err, 4, labels=["Q1 lowest", "Q2", "Q3", "Q4 highest"])
    q = J.groupby("err_quartile", observed=True).agg(images=("recall", "size"), mean_recall=("recall", "mean"), share_dfire=("dataset", lambda s: (s == "dfire_test").mean()))
    q.to_csv(EV / "ae_error_vs_recall.csv"); print(f"Spearman rho = {rho:.3f} (p = {pval:.2g})"); display(q.round(3))
    (EV / "ae_error_vs_recall_spearman.json").write_text(json.dumps({"rho": rho, "p": pval, "n": len(J)}))
else:
    print("Skipped: need results/ae/recon_error_per_image.csv and", MAIN_MODEL)
"""),
    md("## 5. EigenCAM heatmaps: hits, false alarms and missed smoke\n\nGreen = ground truth, red = prediction above the model's threshold. Heatmaps are qualitative evidence only."),
    code("""
def pick_examples(run, key, k=2):
    pi = pd.read_csv(EV / f"per_image_{run}_{key}.csv")
    hit = pi[(pi.n_smoke > 0) & (pi.hit_smoke == pi.n_smoke)].head(k)
    miss = pi[(pi.n_smoke > 0) & (pi.hit_smoke == 0)].head(k)
    fa = pi[(pi.n_fire + pi.n_smoke == 0) & (pi.n_pred > 0)].head(k)
    return [(Path(p), "smoke detected") for p in hit.image] + [(Path(p), "smoke missed") for p in miss.image] + [(Path(p), "false alarm") for p in fa.image]
import cv2
cams = [r for r in CAM_MODELS if r in models]
if MAIN_MODEL in models and cams:
    for key in ["indoor_test", "dfire_test"]:
        ex = pick_examples(MAIN_MODEL, key)
        if not ex: continue
        dets = {r: Detector(models[r], imgsz=IMGSZ) for r in cams}
        thrs = {r: M[(M.run == r) & (M.test == key)].conf_thr.iloc[0] for r in cams}
        fig, axes = plt.subplots(len(ex), len(cams), figsize=(4 * len(cams), 4 * len(ex)), squeeze=False)
        for i, (p, why) in enumerate(ex):
            for j, r in enumerate(cams):
                rgb, cam = eigencam(dets[r], p)
                im = overlay(rgb, cam).copy()
                sx, sy = IMGSZ / cv2.imread(str(p)).shape[1], IMGSZ / cv2.imread(str(p)).shape[0]
                for c, x1, y1, x2, y2 in gt_boxes(p):
                    cv2.rectangle(im, (int(x1*sx), int(y1*sy)), (int(x2*sx), int(y2*sy)), (0, 255, 0), 2)
                for x1, y1, x2, y2, cf, c in PRED[(r, key)][str(p)]:
                    if cf >= thrs[r]:
                        cv2.rectangle(im, (int(x1*sx), int(y1*sy)), (int(x2*sx), int(y2*sy)), (255, 0, 0), 2)
                axes[i, j].imshow(im); axes[i, j].axis("off"); axes[i, j].set_title(f"{r} | {why}", fontsize=8)
        fig.suptitle(f"EigenCAM on {key}"); fig.tight_layout(); fig.savefig(EV / f"eigencam_{key}.png", dpi=110); plt.show()
"""),
    code("""
zip_folder(EV, RESULTS / "eval.zip")
"""),
])
