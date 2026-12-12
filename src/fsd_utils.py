"""Shared helpers for the indoor fire and smoke detection project.

Every notebook writes this file next to itself and imports it, so each notebook
runs on its own on Kaggle, Colab or a local laptop.

Canonical classes everywhere: 0 = fire, 1 = smoke.
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------------------
# Paths and environment
# --------------------------------------------------------------------------------------
IS_KAGGLE = Path("/kaggle").exists()
IS_COLAB = "google.colab" in sys.modules
IS_WINDOWS = os.name == "nt"

if IS_KAGGLE:
    WORK = Path("/kaggle/working")
else:
    # Local: the project folder is the parent of the notebooks folder, or the cwd.
    _cwd = Path.cwd()
    WORK = _cwd.parent if _cwd.name == "notebooks" else _cwd
WORK = Path(os.environ.get("FSD_WORK", WORK))

DATA = WORK / "data"
RAW = DATA / "raw"
PROC = DATA / "processed"
YAMLS = DATA / "yaml"
RESULTS = WORK / "results"
RUNS = WORK / "runs"
for _p in (RAW, PROC, YAMLS, RESULTS, RUNS):
    _p.mkdir(parents=True, exist_ok=True)

CLASSES = ["fire", "smoke"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42

IFS_HF_REPO = "shahriar-5/IFireSmoke"  # linked from the paper's data-availability statement
DFIRE_KAGGLE = "sayedgamal99/smoke-fire-detection-yolo"  # "Kaggle version" linked from the D-Fire README

ZENODO_URL = "https://zenodo.org/records/15826133/files/Indoor%20Fire%20Smoke.zip?download=1"  # Putra (2025), CC BY 4.0
DFIRE_TRAIN_SUB = 3000  # D-Fire training images used for fine-tuning and mixed training
DFIRE_VAL_SUB = 600


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def device_info() -> dict:
    info = {"platform": sys.platform, "python": sys.version.split()[0], "kaggle": IS_KAGGLE, "colab": IS_COLAB}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"
        if torch.cuda.is_available():
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except ImportError:
        info["torch"] = "missing"
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    return info


def default_workers() -> int:
    # Windows notebooks are fragile with many dataloader processes.
    return 2 if IS_WINDOWS else min(8, os.cpu_count() or 2)


def pip_install(*pkgs: str):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)


# --------------------------------------------------------------------------------------
# Small file helpers
# --------------------------------------------------------------------------------------
def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT)


def label_for(img: Path) -> Path:
    """YOLO convention: .../images/x.jpg -> .../labels/x.txt"""
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def read_labels(path: Path) -> np.ndarray:
    """Returns (n, 5) array: cls, xc, yc, w, h (normalised)."""
    if not Path(path).exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    for line in Path(path).read_text().splitlines():
        vals = line.split()
        if len(vals) >= 5:
            rows.append([float(v) for v in vals[:5]])
    return np.array(rows, dtype=np.float32).reshape(-1, 5)


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.symlink(src.resolve(), dst)
    except (OSError, NotImplementedError):
        try:  # Windows without symlink rights: a hard link costs no extra disk space on the same drive
            os.link(src.resolve(), dst)
        except OSError:
            shutil.copy2(src, dst)


def extract_zips(folder: Path):
    for z in list(Path(folder).rglob("*.zip")):
        target = z.with_suffix("")
        if not target.exists():
            print("extracting", z.name)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(target)


def find_names(root: Path) -> list[str] | None:
    """Read class names from the first data.yaml found under root."""
    import yaml

    for y in sorted(Path(root).rglob("*.yaml")):
        try:
            d = yaml.safe_load(y.read_text())
        except Exception:
            continue
        if isinstance(d, dict) and "names" in d:
            n = d["names"]
            if isinstance(n, dict):
                n = [n[k] for k in sorted(n)]
            print(f"class names from {y}: {n}")
            return [str(x).strip().lower() for x in n]
    return None


def split_of(path: Path) -> str | None:
    for part in reversed(path.parts):
        p = part.lower()
        if p in ("train", "training"):
            return "train"
        if p in ("valid", "val", "validation"):
            return "val"
        if p in ("test", "testing"):
            return "test"
    return None


def resolve_names(names: list[str] | None, default: list[str], dataset: str) -> list[str]:
    """Some exports name classes '0', '1'. Then fall back to the order verified by eye for that dataset."""
    if names is None or all(str(n).strip().isdigit() for n in names):
        print(f"WARNING: {dataset} class names are {names}; using verified order {default}. Check the label overlays in notebook 01.")
        return default
    return names


def class_map(names: list[str]) -> dict[int, int]:
    """Map source class ids to canonical 0=fire, 1=smoke by name."""
    m = {}
    for i, n in enumerate(names):
        if "fire" in n or "flame" in n:
            m[i] = 0
        elif "smoke" in n:
            m[i] = 1
    if len(m) != len(names):
        print("WARNING: some classes were not mapped and will be dropped:", names, m)
    return m


# --------------------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------------------
def download_ifiresmoke() -> Path:
    dst = RAW / "ifiresmoke"
    if dst.exists() and any(dst.rglob("*.txt")):
        print("IFireSmoke already downloaded:", dst)
        return dst
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        pip_install("huggingface_hub")
        from huggingface_hub import snapshot_download
    print("Downloading IFireSmoke from Hugging Face:", IFS_HF_REPO)
    try:
        snapshot_download(IFS_HF_REPO, repo_type="dataset", local_dir=str(dst))
    except Exception as e:  # gated dataset or no internet
        raise RuntimeError(
            "IFireSmoke download failed. If the error says the dataset is gated, open "
            f"https://huggingface.co/datasets/{IFS_HF_REPO}, accept the terms, create a read token at "
            "https://huggingface.co/settings/tokens and run: from huggingface_hub import login; login()"
        ) from e
    extract_zips(dst)
    return dst


def download_dfire() -> Path:
    # 1) Kaggle notebook with the dataset attached via "Add Input"
    if IS_KAGGLE:
        for cand in Path("/kaggle/input").glob("*"):
            if "fire" in cand.name.lower() and any(cand.rglob("*.txt")):
                print("Using attached Kaggle input:", cand)
                return cand
    dst = RAW / "dfire"
    if dst.exists() and any(dst.rglob("*.txt")):
        print("D-Fire already downloaded:", dst)
        return dst
    # 2) kagglehub (works on Kaggle; locally it may need a Kaggle API token)
    try:
        import kagglehub
    except ImportError:
        pip_install("kagglehub")
        import kagglehub
    try:
        p = Path(kagglehub.dataset_download(DFIRE_KAGGLE))
        print("Downloaded D-Fire to", p)
        return p
    except Exception as e:
        raise RuntimeError(
            "D-Fire download failed. Either (a) on Kaggle: Add Input -> search 'smoke-fire-detection-yolo', or "
            f"(b) download https://www.kaggle.com/datasets/{DFIRE_KAGGLE} as a zip, extract it into {dst} and rerun."
        ) from e


# --------------------------------------------------------------------------------------
# Building the canonical processed datasets
# --------------------------------------------------------------------------------------
def voc_index(root: Path) -> dict[str, Path]:
    """stem -> Pascal VOC .xml file, for datasets that ship VOC labels instead of YOLO txt."""
    return {x.stem: x for x in Path(root).rglob("*.xml")}


def voc_to_yolo(xml: Path) -> np.ndarray:
    """Pascal VOC boxes -> (n, 5) canonical cls (0 fire, 1 smoke), xc, yc, w, h normalised. Other classes dropped."""
    import xml.etree.ElementTree as ET

    r = ET.parse(xml).getroot()
    W = float(r.findtext("size/width") or 0)
    H = float(r.findtext("size/height") or 0)
    rows = []
    for o in r.iter("object"):
        n = (o.findtext("name") or "").strip().lower()
        c = 0 if ("fire" in n or "flame" in n) else 1 if "smoke" in n else None
        b = o.find("bndbox")
        if c is None or b is None or not W or not H:
            continue
        x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        rows.append([c, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H])
    return np.array(rows, np.float32).reshape(-1, 5)


def build_split(images: list[Path], names: list[str] | None, out: Path, max_n: int | None = None, seed: int = SEED,
                xml_idx: dict | None = None):
    """Copy/link images and write remapped labels into out/images and out/labels.

    YOLO txt labels are remapped with `names`; images without a txt label fall back to a VOC .xml with the same stem.
    """
    cmap = class_map(names) if names else {}
    images = sorted(images)
    if max_n and len(images) > max_n:
        rng = random.Random(seed)
        images = sorted(rng.sample(images, max_n))
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    for img in images:
        link_or_copy(img, out / "images" / img.name)
        lines = []
        if label_for(img).exists() or not (xml_idx and img.stem in xml_idx):
            for c, xc, yc, w, h in read_labels(label_for(img)):
                if int(c) in cmap:
                    lines.append(f"{cmap[int(c)]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        else:
            for c, xc, yc, w, h in voc_to_yolo(xml_idx[img.stem]):
                lines.append(f"{int(c)} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        (out / "labels" / (img.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(images)


def collect_by_split(root: Path) -> dict[str, list[Path]]:
    out = {"train": [], "val": [], "test": []}
    for img in list_images(root):
        if "labels" in img.parts or "__MACOSX" in img.parts:
            continue
        s = split_of(img)
        if s:
            out[s].append(img)
    return out


def prepare_ifiresmoke(force: bool = False) -> dict:
    root = download_ifiresmoke()
    if (PROC / "ifs" / "test" / "images").exists() and not force:
        print("IFireSmoke already processed")
    else:
        names = resolve_names(find_names(root), ["fire", "smoke"], "IFireSmoke")
        splits = collect_by_split(root)
        print({k: len(v) for k, v in splits.items()})
        if not splits["test"]:
            raise RuntimeError("IFireSmoke has no test split folder. Look at the folder layout printed above.")
        for s, imgs in splits.items():
            build_split(imgs, names, PROC / "ifs" / s)
    return {s: len(list_images(PROC / "ifs" / s / "images")) for s in ("train", "val", "test")}


def prepare_dfire(force: bool = False) -> dict:
    root = download_dfire()
    if (PROC / "dfire" / "test" / "images").exists() and not force:
        print("D-Fire already processed")
    else:
        names = resolve_names(find_names(root), ["smoke", "fire"], "D-Fire")  # D-Fire's original order is 0=smoke, 1=fire
        splits = collect_by_split(root)
        print({k: len(v) for k, v in splits.items()})
        if not splits["val"]:  # some versions ship only train/test: carve val from train
            rng = random.Random(SEED)
            tr = sorted(splits["train"])
            rng.shuffle(tr)
            splits["val"], splits["train"] = tr[: DFIRE_VAL_SUB * 2], tr[DFIRE_VAL_SUB * 2 :]
        build_split(splits["train"], names, PROC / "dfire" / "train_sub", max_n=DFIRE_TRAIN_SUB)
        build_split(splits["val"], names, PROC / "dfire" / "val_sub", max_n=DFIRE_VAL_SUB)
        build_split(splits["test"], names, PROC / "dfire" / "test")
    return {s: len(list_images(PROC / "dfire" / s / "images")) for s in ("train_sub", "val_sub", "test")}


def download_zenodo_indoor() -> Path:
    dst = RAW / "zenodo_indoor"
    if dst.exists() and any(p for p in dst.rglob("*") if p.suffix.lower() in IMG_EXT):
        print("Zenodo indoor already downloaded:", dst)
        return dst
    import urllib.request

    dst.mkdir(parents=True, exist_ok=True)
    z = dst / "indoor_fire_smoke.zip"
    print("Downloading Zenodo Indoor Fire Smoke (200 MB) ...")
    urllib.request.urlretrieve(ZENODO_URL, z)
    extract_zips(dst)
    return dst


def prepare_zenodo_indoor(force: bool = False) -> dict:
    """Second, independent indoor dataset. Test-only: all of its images form one external indoor test set."""
    out = PROC / "zen" / "test"
    if (out / "images").exists() and not force:
        print("Zenodo indoor already processed")
    else:
        root = download_zenodo_indoor()
        # data.yaml says names ['0', '1']; boxes drawn on 28 single-class images showed 0 = fire, 1 = smoke
        names = resolve_names(find_names(root), ["fire", "smoke"], "Zenodo indoor")
        imgs = [p for p in list_images(root) if "labels" not in p.parts and "__MACOSX" not in p.parts]
        xml_idx = voc_index(root)
        has_txt = sum(label_for(p).exists() for p in imgs[:200])
        print(f"Zenodo: {len(imgs)} images | YOLO txt labels on {has_txt}/200 sampled | VOC xml files: {len(xml_idx)} | names: {names}")
        if not has_txt and not xml_idx:
            raise RuntimeError("Zenodo dataset: no YOLO txt or VOC xml labels found. Check that the zip was fully extracted (expected train, valid and test folders, each with images and labels).")
        build_split(imgs, names, out, xml_idx=xml_idx)
    return {"test": len(list_images(out / "images"))}


def write_yamls() -> dict[str, Path]:
    import yaml

    P = lambda *a: str(PROC.joinpath(*a, "images"))  # noqa: E731
    cfgs = {
        # indoor training and testing (the paper's setting)
        "ifs": {"train": P("ifs", "train"), "val": P("ifs", "val"), "test": P("ifs", "test")},
        # D-Fire fine-tuning: train on D-Fire subset, test on D-Fire test
        "dfire_ft": {"train": P("dfire", "train_sub"), "val": P("dfire", "val_sub"), "test": P("dfire", "test")},
        # mixed indoor + D-Fire training; test split is indoor (D-Fire test is evaluated separately)
        "mixed": {
            "train": [P("ifs", "train"), P("dfire", "train_sub")],
            "val": [P("ifs", "val"), P("dfire", "val_sub")],
            "test": P("ifs", "test"),
        },
    }
    out = {}
    for name, d in cfgs.items():
        d = {**d, "nc": 2, "names": {0: "fire", 1: "smoke"}}
        p = YAMLS / f"{name}.yaml"
        p.write_text(yaml.safe_dump(d, sort_keys=False))
        out[name] = p
    return out


def test_sets() -> dict[str, list[Path]]:
    """Image lists used by the evaluator."""
    sets = {
        "ifs_val": list_images(PROC / "ifs" / "val" / "images"),
        "ifs_test": list_images(PROC / "ifs" / "test" / "images"),
        "dfire_val": list_images(PROC / "dfire" / "val_sub" / "images"),
        "dfire_test": list_images(PROC / "dfire" / "test" / "images"),
        "zen_test": list_images(PROC / "zen" / "test" / "images"),
    }
    # Clean test lists (from notebook 02) hold file names only, so they work on any machine.
    for key in ("ifs_test", "dfire_test", "zen_test"):
        clean = RESULTS / "leakage" / f"{key}_clean.txt"
        if clean.exists():
            names = set(clean.read_text().split())
            sets[f"{key}_clean"] = [p for p in sets[key] if p.name in names]
    return sets


def prepare_all(need_dfire: bool = True, need_zenodo: bool = True):
    seed_everything()
    a = prepare_ifiresmoke()
    b = prepare_dfire() if need_dfire else "skipped"
    if need_zenodo:
        try:
            print("Zenodo indoor:", prepare_zenodo_indoor())
        except Exception as e:  # never block the main pipeline on the optional third dataset
            print("WARNING: Zenodo indoor test set not prepared:", e)
    y = write_yamls()
    print("IFireSmoke:", a)
    print("D-Fire:", b)
    print("yaml files:", {k: str(v) for k, v in y.items()})
    return y


# --------------------------------------------------------------------------------------
# Dataset statistics (for the audit table)
# --------------------------------------------------------------------------------------
def split_stats(folder: Path) -> dict:
    imgs = list_images(Path(folder) / "images")
    n_inst = [0, 0]
    img_has = {"fire_only": 0, "smoke_only": 0, "both": 0, "none": 0}
    areas = []
    for im in imgs:
        lab = read_labels(Path(folder) / "labels" / (im.stem + ".txt"))
        cls = set(lab[:, 0].astype(int).tolist())
        for c in lab[:, 0].astype(int):
            n_inst[c] += 1
        areas += (lab[:, 3] * lab[:, 4]).tolist()
        key = "both" if cls == {0, 1} else "fire_only" if cls == {0} else "smoke_only" if cls == {1} else "none"
        img_has[key] += 1
    a = np.array(areas) if areas else np.zeros(1)
    return {
        "images": len(imgs),
        "fire_boxes": n_inst[0],
        "smoke_boxes": n_inst[1],
        **img_has,
        "small_boxes_pct(<1%area)": round(100 * float((a < 0.01).mean()), 1),
        "median_box_area_pct": round(100 * float(np.median(a)), 2),
    }


# --------------------------------------------------------------------------------------
# Training helpers
# --------------------------------------------------------------------------------------
YOLOV5_DIR = WORK / "yolov5"

# GA-tuned hyperparameters reported by Sozol et al. (2025), as shown on our presentation slide.
# Parameters the paper does not list keep YOLOv5's hyp.scratch-low defaults.
PAPER_HYP = {
    "lr0": 0.01, "lrf": 0.01, "momentum": 0.98, "weight_decay": 0.00051,
    "warmup_epochs": 2.6604, "warmup_momentum": 0.8, "box": 0.04702, "cls": 0.39525, "obj": 1.187,
    "iou_t": 0.2, "anchor_t": 4.0, "hsv_s": 0.55958, "hsv_v": 0.43654, "scale": 0.45796, "mosaic": 0.973,
}
NO_AUG = {"hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "degrees": 0.0, "translate": 0.0, "scale": 0.0,
          "shear": 0.0, "perspective": 0.0, "flipud": 0.0, "fliplr": 0.0, "mosaic": 0.0, "mixup": 0.0}


def setup_yolov5():
    if not YOLOV5_DIR.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ultralytics/yolov5", str(YOLOV5_DIR)], check=True)
    pip_install("-r", str(YOLOV5_DIR / "requirements.txt"))
    return YOLOV5_DIR


def yolov5_hyp(paper: bool, augment: bool) -> Path:
    import yaml

    base = yaml.safe_load((YOLOV5_DIR / "data" / "hyps" / "hyp.scratch-low.yaml").read_text())
    if paper:
        base.update(PAPER_HYP)
    if not augment:
        base.update(NO_AUG)
    p = YAMLS / f"hyp_v5_paper{int(paper)}_aug{int(augment)}.yaml"
    p.write_text(yaml.safe_dump(base, sort_keys=False))
    return p


CBAM_YAML = """# YOLO26n with CBAM attention after each neck output (P3, P4, P5), before the Detect head.
# CBAM args are the real channel counts for scale n (width 0.25): P3=64, P4=128, P5=256.
nc: 2
end2end: True
reg_max: 1
scales:
  n: [0.50, 0.25, 1024]
backbone:
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, Conv, [128, 3, 2]]
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]]
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, Conv, [1024, 3, 2]]
  - [-1, 2, C3k2, [1024, True]]
  - [-1, 1, SPPF, [1024, 5, 3, True]]
  - [-1, 2, C2PSA, [1024]] # 10
head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 6], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, True]] # 13
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 2, C3k2, [256, True]] # 16 P3
  - [-1, 1, CBAM, [64]] # 17 attention on P3
  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 13], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, True]] # 20 P4
  - [-1, 1, CBAM, [128]] # 21 attention on P4
  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 10], 1, Concat, [1]]
  - [-1, 1, C3k2, [1024, True, 0.5, True]] # 24 P5
  - [-1, 1, CBAM, [256]] # 25 attention on P5
  - [[17, 21, 25], 1, Detect, [nc]]
"""
# pretrained yolo26n layer index -> index in the CBAM model
CBAM_SHIFT = {17: 18, 18: 19, 19: 20, 20: 22, 21: 23, 22: 24, 23: 26}


def register_cbam():
    """Ultralytics ships CBAM but does not expose it to the YAML parser; register it."""
    import ultralytics.nn.tasks as T
    from ultralytics.nn.modules import CBAM

    T.CBAM = CBAM


def build_cbam_init(out: Path | None = None) -> Path:
    """Build YOLO26n+CBAM with COCO-pretrained YOLO26n weights copied in, saved as a .pt to train from."""
    import torch
    from ultralytics import YOLO

    register_cbam()
    out = out or (WORK / "yolo26n-cbam-init.pt")
    ycfg = YAMLS / "yolo26n-cbam.yaml"
    ycfg.write_text(CBAM_YAML)
    m = YOLO(str(ycfg))
    YOLO("yolo26n.pt")  # downloads the pretrained weights if needed
    ck = torch.load("yolo26n.pt", map_location="cpu", weights_only=False)
    src = (ck.get("ema") or ck["model"]).float().state_dict()
    tgt = m.model.state_dict()
    new = {}
    for k, v in src.items():
        mm = re.match(r"model\.(\d+)\.(.*)", k)
        k2 = f"model.{CBAM_SHIFT.get(int(mm.group(1)), int(mm.group(1)))}.{mm.group(2)}"
        if k2 in tgt and tgt[k2].shape == v.shape:
            new[k2] = v
    m.model.load_state_dict(new, strict=False)
    print(f"CBAM model: transferred {len(new)}/{len(tgt)} tensors from yolo26n.pt")
    torch.save({"model": m.model.half(), "train_args": {}, "date": time.ctime(), "version": "fsd-cbam-init"}, out)
    return out


def fire_augmentations():
    """Extra fire/smoke-relevant augmentations: motion blur, sensor noise, low light, haze."""
    try:
        import albumentations as A
    except ImportError:
        pip_install("albumentations")
        import albumentations as A
    augs = [A.MotionBlur(p=0.1), A.RandomBrightnessContrast(brightness_limit=(-0.4, 0.1), contrast_limit=0.2, p=0.2)]
    try:
        augs.append(A.GaussNoise(std_range=(0.02, 0.08), p=0.1))
    except TypeError:
        augs.append(A.GaussNoise(p=0.1))
    try:
        augs.append(A.RandomFog(fog_coef_range=(0.1, 0.3), p=0.05))
    except TypeError:
        augs.append(A.RandomFog(p=0.05))
    return augs


def log_experiment(row: dict):
    import csv

    p = RESULTS / "experiment_log.csv"
    exists = p.exists()
    keys = list(row.keys())
    if exists:
        with open(p, newline="") as f:
            old_keys = next(csv.reader(f), [])
        keys = old_keys + [k for k in keys if k not in old_keys]
    rows = []
    if exists:
        with open(p, newline="") as f:
            rows = list(csv.DictReader(f))
    rows.append(row)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def zip_folder(folder: Path, out_zip: Path, skip_ext=(".cache",)) -> Path:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for f in Path(folder).rglob("*"):
            if f.is_file() and f.suffix not in skip_ext and "last.pt" not in f.name:
                z.write(f, f.relative_to(Path(folder).parent))
    print(f"zipped {out_zip} ({out_zip.stat().st_size / 1e6:.1f} MB)")
    return out_zip


# --------------------------------------------------------------------------------------
# Unified evaluator: the same matching and metrics for YOLOv5 and Ultralytics models
# --------------------------------------------------------------------------------------
IOU_THRS = np.linspace(0.5, 0.95, 10)


class Detector:
    """Wraps an original-repo YOLOv5 model or an Ultralytics model behind one predict() call."""

    def __init__(self, weights: str | Path, kind: str | None = None, imgsz: int = 416, device=None):
        import torch

        self.weights = str(weights)
        self.imgsz = imgsz
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        # Checkpoints from the original YOLOv5 repo cannot be unpickled without that repo, so the kind comes
        # from the argument or the file path (runs from notebook 03 are named y5s_... / yolov5s_...).
        meta = Path(self.weights).parent.parent / "fsd_meta.json"
        if kind is None and meta.exists():
            kind = "yolov5" if json.loads(meta.read_text()).get("model") == "yolov5s" else "ultralytics"
        if kind is None:
            kind = "yolov5" if re.search(r"(yolov5|y5s|v5s)", self.weights.lower()) else "ultralytics"
        self.kind = kind
        if self.kind == "yolov5":
            setup_yolov5()
            self.model = torch.hub.load(str(YOLOV5_DIR), "custom", path=self.weights, source="local", verbose=False)
            self.model.conf, self.model.iou, self.model.max_det = 0.001, 0.6, 300
            if torch.cuda.is_available():
                self.model.cuda()
        else:
            register_cbam()
            from ultralytics import YOLO

            self.model = YOLO(self.weights)

    def predict(self, paths: list[Path], batch: int = 16):
        """Yields (path, array[n, 6]) with x1, y1, x2, y2, conf, cls in pixels."""
        for i in range(0, len(paths), batch):
            chunk = [str(p) for p in paths[i : i + batch]]
            if self.kind == "yolov5":
                res = self.model(chunk, size=self.imgsz)
                for p, det in zip(chunk, res.xyxy):
                    yield Path(p), det.cpu().numpy().astype(np.float32)
            else:
                res = self.model.predict(chunk, imgsz=self.imgsz, conf=0.001, iou=0.6, max_det=300,
                                         device=self.device, verbose=False)
                for p, r in zip(chunk, res):
                    b = r.boxes
                    arr = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]], 1)
                    yield Path(p), arr.astype(np.float32)

    def time_per_image(self, paths: list[Path], n: int = 100) -> float:
        """Mean ms per image at batch 1 (after 10 warm-up images)."""
        import torch

        paths = paths[: n + 10]
        ts = []
        for j, p in enumerate(paths):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            list(self.predict([p], batch=1))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            if j >= 10:
                ts.append((time.perf_counter() - t0) * 1000)
        return float(np.mean(ts)) if ts else float("nan")


def gt_boxes(img: Path) -> np.ndarray:
    """Ground truth for an image as (n, 5): cls, x1, y1, x2, y2 in pixels."""
    from PIL import Image

    lab = read_labels(label_for(img))
    if len(lab) == 0:
        return np.zeros((0, 5), np.float32)
    w, h = Image.open(img).size
    xc, yc, bw, bh = lab[:, 1] * w, lab[:, 2] * h, lab[:, 3] * w, lab[:, 4] * h
    return np.stack([lab[:, 0], xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1).astype(np.float32)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), 2)
    area_a = np.prod(a[:, 2:] - a[:, :2], 1)
    area_b = np.prod(b[:, 2:] - b[:, :2], 1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def match(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Greedy one-to-one matching per IoU threshold (same rule as Ultralytics' validator).

    Returns tp (n_pred, 10) bool and, for IoU 0.5, the index of the matched prediction for each GT (-1 if missed).
    """
    tp = np.zeros((len(pred), len(IOU_THRS)), bool)
    gt_hit = -np.ones(len(gt), int)
    if len(pred) == 0 or len(gt) == 0:
        return tp, gt_hit
    iou = box_iou(gt[:, 1:], pred[:, :4])
    iou = iou * (gt[:, :1] == pred[None, :, 5])
    for k, t in enumerate(IOU_THRS):
        g, p = np.nonzero(iou >= t)
        if len(g):
            order = iou[g, p].argsort()[::-1]
            g, p = g[order], p[order]
            _, ip = np.unique(p, return_index=True)
            g, p = g[ip], p[ip]
            order = iou[g, p].argsort()[::-1]
            g, p = g[order], p[order]
            _, ig = np.unique(g, return_index=True)
            g, p = g[ig], p[ig]
            tp[p, k] = True
            if k == 0:
                gt_hit[g] = p
    return tp, gt_hit


def run_predictions(det: Detector, paths: list[Path]) -> dict:
    out = {}
    for p, arr in det.predict(paths):
        out[str(p)] = arr
    return out


def ap_from(tp, conf, pcls, tcls, nc=2):
    """AP per class at 10 IoU thresholds (COCO-style 101-point interpolation)."""
    ap = np.zeros((nc, len(IOU_THRS)))
    order = np.argsort(-conf)
    tp, conf, pcls = tp[order], conf[order], pcls[order]
    for c in range(nc):
        n_gt = int((tcls == c).sum())
        m = pcls == c
        if n_gt == 0 or m.sum() == 0:
            continue
        tpc = np.cumsum(tp[m], 0)
        fpc = np.cumsum(~tp[m], 0)
        rec = tpc / n_gt
        prec = tpc / (tpc + fpc)
        for k in range(len(IOU_THRS)):
            mrec = np.concatenate([[0.0], rec[:, k], [1.0]])
            mpre = np.concatenate([[1.0], prec[:, k], [0.0]])
            mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
            x = np.linspace(0, 1, 101)
            ap[c, k] = np.trapezoid(np.interp(x, mrec, mpre), x) if hasattr(np, "trapezoid") else np.trapz(np.interp(x, mrec, mpre), x)
    return ap


def evaluate(preds: dict, conf_thr: float | None = None, nc: int = 2) -> dict:
    """Metrics from stored predictions. If conf_thr is None, the max-F1 threshold is found (use on VALIDATION only)."""
    all_tp, all_conf, all_cls, tcls = [], [], [], []
    per_image = []
    gts = {}
    for p, pr in preds.items():
        gt = gt_boxes(Path(p))
        gts[p] = gt
        tp, _ = match(pr, gt)
        all_tp.append(tp)
        all_conf.append(pr[:, 4])
        all_cls.append(pr[:, 5])
        tcls.append(gt[:, 0])
    tp = np.concatenate(all_tp) if all_tp else np.zeros((0, 10), bool)
    conf = np.concatenate(all_conf) if all_conf else np.zeros(0)
    pcls = np.concatenate(all_cls) if all_cls else np.zeros(0)
    tcls = np.concatenate(tcls) if tcls else np.zeros(0)
    try:  # Ultralytics' own AP routine, so numbers line up with what papers using Ultralytics report
        from ultralytics.utils.metrics import ap_per_class

        out = ap_per_class(tp, conf, pcls, tcls)
        ap = np.zeros((nc, len(IOU_THRS)))
        ap[np.asarray(out[6]).astype(int)] = out[5]
    except Exception:
        ap = ap_from(tp, conf, pcls, tcls, nc)

    def pr_at(th):
        P, R = np.zeros(nc), np.zeros(nc)
        for c in range(nc):
            m = (pcls == c) & (conf >= th)
            n_gt = (tcls == c).sum()
            P[c] = tp[m, 0].sum() / max(m.sum(), 1)
            R[c] = tp[m, 0].sum() / max(n_gt, 1)
        return P, R

    if conf_thr is None:
        grid = np.linspace(0.01, 0.95, 95)
        f1s = []
        for th in grid:
            P, R = pr_at(th)
            pres = np.array([(tcls == c).sum() > 0 for c in range(nc)])
            f1s.append(np.mean((2 * P * R / (P + R + 1e-9))[pres]))
        conf_thr = float(grid[int(np.argmax(f1s))])
    P, R = pr_at(conf_thr)
    F1 = 2 * P * R / (P + R + 1e-9)
    present = np.array([(tcls == c).sum() > 0 for c in range(nc)]) if len(tcls) else np.ones(nc, bool)
    # per-image recall at the operating point (used to relate autoencoder error to detector misses)
    for p, pr in preds.items():
        gt = gts[p]
        keep = pr[pr[:, 4] >= conf_thr]
        _, hit = match(keep, gt)
        per_image.append({
            "image": p, "n_fire": int((gt[:, 0] == 0).sum()), "n_smoke": int((gt[:, 0] == 1).sum()),
            "hit_fire": int(((hit >= 0) & (gt[:, 0] == 0)).sum()), "hit_smoke": int(((hit >= 0) & (gt[:, 0] == 1)).sum()),
            "n_pred": int(len(keep)),
        })
    res = {
        "conf_thr": round(conf_thr, 3),
        "P": float(P[present].mean()), "R": float(R[present].mean()), "F1": float(F1[present].mean()),
        "mAP50": float(ap[present, 0].mean()), "mAP50_95": float(ap[present].mean()),
    }
    for c, n in enumerate(CLASSES[:nc]):
        res.update({f"{n}_P": float(P[c]), f"{n}_R": float(R[c]), f"{n}_AP50": float(ap[c, 0]), f"{n}_AP50_95": float(ap[c].mean())})
    res["n_images"] = len(preds)
    res["n_gt_fire"] = int((tcls == 0).sum())
    res["n_gt_smoke"] = int((tcls == 1).sum())
    return {"metrics": res, "per_image": per_image}


# --------------------------------------------------------------------------------------
# Image corruption (for the denoising autoencoder robustness test)
# --------------------------------------------------------------------------------------
def corrupt(img: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """img: HxWx3 uint8 RGB. kind in {'noise', 'blur', 'dark', 'mixed'}."""
    import cv2

    x = img.astype(np.float32)
    if kind in ("noise", "mixed"):
        x = x + rng.normal(0, 25, x.shape)
    if kind in ("blur", "mixed"):
        x = cv2.GaussianBlur(x, (7, 7), 2.0)
    if kind in ("dark", "mixed"):
        x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** 2.2 * 0.6
    return np.clip(x, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------------------
# Autoencoders (notebook 04) and the denoising autoencoder used in notebook 05
# --------------------------------------------------------------------------------------
def torch_models():
    import torch
    import torch.nn as nn

    def block(ci, co):
        return nn.Sequential(nn.Conv2d(ci, co, 3, 2, 1), nn.BatchNorm2d(co), nn.LeakyReLU(0.1))

    def up(ci, co):
        return nn.Sequential(nn.ConvTranspose2d(ci, co, 4, 2, 1), nn.BatchNorm2d(co), nn.LeakyReLU(0.1))

    class ConvAE(nn.Module):
        """Convolutional autoencoder with a vector bottleneck (128x128 input -> latent -> 128x128).

        sparse=True puts a ReLU on the code so an L1 penalty can drive units to exactly zero.
        """

        def __init__(self, latent=128, img=128, sparse=False):
            super().__init__()
            self.s = img // 16
            self.enc = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
            self.fc_e = nn.Linear(256 * self.s * self.s, latent)
            self.fc_d = nn.Linear(latent, 256 * self.s * self.s)
            self.dec = nn.Sequential(up(256, 128), up(128, 64), up(64, 32), nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())
            self.sparse = sparse

        def encode(self, x):
            z = self.fc_e(self.enc(x).flatten(1))
            return torch.relu(z) if self.sparse else z

        def decode(self, z):
            return self.dec(self.fc_d(z).view(-1, 256, self.s, self.s))

        def forward(self, x):
            z = self.encode(x)
            return self.decode(z), z

    class DenoisingAE(nn.Module):
        """Fully convolutional denoising autoencoder: works on any image size divisible by 4."""

        def __init__(self, ch=64):
            super().__init__()
            self.enc = nn.Sequential(nn.Conv2d(3, ch, 3, 1, 1), nn.LeakyReLU(0.1), block(ch, ch), block(ch, ch * 2))
            self.dec = nn.Sequential(up(ch * 2, ch), up(ch, ch), nn.Conv2d(ch, 3, 3, 1, 1))

        def forward(self, x):
            # predicts a correction added to the input, which keeps fine detail
            return torch.clamp(x + self.dec(self.enc(x)), 0, 1)

    return ConvAE, DenoisingAE


def load_images(paths: list[Path], size: int) -> np.ndarray:
    """Load and resize to size x size RGB uint8 array (N, size, size, 3)."""
    import cv2

    out = np.zeros((len(paths), size, size, 3), np.uint8)
    for i, p in enumerate(paths):
        im = cv2.imread(str(p))
        if im is None:
            continue
        out[i] = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA)
    return out


def denoise_folder(dae_weights: Path, src: list[Path], out_dir: Path, size: int = 416, batch: int = 8) -> list[Path]:
    """Run the denoising autoencoder on images and write results plus copied labels in YOLO layout."""
    import cv2
    import torch

    _, DenoisingAE = torch_models()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = DenoisingAE().to(dev).eval()
    m.load_state_dict(torch.load(dae_weights, map_location=dev))
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    outs = []
    for i in range(0, len(src), batch):
        chunk = src[i : i + batch]
        arr = load_images(chunk, size)
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255).to(dev)
        with torch.no_grad():
            y = m(x).clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy()
        for p, im in zip(chunk, y):
            o = out_dir / "images" / (p.stem + ".png")
            cv2.imwrite(str(o), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            lab = label_for(p)
            if lab.exists():
                shutil.copy2(lab, out_dir / "labels" / (p.stem + ".txt"))
            outs.append(o)
    return outs


def corrupt_folder(src: list[Path], out_dir: Path, kind: str = "mixed", size: int = 416, seed: int = SEED) -> list[Path]:
    import cv2

    rng = np.random.default_rng(seed)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    outs = []
    for p in src:
        im = load_images([p], size)[0]
        c = corrupt(im, kind, rng)
        o = out_dir / "images" / (p.stem + ".png")
        cv2.imwrite(str(o), cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
        lab = label_for(p)
        if lab.exists():
            shutil.copy2(lab, out_dir / "labels" / (p.stem + ".txt"))
        outs.append(o)
    return outs


# --------------------------------------------------------------------------------------
# EigenCAM (gradient-free class activation map; suits YOLO, whose outputs are not a single class score)
# --------------------------------------------------------------------------------------
def eigencam(det: "Detector", img_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Returns (rgb image at imgsz, heatmap in [0, 1]) averaged over the three feature maps entering the Detect head."""
    import cv2
    import torch

    if det.kind == "yolov5":
        net = det.model.model.model  # AutoShape -> DetectMultiBackend -> DetectionModel
    else:
        net = det.model.model  # YOLO -> DetectionModel
    head = net.model[-1]
    feats = []
    h = head.register_forward_pre_hook(lambda mod, inp: feats.extend([t.detach().float() for t in inp[0]]))
    rgb = load_images([img_path], det.imgsz)[0]
    p = next(net.parameters())
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(p.device).to(p.dtype).div(255)
    try:
        with torch.no_grad():
            net(x)
    finally:
        h.remove()
    cams = []
    for f in feats[:3]:
        a = f[0].cpu().numpy()  # C, H, W
        C, H, W = a.shape
        r = a.reshape(C, -1).T
        r = r - r.mean(0)
        _, _, vt = np.linalg.svd(r, full_matrices=False)
        proj = (r @ vt[0]).reshape(H, W)
        if abs(proj.min()) > abs(proj.max()):
            proj = -proj
        proj = np.maximum(proj, 0)
        cams.append(cv2.resize(proj / (proj.max() + 1e-9), (det.imgsz, det.imgsz)))
    cam = np.mean(cams, 0) if cams else np.zeros((det.imgsz, det.imgsz))
    return rgb, cam / (cam.max() + 1e-9)


def overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    import cv2

    hm = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return (rgb * (1 - alpha) + hm * alpha).astype(np.uint8)


print("fsd_utils loaded | WORK =", WORK)
