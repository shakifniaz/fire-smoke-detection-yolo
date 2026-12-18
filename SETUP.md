# Setup

## GPU laptops (RTX 5070 laptop, RTX 3050 Ti laptop), Windows

**Disk space:** datasets, weights and results need about 15 GB. Put the project folder on a drive with at least that much free
(on the 3050 Ti laptop that is `D:\fire-smoke-project`, with Miniconda in `D:\miniconda3`). Everything the notebooks write
(`data/`, `runs/`, `results/`) goes inside the project folder.

1. **NVIDIA driver:** update to the latest from the NVIDIA App or nvidia.com. Restart.
2. **Git:** install from https://git-scm.com (default options).
3. **Miniconda:** install from https://www.anaconda.com/download/success (Miniconda, "just me").
4. Open **Anaconda Prompt** and run:

   ```bat
   conda create -n fire python=3.11 -y
   conda activate fire
   ```

5. **PyTorch with CUDA:** go to https://pytorch.org/get-started/locally, choose Stable, Windows, Pip, Python and **CUDA 12.8 or newer**,
   and run the command it shows. For example:

   ```bat
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   ```

   The RTX 5070 (Blackwell) does not work with builds for older CUDA versions.

6. **Project packages** (from the project folder):

   ```bat
   pip install -r requirements.txt
   python -m ipykernel install --user --name fire --display-name "Python (fire)"
   ```

7. **Check the GPU:**

   ```bat
   python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

   It must print `True` and the GPU name.

8. **VS Code:** install the Microsoft **Python** and **Jupyter** extensions. Open the project folder, open a notebook,
   click the kernel picker (top right) and choose **Python (fire)**.

Laptop tips: keep it plugged in, set Windows power mode to Best performance, keep it on a hard surface, and don't run games
while training. Batch 16 fits in 8 GB (RTX 5070). On the 4 GB RTX 3050 Ti use `BATCH = 8` if you train a detector there.

## Kaggle accounts

1. Sign in at https://www.kaggle.com, then **Settings → Phone verification** (needed for GPUs and internet).
2. **Create → New Notebook → File → Import Notebook**, upload the `.ipynb` from `notebooks/`.
3. Right panel: **Session options → Accelerator: GPU T4 x2 (or P100)**, **Internet: On**.
4. **Add Input** → search `home-fire-dataset` (by pengbo00) and `smoke-fire-detection-yolo` (by sayedgamal99) → Add both. If you skip this, the notebook downloads them.
5. Short runs: Run All. Long runs: **Save Version → Save & Run All (Commit)**. It keeps running with the browser closed
   (up to 12 hours). Download the zip from the version's **Output** tab.

Kaggle shows each account's weekly GPU hours on the profile page; a T4 x2 session counts as one session.

## Google Colab

1. Open https://colab.research.google.com, then **File → Upload notebook** and choose the `.ipynb` from `notebooks/`.
2. **Runtime → Change runtime type** → choose the GPU (G4, or T4 on a free account) → Save.
3. **Runtime → Run all**. Allow access to Google Drive when asked. The datasets download by themselves; nothing needs uploading.
4. Keep the tab open while it trains. Trained models and zips are saved in your Drive, in the folder `fire-smoke-detection`.
