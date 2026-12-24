---
title: Indoor Fire and Smoke Detection
emoji: 🔥
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: cc-by-nc-4.0
---

# Indoor fire and smoke detection app

Upload a photo or a short video, choose a model, and see where it finds fire and smoke.

## Run

1. pip install -r requirements.txt
2. python app.py (or double-click Start app.bat)
3. Open http://localhost:7860

Start app with public link.bat also prints a temporary public link.

## Models

| File | Model | Training data | Image size | Default threshold |
|---|---|---|---|---|
| y26s_mixed_640.pt | YOLO26s | Home-fire + D-Fire | 640 | 0.29 |
| y26n_mixed.pt | YOLO26n | Home-fire + D-Fire | 416 | 0.35 |
| y26n_indoor.pt | YOLO26n | Home-fire | 416 | 0.27 |
| y11n_indoor.pt | YOLO11n | Home-fire | 416 | 0.44 |
| y8n_indoor.pt | YOLOv8n | Home-fire | 416 | 0.35 |
| dae.pt | Denoising autoencoder | Home-fire | full size | - |

The weights were trained on Home-fire (CC BY-NC 4.0) and D-Fire, so they are for non-commercial use only. For study and demonstration only; this is not a fire alarm.
