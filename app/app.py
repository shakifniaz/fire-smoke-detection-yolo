import os
import time
import uuid
from collections import deque
from pathlib import Path

import cv2
import gradio as gr
import imageio.v2 as imageio
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from ultralytics import YOLO

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
DEVICE = 0 if torch.cuda.is_available() else "cpu"
CLASSES = ["fire", "smoke"]
COLORS = {0: (255, 80, 20), 1: (60, 160, 255)}

MODELS = {
    "YOLO26s, Home-fire + D-Fire, 640 px (final model)": ("y26s_mixed_640.pt", 640, 0.29),
    "YOLO26n, Home-fire + D-Fire": ("y26n_mixed.pt", 416, 0.35),
    "YOLO26n, Home-fire only": ("y26n_indoor.pt", 416, 0.27),
    "YOLO11n, Home-fire only": ("y11n_indoor.pt", 416, 0.44),
    "YOLOv8n, Home-fire only": ("y8n_indoor.pt", 416, 0.35),
}
DEFAULT = next(iter(MODELS))
_cache = {}


def get_model(name):
    if name not in _cache:
        _cache[name] = YOLO(str(HERE / "models" / MODELS[name][0]))
    return _cache[name]


class DenoisingAE(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        act = nn.LeakyReLU(0.1)
        self.e1 = nn.Sequential(nn.Conv2d(3, ch, 3, 1, 1), act)
        self.e2 = nn.Sequential(nn.Conv2d(ch, ch, 3, 2, 1), act)
        self.e3 = nn.Sequential(nn.Conv2d(ch, ch * 2, 3, 2, 1), act)
        self.d2 = nn.Sequential(nn.ConvTranspose2d(ch * 2, ch, 4, 2, 1), act)
        self.d1 = nn.Sequential(nn.ConvTranspose2d(ch, ch, 4, 2, 1), act)
        self.out = nn.Conv2d(ch, 3, 3, 1, 1)
        self.ctx = nn.Sequential(nn.Linear(15, 64), nn.ReLU(), nn.Linear(64, ch * 4))

    @staticmethod
    def photo_stats(x):
        small = nn.functional.avg_pool2d(x, 4)
        grain = (x - nn.functional.avg_pool2d(x, 3, 1, 1)).abs()
        return torch.cat([x.mean((2, 3)), x.std((2, 3)), small.amax((2, 3)), torch.quantile(small.flatten(2), 0.95, 2),
                          grain.mean((2, 3)) * 10], 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(a)
        z = self.e3(b)
        gain, shift = self.ctx(self.photo_stats(x))[:, :, None, None].chunk(2, 1)
        z = z * (1 + gain) + shift
        return (x + self.out(self.d1(self.d2(z) + b) + a)).clamp(0, 1)


_dae = None


def denoise(rgb):
    global _dae
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if _dae is None:
        _dae = DenoisingAE().to(dev).eval()
        _dae.load_state_dict(torch.load(HERE / "models" / "dae.pt", map_location=dev))
    h, w = rgb.shape[:2]
    s = min(1.0, 640 / max(h, w))
    nh, nw = max(4, int(h * s) // 4 * 4), max(4, int(w * s) // 4 * 4)
    x = torch.from_numpy(cv2.resize(rgb, (nw, nh))).permute(2, 0, 1)[None].float().div(255).to(dev)
    with torch.no_grad():
        y = _dae(x)[0].mul(255).byte().permute(1, 2, 0).cpu().numpy()
    return cv2.resize(y, (w, h))


def detect(rgb, name, conf):
    _, size, _ = MODELS[name]
    t0 = time.perf_counter()
    r = get_model(name).predict(rgb[:, :, ::-1], imgsz=size, conf=conf, iou=0.6, device=DEVICE, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    b = r.boxes
    return b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int), ms


def draw(rgb, boxes, confs, classes):
    im = rgb.copy()
    t = max(2, round(max(im.shape[:2]) / 300))
    for (x1, y1, x2, y2), c, k in zip(boxes.astype(int), confs, classes):
        col = COLORS[k]
        cv2.rectangle(im, (x1, y1), (x2, y2), col, t)
        label = f"{CLASSES[k]} {c:.2f}"
        fs = t / 3
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, t // 2))
        y0 = max(th + 4, y1)
        cv2.rectangle(im, (x1, y0 - th - 6), (x1 + tw + 4, y0), col, -1)
        cv2.putText(im, label, (x1 + 2, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, t // 2))
    return im


def heatmap(rgb, name):
    _, size, _ = MODELS[name]
    net = get_model(name).model
    head = net.model[-1]
    feats = []
    hook = head.register_forward_pre_hook(lambda m, inp: feats.extend([f.detach().float() for f in inp[0]]))
    p = next(net.parameters())
    x = torch.from_numpy(cv2.resize(rgb, (size, size))).permute(2, 0, 1)[None].to(p.device).to(p.dtype).div(255)
    try:
        with torch.no_grad():
            net(x)
    finally:
        hook.remove()
    cams = []
    for f in feats[:3]:
        a = f[0].cpu().numpy()
        c, h, w = a.shape
        m = a.reshape(c, -1).T
        m = m - m.mean(0)
        _, _, vt = np.linalg.svd(m, full_matrices=False)
        proj = (m @ vt[0]).reshape(h, w)
        if abs(proj.min()) > abs(proj.max()):
            proj = -proj
        proj = np.maximum(proj, 0)
        cams.append(cv2.resize(proj / (proj.max() + 1e-9), (rgb.shape[1], rgb.shape[0])))
    cam = np.mean(cams, 0)
    cam = cam / (cam.max() + 1e-9)
    hm = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return (rgb * 0.55 + hm * 0.45).astype(np.uint8)


def run_photo(img, name, conf, clean, show_cam):
    if img is None:
        raise gr.Error("Add a photo first.")
    rgb = denoise(img) if clean else img
    boxes, confs, classes, ms = detect(rgb, name, conf)
    table = pd.DataFrame({"Found": [CLASSES[k] for k in classes], "Confidence": [f"{c:.2f}" for c in confs],
                          "Box (x1, y1, x2, y2)": [", ".join(str(int(v)) for v in b) for b in boxes]})
    n_fire, n_smoke = int((classes == 0).sum()), int((classes == 1).sum())
    if n_fire or n_smoke:
        verdict = f"### Found {n_fire} fire and {n_smoke} smoke"
    else:
        verdict = "### No fire or smoke found"
    verdict += f"\n{ms:.0f} ms on {'GPU' if DEVICE == 0 else 'CPU'}"
    cam = heatmap(rgb, name) if show_cam else None
    return (draw(rgb, boxes, confs, classes), gr.update(value=cam, visible=show_cam),
            gr.update(value=rgb if clean else None, visible=clean), verdict, table)


def run_video(path, name, conf, check_fps, need, window, progress=gr.Progress()):
    if not path:
        gr.Warning("The video is still uploading. It will be checked as soon as it arrives.")
        return gr.update(), gr.update(), gr.update()
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 120 else 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total = total if total > 0 else None
    step = max(1, round(fps / check_fps))
    limit = int(fps * 60)
    out = OUT / f"video_{uuid.uuid4().hex[:8]}.mp4"
    writer = imageio.get_writer(out, fps=fps / step, codec="libx264", quality=7, macro_block_size=2)
    recent = deque(maxlen=int(window))
    rows, alert_at, i = [], None, 0
    cutoff = limit if total is None else min(total, limit)
    while i < limit:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            progress(min(i / cutoff, 0.99), desc="Checking frames")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            s = min(1.0, 960 / max(rgb.shape[:2]))
            if s < 1:
                rgb = cv2.resize(rgb, (int(rgb.shape[1] * s) // 2 * 2, int(rgb.shape[0] * s) // 2 * 2))
            boxes, confs, classes, _ = detect(rgb, name, conf)
            t = i / fps
            best = {k: float(confs[classes == k].max()) if (classes == k).any() else 0.0 for k in (0, 1)}
            recent.append(bool(len(classes)))
            alarm = sum(recent) >= need
            if alarm and alert_at is None:
                alert_at = t
            im = draw(rgb, boxes, confs, classes)
            if alarm:
                cv2.rectangle(im, (0, 0), (im.shape[1], 40), (220, 0, 0), -1)
                cv2.putText(im, "FIRE / SMOKE WARNING", (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(im, f"{t:5.1f} s", (10, im.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.append_data(im)
            rows += [{"Time (s)": round(t, 2), "Class": "fire", "Confidence": best[0]},
                     {"Time (s)": round(t, 2), "Class": "smoke", "Confidence": best[1]}]
        i += 1
    cap.release()
    writer.close()
    if not rows:
        raise gr.Error("Could not read this video.")
    df = pd.DataFrame(rows)
    checked = len(df) // 2
    seen = int((df.groupby("Time (s)")["Confidence"].max() > 0).sum())
    text = f"Checked {checked} frames ({check_fps} per second). Fire or smoke seen in {seen} of them."
    if alert_at is None:
        text = "### No warning\n" + text
    else:
        text = f"### Warning at {alert_at:.1f} s\n" + text
    if i >= limit:
        text += "\n\nOnly the first 60 seconds were checked."
    return str(out), text, df


HEADER = """
<div class="top">
  <div class="name">Fire &amp; Smoke Detector</div>
</div>
"""

CSS = """
body, .gradio-container { background: #f3f1ec !important; }
.gradio-container { max-width: 1120px !important; margin: 0 auto !important; }
.top { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap;
       border-bottom: 3px solid #1f1d1a; padding: 18px 0 12px; margin-bottom: 4px; }
.top .name { font-size: 30px; font-weight: 700; letter-spacing: -0.5px; color: #1f1d1a; }
.top .sub { color: #5c574f; font-size: 14px; margin-top: 2px; }
.top .tag { color: #5c574f; font-size: 12px; text-align: right; line-height: 1.5; }
.block, .form { box-shadow: none !important; }
span[data-testid="block-info"], .block-label, label > span { font-size: 12px !important; text-transform: uppercase;
       letter-spacing: 0.6px; color: #5c574f !important; font-weight: 600 !important; }
.block-label { background: transparent !important; border: none !important; }
.block-label svg { display: none; }
.tab-nav button, button[role="tab"] { font-weight: 600 !important; font-size: 14px !important; }
button[role="tab"][aria-selected="true"] { color: #b3400f !important; border-color: #b3400f !important; }
.verdict h3 { margin: 4px 0 !important; font-size: 20px !important; }
footer { display: none !important; }
@media (max-width: 640px) { .top .tag { text-align: left; } .top .name { font-size: 26px; } }
.chk label > span { text-transform: none !important; font-size: 14px !important; letter-spacing: 0 !important;
       color: #1f1d1a !important; font-weight: 400 !important; }
.block-label { padding: 6px 10px !important; }
"""

FORCE_LIGHT = "() => { document.body.classList.remove('dark'); }"

THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(c50="#fdf3ee", c100="#fbe3d6", c200="#f5c3a8", c300="#ec9a70", c400="#de713f",
                                c500="#c9531f", c600="#b3400f", c700="#93330c", c800="#74290c", c900="#5c220c", c950="#331105"),
    neutral_hue="stone",
    radius_size=gr.themes.sizes.radius_none,
    font=[gr.themes.Font(f) for f in ("Segoe UI", "Helvetica Neue", "Arial", "sans-serif")],
    font_mono=[gr.themes.Font(f) for f in ("Consolas", "Menlo", "monospace")],
).set(
    body_background_fill="#f3f1ec",
    block_background_fill="#ffffff",
    block_border_color="#d9d4cb",
    block_border_width="1px",
    block_shadow="none",
    button_primary_background_fill="#b3400f",
    button_primary_background_fill_hover="#93330c",
    button_primary_text_color="#ffffff",
    button_primary_shadow="none",
    slider_color="#b3400f",
    checkbox_background_color_selected="#b3400f",
)

with gr.Blocks(title="Fire & Smoke Detector", theme=THEME, css=CSS, js=FORCE_LIGHT) as demo:
    gr.HTML(HEADER)
    with gr.Row():
        model = gr.Dropdown(list(MODELS), value=DEFAULT, label="Model")
        conf = gr.Slider(0.05, 0.9, value=MODELS[DEFAULT][2], step=0.01, label="Minimum confidence")
    model.change(lambda n: MODELS[n][2], model, conf)
    with gr.Tab("Photo"):
        with gr.Row():
            with gr.Column():
                photo = gr.Image(type="numpy", sources=["upload", "webcam", "clipboard"], label="Photo")
                with gr.Row():
                    clean = gr.Checkbox(label="Clean the photo first (denoiser)", elem_classes="chk")
                    show_cam = gr.Checkbox(label="Show heatmap", elem_classes="chk")
                go = gr.Button("Run detection", variant="primary")
                gr.Examples([str(p) for p in sorted((HERE / "examples").glob("*.jpg"))], photo)
            with gr.Column():
                result = gr.Image(label="Result")
                verdict = gr.Markdown(elem_classes="verdict")
                table = gr.Dataframe(headers=["Found", "Confidence", "Box (x1, y1, x2, y2)"], label="Detections", interactive=False)
                cam = gr.Image(label="Heatmap: where the model looked", visible=False)
                cleaned = gr.Image(label="Cleaned photo", visible=False)
        go.click(run_photo, [photo, model, conf, clean, show_cam], [result, cam, cleaned, verdict, table])
    with gr.Tab("Video"):
        with gr.Row():
            with gr.Column():
                video = gr.Video(sources=["upload", "webcam"], label="Video (up to 60 s is checked)")
                check_fps = gr.Slider(1, 15, value=5, step=1, label="Frames checked per second")
                with gr.Row():
                    need = gr.Slider(1, 10, value=3, step=1, label="Warn after (frames)")
                    window = gr.Slider(1, 10, value=5, step=1, label="Out of the last")
                vgo = gr.Button("Check video", variant="primary")
            with gr.Column():
                vout = gr.Video(label="Result")
                vtext = gr.Markdown(elem_classes="verdict")
                plot = gr.LinePlot(x="Time (s)", y="Confidence", color="Class", y_lim=[0, 1],
                                   label="Highest confidence per checked frame")
        vargs = ([video, model, conf, check_fps, need, window], [vout, vtext, plot])
        vgo.click(run_video, *vargs)
        video.change(lambda v, *rest: run_video(v, *rest) if v else (gr.update(), gr.update(), gr.update()), *vargs)

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", show_api=False, share=os.environ.get("FSD_SHARE") == "1")
