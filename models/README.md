# Vision Models (Node 2) — Deployment Guide

The trained CNN "vision layer" for this agentic pipeline. These two models replace
`mock_data.py`'s fabricated vision payload with **real** predictions from a chest X-ray:
a **detector** (bounding boxes + confidence) and a **classifier** (pneumonia class +
confidence, which also drives the **Grad-CAM heatmap**). Patient metadata is read
straight from the DICOM header — no model needed.

The classifier's taxonomy — **Normal / Lung Opacity / Other Abnormality** — matches this
project's `CLASS_KEYS` exactly, so the outputs drop straight into `pipeline.run_case()`.

---

## 1. Files to place in this folder

Copy these two weight files here (from the training project
`Medical_Image_Diagnosis/Medical Imaging Folder for Vision/medical-imaging-agent/`):

| File | Copy to | Size | Produces |
|---|---|---|---|
| `runs/detect/outputs/rsna_detection_25/rsna_finetune/weights/best.pt` | `models/detector.pt` | 19 MB | bounding boxes + confidence scores |
| `outputs/rsna_classification_25/checkpoints/best.pt` | `models/classifier.pt` | 28 MB | pneumonia class + confidence; Grad-CAM source |

```bash
cp ".../rsna_detection_25/rsna_finetune/weights/best.pt"   models/detector.pt
cp ".../rsna_classification_25/checkpoints/best.pt"        models/classifier.pt
```

Both are **self-contained** — the classifier checkpoint holds the full network
(backbone + head, 731 tensors), so no separate backbone file is needed.

---

## 2. Dependencies

```bash
pip install torch torchvision ultralytics pydicom pillow numpy
```

- `ultralytics` — loads/runs the YOLO detector.
- `torch` + `torchvision` — the DenseNet121 classifier + Grad-CAM.
- `pydicom` — reads RSNA `.dcm` files (image + patient Age/Sex/ViewPosition).

---

## 3. Output contract (what the agentic pipeline expects)

`pipeline.run_case(vision, metadata)` consumes exactly this shape (same as `mock_data`):

```python
vision = {
    "patient_id": "abc123",
    "classification": "Lung Opacity",          # one of Normal / Lung Opacity / Other Abnormality
    "confidence": 0.62,                          # classifier's softmax prob for that class
    "bounding_boxes": [                          # pixel coords in the INPUT image's space
        {"x": 272, "y": 232, "width": 138, "height": 138, "score": 0.31},
    ],
}
metadata = {"age": 63, "sex": "M", "view_position": "PA"}
# plus a Grad-CAM heatmap image (PIL.Image) for the UI
```

`vision.py` below produces all of it from a single image path.

---

## 4. Drop-in `vision.py` (real Node 2)

**The real, maintained implementation lives at [`../vision.py`](../vision.py).** It is
self-contained (no dependency on the training repo) and exposes:

```python
import vision, pipeline
v, meta, images = vision.analyze_ui("path/to/xray.dcm")  # UI path: images = {original, gradcam, bbox}
# or:  v, meta, heat = vision.analyze(path)              # heat = Grad-CAM PIL image
result = pipeline.run_ui_case(v, meta)                    # runs Nodes 3–7 over the REAL vision payload
```

For the exact output contract, runtime knobs, and the procedure for **updating or
swapping models**, see **[`../MODELS.md`](../MODELS.md)** — that is the authoritative
integration doc. The rest of this file is model provenance and performance.

> Historical note: this section previously inlined a full copy of `vision.py`. That
> copy has been removed to avoid drift — always read the real file, which now also
> carries `analyze_ui`, `image_width/height`, `gradcam_box`, and lazy model loading.

<details>
<summary>Legacy inline source (kept for reference only — may be stale)</summary>

```python
"""Real vision layer (Node 2): chest X-ray -> vision payload + metadata + Grad-CAM.
Replaces mock_data's fabricated vision dict with trained-model predictions."""
from __future__ import annotations
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image
from torchvision.models import densenet121
from ultralytics import YOLO

CLASSES = ("Normal", "Lung Opacity", "Other Abnormality")   # index order the model was trained on
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)

# ---- classifier architecture (must match the saved state_dict keys) ----
class _Backbone(nn.Module):
    def __init__(self):
        super().__init__(); self.features = densenet121(weights=None).features
    def forward(self, x): return self.features(x)

class _Head(nn.Module):
    def __init__(self, in_ch=1024, n=3, dropout=0.2, hidden=128):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1); self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(in_ch, hidden); self.fc2 = nn.Linear(hidden, hidden)
        self.fc_out = nn.Linear(hidden, n); self.act = nn.ReLU(inplace=True)
    def forward(self, f):
        x = self.dropout(self.pool(f).flatten(1))
        x = self.dropout(self.act(self.fc1(x)))
        x = self.dropout(self.act(self.fc2(x)))
        return self.fc_out(x)

class DenseNetClassifier(nn.Module):
    def __init__(self, n=3):
        super().__init__(); self.backbone = _Backbone(); self.head = _Head(1024, n)
    def forward(self, x): return self.head(self.backbone(x))

# ---- load once ----
_MODELS = Path(__file__).parent / "models"
_detector = YOLO(str(_MODELS / "detector.pt"))
_classifier = DenseNetClassifier(len(CLASSES)).to(DEVICE).eval()
_ck = torch.load(_MODELS / "classifier.pt", map_location="cpu", weights_only=True)
_classifier.load_state_dict(_ck.get("model", _ck))

CONF_THRESHOLD = 0.10   # 0.25 misses ~78% of lesions; 0.10 is the recommended operating point
DET_IMGSZ = 640         # set 768 only if you copied the lite2 detector instead

def _load_image_and_meta(path: str):
    p = Path(path)
    if p.suffix.lower() in (".dcm", ".dicom"):
        import pydicom
        ds = pydicom.dcmread(p); px = ds.pixel_array
        if px.dtype != np.uint8:
            px = px.astype(np.float32); s = max(px.max() - px.min(), 1e-8)
            px = ((px - px.min()) / s * 255).astype(np.uint8)
        img = Image.fromarray(px).convert("RGB")
        raw = str(getattr(ds, "PatientAge", "") or "")
        digits = "".join(c for c in raw if c.isdigit())
        unit = next((c for c in raw.upper() if c in "YMWD"), "Y")
        val = int(digits) if digits else None
        age = None if val is None else {"Y": val, "M": val//12, "W": val//52, "D": val//365}[unit]
        age = age if (age is not None and 0 <= age <= 130) else None
        meta = {"age": age, "sex": (getattr(ds, "PatientSex", "") or "U")[:1].upper(),
                "view_position": (getattr(ds, "ViewPosition", "") or "UNKNOWN").upper()}
    else:
        img = Image.open(p).convert("RGB")
        meta = {"age": None, "sex": "U", "view_position": "UNKNOWN"}
    return img, meta

def _preprocess_224(img: Image.Image) -> torch.Tensor:
    a = np.asarray(img.resize((224, 224), Image.BILINEAR), np.float32).transpose(2, 0, 1) / 255.0
    a = (a - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(a)).unsqueeze(0).to(DEVICE)

def classify(img: Image.Image):
    with torch.inference_mode():
        probs = torch.softmax(_classifier(_preprocess_224(img))[0], 0).cpu().numpy()
    i = int(probs.argmax()); return CLASSES[i], float(probs[i])

def detect(img: Image.Image):
    r = _detector.predict(img, conf=CONF_THRESHOLD, imgsz=DET_IMGSZ, verbose=False)[0]
    out = []
    for b in r.boxes:
        x0, y0, x1, y1 = b.xyxy[0].tolist()
        out.append({"x": round(x0), "y": round(y0), "width": round(x1 - x0),
                    "height": round(y1 - y0), "score": float(b.conf)})
    return out

def gradcam(img: Image.Image) -> Image.Image:
    """Grad-CAM heatmap over the classifier's last conv layer, alpha-blended on the image."""
    t = _preprocess_224(img); t.requires_grad_(True)
    convs = [m for m in _classifier.modules() if isinstance(m, nn.Conv2d)]
    acts, grads = [], []
    h1 = convs[-1].register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = convs[-1].register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    logits = _classifier(t)[0]; _classifier.zero_grad(); logits[logits.argmax()].backward()
    h1.remove(); h2.remove()
    a, g = acts[-1].detach()[0], grads[-1].detach()[0]
    cam = torch.relu((g.mean((1, 2))[:, None, None] * a).sum(0)).cpu().numpy()
    cam = (cam - cam.min()) / (cam.ptp() + 1e-8)
    cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)) / 255.0
    r = np.clip(1.5 - np.abs(4 * cam - 3), 0, 1); gr = np.clip(1.5 - np.abs(4 * cam - 2), 0, 1)
    bl = np.clip(1.5 - np.abs(4 * cam - 1), 0, 1)
    heat = (np.stack([r, gr, bl], -1) * 255).astype(np.uint8)
    base = np.asarray(img).astype(np.float32)
    return Image.fromarray((0.6 * base + 0.4 * heat).clip(0, 255).astype(np.uint8))

def analyze(image_path: str, patient_id: str | None = None):
    """Full Node 2: returns (vision_dict, metadata_dict, gradcam_image)."""
    img, meta = _load_image_and_meta(image_path)
    label, conf = classify(img)
    vision = {"patient_id": patient_id or Path(image_path).stem,
              "classification": label, "confidence": conf, "bounding_boxes": detect(img)}
    return vision, meta, gradcam(img)
```

Wire it into the app / pipeline in place of `mock_data`:

```python
import vision, pipeline
v, meta, heat = vision.analyze("path/to/xray.dcm")
result = pipeline.run_ui_case(v, meta)     # runs Nodes 3-7 over the REAL vision payload
# `heat` is the Grad-CAM PIL image for the UI
```

</details>

---

## 5. Model performance (be honest with users)

Held-out RSNA test split:

| Model | Metric | Value |
|---|---|---|
| Classifier (3-class) | test accuracy / macro-F1 / ECE | **0.685 / 0.679 / 0.015** (well-calibrated) |
| Detector (opacity) | ap@0.5 @ conf 0.10 | 0.286 |
| Detector | recall @ conf 0.10 / @ conf 0.25 | 0.45 / 0.18 |

**Detector caveat:** it localizes lesions well (mean IoU ~0.72) but is **under-confident** —
raw box scores sit low (~0.04–0.25), so at the default 0.25 threshold it misses ~78% of
lesions. Use `CONF_THRESHOLD = 0.10` (already set above) as the operating point. This is a
recall-limited screening aid, not a standalone diagnostic — which is exactly why the
human-in-the-loop (Node 9) matters.

**Optional stronger detector:** a 768px variant exists
(`rsna_detection_lite2/rsna_lite_lr002/weights/best.pt`) — marginally better recall but
~2.5× slower inference. To use it, copy that file as `models/detector.pt` and set
`DET_IMGSZ = 768`.
