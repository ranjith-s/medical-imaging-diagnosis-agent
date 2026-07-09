"""Node 2 — Vision layer (real CNN), the seam feeding the agentic pipeline.

Turns a chest X-ray into the exact payload the agentic layer consumes:
  * classification + confidence      (DenseNet121, 3-class RSNA taxonomy)
  * bounding_boxes [{x,y,width,height,score}]   (YOLO11 opacity detector)
  * REAL Grad-CAM: overlay PNG + CAM-derived box + IoU vs the detector box
  * patient metadata {age, sex, view_position}  (from the DICOM header)

`analyze(path)` returns (vision_dict, metadata_dict, gradcam_pil_image).
The vision_dict also carries `gradcam_path` and `gradcam_box` so Node 3
(explainability) can package/cross-check the real artifacts.

Models live in ./models (detector.pt, classifier.pt); see models/README.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import densenet121
from ultralytics import YOLO

CLASSES = ("Normal", "Lung Opacity", "Other Abnormality")   # trained index order
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONF_THRESHOLD = 0.10   # 0.25 misses ~78% of lesions; 0.10 is the recommended operating point
DET_IMGSZ = 640         # set 768 only if models/detector.pt is the lite2 variant
_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
_HERE = Path(__file__).parent
_GRADCAM_DIR = _HERE / "outputs" / "gradcam"


# --------------------------------------------------------------------------- #
# Classifier architecture (must match the saved state_dict keys)
# --------------------------------------------------------------------------- #
class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = densenet121(weights=None).features

    def forward(self, x):
        return self.features(x)


class _Head(nn.Module):
    def __init__(self, in_ch=1024, n=3, dropout=0.2, hidden=128):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(in_ch, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc_out = nn.Linear(hidden, n)
        self.act = nn.ReLU(inplace=True)

    def forward(self, f):
        x = self.dropout(self.pool(f).flatten(1))
        x = self.dropout(self.act(self.fc1(x)))
        x = self.dropout(self.act(self.fc2(x)))
        return self.fc_out(x)


class _Classifier(nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.backbone = _Backbone()
        self.head = _Head(1024, n)

    def forward(self, x):
        return self.head(self.backbone(x))


# --------------------------------------------------------------------------- #
# Lazy model loading (load once, on first use)
# --------------------------------------------------------------------------- #
_detector = None
_classifier = None


def _models():
    global _detector, _classifier
    if _detector is None:
        _detector = YOLO(str(_HERE / "models" / "detector.pt"))
    if _classifier is None:
        clf = _Classifier(len(CLASSES)).to(DEVICE).eval()
        ck = torch.load(_HERE / "models" / "classifier.pt", map_location="cpu", weights_only=True)
        clf.load_state_dict(ck.get("model", ck))
        _classifier = clf
    return _detector, _classifier


# --------------------------------------------------------------------------- #
# Image + metadata loading
# --------------------------------------------------------------------------- #
def _load(path: str):
    p = Path(path)
    if p.suffix.lower() in (".dcm", ".dicom"):
        import pydicom
        ds = pydicom.dcmread(p)
        px = ds.pixel_array
        if px.dtype != np.uint8:
            px = px.astype(np.float32)
            s = max(px.max() - px.min(), 1e-8)
            px = ((px - px.min()) / s * 255).astype(np.uint8)
        img = Image.fromarray(px).convert("RGB")
        raw = str(getattr(ds, "PatientAge", "") or "")
        digits = "".join(c for c in raw if c.isdigit())
        unit = next((c for c in raw.upper() if c in "YMWD"), "Y")
        val = int(digits) if digits else None
        age = None if val is None else {"Y": val, "M": val // 12, "W": val // 52, "D": val // 365}[unit]
        age = age if (age is not None and 0 <= age <= 130) else None
        meta = {"age": age,
                "sex": (getattr(ds, "PatientSex", "") or "U")[:1].upper(),
                "view_position": (getattr(ds, "ViewPosition", "") or "UNKNOWN").upper()}
    else:
        img = Image.open(p).convert("RGB")
        meta = {"age": None, "sex": "U", "view_position": "UNKNOWN"}
    return img, meta


def _preprocess_224(img: Image.Image) -> torch.Tensor:
    a = np.asarray(img.resize((224, 224), Image.BILINEAR), np.float32).transpose(2, 0, 1) / 255.0
    a = (a - _MEAN) / _STD
    return torch.from_numpy(np.ascontiguousarray(a)).unsqueeze(0).to(DEVICE)


# --------------------------------------------------------------------------- #
# The three vision products
# --------------------------------------------------------------------------- #
def _classify(clf, img: Image.Image):
    with torch.inference_mode():
        probs = torch.softmax(clf(_preprocess_224(img))[0], 0).cpu().numpy()
    i = int(probs.argmax())
    return CLASSES[i], float(probs[i])


# --- Localization policy ------------------------------------------------------ #
# Boxes are LOCALIZATION aids, not a confidence signal. The diagnostic confidence
# comes from the classifier (softmax); the detector's job is only to mark *where*
# in the lungs the region driving the classification sits, and these boxes already
# overlap ground truth well. The detector's own box *scores* are miscalibrated-low
# (best box on a true opacity is ~0.05), so we do NOT gate localization on them:
# for a predicted "Lung Opacity" we surface the best-localized box even if its
# score is below CONF_THRESHOLD, so the lesion region is always shown. (A future
# detector with calibrated scores will clear CONF_THRESHOLD on its own; nothing
# here needs to change.)
DET_RESCUE_FLOOR = 0.02   # low floor so a well-localized but low-scored box is still found


def _detect(det, img: Image.Image, rescue_top: bool = False):
    # For a predicted opacity, predict at the low floor so a well-localized box is
    # recovered regardless of its (unreliable) score; otherwise keep the normal
    # threshold. Confidence is never derived from these scores.
    floor = min(CONF_THRESHOLD, DET_RESCUE_FLOOR) if rescue_top else CONF_THRESHOLD
    r = det.predict(img, conf=floor, imgsz=DET_IMGSZ, verbose=False)[0]
    boxes = []
    for b in r.boxes:
        x0, y0, x1, y1 = b.xyxy[0].tolist()
        boxes.append({"x": round(x0), "y": round(y0), "width": round(x1 - x0),
                      "height": round(y1 - y0), "score": round(float(b.conf), 4)})
    kept = [b for b in boxes if b["score"] >= CONF_THRESHOLD]
    if kept or not rescue_top or not boxes:
        return kept
    # No box cleared the threshold on a predicted opacity — surface the single
    # best-localized box so the region is still marked (localization only).
    return [max(boxes, key=lambda b: b["score"])]


def _gradcam(clf, img: Image.Image):
    """Real Grad-CAM over the classifier's last conv layer.

    Returns (overlay_pil, cam_full) where cam_full is the [0,1] heatmap at the
    image's original resolution — used both for the overlay and to derive a box.
    """
    t = _preprocess_224(img)
    t.requires_grad_(True)
    convs = [m for m in clf.modules() if isinstance(m, nn.Conv2d)]
    acts, grads = [], []
    h1 = convs[-1].register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = convs[-1].register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    logits = clf(t)[0]
    clf.zero_grad(set_to_none=True)
    logits[int(logits.argmax())].backward()
    h1.remove()
    h2.remove()
    a, g = acts[-1].detach()[0], grads[-1].detach()[0]
    cam = torch.relu((g.mean(dim=(1, 2))[:, None, None] * a).sum(0)).cpu().numpy().astype(np.float32)
    span = cam.max() - cam.min()
    cam = (cam - cam.min()) / span if span > 1e-8 else np.zeros_like(cam)
    cam_full = np.asarray(
        Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    ).astype(np.float32) / 255.0

    # jet-ish overlay
    r = np.clip(1.5 - np.abs(4 * cam_full - 3), 0, 1)
    gr = np.clip(1.5 - np.abs(4 * cam_full - 2), 0, 1)
    bl = np.clip(1.5 - np.abs(4 * cam_full - 1), 0, 1)
    heat = (np.stack([r, gr, bl], -1) * 255).astype(np.uint8)
    base = np.asarray(img).astype(np.float32)
    overlay = Image.fromarray((0.6 * base + 0.4 * heat).clip(0, 255).astype(np.uint8))
    return overlay, cam_full


def _cam_box(cam_full: np.ndarray, thresh: float = 0.5) -> dict | None:
    """Threshold the CAM at ``thresh * max`` and return the bounding box of the
    largest connected activation region (falls back to bbox of all hot pixels
    if scipy isn't available)."""
    mask = cam_full >= thresh * cam_full.max()
    if not mask.any():
        return None
    try:
        from scipy import ndimage
        labels, n = ndimage.label(mask)
        if n > 1:
            sizes = ndimage.sum(mask, labels, range(1, n + 1))
            mask = labels == (int(np.argmax(sizes)) + 1)
    except Exception:
        pass  # bbox of all hot pixels
    ys, xs = np.where(mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    return {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}


def _iou(a: dict, b: dict) -> float:
    ax2, ay2 = a["x"] + a["width"], a["y"] + a["height"]
    bx2, by2 = b["x"] + b["width"], b["y"] + b["height"]
    ix1, iy1 = max(a["x"], b["x"]), max(a["y"], b["y"])
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union else 0.0


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def analyze(image_path: str, patient_id: str | None = None):
    """Full Node 2. Returns (vision_dict, metadata_dict, gradcam_pil_image)."""
    det, clf = _models()
    img, meta = _load(image_path)
    pid = patient_id or Path(image_path).stem

    label, conf = _classify(clf, img)
    # rescue a below-threshold box only for predicted opacities (see _detect bridge).
    boxes = _detect(det, img, rescue_top=(label == "Lung Opacity"))
    overlay, cam_full = _gradcam(clf, img)
    cam_box = _cam_box(cam_full)

    _GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    gradcam_path = str(_GRADCAM_DIR / f"{pid}_gradcam.png")
    overlay.save(gradcam_path)

    det_box = boxes[0] if boxes else None
    gradcam_detector_iou = round(_iou(cam_box, det_box), 3) if (cam_box and det_box) else None

    vision = {
        "patient_id": pid,
        "classification": label,
        "confidence": conf,
        "bounding_boxes": boxes,
        "image_width": img.width,
        "image_height": img.height,
        # real Grad-CAM artifacts, consumed by Node 3:
        "gradcam_path": gradcam_path,
        "gradcam_box": cam_box,
        "gradcam_detector_iou": gradcam_detector_iou,
    }
    return vision, meta, overlay


def read_metadata(path: str) -> dict:
    """Cheap DICOM-header read (no model inference) for prefilling a UI form."""
    _, meta = _load(path)
    return meta


def _bbox_overlay(img: Image.Image, boxes: list[dict], label: str = "") -> Image.Image:
    """Draw localization boxes onto a copy of the image. Boxes mark *where* the
    region driving the classification is — they are not a confidence signal, so
    they carry a region label (e.g. the class), not a detector score."""
    from PIL import ImageDraw, ImageFont
    out = img.copy()
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                                  max(14, out.width // 45))
    except Exception:
        font = ImageFont.load_default()
    for b in boxes:
        x, y, w, h = b["x"], b["y"], b["width"], b["height"]
        d.rectangle([x, y, x + w, y + h], outline=(255, 64, 64), width=max(2, out.width // 300))
        if label:
            d.text((x, max(0, y - out.width // 40)), label, fill=(255, 140, 140), font=font)
    return out


def analyze_ui(image_path: str, patient_id: str | None = None):
    """UI-facing Node 2: returns (vision_dict, metadata_dict, images_dict) where
    images_dict = {"original", "gradcam", "bbox"} are PIL images ready to render."""
    det, clf = _models()
    img, meta = _load(image_path)
    pid = patient_id or Path(image_path).stem

    label, conf = _classify(clf, img)
    # rescue a below-threshold box only for predicted opacities (see _detect bridge).
    boxes = _detect(det, img, rescue_top=(label == "Lung Opacity"))
    overlay, cam_full = _gradcam(clf, img)
    cam_box = _cam_box(cam_full)

    _GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    gradcam_path = str(_GRADCAM_DIR / f"{pid}_gradcam.png")
    overlay.save(gradcam_path)

    det_box = boxes[0] if boxes else None
    gradcam_detector_iou = round(_iou(cam_box, det_box), 3) if (cam_box and det_box) else None

    vision = {
        "patient_id": pid, "classification": label, "confidence": conf,
        "bounding_boxes": boxes, "image_width": img.width, "image_height": img.height,
        "gradcam_path": gradcam_path, "gradcam_box": cam_box,
        "gradcam_detector_iou": gradcam_detector_iou,
    }
    images = {"original": img, "gradcam": overlay,
              "bbox": _bbox_overlay(img, boxes, label=label if boxes else "")}
    return vision, meta, images


if __name__ == "__main__":  # quick smoke test
    import sys
    v, m, _ = analyze(sys.argv[1])
    import json
    print(json.dumps({"vision": {k: v[k] for k in v if k != "gradcam_path"},
                      "metadata": m}, indent=2))
    print("gradcam ->", v["gradcam_path"])
