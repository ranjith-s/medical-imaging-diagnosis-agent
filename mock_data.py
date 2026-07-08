"""Mock pipeline outputs following the JSON contract in TEAM_PLAN.md.

Everything here is synthesized at runtime (no dataset needed) so the UI
skeleton runs on any machine. AG-5 / ML squad: replace `run_pipeline()`
in app.py with real model + agent outputs — keep the same dict shape.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 512

CLASS_COLORS = {
    "Lung Opacity": "#F87171",
    "Normal": "#4ADE80",
    "Other Abnormality": "#FBBF24",
}

# ---------------------------------------------------------------------------
# Synthetic "X-ray" image generation
# ---------------------------------------------------------------------------

def _base_xray(seed: int) -> np.ndarray:
    """Draw a plausible chest-X-ray-like grayscale image (torso, lungs, ribs, spine)."""
    rng = np.random.default_rng(seed)
    img = Image.new("L", (SIZE, SIZE), 6)
    d = ImageDraw.Draw(img)
    d.ellipse([36, 24, SIZE - 36, SIZE + 90], fill=112)          # torso
    d.ellipse([88, 105, 240, 430], fill=42)                       # left lung (air = dark)
    d.ellipse([272, 105, 424, 430], fill=42)                      # right lung
    d.rectangle([236, 36, 276, 480], fill=152)                    # spine
    for i in range(6):                                            # ribs
        y = 115 + i * 54
        d.arc([64, y, 252, y + 160], 200, 340, fill=142, width=7)
        d.arc([260, y, 448, y + 160], 200, 340, fill=142, width=7)
    d.ellipse([250, 300, 400, 470], fill=120)                     # heart shadow
    img = img.filter(ImageFilter.GaussianBlur(5))
    arr = np.asarray(img, dtype=float) + rng.normal(0, 9, (SIZE, SIZE))
    return np.clip(arr, 0, 255)


def _gauss_blob(cx: int, cy: int, radius: float) -> np.ndarray:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    return np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * radius ** 2)))


def make_xray(case: dict) -> Image.Image:
    arr = _base_xray(case["seed"])
    for les in case["lesions"]:
        arr = np.clip(arr + les["strength"] * _gauss_blob(les["cx"], les["cy"], les["r"]), 0, 255)
    return Image.fromarray(arr.astype(np.uint8)).convert("RGB")


def make_gradcam(xray: Image.Image, case: dict) -> Image.Image:
    """Blend a heat map (hot at lesion sites, cool elsewhere) over the X-ray."""
    heat = np.full((SIZE, SIZE), 0.06)
    for les in case["lesions"]:
        heat = np.maximum(heat, _gauss_blob(les["cx"], les["cy"], les["r"] * 1.25))
    if not case["lesions"]:  # normal case: faint diffuse activation over both lungs
        heat = np.maximum(heat, 0.22 * _gauss_blob(165, 265, 120))
        heat = np.maximum(heat, 0.22 * _gauss_blob(348, 265, 120))

    # tiny blue→cyan→green→yellow→red colormap (avoids a matplotlib dependency)
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    r = np.interp(heat, stops, [0.05, 0.00, 0.15, 0.98, 1.00])
    g = np.interp(heat, stops, [0.05, 0.55, 0.85, 0.85, 0.15])
    b = np.interp(heat, stops, [0.30, 0.90, 0.30, 0.05, 0.10])
    heat_rgb = np.stack([r, g, b], axis=-1) * 255

    gray = np.asarray(xray, dtype=float)
    alpha = (0.18 + 0.55 * heat)[..., None]
    out = (1 - alpha) * gray + alpha * heat_rgb
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def make_bbox_overlay(xray: Image.Image, case: dict) -> Image.Image:
    out = xray.copy()
    d = ImageDraw.Draw(out)
    color = CLASS_COLORS[case["classification"]]
    for box in case["bounding_boxes"]:
        x, y, w, h = box["x"], box["y"], box["width"], box["height"]
        d.rectangle([x, y, x + w, y + h], outline=color, width=4)
        label = f" {box['score']:.2f} "
        d.rectangle([x, y - 18, x + 9 * len(label), y], fill=color)
        d.text((x + 4, y - 16), label.strip(), fill="#0E1525")
    return out


# ---------------------------------------------------------------------------
# Demo cases — shape mirrors the TEAM_PLAN.md JSON contract
# ---------------------------------------------------------------------------

CASES = {
    "Clear Pneumonia": {
        "patient_id": "demo-001",
        "seed": 7,
        "classification": "Lung Opacity",
        "confidence": 0.91,
        "lesions": [{"cx": 340, "cy": 300, "r": 46, "strength": 85}],
        "bounding_boxes": [{"x": 272, "y": 232, "width": 138, "height": 138, "score": 0.88}],
        "metadata": {"age": 63, "sex": "M", "view_position": "PA"},
        "report": (
            "**Findings:** Frontal chest radiograph demonstrates a focal area of increased "
            "opacity in the right mid-to-lower lung zone, consistent with consolidation. "
            "Grad-CAM activation is concentrated over the same region, supporting model focus "
            "on the lesion. No pleural effusion or pneumothorax identified.\n\n"
            "**Impression:** Findings are consistent with **community-acquired pneumonia (CAP)** "
            "in the right lung (model confidence 91%).\n\n"
            "**Recommendation:** Per ATS/IDSA 2019 guidelines, initiate empiric antibiotic therapy "
            "appropriate to severity assessment [1]; clinical correlation with temperature, WBC "
            "count, and respiratory symptoms advised [2]."
        ),
        "evidence": [
            {"source": "ATS/IDSA CAP Guidelines 2019 — §Diagnosis", "text": "In adults with suspected CAP, we recommend chest imaging demonstrating an infiltrate for diagnosis; radiographic consolidation with compatible clinical features supports the diagnosis of pneumonia."},
            {"source": "ATS/IDSA CAP Guidelines 2019 — §Initial Treatment", "text": "For adults with severe CAP, empiric therapy should be initiated promptly after diagnosis; delay in antibiotic administration is associated with worse outcomes."},
        ],
        "verifier": [
            {"check": "Confidence ≥ 0.70 threshold", "passed": True, "note": "0.91 — well above threshold"},
            {"check": "Grad-CAM / bounding-box agreement", "passed": True, "note": "IoU 0.78 between activation region and detected box"},
            {"check": "Metadata consistency", "passed": True, "note": "Age 63, M — within typical CAP risk demographic"},
            {"check": "Evidence supports impression", "passed": True, "note": "2 guideline passages retrieved, both consistent"},
        ],
        "verifier_status": "PASSED",
    },
    "Normal": {
        "patient_id": "demo-002",
        "seed": 21,
        "classification": "Normal",
        "confidence": 0.94,
        "lesions": [],
        "bounding_boxes": [],
        "metadata": {"age": 29, "sex": "F", "view_position": "PA"},
        "report": (
            "**Findings:** Frontal chest radiograph shows clear, well-aerated lung fields "
            "bilaterally. No focal consolidation, opacity, effusion, or pneumothorax. "
            "Cardiomediastinal silhouette within normal limits. Grad-CAM shows only diffuse, "
            "low-magnitude activation with no focal attention region.\n\n"
            "**Impression:** **No radiographic evidence of pneumonia** (model confidence 94%).\n\n"
            "**Recommendation:** No antibiotic therapy indicated on imaging grounds [1]. If clinical "
            "suspicion persists, consider repeat imaging in 24–48 hours."
        ),
        "evidence": [
            {"source": "ATS/IDSA CAP Guidelines 2019 — §Diagnosis", "text": "A negative chest radiograph in a patient with low clinical probability of pneumonia makes the diagnosis of CAP unlikely; routine empiric antibiotics are not recommended in this setting."},
        ],
        "verifier": [
            {"check": "Confidence ≥ 0.70 threshold", "passed": True, "note": "0.94 — well above threshold"},
            {"check": "Grad-CAM / bounding-box agreement", "passed": True, "note": "No focal activation, no boxes — consistent"},
            {"check": "Metadata consistency", "passed": True, "note": "Age 29, F — no conflicting risk factors"},
            {"check": "Evidence supports impression", "passed": True, "note": "Guideline passage consistent with negative finding"},
        ],
        "verifier_status": "PASSED",
    },
    "Borderline (Verifier flags)": {
        "patient_id": "demo-003",
        "seed": 42,
        "classification": "Lung Opacity",
        "confidence": 0.58,
        "lesions": [{"cx": 160, "cy": 350, "r": 38, "strength": 42}],
        "bounding_boxes": [{"x": 105, "y": 295, "width": 112, "height": 112, "score": 0.51}],
        "metadata": {"age": 45, "sex": "F", "view_position": "AP"},
        "report": (
            "**Findings:** Frontal chest radiograph (AP view) shows a subtle area of increased "
            "opacity in the left lower lung zone. Grad-CAM activation partially overlaps the "
            "detected region but is diffuse. AP projection limits assessment.\n\n"
            "**Impression:** **Possible early pneumonia** in the left lower zone — model confidence "
            "is LOW (58%) and below the verification threshold.\n\n"
            "**Recommendation:** ⚠️ The Verifier Agent has flagged this case for careful human "
            "review. Consider lateral view or repeat PA imaging and clinical correlation before "
            "treatment decisions [1]."
        ),
        "evidence": [
            {"source": "ATS/IDSA CAP Guidelines 2019 — §Diagnosis", "text": "When radiographic findings are equivocal, clinical judgment and, where available, additional imaging should guide the diagnosis; treatment should not rely on imaging alone."},
        ],
        "verifier": [
            {"check": "Confidence ≥ 0.70 threshold", "passed": False, "note": "0.58 — BELOW threshold, flagged for human review"},
            {"check": "Grad-CAM / bounding-box agreement", "passed": False, "note": "IoU 0.41 — weak overlap between activation and box"},
            {"check": "Metadata consistency", "passed": True, "note": "AP view noted — reduced diagnostic quality flagged in report"},
            {"check": "Evidence supports impression", "passed": True, "note": "Guideline passage on equivocal findings retrieved"},
        ],
        "verifier_status": "FLAGGED — NEEDS CAREFUL REVIEW",
    },
}


def get_case(name: str) -> dict:
    """Return a fully rendered mock result for a demo case (images included)."""
    case = dict(CASES[name])
    xray = make_xray(case)
    case["images"] = {
        "original": xray,
        "gradcam": make_gradcam(xray, case),
        "bbox": make_bbox_overlay(xray, case),
    }
    return case
