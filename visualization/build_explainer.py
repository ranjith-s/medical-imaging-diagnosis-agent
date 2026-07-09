"""Build the PneumoScan Explainer — an interactive, Transformer-Explainer-style
layer-by-layer visualization of the WHOLE pipeline, fed with REAL model output.

For each demo case it runs the real pipeline (vision Node 2 + agentic Nodes 3-10)
and captures every layer's true input/output — including the raw classifier
logits, the full softmax, the 7×7 Grad-CAM grid from the last conv block, and
EVERY detector candidate down to conf 0.02 (so the page's threshold slider is a
real, client-side re-run of the operating-point decision). It renders a single
self-contained HTML file (data + images inlined) that opens in any browser with
no server.

Additive only: reads the existing project modules, writes nothing outside
./visualization/. Run from the project root:

    python visualization/build_explainer.py
"""
from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import pipeline  # noqa: E402
import vision  # noqa: E402

DEMO = [
    ("opacity_1.dcm", "Lung Opacity"),
    ("opacity_2.dcm", "Lung Opacity"),
    ("normal_1.dcm", "Normal"),
    ("other_1.dcm", "No Lung Opacity / Not Normal"),
]


def b64(pil, max_side: int = 520, fmt: str = "JPEG") -> str:
    im = pil.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format=fmt, quality=84)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"


def classifier_forward(clf, img) -> dict:
    """One real forward pass, keeping the raw logits AND the softmax (in the
    trained class-index order, so the page can show logits → softmax)."""
    with torch.inference_mode():
        logits = clf(vision._preprocess_224(img))[0].cpu().numpy()
    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    return {
        "classes": list(vision.CLASSES),
        "logits": [round(float(v), 3) for v in logits],
        "probs": [round(float(v), 5) for v in probs],
    }


def cam_grid(clf, img, cells: int = 7) -> list[list[float]]:
    """The Grad-CAM heatmap resampled to the last conv block's native 7×7 grid
    (cam_full was bilinearly upsampled FROM 7×7, so this recovers it)."""
    from PIL import Image
    _, cam_full = vision._gradcam(clf, img)
    small = np.asarray(Image.fromarray((cam_full * 255).astype(np.uint8))
                       .resize((cells, cells), Image.BILINEAR)).astype(np.float32) / 255.0
    return [[round(float(v), 3) for v in row] for row in small]


def raw_candidates(det, img) -> list[dict]:
    """Every detector candidate down to conf 0.02 — the page's threshold slider
    filters this list client-side to recreate the operating-point decision."""
    r = det.predict(img, conf=0.02, imgsz=vision.DET_IMGSZ, verbose=False)[0]
    out = []
    for b in r.boxes:
        x0, y0, x1, y1 = b.xyxy[0].tolist()
        out.append({"x": round(x0), "y": round(y0), "width": round(x1 - x0),
                    "height": round(y1 - y0), "score": round(float(b.conf), 4)})
    return sorted(out, key=lambda b: -b["score"])[:12]


def evidence_queries(state) -> list[str]:
    """Reconstruct the exact queries the Evidence Agent built (reasoning.py)."""
    impression = state.get("draft_diagnosis", {}).get("impression", "")
    classification = state.get("vision", {}).get("classification", "")
    return [q for q in dict.fromkeys([
        impression,
        f"{classification} chest x-ray management",
        "community-acquired pneumonia diagnosis chest imaging",
    ]) if q]


def collect_case(fname: str, truth: str) -> dict:
    path = str(ROOT / "demo_cases" / fname)
    det, clf = vision._models()

    t0 = time.perf_counter()
    v, meta, images = vision.analyze_ui(path)
    t_vision = time.perf_counter() - t0

    fwd = classifier_forward(clf, images["original"])
    cam7 = cam_grid(clf, images["original"])
    cands = raw_candidates(det, images["original"])

    t0 = time.perf_counter()
    state = pipeline.run_case(v, meta)
    t_agents = time.perf_counter() - t0

    ex = state.get("explain", {})
    pc = state.get("patient_context", {})
    dd = state.get("draft_diagnosis", {})
    ver = state.get("verification", {})

    ow, oh = images["original"].size
    return {
        "id": fname.split(".")[0],
        "truth": truth,
        "metadata": meta,
        "images": {
            "original": b64(images["original"]),
            "gradcam": b64(images["gradcam"]),
            "bbox": b64(images["bbox"]),
        },
        "input": {"width": ow, "height": oh, "modality": "Chest X-ray (DICOM)"},
        "perception": {
            "classification": v["classification"],
            "confidence": v["confidence"],
            "classes": fwd["classes"],
            "logits": fwd["logits"],
            "probs": fwd["probs"],
            "boxes": v["bounding_boxes"],
            "candidates": cands,
            "conf_threshold": vision.CONF_THRESHOLD,
            "rescued": bool(v["bounding_boxes"]) and all(
                b["score"] < vision.CONF_THRESHOLD for b in v["bounding_boxes"]),
        },
        "cam7": cam7,
        "explain": {
            "source": ex.get("gradcam_source"),
            "focus_region": ex.get("focus_region"),
            "iou": ex.get("gradcam_detector_iou"),
            "box": ex.get("gradcam_box"),
        },
        "context": {
            "valid": pc.get("metadata_valid"),
            "risks": pc.get("risk_factors", []),
            "note": pc.get("context_note", ""),
        },
        "reasoning": {
            "findings": dd.get("findings", ""),
            "impression": dd.get("impression", ""),
            "differential": dd.get("differential", ""),
            "queries": evidence_queries(state),
        },
        "rag": state.get("evidence", []),
        "verify": {
            "status": ver.get("status"),
            "calibrated_confidence": ver.get("calibrated_confidence"),
            "checks": ver.get("checks", []),
            "feedback": ver.get("feedback_for_revision", ""),
        },
        "report": state.get("final_report", ""),
        "trace": state.get("trace", []),
        "revisions": state.get("revision_count", 0),
        "timing": {"vision_s": round(t_vision, 2), "agents_s": round(t_agents, 2)},
    }


def main() -> None:
    from agents import rag
    from agents.llm import get_llm

    cases = []
    for fname, truth in DEMO:
        print(f"  running pipeline on {fname} ...", flush=True)
        try:
            cases.append(collect_case(fname, truth))
        except Exception as exc:  # noqa: BLE001
            print(f"    skipped {fname}: {exc}")

    payload = {
        "cases": cases,
        "system": {"llm": get_llm().name, "rag": rag.backend_name(),
                   "device": vision.DEVICE, "det_imgsz": vision.DET_IMGSZ,
                   "conf_threshold": vision.CONF_THRESHOLD},
    }
    data_json = json.dumps(payload)

    template = (HERE / "template.html").read_text(encoding="utf-8")
    html = template.replace("/*__PIPELINE_DATA__*/", data_json)
    out = HERE / "pneumoscan_explainer.html"
    out.write_text(html, encoding="utf-8")
    print(f"\nWrote {out}  ({len(cases)} cases, {out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
