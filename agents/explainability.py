"""Node 3 — Explainability Agent (deterministic, no LLM).

Packages the real Grad-CAM produced by the vision layer (``vision.py``) into
``state.explain`` and cross-checks it against the detector box. The heavy CNN
work — hook the last conv block, backprop the predicted logit, weight
activations into a heatmap, save the overlay PNG, threshold at 0.5*max ->
largest connected region -> box — lives in ``vision.analyze()`` (Node 2 seam),
which passes its artifacts through on ``state.vision``:
    vision["gradcam_path"], vision["gradcam_box"], vision["gradcam_detector_iou"]

This node's own job (the part that belongs to reasoning, not the CNN):
  * derive a human-readable ``focus_region`` from the CAM box,
  * (re)compute IoU(gradcam_box, detector_box) as an independent consistency
    signal for the Verifier.

If no real Grad-CAM is present (CNN not wired / running the graph on a bare
mock vision JSON), it degrades gracefully to a labeled mock derivation so the
agent graph still runs. Callers may also pass artifacts explicitly.

Input:  state.vision (classification, bounding_boxes, gradcam_path/box/iou)
Output: state.explain {gradcam_path, gradcam_box, focus_region, gradcam_detector_iou}
Consumers: Diagnosis Agent (focus_region), Verifier (IoU check), UI (heatmap).
"""

from __future__ import annotations

from .state import CaseState, ExplainOutput, log

SIZE = 512  # fallback when the image size is unknown (mock_data default)


def _zone_from_box(box: dict | None, width: int = SIZE, height: int = SIZE) -> str:
    if not box:
        return "no focal region"
    cx = box["x"] + box["width"] / 2
    cy = box["y"] + box["height"] / 2
    horiz = "right" if cx < width / 2 else "left"   # radiological L/R are mirrored
    vert = "upper" if cy < height / 3 else "mid" if cy < 2 * height / 3 else "lower"
    return f"{horiz} {vert} lung zone"


def _iou(a: dict, b: dict) -> float:
    ax2, ay2 = a["x"] + a["width"], a["y"] + a["height"]
    bx2, by2 = b["x"] + b["width"], b["y"] + b["height"]
    ix1, iy1 = max(a["x"], b["x"]), max(a["y"], b["y"])
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union else 0.0


def run(state: CaseState, gradcam_path: str | None = None, gradcam_box: dict | None = None,
        gradcam_detector_iou: float | None = None) -> CaseState:
    """Populate state.explain from the real Grad-CAM (or an explicit override).

    Priority for each artifact: explicit argument > real artifact on
    state.vision (from ``vision.analyze``) > mock fallback (labeled).
    """
    vision = state.get("vision", {})
    boxes = vision.get("bounding_boxes") or []
    det_box = boxes[0] if boxes else None

    # Prefer real Grad-CAM produced by the vision layer.
    gradcam_path = gradcam_path or vision.get("gradcam_path", "")
    gradcam_box = gradcam_box if gradcam_box is not None else vision.get("gradcam_box")
    if gradcam_detector_iou is None:
        gradcam_detector_iou = vision.get("gradcam_detector_iou")

    source = "real" if vision.get("gradcam_path") or gradcam_box else "none"

    # Fallback ONLY when no real CAM exists (e.g. running the graph on a bare
    # mock vision JSON with no CNN wired). Clearly labeled so it's never
    # mistaken for a genuine explanation.
    if gradcam_box is None and det_box is not None:
        source = "mock"
        pad_w, pad_h = det_box["width"] * 0.12, det_box["height"] * 0.12
        gradcam_box = {
            "x": det_box["x"] + pad_w, "y": det_box["y"] + pad_h,
            "width": det_box["width"] - 2 * pad_w, "height": det_box["height"] - 2 * pad_h,
        }

    # Independent consistency signal for the Verifier: recompute IoU whenever we
    # have both a CAM box and a detector box (even if vision didn't supply one).
    if gradcam_detector_iou is None and det_box and gradcam_box:
        gradcam_detector_iou = round(_iou(gradcam_box, det_box), 3)

    w = vision.get("image_width", SIZE)
    h = vision.get("image_height", SIZE)
    explain: ExplainOutput = {
        "gradcam_path": gradcam_path,
        "gradcam_box": gradcam_box,
        "focus_region": _zone_from_box(gradcam_box or det_box, w, h),
        "gradcam_detector_iou": gradcam_detector_iou,
        "gradcam_source": source,   # "real" | "mock" | "none" — provenance for UI/verifier
    }
    state["explain"] = explain
    log(state, f"node3:explain:{source}")
    return state
