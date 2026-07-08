"""Node 3 — Explainability Agent (deterministic, no LLM).

Real implementation (ML-5's job per TEAM_PLAN):
  * register a forward/backward hook on the CNN's last conv block,
  * backprop the predicted logit, weight activations -> Grad-CAM heatmap,
  * save an overlay PNG, threshold at 0.5*max -> largest connected region -> box,
  * IoU(gradcam_box, detector_box).

This skeleton ships the *interface* plus a mock that derives the fields from the
vision JSON, so the agent graph runs before the CNN exists. Swap `run` for the
real Grad-CAM at the `# TODO(ML-5)` marker; keep the output shape identical.

Input:  state.vision (classification, bounding_boxes) [+ real: model + image tensor]
Output: state.explain {gradcam_path, gradcam_box, focus_region, gradcam_detector_iou}
Consumers: Diagnosis Agent (focus_region), Verifier (IoU check), UI (heatmap).
"""

from __future__ import annotations

from .state import CaseState, ExplainOutput, log

SIZE = 512  # matches mock_data.SIZE / model input


def _zone_from_box(box: dict | None) -> str:
    if not box:
        return "no focal region"
    cx = box["x"] + box["width"] / 2
    cy = box["y"] + box["height"] / 2
    horiz = "right" if cx < SIZE / 2 else "left"   # radiological L/R are mirrored
    vert = "upper" if cy < SIZE / 3 else "mid" if cy < 2 * SIZE / 3 else "lower"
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
    """Populate state.explain.

    In the real pipeline the caller passes the computed Grad-CAM artifacts
    (path/box/iou). In the mock, they are derived from the detector box.
    """
    vision = state.get("vision", {})
    boxes = vision.get("bounding_boxes") or []
    det_box = boxes[0] if boxes else None

    # TODO(ML-5): replace this mock derivation with real Grad-CAM outputs.
    if gradcam_box is None and det_box is not None:
        # Mock: assume the CAM peak roughly coincides with the detector box,
        # slightly shrunk, to yield a realistic (high but <1) IoU.
        pad_w, pad_h = det_box["width"] * 0.12, det_box["height"] * 0.12
        gradcam_box = {
            "x": det_box["x"] + pad_w, "y": det_box["y"] + pad_h,
            "width": det_box["width"] - 2 * pad_w, "height": det_box["height"] - 2 * pad_h,
        }
    if gradcam_detector_iou is None and det_box and gradcam_box:
        gradcam_detector_iou = round(_iou(gradcam_box, det_box), 3)

    explain: ExplainOutput = {
        "gradcam_path": gradcam_path or vision.get("gradcam_path", ""),
        "gradcam_box": gradcam_box,
        "focus_region": _zone_from_box(gradcam_box or det_box),
        "gradcam_detector_iou": gradcam_detector_iou,
    }
    state["explain"] = explain
    log(state, "node3:explain")
    return state
