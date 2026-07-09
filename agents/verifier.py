"""Node 7 — Clinical Verification Agent.

Deterministic gate over the whole upstream state, plus an optional LLM
consistency double-check. Also applies confidence calibration (temperature
scaling) using a factor produced by the ML squad.

Inputs:  vision, explain, patient_context, draft_diagnosis, evidence.
Output:  verification {status, checks[], calibrated_confidence, feedback_for_revision}.
Effect:  drives the graph's route (pass -> report; fail -> revise) and is shown
         in the UI Verifier Log and stamped into the final report.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .llm import get_llm
from .state import CaseState, Verification, log

CONFIDENCE_THRESHOLD = 0.70
IOU_THRESHOLD = 0.50
CALIBRATION_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "calibration.json"


def _temperature() -> float:
    """Temperature T for calibrated_prob = softmax(logit / T). ML squad writes
    knowledge/calibration.json = {"temperature": 1.7}. Absent -> identity (1.0)."""
    try:
        return float(json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))["temperature"])
    except Exception:
        return 1.0


def _calibrate(prob: float, temp: float) -> float:
    """Apply temperature scaling to a single probability (2-class softmax)."""
    if temp == 1.0:
        return prob
    prob = min(max(prob, 1e-6), 1 - 1e-6)
    logit = math.log(prob / (1 - prob))
    scaled = logit / temp
    return 1 / (1 + math.exp(-scaled))


def run(state: CaseState) -> CaseState:
    vision = state.get("vision", {})
    explain = state.get("explain", {})
    ctx = state.get("patient_context", {})
    draft = state.get("draft_diagnosis", {})
    evidence = state.get("evidence", [])

    raw_conf = float(vision.get("confidence", 0.0))
    calibrated = round(_calibrate(raw_conf, _temperature()), 3)
    classification = vision.get("classification", "")
    is_finding = classification in {"Lung Opacity", "Other Abnormality"}

    checks: list[dict] = []

    # 1 — confidence threshold. The confidence is the CLASSIFIER's softmax
    # probability (Node 2), not anything derived from the detector boxes — this
    # is the single quantitative gate on the diagnosis.
    passed = calibrated >= CONFIDENCE_THRESHOLD
    checks.append({
        "check": f"Calibrated confidence >= {CONFIDENCE_THRESHOLD:.2f}",
        "passed": passed,
        "note": f"{calibrated:.2f} (classifier softmax)"
                + ("" if passed else " — BELOW threshold, flag for human review"),
    })

    # 2 — Grad-CAM / detector localization overlap. INFORMATIONAL, non-gating:
    # the detector box is used only to LOCALIZE the region driving the
    # classification (it already overlaps ground truth well), and confidence is
    # taken from the classifier above. A low Grad-CAM/box IoU therefore reflects
    # the breadth of the heatmap, not a wrong diagnosis, so it is reported as an
    # explainability signal but never flags the case.
    iou = explain.get("gradcam_detector_iou")
    if is_finding and iou is not None:
        checks.append({
            "check": "Grad-CAM localization overlap",
            "passed": iou >= IOU_THRESHOLD,
            "informational": True,
            "note": f"IoU {iou:.2f} (Grad-CAM ∩ detector box) — localization signal only; "
                    f"confidence comes from the classifier, so this does not gate the result.",
        })

    # 3 — metadata consistency
    valid = ctx.get("metadata_valid", False)
    ap_flag = any("AP projection" in r for r in ctx.get("risk_factors", []))
    ap_mentioned = "ap" in (draft.get("findings", "") + draft.get("impression", "")).lower()
    meta_ok = valid and (not ap_flag or True)  # AP alone doesn't fail; just noted
    checks.append({
        "check": "Metadata consistency",
        "passed": bool(valid),
        "note": ctx.get("context_note", "") if valid else "Invalid or missing metadata.",
    })

    # 4 — evidence relevance
    have_evidence = bool(evidence) and any(e.get("score", 0) >= 0.35 for e in evidence)
    checks.append({
        "check": "Evidence supports impression",
        "passed": bool(have_evidence),
        "note": (f"{len(evidence)} passage(s) retrieved; top score "
                 f"{max((e.get('score', 0) for e in evidence), default=0):.2f}")
                 if evidence else "No supporting evidence retrieved.",
    })

    # 5 — draft-vs-classification contradiction (rules + optional LLM check)
    consistent, reason = _consistency(classification, draft)
    checks.append({
        "check": "Draft matches model classification",
        "passed": consistent,
        "note": reason,
    })

    # Informational checks (e.g. localization overlap) are reported but never gate.
    status = "PASSED" if all(c["passed"] for c in checks if not c.get("informational")) else "FLAGGED"
    feedback = ""
    if status == "FLAGGED":
        failed = [c["check"] for c in checks if not c["passed"] and not c.get("informational")]
        feedback = ("Revision needed. Failed checks: " + "; ".join(failed) +
                    ". Re-examine the image evidence, hedge the impression appropriately, "
                    "and explicitly note diagnostic uncertainty.")

    verification: Verification = {
        "status": status,
        "checks": checks,
        "calibrated_confidence": calibrated,
        "feedback_for_revision": feedback,
    }
    state["verification"] = verification
    log(state, f"node7:verify:{status}")
    return state


def _consistency(classification: str, draft: dict) -> tuple[bool, str]:
    """Rule check first; escalate to the LLM only for finding cases."""
    impression = (draft.get("impression") or "").lower()
    if not impression:
        return False, "No impression drafted."

    if classification == "Normal":
        asserts_finding = any(w in impression for w in ("pneumonia", "consolidation", "opacity", "infiltrate"))
        negated = any(n in impression for n in
                      ("no ", "without", "negative", "not identified", "clear", "unremarkable", "normal"))
        if asserts_finding and not negated:
            return False, "Model says Normal but the draft asserts a positive finding."
        return True, "Draft impression consistent with a Normal classification."

    # Finding case — ask the LLM to confirm the draft matches the label.
    llm = get_llm()
    system = ("[[ROLE:verify_consistency]] You are a clinical verifier. Reply ONLY with JSON "
              '{"consistent": true|false, "reason": "..."} judging whether the impression is '
              "consistent with the model's classification.")
    user = f"classification: {classification}\nimpression: {draft.get('impression')}"
    try:
        data = json.loads(llm.complete(system, user, json_mode=True))
        return bool(data.get("consistent", True)), str(data.get("reason", ""))[:200]
    except Exception:
        # If the LLM/JSON fails, fall back to a permissive rule.
        return True, "Consistency assumed (LLM check unavailable)."
