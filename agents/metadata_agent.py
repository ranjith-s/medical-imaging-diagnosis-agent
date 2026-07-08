"""Node 4 — Patient Metadata Agent (deterministic, no LLM).

Input:  raw metadata {age, sex, view_position} (from DICOM header or UI form).
Output: patient_context {metadata_valid, risk_factors[], context_note}.
Consumers: Diagnosis Agent (prompt context) and Verifier (consistency checks).
"""

from __future__ import annotations

from .state import CaseState, PatientContext, log


def run(state: CaseState) -> CaseState:
    meta = state.get("metadata", {}) or {}
    age = meta.get("age")
    sex = (meta.get("sex") or "").upper()
    view = (meta.get("view_position") or "").upper()

    valid = isinstance(age, (int, float)) and 0 <= age <= 120 and sex in {"M", "F"} and view in {"PA", "AP"}

    risk: list[str] = []
    if isinstance(age, (int, float)):
        if age >= 65:
            risk.append("Age >= 65: elevated risk and severity for community-acquired pneumonia.")
        elif age < 5:
            risk.append("Pediatric patient (age < 5): interpret with pediatric caution; adult CAP guidance may not apply.")
    if view == "AP":
        risk.append("AP projection: reduced diagnostic quality vs PA; magnification/positioning can mimic or mask opacity.")
    if sex not in {"M", "F"}:
        risk.append("Sex not recorded or invalid.")

    parts = [f"Patient: age {age}, sex {sex or 'unknown'}, {view or 'unknown'} view."]
    parts += risk if risk else ["No notable demographic risk modifiers."]
    context_note = " ".join(parts)

    ctx: PatientContext = {
        "metadata_valid": valid,
        "risk_factors": risk,
        "context_note": context_note,
    }
    state["patient_context"] = ctx
    log(state, "node4:metadata")
    return state
