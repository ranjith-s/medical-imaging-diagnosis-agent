"""CaseState — the single shared object every agentic node reads and writes.

Extends the JSON contract from TEAM_PLAN.md. LangGraph passes this dict between
nodes; each node adds its own sub-dict. Using plain dicts (not pydantic) keeps
the skeleton dependency-light and JSON-serializable for the UI.
"""

from __future__ import annotations

from typing import Any, Optional, TypedDict


# ---- Sub-structures (documentation of the shapes each node emits) -----------

class VisionOutput(TypedDict, total=False):
    """Node 2 (Chest X-ray Analysis Agent) output — produced by the ML squad.
    The agentic layer treats this as read-only input."""
    patient_id: str
    classification: str            # "Normal" | "Lung Opacity" | "Other Abnormality"
    confidence: float              # raw model probability (pre-calibration), 0-1
    bounding_boxes: list[dict]     # [{x, y, width, height, score}]


class ExplainOutput(TypedDict, total=False):
    """Node 3 output."""
    gradcam_path: str
    gradcam_box: Optional[dict]           # {x, y, width, height} from thresholded CAM
    focus_region: str                     # human-readable, e.g. "right lower zone"
    gradcam_detector_iou: Optional[float] # agreement with Node 2 box (None if no box)
    gradcam_source: str                   # "real" | "mock" | "none" — artifact provenance


class PatientContext(TypedDict, total=False):
    """Node 4 output."""
    metadata_valid: bool
    risk_factors: list[str]
    context_note: str              # short paragraph injected into the LLM prompt


class Evidence(TypedDict, total=False):
    source: str
    section: str
    text: str
    score: float


class Verification(TypedDict, total=False):
    """Node 7 output."""
    status: str                    # "PASSED" | "FLAGGED"
    checks: list[dict]             # [{check, passed, note}]
    calibrated_confidence: float
    feedback_for_revision: str


# ---- The graph state -------------------------------------------------------

class CaseState(TypedDict, total=False):
    # inputs
    vision: VisionOutput
    metadata: dict                 # {age, sex, view_position}
    # per-node products
    explain: ExplainOutput
    patient_context: PatientContext
    draft_diagnosis: dict          # {findings, impression, differential}
    evidence: list[Evidence]
    verification: Verification
    final_report: str
    # control
    revision_count: int
    human_feedback: Optional[str]
    trace: list[str]               # ordered log of which nodes ran (for UI/debug)


def new_state(vision: dict, metadata: dict, human_feedback: str | None = None) -> CaseState:
    """Seed a fresh CaseState from a vision-JSON payload + patient metadata."""
    return CaseState(
        vision=vision,
        metadata=metadata,
        explain={},
        patient_context={},
        draft_diagnosis={},
        evidence=[],
        verification={},
        final_report="",
        revision_count=0,
        human_feedback=human_feedback,
        trace=[],
    )


def log(state: CaseState, msg: str) -> None:
    state.setdefault("trace", []).append(msg)
