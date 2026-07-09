"""Node 5 — Multi-Agent Clinical Reasoning (LangGraph StateGraph).

Four LLM nodes over CaseState:
  diagnosis_agent -> evidence_agent -> verifier(Node 7) -> [report_agent | loop back]

Routing:
  verify PASSED                         -> report_agent -> END
  verify FLAGGED & revision_count < MAX -> diagnosis_agent (with verifier feedback)
  verify FLAGGED & revision_count >= MAX -> report_agent (report marked "needs review")

Human "Revise" from the UI re-enters at diagnosis with state.human_feedback set.
If langgraph is unavailable, `build_graph()` returns a plain-Python runner with
identical semantics so the pipeline still works.
"""

from __future__ import annotations

import json

from . import rag, verifier
from .llm import get_llm
from .state import CaseState, log

MAX_REVISIONS = 2


# ---------------------------------------------------------------------------
# Agent nodes
# ---------------------------------------------------------------------------

def diagnosis_agent(state: CaseState) -> CaseState:
    vision = state.get("vision", {})
    explain = state.get("explain", {})
    ctx = state.get("patient_context", {})
    # Re-entry after a failed verification counts as one revision. Doing the
    # increment here (a real node) makes it persist under LangGraph, unlike a
    # mutation inside the conditional-edge router.
    if state.get("verification", {}).get("status") == "FLAGGED":
        state["revision_count"] = state.get("revision_count", 0) + 1
    feedback_bits = []
    if state.get("verification", {}).get("feedback_for_revision"):
        feedback_bits.append("REVISION FEEDBACK (verifier): " + state["verification"]["feedback_for_revision"])
    if state.get("human_feedback"):
        feedback_bits.append("REVISION FEEDBACK (clinician): " + state["human_feedback"])

    system = ("[[ROLE:diagnosis]] You are a radiology diagnosis agent. Given the vision model "
              "output, Grad-CAM focus, and patient context, produce a structured draft. "
              'Reply ONLY with JSON: {"findings": "...", "impression": "...", "differential": "..."}. '
              "Do not fabricate findings beyond the provided evidence; hedge when confidence is low.")
    user = "\n".join([
        f"classification: {vision.get('classification', '')}",
        f"confidence: {vision.get('confidence', 0):.2f}",
        f"focus_region: {explain.get('focus_region', 'n/a')}",
        f"gradcam_detector_iou: {explain.get('gradcam_detector_iou')}",
        f"patient_context: {ctx.get('context_note', '')}",
        *feedback_bits,
    ])

    raw = get_llm().complete(system, user, json_mode=True)
    state["draft_diagnosis"] = _safe_json(raw, default={
        "findings": "Unstructured model output.", "impression": vision.get("classification", "Undetermined"),
        "differential": "",
    })
    # Human feedback is kept for the whole run so it survives internal revision
    # loops (each fresh clinician "Revise" click is a new run with count 0).
    log(state, "node5:diagnosis")
    return state


def evidence_agent(state: CaseState) -> CaseState:
    draft = state.get("draft_diagnosis", {})
    impression = draft.get("impression", "")
    classification = state.get("vision", {}).get("classification", "")
    # Build 1-3 focused retrieval queries from the impression + label.
    queries = [q for q in {
        impression,
        f"{classification} chest x-ray management",
        "community-acquired pneumonia diagnosis chest imaging",
    } if q]

    seen, evidence = set(), []
    for q in queries:
        for passage in rag.retrieve(q, k=2):
            key = passage["text"][:60]
            if key not in seen:
                seen.add(key)
                evidence.append(passage)

    # Live literature citations (Semantic Scholar), on top of the guideline
    # passages. Best-effort — retrieve_papers() returns [] on any network issue.
    for paper in rag.retrieve_papers(impression or classification, limit=2):
        key = paper["text"][:60]
        if key not in seen:
            seen.add(key)
            evidence.append(paper)

    state["evidence"] = evidence[:6]
    log(state, f"node5:evidence:{rag.backend_name()}:{len(state['evidence'])}")
    return state


def report_agent(state: CaseState) -> CaseState:
    draft = state.get("draft_diagnosis", {})
    evidence = state.get("evidence", [])
    ver = state.get("verification", {})
    cited = "\n".join(f"[{i+1}] {e['source']} — {e['section']}: {e['text']}"
                      for i, e in enumerate(evidence))

    system = ("[[ROLE:report]] You are a clinical report writer. Compose a concise radiology "
              "report with three sections: Findings, Impression, Recommendation. Cite evidence "
              "as [1], [2] where used. Keep it factual and grounded in the provided material.")
    user = "\n".join([
        f"findings: {draft.get('findings', '')}",
        f"impression: {draft.get('impression', '')}",
        f"differential: {draft.get('differential', '')}",
        f"verifier_status: {ver.get('status', '')}",
        f"calibrated_confidence: {ver.get('calibrated_confidence', '')}",
        f"evidence:\n{cited}",
    ])
    report = get_llm().complete(system, user)

    if ver.get("status") == "FLAGGED":
        report += ("\n\n> ⚠️ **Verifier flagged this case** — "
                   f"{ver.get('feedback_for_revision', 'careful human review required.')}")
    state["final_report"] = report
    log(state, "node5:report")
    return state


def _route(state: CaseState) -> str:
    """Pure routing decision — no state mutation (the revision counter is
    advanced in diagnosis_agent so it persists across LangGraph steps)."""
    status = state.get("verification", {}).get("status")
    if status == "PASSED":
        return "report"
    return "revise" if state.get("revision_count", 0) < MAX_REVISIONS else "report"


# ---------------------------------------------------------------------------
# Graph construction (LangGraph, with a plain-Python fallback)
# ---------------------------------------------------------------------------

def _build_langgraph():
    from langgraph.graph import END, StateGraph
    from .state import CaseState as _S

    g = StateGraph(_S)
    g.add_node("diagnosis", diagnosis_agent)
    g.add_node("evidence", evidence_agent)
    g.add_node("verify", verifier.run)
    g.add_node("report", report_agent)
    g.set_entry_point("diagnosis")
    g.add_edge("diagnosis", "evidence")
    g.add_edge("evidence", "verify")
    g.add_conditional_edges("verify", _route, {"revise": "diagnosis", "report": "report"})
    g.add_edge("report", END)
    return g.compile()


class _SequentialGraph:
    """Fallback runner with the same routing as the LangGraph version."""

    def invoke(self, state: CaseState) -> CaseState:
        diagnosis_agent(state)
        while True:
            evidence_agent(state)
            verifier.run(state)
            route = _route(state)
            if route == "report":
                break
            diagnosis_agent(state)  # revision loop
        report_agent(state)
        return state


def build_graph():
    try:
        return _build_langgraph()
    except Exception:
        return _SequentialGraph()


def _safe_json(raw: str, default: dict) -> dict:
    try:
        start, end = raw.find("{"), raw.rfind("}")
        return json.loads(raw[start:end + 1]) if start >= 0 else default
    except Exception:
        return default
