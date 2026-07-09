"""Pipeline entry point — the single seam between the vision layer, the agentic
layer, and the UI.

    vision JSON (Node 2, ML squad)  +  metadata
             |
        explainability (Node 3)  ->  metadata (Node 4)
             |
        reasoning graph (Node 5): diagnosis -> evidence(Node 6) -> verify(Node 7)
             |                                   ^______ revise loop ______|
        UI-shaped result dict  ->  Streamlit / final report

`run_case()` runs the agentic layer over a vision payload. `to_ui_result()`
reshapes the final CaseState into the exact dict app.py already renders, so the
UI needs no structural change. `run_ui_case()` is the convenience the app calls.

CLI smoke test:  python -m pipeline --case borderline
"""

from __future__ import annotations

import argparse
import json

from agents import explainability, metadata_agent, reasoning
from agents.state import CaseState, new_state

# Human-readable labels for the vision classes (kept in sync with mock_data).
CLASS_KEYS = {"Normal", "Lung Opacity", "Other Abnormality"}


def run_case(vision: dict, metadata: dict, human_feedback: str | None = None) -> CaseState:
    """Run Nodes 3-7 over a vision payload and return the final CaseState."""
    state = new_state(vision=vision, metadata=metadata, human_feedback=human_feedback)
    explainability.run(state)        # Node 3
    metadata_agent.run(state)        # Node 4
    graph = reasoning.build_graph()  # Node 5 (wraps Node 6 + Node 7)
    state = graph.invoke(state)
    return state


def to_ui_result(state: CaseState) -> dict:
    """Reshape a finished CaseState into the dict the Streamlit UI renders."""
    vision = state.get("vision", {})
    ver = state.get("verification", {})
    return {
        "patient_id": vision.get("patient_id", "unknown"),
        "classification": vision.get("classification", ""),
        "confidence": ver.get("calibrated_confidence", vision.get("confidence", 0.0)),
        "raw_confidence": vision.get("confidence", 0.0),
        "bounding_boxes": vision.get("bounding_boxes", []),
        "metadata": state.get("metadata", {}),
        "report": state.get("final_report", ""),
        "evidence": [{"source": e.get("source", ""), "section": e.get("section", ""),
                      "text": e["text"], "score": e.get("score")}
                     for e in state.get("evidence", [])],
        "verifier": ver.get("checks", []),
        "verifier_status": ver.get("status", ""),
        "trace": state.get("trace", []),
        # richer fields so the UI can showcase the whole agentic layer:
        "draft_diagnosis": state.get("draft_diagnosis", {}),
        "patient_context": state.get("patient_context", {}),
        "explain": state.get("explain", {}),
        "revision_count": state.get("revision_count", 0),
    }


def run_ui_case(vision: dict, metadata: dict, human_feedback: str | None = None) -> dict:
    """Convenience: run the agentic layer and return a UI-ready result dict."""
    return to_ui_result(run_case(vision, metadata, human_feedback))


# --------------------------------------------------------------------------- #
# Streaming variant — same Nodes 3-7, but yields live per-node progress so the
# UI can show a step-by-step checklist instead of a static list. The reasoning
# graph (Node 5) is streamed per-agent, so Diagnosis -> Evidence -> Verify ->
# Report (and the revision loop) light up individually as they run.
# --------------------------------------------------------------------------- #
def _node5_events(entry: str, snap: dict):
    """Translate one freshly-appended Node-5 trace entry into UI step events:
    mark the finished agent done and the next one running (mirrors `_route`)."""
    if entry.startswith("node5:diagnosis"):
        yield ("step", "node5:diagnosis", "done", "")
        yield ("step", "node5:evidence", "running", "")
    elif entry.startswith("node5:evidence"):
        yield ("step", "node5:evidence", "done", f"{len(snap.get('evidence', []))} passages")
        yield ("step", "node5:verify", "running", "")
    elif entry.startswith("node7"):       # verifier logs itself as node7:verify:*

        ver = snap.get("verification", {})
        status = ver.get("status", "")
        rev = snap.get("revision_count", 0)
        looping = status == "FLAGGED" and rev < reasoning.MAX_REVISIONS
        note = status + (f" · revising {rev + 1}/{reasoning.MAX_REVISIONS}" if looping else "")
        yield ("step", "node5:verify", "done", note)
        if looping:                       # verifier rejected the draft -> revise
            yield ("step", "node5:diagnosis", "running", f"revision {rev + 1}")
        else:                             # PASSED, or revisions exhausted
            yield ("step", "node5:report", "running", "")
    elif entry.startswith("node5:report"):
        yield ("step", "node5:report", "done", "")


def _sequential_snapshots(state: CaseState):
    """Fallback for when LangGraph is absent: run the same sequence as
    reasoning._SequentialGraph, yielding the state after every node so the
    caller sees the trace grow one entry at a time (like a values-stream)."""
    from agents import reasoning as r, verifier
    r.diagnosis_agent(state); yield state
    while True:
        r.evidence_agent(state); yield state
        verifier.run(state); yield state
        if r._route(state) == "report":
            break
        r.diagnosis_agent(state); yield state
    r.report_agent(state); yield state


def run_case_events(vision: dict, metadata: dict, human_feedback: str | None = None):
    """Generator: run Nodes 3-7 and yield live progress, then the final state.

    Yields tuples:
        ("step", key, status, note)   status ∈ {"running", "done"}
        ("result", final_state, "", "")   once, at the end
    where key ∈ {node3, node4, node5:diagnosis, node5:evidence, node5:verify,
    node5:report}. The returned state matches what run_case() would produce."""
    state = new_state(vision=vision, metadata=metadata, human_feedback=human_feedback)

    yield ("step", "node3", "running", "")
    explainability.run(state)            # Node 3
    yield ("step", "node3", "done", state.get("explain", {}).get("gradcam_source", ""))

    yield ("step", "node4", "running", "")
    metadata_agent.run(state)            # Node 4
    nrisk = len(state.get("patient_context", {}).get("risk_factors", []))
    yield ("step", "node4", "done", f"{nrisk} risk modifier(s)" if nrisk else "no risk flags")

    graph = reasoning.build_graph()      # Node 5 (+ Node 6 RAG, Node 7 verify)
    yield ("step", "node5:diagnosis", "running", "")

    if hasattr(graph, "stream"):
        snapshots = graph.stream(state, stream_mode="values")
    else:
        snapshots = _sequential_snapshots(state)

    seen = len(state.get("trace", []))   # node3 + node4 already logged
    last = state
    for snap in snapshots:
        last = snap
        trace = snap.get("trace", [])
        while seen < len(trace):
            yield from _node5_events(trace[seen], snap)
            seen += 1

    yield ("result", last, "", "")


def vision_from_mock(case_name: str) -> tuple[dict, dict]:
    """Build a vision JSON payload + metadata from a mock_data demo case, so the
    agentic layer can be exercised before the real CNN exists."""
    import mock_data
    case = mock_data.CASES[case_name]
    vision = {
        "patient_id": case["patient_id"],
        "classification": case["classification"],
        "confidence": case["confidence"],
        "bounding_boxes": case["bounding_boxes"],
    }
    return vision, dict(case["metadata"])


_CLI_ALIASES = {
    "pneumonia": "Clear Pneumonia",
    "normal": "Normal",
    "borderline": "Borderline (Verifier flags)",
}


def _main() -> None:
    # Windows consoles default to cp1252; reports contain em-dashes/emoji.
    try:
        import sys
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="PneumoScan agentic pipeline smoke test")
    ap.add_argument("--case", default="borderline", choices=list(_CLI_ALIASES),
                    help="which mock vision case to feed in")
    ap.add_argument("--feedback", default=None, help="optional clinician revision feedback")
    args = ap.parse_args()

    from agents.llm import get_llm
    from agents import rag

    vision, metadata = vision_from_mock(_CLI_ALIASES[args.case])
    state = run_case(vision, metadata, human_feedback=args.feedback)

    print(f"LLM backend    : {get_llm().name}")
    print(f"RAG backend    : {rag.backend_name()}")
    print(f"Trace          : {' -> '.join(state.get('trace', []))}")
    print(f"Verifier status: {state['verification']['status']}")
    print(f"Calibrated conf: {state['verification']['calibrated_confidence']}")
    print("\n--- Verifier checks ---")
    for c in state["verification"]["checks"]:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']} — {c['note']}")
    print("\n--- Evidence ---")
    for e in state["evidence"]:
        print(f"  ({e.get('score')}) {e['source']} / {e.get('section')}")
    print("\n--- Final report ---")
    print(state["final_report"])
    print("\n--- UI result keys ---")
    print(json.dumps(list(to_ui_result(state).keys())))


if __name__ == "__main__":
    _main()
