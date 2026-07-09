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
        "bounding_boxes": vision.get("bounding_boxes", []),
        "metadata": state.get("metadata", {}),
        "report": state.get("final_report", ""),
        "evidence": [{"source": f"{e['source']} — {e.get('section', '')}".strip(" —"),
                      "text": e["text"], "url": e.get("url", "")} for e in state.get("evidence", [])],
        "verifier": ver.get("checks", []),
        "verifier_status": ver.get("status", ""),
        "trace": state.get("trace", []),
    }


def run_ui_case(vision: dict, metadata: dict, human_feedback: str | None = None) -> dict:
    """Convenience: run the agentic layer and return a UI-ready result dict."""
    return to_ui_result(run_case(vision, metadata, human_feedback))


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
