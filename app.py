"""PneumoScan AI — Streamlit UI skeleton (dark radiology theme).

Runs entirely on mock data (mock_data.py). Integration seams for the real
pipeline are marked with `# TODO(pipeline)`.
"""

import time
from datetime import datetime

import streamlit as st
from PIL import Image

import mock_data
import pipeline
from mock_data import CLASS_COLORS

st.set_page_config(page_title="PneumoScan AI", page_icon="🫁", layout="wide")

# ---------------------------------------------------------------------------
# Theme accents beyond config.toml
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .verdict {
        border: 1px solid; border-radius: 12px; padding: 18px 24px;
        display: flex; align-items: center; gap: 24px; margin-bottom: 8px;
      }
      .verdict .cls { font-size: 1.6rem; font-weight: 700; letter-spacing: .02em; }
      .verdict .sub { color: #94A3B8; font-size: .9rem; }
      .confbar { background: #1B2436; border-radius: 6px; height: 10px; width: 100%; }
      .confbar > div { height: 10px; border-radius: 6px; }
      .footer-note {
        color: #64748B; font-size: .8rem; text-align: center;
        border-top: 1px solid #1B2436; padding-top: 12px; margin-top: 32px;
      }
      .check-pass { color: #4ADE80; }
      .check-fail { color: #F87171; font-weight: 600; }
      div[data-testid="stSidebar"] .stButton button { width: 100%; }
    </style>
    """,
    unsafe_allow_html=True,
)

PIPELINE_STAGES = [
    "Preprocessing image",
    "CNN analysis (classify + detect)",
    "Generating Grad-CAM",
    "Diagnosis Agent",
    "Evidence Agent (RAG)",
    "Verifier Agent",
    "Report Agent",
]

if "stage" not in st.session_state:
    st.session_state.stage = "idle"        # idle → analyzed → approved / revision
    st.session_state.result = None
    st.session_state.approved_at = None
    st.session_state.feedback = ""


def run_pipeline(case_name: str, uploaded: Image.Image | None, meta: dict,
                 human_feedback: str | None = None) -> dict:
    """Run the real agentic layer (Nodes 3-7) over a vision payload.

    Vision output + images still come from mock_data (the ML squad's Node 2 is
    built separately); the report, evidence, and verifier findings now come from
    the LangGraph pipeline in ../pipeline.py. Swap `vision`/images for real model
    output and this function needs no change."""
    case = mock_data.get_case(case_name)              # images + mock vision fields
    vision = {
        "patient_id": case["patient_id"],
        "classification": case["classification"],
        "confidence": case["confidence"],
        "bounding_boxes": case["bounding_boxes"],
        "gradcam_path": "",
    }
    agentic = pipeline.run_ui_case(vision, meta, human_feedback=human_feedback)  # Nodes 3-7
    agentic["images"] = case["images"]
    if uploaded is not None:
        agentic["images"]["original"] = uploaded.convert("RGB").resize((mock_data.SIZE, mock_data.SIZE))
    return agentic


def build_report_md(res: dict, approved_at: str) -> str:
    m = res["metadata"]
    lines = [
        "# Final Diagnostic Report — PneumoScan AI",
        f"**Patient ID:** {res['patient_id']}  |  **Age:** {m['age']}  |  **Sex:** {m['sex']}  |  **View:** {m['view_position']}",
        f"**Classification:** {res['classification']}  |  **Confidence:** {res['confidence']:.0%}",
        f"**Verifier status:** {res['verifier_status']}",
        "",
        res["report"],
        "",
        "## Evidence",
        *[f"[{i+1}] *{e['source']}* — {e['text']}" + (f" ({e['url']})" if e.get("url") else "")
          for i, e in enumerate(res["evidence"])],
        "",
        f"## Human Approval",
        f"✅ Approved by clinician at {approved_at}",
        "",
        "_Hackathon demo — not for clinical use._",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sidebar — patient intake
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🫁 PneumoScan AI")
    st.caption("Autonomous Medical Imaging Diagnosis & Clinical Decision Agent")
    st.divider()

    case_name = st.selectbox("Demo case", list(mock_data.CASES.keys()))
    upload = st.file_uploader("…or upload a chest X-ray", type=["png", "jpg", "jpeg"])

    st.markdown("**Patient metadata**")
    defaults = mock_data.CASES[case_name]["metadata"]
    age = st.number_input("Age", 0, 120, defaults["age"])
    sex = st.selectbox("Sex", ["M", "F"], index=["M", "F"].index(defaults["sex"]))
    view = st.selectbox("View position", ["PA", "AP"], index=["PA", "AP"].index(defaults["view_position"]))

    run = st.button("▶  Run Analysis", type="primary")
    status_box = st.empty()

    if st.session_state.stage != "idle":
        status_box.markdown("\n".join(f"✅ {s}" for s in PIPELINE_STAGES))

if run:
    uploaded_img = Image.open(upload) if upload else None
    meta = {"age": age, "sex": sex, "view_position": view}
    for i in range(len(PIPELINE_STAGES)):
        done = "\n".join(f"✅ {s}" for s in PIPELINE_STAGES[: i + 1])
        todo = "\n".join(f"⏳ {s}" for s in PIPELINE_STAGES[i + 1 :])
        status_box.markdown(done + ("\n" + todo if todo else ""))
        time.sleep(0.25)  # TODO(pipeline): remove — real stages take real time
    st.session_state.result = run_pipeline(case_name, uploaded_img, meta)
    st.session_state.run_case = case_name          # remembered for revision re-runs
    st.session_state.run_meta = meta
    st.session_state.stage = "analyzed"
    st.session_state.approved_at = None

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
if st.session_state.stage == "idle":
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        "<h3 style='text-align:center;color:#94A3B8'>Select a demo case in the sidebar and run analysis</h3>"
        "<p style='text-align:center;color:#64748B'>X-ray → CNN + Grad-CAM → Multi-agent reasoning → Evidence (RAG) → Verification → Your approval</p>",
        unsafe_allow_html=True,
    )
else:
    res = st.session_state.result
    color = CLASS_COLORS[res["classification"]]
    conf = res["confidence"]

    # 1 — Verdict banner
    st.markdown(
        f"""
        <div class="verdict" style="border-color:{color}; background:{color}18">
          <div>
            <div class="cls" style="color:{color}">{res['classification']}</div>
            <div class="sub">Patient {res['patient_id']} · Age {res['metadata']['age']} · {res['metadata']['sex']} · {res['metadata']['view_position']} view</div>
          </div>
          <div style="flex:1">
            <div class="sub" style="margin-bottom:4px">Calibrated confidence — {conf:.0%} · Verifier: {res['verifier_status']}</div>
            <div class="confbar"><div style="width:{conf:.0%}; background:{color}"></div></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2 — Image row
    c1, c2, c3 = st.columns(3)
    c1.image(res["images"]["original"], caption="Original X-ray", width="stretch")
    c2.image(res["images"]["gradcam"], caption="Grad-CAM explainability heatmap", width="stretch")
    c3.image(res["images"]["bbox"], caption="Lesion localization", width="stretch")

    # 3 — Report / Evidence / Verifier tabs
    tab_report, tab_evidence, tab_verifier = st.tabs(["📋 Clinical Report", "📚 Evidence (RAG)", "🛡️ Verifier Log"])
    with tab_report:
        st.markdown(res["report"])
    with tab_evidence:
        for i, ev in enumerate(res["evidence"], 1):
            header = f"**[{i}] {ev['source']}**"
            if ev.get("url"):
                header += f"  \n🔗 [{ev['url']}]({ev['url']})"
            st.markdown(header)
            st.info(ev["text"])
    with tab_verifier:
        for chk in res["verifier"]:
            icon, cls = ("✅", "check-pass") if chk["passed"] else ("❌", "check-fail")
            st.markdown(f"{icon} <span class='{cls}'>{chk['check']}</span> — {chk['note']}", unsafe_allow_html=True)

    st.divider()

    # 4 — Human-in-the-loop
    if st.session_state.stage == "approved":
        st.success(f"Report approved at {st.session_state.approved_at}. Final diagnostic report is ready.")
        st.download_button(
            "⬇  Download Final Report (.md)",
            data=build_report_md(res, st.session_state.approved_at),
            file_name=f"report_{res['patient_id']}.md",
            type="primary",
        )
    elif st.session_state.stage == "revision":
        st.info(
            f"↺ Revision requested — feedback re-entered the reasoning graph at the Diagnosis Agent: "
            f"“{st.session_state.feedback}”. The report below is the revised result."
        )
        if st.button("↩  Back to review"):
            st.session_state.stage = "analyzed"
            st.rerun()
    else:
        st.markdown("### 🧑‍⚕️ Clinician review")
        col_a, col_b = st.columns([1, 2])
        with col_a:
            if st.button("✓  Approve diagnosis", type="primary"):
                st.session_state.stage = "approved"
                st.session_state.approved_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                st.rerun()
        with col_b:
            fb = st.text_area("Feedback for revision", placeholder="e.g. Opacity looks like an artifact — recheck the left lower zone.", label_visibility="collapsed")
            if st.button("↺  Request revision"):
                st.session_state.feedback = fb or "(no details given)"
                with st.spinner("Re-running the reasoning graph with clinician feedback…"):
                    st.session_state.result = run_pipeline(
                        st.session_state.run_case, None, st.session_state.run_meta,
                        human_feedback=st.session_state.feedback,
                    )
                st.session_state.stage = "revision"
                st.rerun()

st.markdown("<div class='footer-note'>Hackathon demo — not for clinical use · PneumoScan AI · RSNA Pneumonia Detection Challenge benchmark</div>", unsafe_allow_html=True)
