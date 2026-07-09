"""PneumoScan AI — Autonomous Chest X-ray Diagnosis & Clinical Decision Agent.

Premium clinical dashboard driving REAL chest X-rays through the full pipeline:
  vision.py (Node 2: DenseNet classify + YOLO detect + Grad-CAM)
      -> agentic layer (Nodes 3-7 via pipeline.py / LangGraph)
      -> human-in-the-loop approval (Node 9) -> final report (Node 10).
"""
from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

import pipeline
import vision
from agents.llm import get_llm

st.set_page_config(page_title="PneumoScan AI", page_icon="🫁", layout="wide",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# Palette + design system
# --------------------------------------------------------------------------- #
ACCENT = "#2DD4BF"
CLASS_COLORS = {
    "Normal": "#2DD4BF",
    "Lung Opacity": "#FB7185",
    "Other Abnormality": "#C084FC",
}
STATUS_COLORS = {"PASSED": "#4ADE80", "FLAGGED": "#FBBF24"}
HERE = Path(__file__).parent
DEMO_DIR = HERE / "demo_cases"

DEMO_CASES = {
    "🔴  Lung Opacity — A": {"file": "opacity_1.dcm", "truth": "Lung Opacity"},
    "🔴  Lung Opacity — B": {"file": "opacity_2.dcm", "truth": "Lung Opacity"},
    "🟢  Normal — A": {"file": "normal_1.dcm", "truth": "Normal"},
    "🟢  Normal — B": {"file": "normal_2.dcm", "truth": "Normal"},
    "🟣  Other Abnormality — A": {"file": "other_1.dcm", "truth": "No Lung Opacity / Not Normal"},
    "🟣  Other Abnormality — B": {"file": "other_2.dcm", "truth": "No Lung Opacity / Not Normal"},
}

CSS = f"""
<style>
  :root {{ --accent:{ACCENT}; --panel:#141C2E; --panel2:#1B2436; --line:#243247;
           --muted:#94A3B8; --muted2:#64748B; }}
  /* Neutralize Streamlit's fixed top chrome so it doesn't crop the banner.
     The header stays (keeps the sidebar toggle) but transparent; the decoration
     strip is hidden and content is padded clear of the toolbar. */
  [data-testid="stHeader"] {{ background: transparent; }}
  [data-testid="stDecoration"] {{ display: none; }}
  [data-testid="stToolbar"] {{ right: 8px; }}
  .block-container {{ padding-top: 3.6rem; max-width: 1500px; }}
  h1,h2,h3,h4 {{ letter-spacing:-.01em; }}

  /* top bar */
  .topbar {{ display:flex; align-items:center; justify-content:space-between;
    padding:14px 22px; border:1px solid var(--line); border-radius:16px;
    background:linear-gradient(120deg,#101827 0%,#131d31 60%,#0f1a2b 100%); margin-bottom:18px; }}
  .brand {{ display:flex; align-items:center; gap:14px; }}
  .brand .logo {{ font-size:1.7rem; filter:drop-shadow(0 0 10px {ACCENT}66); }}
  .brand .t {{ font-size:1.15rem; font-weight:700; }}
  .brand .s {{ color:var(--muted); font-size:.78rem; }}
  .sysline {{ display:flex; gap:10px; flex-wrap:wrap; }}
  .pill {{ font-size:.72rem; padding:4px 11px; border-radius:999px; border:1px solid var(--line);
    background:#0f1828; color:var(--muted); }}
  .pill b {{ color:#CBD5E1; font-weight:600; }}

  /* verdict hero */
  .verdict {{ border:1px solid; border-radius:18px; padding:22px 26px; margin-bottom:16px;
    display:flex; align-items:center; gap:30px; position:relative; overflow:hidden; }}
  .verdict::after {{ content:""; position:absolute; right:-40px; top:-40px; width:220px; height:220px;
    border-radius:50%; opacity:.13; filter:blur(6px); }}
  .verdict .cls {{ font-size:2.1rem; font-weight:800; letter-spacing:-.02em; line-height:1; }}
  .verdict .sub {{ color:var(--muted); font-size:.85rem; margin-top:8px; }}
  .meterwrap {{ flex:1; min-width:220px; }}
  .meter {{ background:#0d1524; border-radius:8px; height:12px; width:100%; overflow:hidden;
    border:1px solid var(--line); }}
  .meter > div {{ height:100%; border-radius:8px; transition:width .6s ease; }}
  .chip {{ display:inline-flex; align-items:center; gap:6px; font-size:.76rem; font-weight:700;
    padding:5px 13px; border-radius:999px; }}

  /* stat tiles */
  .tiles {{ display:grid; grid-template-columns:repeat(6,1fr); gap:12px; margin-bottom:6px; }}
  .tile {{ background:var(--panel); border:1px solid var(--line); border-radius:14px;
    padding:14px 16px; position:relative; }}
  .tile .k {{ color:var(--muted); font-size:.7rem; text-transform:uppercase; letter-spacing:.06em; }}
  .tile .v {{ font-size:1.5rem; font-weight:800; margin-top:6px; line-height:1; }}
  .tile .u {{ color:var(--muted2); font-size:.7rem; margin-top:4px; }}
  .tile .bar {{ position:absolute; left:0; top:0; bottom:0; width:3px; border-radius:14px 0 0 14px; }}

  /* generic card */
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:16px;
    padding:18px 20px; margin-bottom:14px; }}
  .card h4 {{ margin:0 0 12px 0; font-size:.95rem; color:#E2E8F0; display:flex; gap:8px; align-items:center; }}
  .card h4 .dot {{ width:8px; height:8px; border-radius:50%; background:var(--accent);
    box-shadow:0 0 8px var(--accent); }}
  .kv {{ display:flex; gap:8px; margin:6px 0; font-size:.86rem; }}
  .kv .kk {{ color:var(--muted); min-width:96px; }}

  /* timeline */
  .tl {{ position:relative; padding-left:26px; }}
  .tl::before {{ content:""; position:absolute; left:9px; top:4px; bottom:4px; width:2px;
    background:linear-gradient(180deg,var(--accent),#334155); opacity:.5; }}
  .tl .step {{ position:relative; margin-bottom:13px; }}
  .tl .step .ic {{ position:absolute; left:-26px; top:0; width:20px; height:20px; border-radius:50%;
    background:var(--panel2); border:2px solid var(--accent); display:flex; align-items:center;
    justify-content:center; font-size:.6rem; }}
  .tl .step .lab {{ font-size:.86rem; font-weight:600; }}
  .tl .step .meta {{ font-size:.74rem; color:var(--muted); }}

  /* evidence + checks */
  .ev {{ border:1px solid var(--line); border-left:3px solid var(--accent); border-radius:10px;
    padding:11px 14px; margin-bottom:10px; background:#111a29; }}
  .ev .src {{ font-size:.78rem; color:var(--accent); font-weight:700; }}
  .ev .sec {{ font-size:.72rem; color:var(--muted); }}
  .ev .tx {{ font-size:.82rem; color:#CBD5E1; margin-top:6px; }}
  .ev .score {{ float:right; font-size:.7rem; color:var(--muted2); border:1px solid var(--line);
    padding:1px 8px; border-radius:999px; }}
  .chk {{ display:flex; gap:10px; align-items:flex-start; padding:9px 12px; border-radius:10px;
    margin-bottom:7px; background:#111a29; border:1px solid var(--line); }}
  .chk.p {{ border-left:3px solid #4ADE80; }}
  .chk.f {{ border-left:3px solid #FB7185; }}
  .chk.i {{ border-left:3px solid #38BDF8; }}
  .chk .nm {{ font-weight:600; font-size:.84rem; }}
  .chk .nt {{ color:var(--muted); font-size:.76rem; }}
  .riskchip {{ display:inline-block; font-size:.74rem; background:#2a1e12; color:#FBBF24;
    border:1px solid #4a361c; border-radius:999px; padding:3px 11px; margin:3px 4px 3px 0; }}
  .footer {{ color:var(--muted2); font-size:.76rem; text-align:center; border-top:1px solid var(--line);
    padding-top:14px; margin-top:26px; }}
  section[data-testid="stSidebar"] .stButton button {{ width:100%; border-radius:10px; font-weight:600; }}
  .cap {{ text-align:center; color:var(--muted); font-size:.78rem; margin-top:4px; }}

  /* live pipeline progress checklist */
  .psteps {{ display:flex; flex-direction:column; gap:7px; margin:4px 0 6px; }}
  .pstep {{ display:flex; align-items:center; gap:11px; padding:10px 14px; border-radius:12px;
    border:1px solid var(--line); background:var(--panel); transition:all .25s ease; }}
  .pstep .pico {{ width:20px; text-align:center; font-size:.95rem; }}
  .pstep .plab {{ flex:1; font-size:.86rem; color:#E2E8F0; }}
  .pstep .pnote {{ font-size:.74rem; color:var(--muted); border:1px solid var(--line);
    padding:2px 9px; border-radius:999px; white-space:nowrap; }}
  .pstep.pend {{ opacity:.45; }}
  .pstep.pend .plab {{ color:var(--muted); }}
  .pstep.run {{ border-color:{ACCENT}; background:{ACCENT}12;
    box-shadow:0 0 0 1px {ACCENT}44, 0 0 18px {ACCENT}22; animation:pulse 1.1s ease-in-out infinite; }}
  .pstep.done {{ border-left:3px solid #4ADE80; }}
  @keyframes pulse {{ 0%,100% {{ opacity:1; }} 50% {{ opacity:.6; }} }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _c(cls: str) -> str:
    return CLASS_COLORS.get(cls, ACCENT)


def tiles(res: dict) -> str:
    ex = res.get("explain", {})
    iou = ex.get("gradcam_detector_iou")
    src = ex.get("gradcam_source", "—")
    n_box = len(res.get("bounding_boxes", []))
    n_ev = len(res.get("evidence", []))
    rev = res.get("revision_count", 0)
    conf = res.get("confidence", 0)
    raw = res.get("raw_confidence", conf)
    items = [
        ("Calibrated conf.", f"{conf:.0%}", f"classifier · raw {raw:.0%}", _c(res["classification"])),
        ("Region localized", f"{n_box}", "localization box(es)", "#FB7185" if n_box else "#475569"),
        ("Localization IoU", "—" if iou is None else f"{iou:.2f}",
         "Grad-CAM ∩ box · info", "#38BDF8"),
        ("Grad-CAM", src, "explainability", ACCENT if src == "real" else "#475569"),
        ("Evidence", f"{n_ev}", "RAG passages", "#38BDF8"),
        ("Revisions", f"{rev}", "verifier loops", "#FBBF24" if rev else "#475569"),
    ]
    cells = "".join(
        f'<div class="tile"><div class="bar" style="background:{c}"></div>'
        f'<div class="k">{k}</div><div class="v" style="color:{c}">{v}</div>'
        f'<div class="u">{u}</div></div>' for k, v, u, c in items)
    return f'<div class="tiles">{cells}</div>'


_TRACE_MAP = {
    "node3": ("🔍", "Explainability — Grad-CAM"),
    "node4": ("👤", "Patient Metadata Agent"),
    "node5:diagnosis": ("🩺", "Diagnosis Agent"),
    "node5:evidence": ("📚", "Evidence Agent (RAG)"),
    "node5:report": ("📝", "Report Agent"),
    "node7": ("🛡️", "Verifier Agent"),
}


def timeline(trace: list[str]) -> str:
    steps = ""
    for t in trace:
        key = next((k for k in _TRACE_MAP if t.startswith(k)), None)
        if not key:
            key = t.split(":")[0]
        ic, lab = _TRACE_MAP.get(key, ("•", t))
        tail = ":".join(t.split(":")[2:]) if t.count(":") >= 2 else ""
        meta = ""
        if "verify" in t and tail:
            col = STATUS_COLORS.get(tail.upper(), "#94A3B8")
            meta = f'<span style="color:{col};font-weight:700">{tail}</span>'
        elif tail:
            meta = tail
        steps += (f'<div class="step"><div class="ic">{ic}</div>'
                  f'<div class="lab">{lab}</div>'
                  + (f'<div class="meta">{meta}</div>' if meta else "") + "</div>")
    return f'<div class="tl">{steps}</div>'


def build_report_md(res: dict, approved_at: str) -> str:
    m = res["metadata"]
    ev = "\n".join(f"[{i+1}] *{e['source']} — {e.get('section','')}* : {e['text']}"
                   for i, e in enumerate(res["evidence"]))
    return "\n".join([
        "# Final Diagnostic Report — PneumoScan AI", "",
        f"**Patient:** {res['patient_id']}  |  **Age:** {m.get('age')}  |  "
        f"**Sex:** {m.get('sex')}  |  **View:** {m.get('view_position')}",
        f"**Classification:** {res['classification']}  ·  "
        f"**Calibrated confidence:** {res['confidence']:.0%}  ·  "
        f"**Verifier:** {res['verifier_status']}", "",
        "## Report", res["report"], "",
        "## Evidence", ev, "",
        "## Human Approval", f"✅ Approved by clinician at {approved_at}", "",
        "_Research demo — not for clinical use._",
    ])


# --- PDF report (text + the three imaging panels), via reportlab ------------- #
_PDF_EMOJI = {"✅": "[APPROVED]", "⚠️": "[!]", "⚠": "[!]", "✓": "", "🫁": "", "↺": ""}


def _pdf_safe(s: str) -> str:
    """Drop glyphs the default PDF fonts can't render (emoji) but keep typography."""
    for k, v in _PDF_EMOJI.items():
        s = s.replace(k, v)
    return "".join(ch for ch in s if ord(ch) < 0x2600)


def _rl_image(pil, width):
    """PIL image -> reportlab flowable scaled to `width`, aspect preserved."""
    import io
    from reportlab.platypus import Image as RLImage
    buf = io.BytesIO()
    pil.convert("RGB").save(buf, format="PNG")
    buf.seek(0)
    w, h = pil.size
    return RLImage(buf, width=width, height=width * h / w)


def _md_to_flowables(text, body, quote):
    """Light markdown -> reportlab Paragraphs: **bold**, #/## headings, > quote."""
    import re
    import xml.sax.saxutils as sx
    from reportlab.platypus import Paragraph, Spacer
    out = []
    for raw in text.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            out.append(Spacer(1, 4))
            continue
        is_quote = line.lstrip().startswith(">")
        if is_quote:
            line = line.lstrip()[1:].strip()
        heading = False
        while line.startswith("#"):
            line, heading = line[1:], True
        esc = sx.escape(_pdf_safe(line.strip()))
        esc = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc)   # bold
        if heading:
            esc = f"<b>{esc}</b>"
        out.append(Paragraph(esc, quote if is_quote else body))
    return out


def build_report_pdf(res: dict, approved_at: str) -> bytes:
    """Assemble the final diagnostic report as a PDF: header, the three imaging
    panels (original / Grad-CAM / lesion box), clinical report, evidence, sign-off."""
    import io
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image as RLImage, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, topMargin=15 * mm, bottomMargin=14 * mm,
        leftMargin=15 * mm, rightMargin=15 * mm,
        title=f"PneumoScan Report {str(res['patient_id'])[:8]}")
    W = doc.width
    s = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=s["Normal"], fontSize=9.5, leading=13)
    h1 = ParagraphStyle("h1", parent=s["Title"], fontSize=17, spaceAfter=1)
    h2 = ParagraphStyle("h2", parent=s["Heading2"], fontSize=12, spaceBefore=9,
                        spaceAfter=4, textColor=colors.HexColor("#0f766e"))
    meta = ParagraphStyle("meta", parent=body, textColor=colors.HexColor("#334155"))
    cap = ParagraphStyle("cap", parent=body, fontSize=8, alignment=TA_CENTER,
                         textColor=colors.HexColor("#64748b"))
    quote = ParagraphStyle("quote", parent=body, leftIndent=8, spaceBefore=4,
                           spaceAfter=4, textColor=colors.HexColor("#9a3412"),
                           backColor=colors.HexColor("#fff7ed"), borderPadding=5)

    m = res["metadata"]
    story = [
        Paragraph("PneumoScan AI &mdash; Final Diagnostic Report", h1),
        Paragraph("Autonomous Medical Imaging Diagnosis &amp; Clinical Decision Agent", cap),
        Spacer(1, 6),
        Paragraph(f"<b>Patient:</b> {_pdf_safe(str(res['patient_id']))} &nbsp;|&nbsp; "
                  f"<b>Age:</b> {m.get('age')} &nbsp;|&nbsp; <b>Sex:</b> {m.get('sex')} "
                  f"&nbsp;|&nbsp; <b>View:</b> {m.get('view_position')}", meta),
        Paragraph(f"<b>Classification:</b> {_pdf_safe(res['classification'])} &nbsp;&middot;&nbsp; "
                  f"<b>Calibrated confidence:</b> {res['confidence']:.0%} &nbsp;&middot;&nbsp; "
                  f"<b>Verifier:</b> {res['verifier_status']}", meta),
        Spacer(1, 8),
    ]

    imgs = res.get("images") or {}
    cells, caps = [], []
    colw = (W - 8 * mm) / 3
    for key, label in [("original", "Original X-ray"), ("gradcam", "Grad-CAM overlay"),
                       ("bbox", "Lesion localization")]:
        if imgs.get(key) is not None:
            cells.append(_rl_image(imgs[key], colw))
            caps.append(Paragraph(label, cap))
    if cells:
        t = Table([cells, caps], colWidths=[colw] * len(cells))
        t.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 1), (-1, 1), 2)]))
        story += [t, Spacer(1, 6)]

    story.append(Paragraph("Clinical Report", h2))
    story += _md_to_flowables(res.get("report", ""), body, quote)

    ev = res.get("evidence", [])
    if ev:
        story.append(Paragraph("Evidence (RAG &mdash; ATS/IDSA 2019 CAP Guidelines)", h2))
        for i, e in enumerate(ev, 1):
            src = _pdf_safe(f"{e.get('source', '')} — {e.get('section', '')}".strip(" —"))
            story.append(Paragraph(f"<b>[{i}]</b> <i>{src}</i>", body))
            story.append(Paragraph(_pdf_safe(e.get("text", "")[:600]), body))
            story.append(Spacer(1, 3))

    story += [
        Spacer(1, 6),
        Paragraph("Human Approval", h2),
        Paragraph(f"[APPROVED] Approved by clinician at {approved_at}", body),
        Spacer(1, 10),
        Paragraph("Research demo &mdash; not for clinical use.", cap),
    ]
    doc.build(story)
    return buf.getvalue()


# --- Live pipeline progress -------------------------------------------------- #
PIPELINE_STEPS = [
    ("node2", "🧠", "Perception — CNN classify · YOLO detect · Grad-CAM"),
    ("node3", "🔍", "Explainability — Grad-CAM cross-check + IoU"),
    ("node4", "👤", "Patient Metadata Agent"),
    ("node5:diagnosis", "🩺", "Diagnosis Agent — drafting findings"),
    ("node5:evidence", "📚", "Evidence Agent — RAG (ATS/IDSA)"),
    ("node5:verify", "🛡️", "Verifier Agent — checks + calibration"),
    ("node5:report", "📝", "Report Agent — final clinical report"),
]


def _render_steps(ph, status: dict, notes: dict) -> None:
    rows = ""
    for key, icon, label in PIPELINE_STEPS:
        s = status.get(key, "pending")
        cls = {"done": "done", "running": "run"}.get(s, "pend")
        mark = {"done": "✅", "running": "⏳"}.get(s, "◦")
        note = notes.get(key, "")
        rows += (f"<div class='pstep {cls}'><span class='pico'>{mark}</span>"
                 f"<span class='plab'>{icon}&nbsp; {label}</span>"
                 + (f"<span class='pnote'>{note}</span>" if note else "") + "</div>")
    ph.markdown(f"<div class='psteps'>{rows}</div>", unsafe_allow_html=True)


def run_with_progress(image_path: str, meta: dict, human_feedback: str | None = None) -> dict:
    """Node 2 (vision) + Nodes 3-7 (agentic), rendering a live step checklist as
    each node runs — pending -> running -> done. Returns the UI result + images."""
    status = {k: "pending" for k, _, _ in PIPELINE_STEPS}
    notes: dict = {}
    ph = st.empty()

    # Node 2 — real vision (the heavy CNN / YOLO / Grad-CAM step).
    status["node2"] = "running"; _render_steps(ph, status, notes)
    v, _dicom_meta, images = vision.analyze_ui(image_path)
    notes["node2"] = f"{v['classification']} · {v['confidence']:.0%}"
    status["node2"] = "done"; _render_steps(ph, status, notes)

    # Nodes 3-7 — streamed per node (agents light up one at a time).
    final_state = None
    for kind, a, b, c in pipeline.run_case_events(v, meta, human_feedback=human_feedback):
        if kind == "result":
            final_state = a
            continue
        key, stt, note = a, b, c
        # Diagnosis re-entering "running" = a verifier revision loop; reset the
        # downstream agents so the loop is visible rather than stuck on "done".
        if key == "node5:diagnosis" and stt == "running" and status.get(key) == "done":
            for k in ("node5:evidence", "node5:verify", "node5:report"):
                status[k] = "pending"; notes.pop(k, None)
        status[key] = stt
        if note:
            notes[key] = note
        _render_steps(ph, status, notes)

    ph.empty()   # transient — the Reasoning Trace panel is the permanent record
    res = pipeline.to_ui_result(final_state)
    res["images"] = images
    res["truth_hint"] = st.session_state.get("truth_hint", "")
    return res


def collapse_sidebar() -> None:
    """Collapse the intake sidebar (once) to give the results full width.

    Streamlit exposes no Python API to collapse the sidebar mid-session
    (`initial_sidebar_state` only applies on first load), so we click its own
    collapse control from a tiny JS component in the parent document. Guarded to
    only fire while the sidebar is still expanded, so it never toggles it back."""
    from streamlit.components.v1 import html as _html
    _html(
        """
        <script>
        const doc = window.parent.document;
        let tries = 0;
        const iv = setInterval(() => {
          const sb = doc.querySelector('[data-testid="stSidebar"]');
          const btn = doc.querySelector('[data-testid="stSidebarCollapseButton"] button')
                   || doc.querySelector('[data-testid="stSidebarCollapseButton"]')
                   || doc.querySelector('button[aria-label="Close sidebar"]');
          const expanded = sb && sb.getBoundingClientRect().width > 120;
          if (btn && expanded) { btn.click(); clearInterval(iv); }
          else if (++tries > 15) { clearInterval(iv); }
        }, 80);
        </script>
        """,
        height=0,
    )


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
ss = st.session_state
ss.setdefault("stage", "idle")     # idle → analyzed → approved / revision
ss.setdefault("result", None)
ss.setdefault("approved_at", None)
ss.setdefault("feedback", "")
ss.setdefault("run_path", None)
ss.setdefault("run_meta", None)


# --------------------------------------------------------------------------- #
# Sidebar — intake
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(f"<div class='brand'><span class='logo'>🫁</span>"
                f"<div><div class='t'>PneumoScan&nbsp;AI</div>"
                f"<div class='s'>Clinical Decision Agent</div></div></div>",
                unsafe_allow_html=True)
    st.divider()

    src_mode = st.radio("Image source", ["Demo case", "Upload"], horizontal=True)
    image_path, truth_hint = None, ""
    if src_mode == "Demo case":
        case_name = st.selectbox("Select a case", list(DEMO_CASES.keys()))
        image_path = str(DEMO_DIR / DEMO_CASES[case_name]["file"])
        truth_hint = DEMO_CASES[case_name]["truth"]
        st.caption(f"Ground truth (RSNA): **{truth_hint}**")
    else:
        up = st.file_uploader("Chest X-ray", type=["dcm", "dicom", "png", "jpg", "jpeg"])
        if up is not None:
            suffix = Path(up.name).suffix or ".png"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(up.getvalue()); tmp.flush()
            image_path = tmp.name

    # prefill metadata from the DICOM header when possible
    prefill = {"age": 50, "sex": "M", "view_position": "PA"}
    if image_path and image_path.lower().endswith((".dcm", ".dicom")):
        try:
            dm = vision.read_metadata(image_path)
            prefill = {"age": dm.get("age") or 50,
                       "sex": dm.get("sex") if dm.get("sex") in ("M", "F") else "M",
                       "view_position": dm.get("view_position") if dm.get("view_position") in ("PA", "AP") else "PA"}
        except Exception:
            pass

    st.markdown("**Patient metadata**")
    age = st.number_input("Age", 0, 120, int(prefill["age"]))
    sex = st.selectbox("Sex", ["M", "F"], index=["M", "F"].index(prefill["sex"]))
    view = st.selectbox("View position", ["PA", "AP"], index=["PA", "AP"].index(prefill["view_position"]))

    run = st.button("▶  Run Full Analysis", type="primary", disabled=image_path is None)
    st.divider()
    llm = get_llm()
    st.caption(f"⚙️ device `{vision.DEVICE}` · detector `conf≥{vision.CONF_THRESHOLD}` · "
               f"LLM `{llm.name}`")

# top bar
st.markdown(
    f"""<div class="topbar"><div class="brand">
      <span class="logo">🫁</span>
      <div><div class="t">PneumoScan AI</div>
      <div class="s">Autonomous Medical Imaging Diagnosis &amp; Clinical Decision Agent</div></div></div>
      <div class="sysline">
        <span class="pill">Node 2 <b>DenseNet + YOLO</b></span>
        <span class="pill">Nodes 3–7 <b>LangGraph</b></span>
        <span class="pill">RAG <b>ATS/IDSA · FAISS</b></span>
        <span class="pill">LLM <b>{llm.name}</b></span>
      </div></div>""",
    unsafe_allow_html=True)

# run
if run and image_path:
    meta = {"age": age, "sex": sex, "view_position": view}
    ss.truth_hint = truth_hint
    collapse_sidebar()   # tuck the intake panel away as analysis starts
    st.markdown("<div class='cap' style='text-align:left;margin:2px 0 6px;font-weight:600'>"
                "⚙️ Running full diagnostic pipeline — watch each node complete</div>",
                unsafe_allow_html=True)
    ss.result = run_with_progress(image_path, meta)
    ss.run_path, ss.run_meta = image_path, meta
    ss.stage = "analyzed"
    ss.approved_at = None


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if ss.stage == "idle":
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        "<div style='text-align:center;padding:40px 0'>"
        "<div style='font-size:3rem'>🫁</div>"
        "<h2 style='color:#E2E8F0;margin:6px 0'>Autonomous Chest X-ray Diagnosis</h2>"
        "<p style='color:#94A3B8;max-width:680px;margin:0 auto'>Select a demo case or upload a "
        "chest X-ray, then run the full pipeline: real CNN classification &amp; lesion detection, "
        "Grad-CAM explainability, multi-agent clinical reasoning grounded in ATS/IDSA guidelines "
        "(RAG), automated verification, and clinician sign-off.</p></div>",
        unsafe_allow_html=True)
    cols = st.columns(4)
    for col, (ic, t, s) in zip(cols, [
        ("🧠", "Perception", "DenseNet121 + YOLO11 on real DICOMs"),
        ("🔍", "Explainable", "Grad-CAM + detector IoU cross-check"),
        ("📚", "Evidence-grounded", "ATS/IDSA guidelines via FAISS RAG"),
        ("🛡️", "Verified", "Auto-checks + human-in-the-loop"),
    ]):
        col.markdown(f"<div class='card' style='text-align:center'><div style='font-size:1.6rem'>{ic}</div>"
                     f"<div style='font-weight:700;margin-top:6px'>{t}</div>"
                     f"<div style='color:#94A3B8;font-size:.8rem;margin-top:4px'>{s}</div></div>",
                     unsafe_allow_html=True)
else:
    res = ss.result
    cls = res["classification"]
    color = _c(cls)
    conf = res["confidence"]
    vstat = res["verifier_status"]
    scol = STATUS_COLORS.get(vstat, "#94A3B8")
    m = res["metadata"]

    # verdict hero
    hint = res.get("truth_hint", "")
    hint_html = f" · ground truth: {hint}" if hint else ""
    st.markdown(
        f"""<div class="verdict" style="border-color:{color};background:{color}14">
          <div><div class="cls" style="color:{color}">{cls}</div>
            <div class="sub">Patient {res['patient_id'][:8]} · {m.get('age')} yrs · {m.get('sex')} · {m.get('view_position')} view{hint_html}</div></div>
          <div class="meterwrap">
            <div class="sub" style="margin-bottom:6px">Calibrated confidence — <b style="color:#E2E8F0">{conf:.0%}</b></div>
            <div class="meter"><div style="width:{conf*100:.0f}%;background:linear-gradient(90deg,{color}99,{color})"></div></div>
          </div>
          <div><span class="chip" style="background:{scol}22;color:{scol};border:1px solid {scol}55">
            {'✓' if vstat=='PASSED' else '⚠'} Verifier {vstat}</span></div>
        </div>""", unsafe_allow_html=True)

    # stat tiles
    st.markdown(tiles(res), unsafe_allow_html=True)

    # imaging triptych
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    ic1, ic2, ic3 = st.columns(3)
    ic1.image(res["images"]["original"], use_container_width=True)
    ic1.markdown("<div class='cap'>Original X-ray</div>", unsafe_allow_html=True)
    ic2.image(res["images"]["gradcam"], use_container_width=True)
    ic2.markdown("<div class='cap'>Grad-CAM explainability</div>", unsafe_allow_html=True)
    ic3.image(res["images"]["bbox"], use_container_width=True)
    ic3.markdown("<div class='cap'>Lesion localization</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # two-column: reasoning (left) | trace (right)
    left, right = st.columns([1.6, 1])
    with left:
        dd = res.get("draft_diagnosis", {})
        st.markdown(
            f"""<div class="card"><h4><span class="dot"></span>Diagnostic Reasoning</h4>
              <div class="kv"><span class="kk">Findings</span><span>{dd.get('findings','—')}</span></div>
              <div class="kv"><span class="kk">Impression</span><span><b>{dd.get('impression','—')}</b></span></div>
              <div class="kv"><span class="kk">Differential</span><span>{dd.get('differential','—')}</span></div>
            </div>""", unsafe_allow_html=True)

        tab_r, tab_e, tab_v, tab_c = st.tabs(
            ["📋 Clinical Report", "📚 Evidence (RAG)", "🛡️ Verifier", "👤 Patient Context"])
        with tab_r:
            st.markdown(res["report"])
        with tab_e:
            for i, e in enumerate(res["evidence"], 1):
                sc = f'<span class="score">score {e["score"]:.2f}</span>' if e.get("score") is not None else ""
                st.markdown(
                    f'<div class="ev">{sc}<div class="src">[{i}] {e["source"]}</div>'
                    f'<div class="sec">{e.get("section","")}</div>'
                    f'<div class="tx">{e["text"][:400]}</div></div>', unsafe_allow_html=True)
        with tab_v:
            for chk in res["verifier"]:
                if chk.get("informational"):
                    cls, icon = "i", "ℹ️"       # reported, but does not gate the verdict
                else:
                    p = chk["passed"]
                    cls, icon = ("p", "✅") if p else ("f", "❌")
                st.markdown(
                    f'<div class="chk {cls}">'
                    f'<div>{icon}</div>'
                    f'<div><div class="nm">{chk["check"]}</div>'
                    f'<div class="nt">{chk["note"]}</div></div></div>', unsafe_allow_html=True)
        with tab_c:
            pc = res.get("patient_context", {})
            risks = pc.get("risk_factors", [])
            chips = "".join(f'<span class="riskchip">⚠ {r.split(":")[0]}</span>' for r in risks) \
                or "<span style='color:#94A3B8'>No notable risk modifiers.</span>"
            st.markdown(f'<div style="margin-bottom:8px">{chips}</div>', unsafe_allow_html=True)
            st.caption(pc.get("context_note", ""))

    with right:
        st.markdown('<div class="card"><h4><span class="dot"></span>Reasoning Trace</h4>'
                    + timeline(res.get("trace", [])) + "</div>", unsafe_allow_html=True)

    st.divider()

    # human-in-the-loop
    if ss.stage == "approved":
        st.success(f"✅ Report approved by clinician at {ss.approved_at}.")
        pid = str(res["patient_id"])[:8]
        dl_pdf, dl_md = st.columns([1, 1])
        with dl_pdf:
            try:
                st.download_button("⬇  Download Final Report (PDF)",
                                   data=build_report_pdf(res, ss.approved_at),
                                   file_name=f"report_{pid}.pdf",
                                   mime="application/pdf", type="primary")
            except Exception as e:  # never block the demo on PDF assembly
                st.error(f"PDF export failed ({e}); use the Markdown download.")
        with dl_md:
            st.download_button("⬇  Markdown",
                               data=build_report_md(res, ss.approved_at),
                               file_name=f"report_{pid}.md")
    elif ss.stage == "revision":
        st.info(f"↺ Revision re-entered the reasoning graph at the Diagnosis Agent — "
                f"feedback: “{ss.feedback}”. The result above is revised.")
        if st.button("↩  Back to review"):
            ss.stage = "analyzed"; st.rerun()
    else:
        st.markdown("### 🧑‍⚕️ Clinician review — Human-in-the-Loop (Node 9)")
        ca, cb = st.columns([1, 2])
        with ca:
            if st.button("✓  Approve diagnosis", type="primary"):
                ss.stage = "approved"
                ss.approved_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                st.rerun()
        with cb:
            fb = st.text_input("Feedback for revision",
                               placeholder="e.g. opacity looks like an artifact — recheck the left lower zone",
                               label_visibility="collapsed")
            if st.button("↺  Request revision"):
                ss.feedback = fb or "(no details given)"
                st.markdown("<div class='cap' style='text-align:left;margin:2px 0 6px;font-weight:600'>"
                            "↺ Re-running the reasoning graph with clinician feedback</div>",
                            unsafe_allow_html=True)
                ss.result = run_with_progress(ss.run_path, ss.run_meta, human_feedback=ss.feedback)
                ss.stage = "revision"; st.rerun()

st.markdown("<div class='footer'>Research demo — not for clinical use · PneumoScan AI · "
            "RSNA Pneumonia Detection Challenge · ATS/IDSA 2019 CAP Guidelines</div>",
            unsafe_allow_html=True)
