"""Shared infrastructure for the admin portal: Poloclub-inspired design system
(light, minimalist, academic), health checks, dependency probes, model registry,
cached batch analysis over the REAL pipeline, and the animated architecture map.
Read-only with respect to every existing module.
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import streamlit as st

from admin.charts import CHART_CSS

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# --------------------------------------------------------------------------- #
# Design system — inspired by poloclub.github.io: white canvas, ink text,
# hairline borders, generous whitespace, one violet accent, colorful node hues.
# --------------------------------------------------------------------------- #
ACCENT = "#7C3AED"          # violet (interactive / brand)
INK = "#0F172A"
MUTED = "#64748B"
MUTED2 = "#94A3B8"
LINE = "#E2E8F0"
SOFT = "#F8FAFC"
OK, WARN, BAD = "#059669", "#D97706", "#E11D48"
BLUE, TEAL, ROSE, AMBER = "#0284C7", "#0D9488", "#E11D48", "#D97706"

CLASS_COLORS = {"Normal": TEAL, "Lung Opacity": ROSE, "Other Abnormality": ACCENT}
STATUS_COLORS = {"PASSED": OK, "FLAGGED": AMBER}

NODE_HUES = {  # one hue per pipeline layer (architecture map + page accents)
    "input": "#475569", "node1": "#64748B", "node2a": TEAL, "node2b": ROSE,
    "node3": BLUE, "node4": "#9333EA", "node5": ACCENT, "node6": "#0EA5E9",
    "node7": AMBER, "node9": "#334155", "node10": OK,
}

DEMO_CASES = [
    ("opacity_1.dcm", "Lung Opacity"),
    ("opacity_2.dcm", "Lung Opacity"),
    ("normal_1.dcm", "Normal"),
    ("normal_2.dcm", "Normal"),
    ("other_1.dcm", "No Lung Opacity / Not Normal"),
    ("other_2.dcm", "No Lung Opacity / Not Normal"),
]
TRUTH_TO_CLASS = {"Lung Opacity": "Lung Opacity", "Normal": "Normal",
                  "No Lung Opacity / Not Normal": "Other Abnormality"}

# Verified test-set metrics from the training runs (RSNA held-out split).
MODEL_REGISTRY = {
    "classifier": {
        "name": "DenseNet121 · 3-class", "file": "models/classifier.pt", "task": "Classification (Node 2a)",
        "metrics": {"Test accuracy": "0.685", "Macro-F1": "0.679", "ECE (calibration)": "0.015"},
        "note": "Well-calibrated; test accuracy slightly exceeds validation (no overfitting).",
    },
    "detector": {
        "name": "YOLO11s · opacity (nc=1)", "file": "models/detector.pt", "task": "Detection (Node 2b)",
        "metrics": {"AP@0.5 (conf 0.10)": "0.286", "Recall (0.10 / 0.25)": "0.45 / 0.18",
                    "Mean matched IoU": "0.72"},
        "note": "Localizes well but under-confident — operating threshold set to 0.10.",
    },
}

CSS = f"""
<style>
  /* ------- force a light, Poloclub-style canvas over the dark base theme ---- */
  .stApp {{ background:#FFFFFF; }}
  .stApp, .stApp p, .stApp li, .stMarkdown, .stMarkdown p {{ color:{INK}; }}
  h1,h2,h3,h4,h5 {{ color:{INK} !important; letter-spacing:-.01em; }}
  [data-testid="stHeader"] {{ background:rgba(255,255,255,.85); backdrop-filter:blur(6px); }}
  [data-testid="stDecoration"] {{ display:none; }}
  .block-container {{ padding-top:2.4rem; max-width:1360px; }}
  a {{ color:{ACCENT}; }}
  hr {{ border-color:{LINE}; }}
  [data-testid="stCaptionContainer"], .stCaption, small {{ color:{MUTED} !important; }}

  section[data-testid="stSidebar"] {{ background:{SOFT}; border-right:1px solid {LINE}; }}
  section[data-testid="stSidebar"] * {{ color:{INK}; }}
  section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {{ color:{MUTED}; }}
  [data-testid="stSidebarNav"] a, [data-testid="stSidebarNav"] span {{ color:#334155 !important; }}
  [data-testid="stSidebarNav"] a:hover {{ background:#EEF2F7; border-radius:8px; }}
  [data-testid="stSidebarNav"] a[aria-current="page"] {{ background:{ACCENT}14; border-radius:8px; }}
  [data-testid="stSidebarNav"] a[aria-current="page"] span {{ color:{ACCENT} !important; font-weight:700; }}

  .stButton button, .stDownloadButton button {{ background:#FFFFFF; color:{INK};
    border:1px solid {LINE}; border-radius:10px; font-weight:600;
    transition:transform .15s ease, box-shadow .15s ease; }}
  .stButton button:hover, .stDownloadButton button:hover {{ border-color:{ACCENT};
    color:{ACCENT}; transform:translateY(-1px); box-shadow:0 4px 14px -6px {ACCENT}55; }}
  .stButton button[kind="primary"], [data-testid="stBaseButton-primary"] {{
    background:{ACCENT}; color:#FFFFFF !important; border:none; }}
  .stButton button[kind="primary"]:hover {{ background:#6D28D9; color:#fff; }}

  [data-baseweb="select"] > div {{ background:#FFFFFF; border-color:{LINE}; color:{INK}; }}
  [data-baseweb="select"] svg {{ fill:{MUTED}; }}
  [data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul {{
    background:#FFFFFF !important; }}
  [data-baseweb="popover"] li {{ color:{INK} !important; background:#FFFFFF; }}
  [data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] {{
    background:{SOFT} !important; }}
  label[data-testid="stWidgetLabel"] p {{ color:#334155 !important; font-weight:600; }}
  .stTextInput input, .stNumberInput input {{ background:#fff; color:{INK}; border-color:{LINE}; }}
  [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {{
    background:{ACCENT}; border-color:{ACCENT}; }}
  [data-testid="stSlider"] [data-testid="stTickBar"] * {{ color:{MUTED}; }}
  [data-testid="stSlider"] [data-baseweb="slider"] > div > div {{ background:{LINE}; }}
  [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {{ background:{ACCENT}; }}

  [data-testid="stExpander"] {{ background:#FFFFFF; border:1px solid {LINE}; border-radius:12px; }}
  [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {{ color:{INK}; }}
  [data-testid="stExpander"] svg {{ fill:{MUTED}; }}
  [data-testid="stAlert"] {{ background:{SOFT}; border:1px solid {LINE}; border-radius:12px; }}
  [data-testid="stAlert"] * {{ color:#334155 !important; }}
  [data-testid="stTabs"] button p {{ color:{MUTED}; }}
  [data-testid="stTabs"] button[aria-selected="true"] p {{ color:{ACCENT}; font-weight:700; }}
  [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ background:{ACCENT}; }}

  /* ------- portal components ------- */
  .hbar {{ display:flex; align-items:flex-end; justify-content:space-between; gap:14px;
    flex-wrap:wrap; padding:0 0 14px; border-bottom:1px solid {LINE}; margin-bottom:20px;
    animation:slidein .5s ease; }}
  .hbar .t {{ font-weight:800; font-size:1.5rem; letter-spacing:-.02em; color:{INK}; }}
  .hbar .t .accent {{ color:{ACCENT}; }}
  .hbar .s {{ color:{MUTED}; font-size:.85rem; margin-top:3px; }}
  .pill {{ font-size:.7rem; padding:4px 12px; border-radius:999px; border:1px solid {LINE};
    background:#FFFFFF; color:{MUTED}; }}
  .pill b {{ color:{INK}; font-weight:700; }}
  .pill.live b {{ color:{OK}; }}
  .pill .dotp {{ display:inline-block; width:7px; height:7px; border-radius:50%; background:{OK};
    margin-right:5px; animation:blink 1.6s ease infinite; }}
  @keyframes blink {{ 0%,100% {{ opacity:1 }} 50% {{ opacity:.25 }} }}
  @keyframes slidein {{ from {{ opacity:0; transform:translateY(6px) }} to {{ opacity:1; transform:none }} }}

  .tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(158px,1fr)); gap:14px;
    margin:4px 0 18px; }}
  .tile {{ background:#FFFFFF; border:1px solid {LINE}; border-radius:14px; padding:15px 17px;
    position:relative; overflow:hidden; opacity:0; animation:tilein .55s ease forwards;
    transition:transform .18s ease, box-shadow .18s ease; }}
  .tile:hover {{ transform:translateY(-3px); box-shadow:0 10px 26px -14px rgba(15,23,42,.28); }}
  .tile:nth-child(1){{animation-delay:.0s}} .tile:nth-child(2){{animation-delay:.07s}}
  .tile:nth-child(3){{animation-delay:.14s}} .tile:nth-child(4){{animation-delay:.21s}}
  .tile:nth-child(5){{animation-delay:.28s}} .tile:nth-child(6){{animation-delay:.35s}}
  @keyframes tilein {{ from {{ opacity:0; transform:translateY(10px) }} to {{ opacity:1; transform:none }} }}
  .tile .k {{ color:{MUTED}; font-size:.67rem; text-transform:uppercase; letter-spacing:.08em;
    font-weight:700; }}
  .tile .v {{ font-size:1.55rem; font-weight:800; margin-top:6px; line-height:1; color:{INK}; }}
  .tile .u {{ color:{MUTED2}; font-size:.7rem; margin-top:5px; }}
  .tile .bar {{ position:absolute; left:0; top:0; right:0; height:3px; }}

  .card {{ background:#FFFFFF; border:1px solid {LINE}; border-radius:16px; padding:18px 20px;
    margin-bottom:16px; animation:tilein .5s ease both; }}
  .card:hover {{ box-shadow:0 12px 30px -18px rgba(15,23,42,.22); }}
  .card h4 {{ margin:0 0 12px; font-size:.95rem; display:flex; gap:9px; align-items:center;
    color:{INK}; }}
  .card h4 .dot {{ width:9px; height:9px; border-radius:3px; background:var(--hue,{ACCENT});
    flex:0 0 auto; }}
  .card .sub {{ color:{MUTED}; font-size:.78rem; margin:-8px 0 12px; }}

  .hrow {{ display:flex; align-items:center; gap:12px; padding:10px 13px; border-radius:10px;
    margin-bottom:7px; background:{SOFT}; border:1px solid #EEF2F7;
    transition:transform .15s ease; }}
  .hrow:hover {{ transform:translateX(3px); }}
  .hrow .st {{ width:9px; height:9px; border-radius:50%; flex:0 0 auto;
    box-shadow:0 0 0 3px color-mix(in srgb, currentColor 18%, transparent); }}
  .hrow .nm {{ font-weight:600; font-size:.84rem; min-width:210px; color:{INK}; }}
  .hrow .dt {{ color:{MUTED}; font-size:.77rem; }}

  .chip {{ display:inline-flex; gap:6px; align-items:center; font-size:.72rem; font-weight:700;
    padding:4px 12px; border-radius:999px; }}
  .mono {{ font-family:ui-monospace,Menlo,monospace; font-size:.78rem; color:#334155; }}
  .callout {{ border:1px solid {LINE}; border-left:3px solid var(--hue,{ACCENT});
    background:{SOFT}; border-radius:10px; padding:12px 15px; font-size:.82rem; color:#334155;
    margin:10px 0; }}

  .atablewrap {{ overflow-x:auto; border:1px solid {LINE}; border-radius:12px; }}
  table.atable {{ width:100%; border-collapse:collapse; font-size:.8rem; background:#fff; }}
  table.atable th {{ background:{SOFT}; color:{MUTED}; font-size:.68rem; text-transform:uppercase;
    letter-spacing:.06em; padding:9px 13px; border-bottom:1px solid {LINE}; }}
  table.atable td {{ padding:8px 13px; border-bottom:1px solid #F1F5F9; color:{INK}; }}
  table.atable tr:last-child td {{ border-bottom:none; }}
  table.atable tr:hover td {{ background:#FBFCFE; }}

  /* live simulation stepper */
  .psteps {{ display:flex; flex-direction:column; gap:7px; margin:6px 0; }}
  .pstep {{ display:flex; align-items:center; gap:11px; padding:10px 14px; border-radius:12px;
    border:1px solid {LINE}; background:#FFFFFF; transition:all .25s ease; }}
  .pstep .pico {{ width:20px; text-align:center; font-size:.95rem; }}
  .pstep .plab {{ flex:1; font-size:.85rem; color:{INK}; }}
  .pstep .pnote {{ font-size:.72rem; color:{MUTED}; border:1px solid {LINE};
    padding:2px 9px; border-radius:999px; white-space:nowrap; background:{SOFT}; }}
  .pstep.pend {{ opacity:.5; }}
  .pstep.run {{ border-color:{ACCENT}; background:{ACCENT}0d;
    box-shadow:0 0 0 1px {ACCENT}33, 0 6px 18px -8px {ACCENT}66; animation:pulse 1.1s ease-in-out infinite; }}
  .pstep.done {{ border-left:3px solid {OK}; }}
  @keyframes pulse {{ 0%,100% {{ opacity:1 }} 50% {{ opacity:.65 }} }}

  .footer {{ color:{MUTED2}; font-size:.75rem; text-align:center; border-top:1px solid {LINE};
    padding-top:14px; margin-top:30px; }}
  {CHART_CSS}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str, hue: str = ACCENT) -> None:
    dev = deps().get("torch_device", "cpu")
    st.markdown(
        f"""<div class="hbar"><div>
          <div class="t">{title.split('·')[0]}<span class="accent">{'·' + title.split('·')[1] if '·' in title else ''}</span></div>
          <div class="s">{subtitle}</div></div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            <span class="pill live"><span class="dotp"></span>device <b>{dev.upper()}</b></span>
            <span class="pill">LLM <b>{llm_backend()}</b></span>
            <span class="pill">RAG <b>{rag_backend()}</b></span></div></div>""",
        unsafe_allow_html=True)


def tiles(items: list[tuple]) -> None:
    """items: (key, value, unit, color)."""
    cells = "".join(
        f'<div class="tile"><div class="bar" style="background:linear-gradient(90deg,{c},{c}55)"></div>'
        f'<div class="k">{k}</div><div class="v">{v}</div><div class="u" style="color:{c}">{u}</div></div>'
        for k, v, u, c in items)
    st.markdown(f'<div class="tiles">{cells}</div>', unsafe_allow_html=True)


def hrow(status_color: str, name: str, detail: str) -> str:
    return (f'<div class="hrow"><div class="st" style="background:{status_color};color:{status_color}"></div>'
            f'<div class="nm">{name}</div><div class="dt">{detail}</div></div>')


def card(title: str, body_html: str, hue: str = ACCENT, sub: str = "") -> None:
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    st.markdown(f'<div class="card" style="--hue:{hue}"><h4><span class="dot"></span>{title}</h4>'
                f'{sub_html}{body_html}</div>', unsafe_allow_html=True)


def callout(text: str, hue: str = ACCENT) -> None:
    st.markdown(f'<div class="callout" style="--hue:{hue}">{text}</div>', unsafe_allow_html=True)


def footer() -> None:
    st.markdown('<div class="footer">PneumoScan Admin · design inspired by Polo Club of Data '
                'Science (Georgia Tech) · research demo — not for clinical use</div>',
                unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Animated architecture map (JS component — particles flowing along the edges)
# --------------------------------------------------------------------------- #
def architecture_map(health: dict[str, str] | None = None, height: int = 430,
                     active: str | None = None) -> None:
    """Full pipeline map with animated data-flow particles. `health` maps node
    keys → status colors; `active` highlights one node."""
    from streamlit.components.v1 import html as _html
    health = health or {}
    nodes = [
        ("input", "Chest X-ray", "DICOM + header", 30, 165),
        ("node1", "Preprocess", "Node 1 · VOI-LUT → 224²/640²", 165, 165),
        ("node2a", "Classifier", "Node 2a · DenseNet121", 315, 80),
        ("node2b", "Detector", "Node 2b · YOLO11s", 315, 250),
        ("node3", "Grad-CAM", "Node 3 · Explainability", 465, 80),
        ("node4", "Metadata", "Node 4 · risk rules", 465, 250),
        ("node5", "Diagnosis", "Node 5 · LLM draft", 615, 165),
        ("node6", "RAG", "Node 6 · FAISS · ATS/IDSA", 745, 300),
        ("node7", "Verifier", "Node 7 · gate + calibration", 765, 165),
        ("node9", "Clinician", "Node 9 · human-in-loop", 915, 165),
        ("node10", "Report", "Node 10 · signed report", 1045, 165),
    ]
    edges = [("input", "node1"), ("node1", "node2a"), ("node1", "node2b"),
             ("node2a", "node3"), ("node2b", "node3"), ("node1", "node4"),
             ("node3", "node5"), ("node4", "node5"), ("node5", "node6"),
             ("node6", "node7"), ("node5", "node7"), ("node7", "node9"),
             ("node9", "node10")]
    loop = ("node7", "node5")   # revision loop, drawn dashed
    data = {"nodes": [{"id": k, "label": l, "sub": s, "x": x, "y": y,
                       "hue": NODE_HUES.get(k, ACCENT),
                       "health": health.get(k, OK)} for k, l, s, x, y in nodes],
            "edges": [{"a": a, "b": b} for a, b in edges],
            "loop": {"a": loop[0], "b": loop[1]}, "active": active}
    _html("""
<div id="archmap" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif"></div>
<script>
const D = """ + json.dumps(data) + """;
const W = 1130, H = 380, NW = 108, NH = 54;
const byId = {}; D.nodes.forEach(n => byId[n.id] = n);
function edgePath(a, b){
  const x1 = a.x + NW/2, y1 = a.y, x2 = b.x - NW/2, y2 = b.y;
  const mx = (x1 + x2) / 2;
  return `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`;
}
let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="background:#FFFFFF">`;
svg += `<defs><filter id="soft" x="-40%" y="-40%" width="180%" height="180%">
  <feDropShadow dx="0" dy="3" stdDeviation="5" flood-color="#0F172A" flood-opacity="0.10"/></filter></defs>`;
D.edges.forEach((e, i) => {
  const p = edgePath(byId[e.a], byId[e.b]);
  svg += `<path d="${p}" fill="none" stroke="#E2E8F0" stroke-width="2"/>`;
  svg += `<path class="flow" id="edge${i}" d="${p}" fill="none" stroke="${byId[e.b].hue}"
    stroke-width="2" stroke-dasharray="6 10" opacity=".65">
    <animate attributeName="stroke-dashoffset" from="64" to="0" dur="1.6s" repeatCount="indefinite"/></path>`;
});
// revision loop (dashed, arcing over the top)
const la = byId[D.loop.a], lb = byId[D.loop.b];
const lp = `M ${la.x} ${la.y - NH/2} C ${la.x} ${la.y - 105}, ${lb.x} ${lb.y - 105}, ${lb.x} ${lb.y - NH/2}`;
svg += `<path d="${lp}" fill="none" stroke="#D97706" stroke-width="1.8" stroke-dasharray="4 6" opacity=".8">
  <animate attributeName="stroke-dashoffset" from="0" to="40" dur="2s" repeatCount="indefinite"/></path>`;
svg += `<text x="${(la.x + lb.x)/2}" y="${la.y - 96}" text-anchor="middle"
  font-size="10" fill="#D97706">revision loop (max 2) — FLAGGED drafts re-enter Diagnosis</text>`;
D.nodes.forEach((n, i) => {
  const activeRing = (D.active === n.id) ? `stroke="${n.hue}" stroke-width="2.5"` : `stroke="#E2E8F0" stroke-width="1.2"`;
  svg += `<g class="nodeg" style="animation-delay:${i*70}ms" transform="translate(${n.x - NW/2}, ${n.y - NH/2})">
    <rect width="${NW}" height="${NH}" rx="12" fill="#FFFFFF" ${activeRing} filter="url(#soft)"/>
    <rect width="${NW}" height="4" rx="2" fill="${n.hue}"/>
    <circle cx="${NW - 11}" cy="14" r="4" fill="${n.health}">
      <animate attributeName="opacity" values="1;.35;1" dur="2.2s" repeatCount="indefinite"/></circle>
    <text x="10" y="24" font-size="11.5" font-weight="700" fill="#0F172A">${n.label}</text>
    <text x="10" y="40" font-size="8.4" fill="#64748B">${n.sub}</text>
    <title>${n.label} — ${n.sub}</title></g>`;
});
// flowing particles
D.edges.forEach((e, i) => {
  svg += `<circle r="3.2" fill="${byId[e.b].hue}">
    <animateMotion dur="${(2.2 + (i % 5) * 0.35).toFixed(2)}s" begin="${(i * 0.28).toFixed(2)}s"
      repeatCount="indefinite"><mpath href="#edge${i}"/></animateMotion></circle>`;
});
svg += `</svg>`;
document.getElementById('archmap').innerHTML = svg +
 `<style>.nodeg{opacity:0;animation:nin .5s ease forwards}@keyframes nin{to{opacity:1}}</style>`;
</script>""", height=height)


# --------------------------------------------------------------------------- #
# Probes
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def deps() -> dict:
    out = {}
    for mod in ("torch", "torchvision", "ultralytics", "pydicom", "numpy", "PIL",
                "langgraph", "faiss", "sentence_transformers", "llama_cpp", "requests"):
        try:
            m = importlib.import_module(mod)
            out[mod] = getattr(m, "__version__", "installed")
        except Exception:
            out[mod] = None
    try:
        import torch
        out["torch_device"] = "cuda" if torch.cuda.is_available() else "cpu"
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "—"
    except Exception:
        out["torch_device"], out["gpu"] = "cpu", "—"
    return out


def llm_backend() -> str:
    try:
        from agents.llm import get_llm
        return get_llm().name
    except Exception:
        return "unavailable"


def rag_backend() -> str:
    try:
        from agents import rag
        return rag.backend_name()
    except Exception:
        return "unavailable"


def models_present() -> dict:
    return {n: (ROOT / f"models/{n}.pt").exists() for n in ("detector", "classifier")}


def component_health() -> list[tuple]:
    """(node_key, node_label, name, color, detail) for every pipeline component."""
    d = deps()
    mp = models_present()
    kb = (ROOT / "knowledge" / "index.faiss").exists()
    rows = [
        ("node1", "Node 1", "Preprocessing", OK if d["pydicom"] else WARN,
         "pydicom " + (d["pydicom"] or "missing") + " · DICOM VOI-LUT → RGB"),
        ("node2a", "Node 2a", "Classifier (DenseNet121)", OK if (mp["classifier"] and d["torch"]) else BAD,
         f"models/classifier.pt {'✓' if mp['classifier'] else '✗'} · torch {d['torch'] or '—'} · {d['torch_device']}"),
        ("node2b", "Node 2b", "Detector (YOLO11)", OK if (mp["detector"] and d["ultralytics"]) else BAD,
         f"models/detector.pt {'✓' if mp['detector'] else '✗'} · ultralytics {d['ultralytics'] or '—'}"),
        ("node3", "Node 3", "Explainability (Grad-CAM)", OK if d["torch"] else BAD, "torch hooks on last conv"),
        ("node4", "Node 4", "Patient Metadata Agent", OK, "rule-based · deterministic"),
        ("node5", "Node 5", "Reasoning (LangGraph)", OK if d["langgraph"] else WARN,
         "langgraph " + (d["langgraph"] or "fallback: sequential runner")),
        ("node6", "Node 6", "Medical RAG", OK if kb else WARN,
         f"backend {rag_backend()} · index {'✓' if kb else 'fallback'}"),
        ("node7", "Node 7", "Clinical Verifier", OK, "rule-based checks + calibration"),
        ("node9", "Node 9", "Human-in-the-Loop", OK, "approve / revise gate"),
        ("node10", "Node 10", "Report Generator", OK, "structured report + evidence citations"),
    ]
    return rows


# --------------------------------------------------------------------------- #
# Cached batch analysis over the real pipeline (metrics only — picklable)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Running the real pipeline over the demo batch (cached afterwards)…")
def batch_analyze() -> list[dict]:
    import torch
    import pipeline
    import vision

    det, clf = vision._models()
    out = []
    for fname, truth in DEMO_CASES:
        path = str(ROOT / "demo_cases" / fname)
        try:
            t0 = time.perf_counter()
            v, meta, _ = vision.analyze_ui(path)
            t_vision = time.perf_counter() - t0
            with torch.inference_mode():
                img, _ = vision._load(path)
                probs = torch.softmax(clf(vision._preprocess_224(img))[0], 0).cpu().numpy().tolist()
            t0 = time.perf_counter()
            state = pipeline.run_case(v, meta)
            t_agents = time.perf_counter() - t0
            ex = state.get("explain", {})
            ver = state.get("verification", {})
            out.append({
                "id": fname.split(".")[0], "truth": truth, "metadata": meta,
                "classification": v["classification"], "confidence": v["confidence"],
                "probs": {c: float(p) for c, p in zip(vision.CLASSES, probs)},
                "n_boxes": len(v["bounding_boxes"]),
                "box_scores": [b["score"] for b in v["bounding_boxes"]],
                "gradcam_source": ex.get("gradcam_source"), "iou": ex.get("gradcam_detector_iou"),
                "focus_region": ex.get("focus_region"),
                "risks": state.get("patient_context", {}).get("risk_factors", []),
                "verifier_status": ver.get("status"),
                "calibrated_confidence": ver.get("calibrated_confidence"),
                "checks": ver.get("checks", []),
                "n_evidence": len(state.get("evidence", [])),
                "evidence_scores": [e.get("score") for e in state.get("evidence", []) if e.get("score") is not None],
                "revisions": state.get("revision_count", 0),
                "trace": state.get("trace", []),
                "t_vision": round(t_vision, 2), "t_agents": round(t_agents, 2),
            })
        except Exception as exc:  # noqa: BLE001
            out.append({"id": fname.split(".")[0], "truth": truth, "error": str(exc)})
    return out
