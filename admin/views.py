"""Admin portal pages — one render function per view.

Poloclub-style (light, minimalist) monitoring + control portal built on
admin.core (real-pipeline batch metrics) and admin.charts (animated SVG/CSS
charts). Monitoring pages are read-only; the Live Simulation page applies
temporary, per-run overrides and always restores the real configuration.
"""
from __future__ import annotations

import os
import time
from collections import Counter, defaultdict

import streamlit as st

from admin import charts, core, training_logs
from admin.core import (ACCENT, AMBER, BAD, BLUE, CLASS_COLORS, INK, LINE, MUTED,
                        NODE_HUES, OK, ROSE, SOFT, STATUS_COLORS, TEAL, WARN)


def _ok_cases(rows):
    return [r for r in rows if "error" not in r]


def _ccol(cls):
    return CLASS_COLORS.get(cls, ACCENT)


# --------------------------------------------------------------------------- #
# 1 · System Overview
# --------------------------------------------------------------------------- #
def overview():
    core.header("System · Overview", "End-to-end health, live architecture map, and "
                "component-level status of every pipeline layer")
    d = core.deps()
    rows = core.batch_analyze()
    ok = _ok_cases(rows)
    flagged = sum(1 for r in ok if r.get("verifier_status") == "FLAGGED")
    health = core.component_health()
    healthy = sum(1 for _, _, _, c, _ in health if c == OK)

    core.tiles([
        ("Components healthy", f"{healthy}/{len(health)}", "pipeline nodes",
         OK if healthy == len(health) else WARN),
        ("Device", d["torch_device"].upper(), (d.get("gpu") or "—")[:20], ACCENT),
        ("LLM backend", core.llm_backend().split(":")[0], "reasoning",
         TEAL if core.llm_backend().startswith("ollama") else WARN),
        ("RAG backend", core.rag_backend(), "evidence retrieval", BLUE),
        ("Batch verdicts", f"{len(ok) - flagged}/{len(ok)}", f"passed · {flagged} flagged",
         AMBER if flagged else OK),
    ])

    st.markdown("#### Live architecture — data flowing through every layer")
    st.caption("Real component health on each node (pulsing dot) · particles trace the actual "
               "dataflow · amber arc is the Verifier's revision loop.")
    core.architecture_map({k: c for k, _, _, c, _ in health})

    c1, c2 = st.columns([1.35, 1])
    with c1:
        core.card("Component health — all layers",
                  "".join(core.hrow(col, f"{lbl} · {nm}", dt)
                          for _, lbl, nm, col, dt in health), hue=OK)
        if ok:
            core.card("End-to-end latency per case (seconds)",
                      charts.hbars(
                          [(r["id"], (r.get("t_vision", 0) + r.get("t_agents", 0)),
                            _ccol(r["classification"])) for r in ok],
                          value_fmt=lambda v: f"{v:.1f}s"),
                      hue=BLUE, sub="Node 2 vision + Nodes 3–10 agentic, measured on this machine")
    with c2:
        for m in core.MODEL_REGISTRY.values():
            body = "".join(
                f'<div style="display:flex;justify-content:space-between;font-size:.82rem;'
                f'padding:4px 0;border-bottom:1px solid #F1F5F9">'
                f'<span style="color:{MUTED}">{k}</span><b>{v}</b></div>'
                for k, v in m["metrics"].items())
            core.card(m["name"],
                      f'<div style="color:{MUTED};font-size:.75rem;margin-bottom:8px">'
                      f'{m["task"]} · <span class="mono">{m["file"]}</span></div>{body}'
                      f'<div style="color:#94A3B8;font-size:.72rem;margin-top:8px">{m["note"]}</div>',
                      hue=TEAL if "Dense" in m["name"] else ROSE)
        dep_rows = [[k, v or "— not installed",
                     f'<span style="color:{OK if v else WARN};font-weight:700">'
                     f'{"●  ok" if v else "○  missing"}</span>']
                    for k, v in d.items() if k not in ("torch_device", "gpu")]
        core.card("Dependencies", charts.table(["Package", "Version", "Status"], dep_rows),
                  hue=ACCENT)
    core.footer()


# --------------------------------------------------------------------------- #
# 2 · Perception (Node 2)
# --------------------------------------------------------------------------- #
def perception():
    core.header("Perception · Node 2", "DenseNet121 classifier + YOLO11 detector — "
                "registry metrics and live behaviour on the demo batch", NODE_HUES["node2a"])
    rows = _ok_cases(core.batch_analyze())
    correct = sum(1 for r in rows
                  if core.TRUTH_TO_CLASS.get(r["truth"]) == r["classification"])

    core.tiles([
        ("Batch accuracy", f"{correct}/{len(rows)}", "vs RSNA ground truth",
         OK if correct == len(rows) else AMBER),
        ("Test accuracy", "0.685", "held-out RSNA split", TEAL),
        ("Macro-F1", "0.679", "3-class balance", TEAL),
        ("ECE", "0.015", "well-calibrated", OK),
        ("Detector AP@0.5", "0.286", "@ conf 0.10", ROSE),
        ("Mean matched IoU", "0.72", "localization quality", ROSE),
    ])

    a, b = st.columns(2)
    with a:
        core.card("Classifier confidence per case",
                  charts.hbars([(f'{r["id"]} · {r["classification"]}', r["confidence"],
                                 _ccol(r["classification"])) for r in rows],
                               vmax=1.0, value_fmt=lambda v: f"{v:.0%}"),
                  hue=TEAL, sub="Softmax probability of the predicted class")
        core.card("Predicted class distribution",
                  charts.columns([(c, n, _ccol(c)) for c, n in
                                  Counter(r["classification"] for r in rows).items()],
                                 value_fmt=lambda v: f"{v:.0f}"), hue=TEAL)
    with b:
        classes = list(CLASS_COLORS)
        mat = [[sum(1 for r in rows
                    if core.TRUTH_TO_CLASS.get(r["truth"]) == t and r["classification"] == p)
                for p in classes] for t in classes]
        core.card("Confusion matrix — truth (rows) × predicted (columns)",
                  charts.heatmap([c.replace(" Abnormality", "") for c in classes],
                                 [c.replace(" Abnormality", "") for c in classes],
                                 [[float(v) for v in row] for row in mat],
                                 color=ACCENT, value_fmt=lambda v: f"{v:.0f}"),
                  hue=ACCENT, sub="Demo batch, RSNA labels")
        core.card("Full softmax per case — where the probability mass sits",
                  charts.heatmap([r["id"] for r in rows],
                                 [c.replace(" Abnormality", "") for c in classes],
                                 [[r["probs"].get(c, 0.0) for c in classes] for r in rows],
                                 color=TEAL), hue=TEAL)

    a, b = st.columns(2)
    with a:
        core.card("Detections per case (operating point conf ≥ 0.10)",
                  charts.columns([(r["id"], r["n_boxes"], ROSE) for r in rows],
                                 value_fmt=lambda v: f"{v:.0f}"), hue=ROSE)
    with b:
        allscores = sorted(s for r in rows for s in r["box_scores"])
        core.card("Detector box scores (every box in the batch)",
                  charts.hbars([(f"box {i + 1}", s, ROSE) for i, s in enumerate(allscores)],
                               vmax=max(allscores + [0.3]), gate=0.10,
                               value_fmt=lambda v: f"{v:.3f}")
                  if allscores else '<div style="color:#94A3B8">No boxes in batch.</div>',
                  hue=ROSE, sub="Black marker = 0.10 operating threshold")
    core.callout("<b>Known limitation (tracked):</b> the detector localizes opacities well "
                 "(mean IoU ≈ 0.72) but is <b>under-confident</b> — at conf 0.25 it misses "
                 "~78% of lesions, so the operating threshold is 0.10 and boxes are treated as "
                 "<i>localization only</i>, never as a confidence signal. Diagnostic confidence "
                 "comes exclusively from the classifier softmax.", hue=AMBER)
    core.footer()


# --------------------------------------------------------------------------- #
# 3 · Explainability (Node 3)
# --------------------------------------------------------------------------- #
def explainability():
    core.header("Explainability · Node 3", "Grad-CAM provenance, attention/detector agreement, "
                "and the heatmaps themselves", NODE_HUES["node3"])
    rows = _ok_cases(core.batch_analyze())
    real = sum(1 for r in rows if r.get("gradcam_source") == "real")
    ious = [r["iou"] for r in rows if r.get("iou") is not None]
    weak = sum(1 for i in ious if i < 0.5)

    core.tiles([
        ("Grad-CAM real", f"{real}/{len(rows)}", "genuine CNN CAM", BLUE),
        ("IoU computed", str(len(ious)), "cases with a detector box", BLUE),
        ("Weak overlap", f"{weak}/{len(ious) or 1}", "IoU < 0.50 (informational)",
         AMBER if weak else OK),
        ("Mean IoU", f"{(sum(ious) / len(ious)):.2f}" if ious else "—", "attention ∩ box", BLUE),
    ])

    a, b = st.columns(2)
    with a:
        core.card("Grad-CAM ↔ detector IoU per case",
                  charts.hbars([(r["id"], r["iou"], BLUE) for r in rows if r.get("iou") is not None],
                               vmax=1.0, gate=0.5, value_fmt=lambda v: f"{v:.2f}")
                  if ious else '<div style="color:#94A3B8">No IoU — no detector boxes.</div>',
                  hue=BLUE, sub="Black marker = 0.50 agreement threshold (informational check)")
    with b:
        fr = Counter(r.get("focus_region") or "—" for r in rows)
        core.card("Where the model looks — focus-region distribution",
                  charts.columns([(k, v, BLUE) for k, v in fr.items()],
                                 value_fmt=lambda v: f"{v:.0f}"), hue=BLUE)

    st.markdown("#### Grad-CAM gallery — the classifier's attention on every demo case")
    cols = st.columns(3)
    shown = 0
    for r in rows:
        p = core.ROOT / "outputs" / "gradcam" / f'{r["id"]}_gradcam.png'
        if p.exists():
            with cols[shown % 3]:
                st.image(str(p), use_container_width=True)
                st.markdown(f'<div style="text-align:center;font-size:.76rem;color:{MUTED};'
                            f'margin-top:-6px">{r["id"]} · <b style="color:'
                            f'{_ccol(r["classification"])}">{r["classification"]}</b>'
                            f' · IoU {r["iou"] if r["iou"] is not None else "—"}</div>',
                            unsafe_allow_html=True)
            shown += 1
    core.callout("The IoU between the classifier's Grad-CAM attention and the detector box is an "
                 "independent consistency signal consumed by the Verifier (Node 7). It is "
                 "<b>informational</b> — a broad CAM does not flag a case when the box localizes "
                 "correctly.", hue=BLUE)
    core.footer()


# --------------------------------------------------------------------------- #
# 4 · Patient Context (Node 4)
# --------------------------------------------------------------------------- #
def context():
    core.header("Patient Context · Node 4", "Deterministic metadata validation and demographic "
                "risk modifiers — auditable, never hallucinated", NODE_HUES["node4"])
    rows = _ok_cases(core.batch_analyze())
    flags = Counter(rk.split(":")[0] for r in rows for rk in r.get("risks", []))
    core.tiles([
        ("Cases analyzed", str(len(rows)), "demo batch", ACCENT),
        ("With risk flags", str(sum(1 for r in rows if r.get("risks"))), "≥ 1 modifier", AMBER),
        ("Distinct flag types", str(len(flags)), "rule table hits", "#9333EA"),
        ("Metadata valid", f'{sum(1 for r in rows if r["metadata"].get("age") is not None)}'
         f"/{len(rows)}", "age parsed from DICOM", OK),
    ])
    a, b = st.columns(2)
    with a:
        core.card("Risk-flag frequency",
                  charts.hbars([(k, v, AMBER) for k, v in flags.items()],
                               value_fmt=lambda v: f"{v:.0f}")
                  if flags else '<div style="color:#94A3B8">No risk flags in this batch.</div>',
                  hue=AMBER)
    with b:
        core.card("Age per case (≥ 65 triggers the elevated-CAP-risk rule)",
                  charts.columns([(r["id"], r["metadata"].get("age") or 0, "#9333EA")
                                  for r in rows], value_fmt=lambda v: f"{v:.0f}"),
                  hue="#9333EA")
    core.card("Metadata table (from DICOM headers)",
              charts.table(["Case", "Age", "Sex", "View", "Risk flags"],
                           [[r["id"], r["metadata"].get("age"), r["metadata"].get("sex"),
                             r["metadata"].get("view_position"),
                             ", ".join(x.split(":")[0] for x in r.get("risks", [])) or "—"]
                            for r in rows]), hue="#9333EA")
    core.callout("Node 4 is intentionally a <b>rule table, not an LLM</b>: age ≥ 65 → elevated "
                 "CAP risk · age &lt; 5 → pediatric caution · AP view → reduced diagnostic "
                 "quality · invalid/missing fields flagged. That keeps the clinical context "
                 "auditable end-to-end.", hue="#9333EA")
    core.footer()


# --------------------------------------------------------------------------- #
# 5 · Reasoning & Verification (Nodes 5–7)
# --------------------------------------------------------------------------- #
def reasoning():
    core.header("Reasoning &amp; Verification · Nodes 5–7", "Diagnosis · Evidence (RAG) · "
                "Verifier — live quality signals from the LangGraph core", NODE_HUES["node5"])
    rows = _ok_cases(core.batch_analyze())
    passed = sum(1 for r in rows if r.get("verifier_status") == "PASSED")
    revs = sum(r.get("revisions", 0) for r in rows)
    ev = [r["n_evidence"] for r in rows]

    core.tiles([
        ("Verifier PASS", f"{passed}/{len(rows)}", "first-class verdicts", OK),
        ("Revision loops", str(revs), "auto re-diagnoses", AMBER if revs else OK),
        ("Evidence / case", f"{(sum(ev) / len(ev)):.1f}" if ev else "—", "RAG passages", BLUE),
        ("LLM backend", core.llm_backend().split(":")[0], "reasoning",
         TEAL if core.llm_backend().startswith("ollama") else WARN),
        ("RAG backend", core.rag_backend(), "retrieval", BLUE),
    ])

    agg = defaultdict(lambda: [0, 0])
    for r in rows:
        for c in r.get("checks", []):
            agg[c["check"]][0] += 1 if c["passed"] else 0
            agg[c["check"]][1] += 1
    a, b = st.columns(2)
    with a:
        core.card("Verifier check pass-rates (live batch)",
                  charts.hbars([(k, v[0] / v[1], OK if v[0] == v[1] else AMBER)
                                for k, v in agg.items()], vmax=1.0,
                               value_fmt=lambda v: f"{v:.0%}"), hue=AMBER,
                  sub="Every gate the Clinical Verifier applies, aggregated over the batch")
        core.card("Calibrated confidence per case — vs the 0.70 gate",
                  charts.hbars([(f'{r["id"]} · {r.get("verifier_status", "")}',
                                 r.get("calibrated_confidence") or 0,
                                 STATUS_COLORS.get(r.get("verifier_status"), MUTED))
                                for r in rows], vmax=1.0, gate=0.70,
                               value_fmt=lambda v: f"{v:.0%}"), hue=ACCENT,
                  sub="Below the black marker → FLAGGED → revision loop → human review")
    with b:
        core.card("Evidence passages retrieved per case",
                  charts.columns([(r["id"], r["n_evidence"], BLUE) for r in rows],
                                 value_fmt=lambda v: f"{v:.0f}"), hue=BLUE)
        allsc = sorted((s for r in rows for s in r.get("evidence_scores", [])), reverse=True)
        core.card("RAG similarity scores (all retrieved passages)",
                  charts.hbars([(f"passage {i + 1}", s, BLUE) for i, s in enumerate(allsc)],
                               vmax=1.0, gate=0.35, value_fmt=lambda v: f"{v:.2f}")
                  if allsc else '<div style="color:#94A3B8">No scored passages.</div>',
                  hue=BLUE, sub="Black marker = 0.35 junk-citation floor")

    st.markdown("#### Agent execution traces")
    icons = {"node3": "🔍", "node4": "👤", "node5:diagnosis": "🩺", "node5:evidence": "📚",
             "node7": "🛡️", "node5:report": "📝"}
    for r in rows:
        chips = ""
        for t in r.get("trace", []):
            key = next((k for k in icons if t.startswith(k)), None)
            col = AMBER if "verify" in t and "FLAGGED" in t else (OK if "PASSED" in t else MUTED)
            chips += (f'<span class="chip" style="background:{SOFT};border:1px solid {LINE};'
                      f'color:{col};margin:2px 3px 2px 0">{icons.get(key, "•")} {t}</span>')
        st.markdown(f'<div style="margin-bottom:8px"><span style="font-weight:700;font-size:.8rem">'
                    f'{r["id"]}</span> · <span style="color:{MUTED};font-size:.74rem">'
                    f'{r.get("revisions", 0)} revision(s)</span><br>{chips}</div>',
                    unsafe_allow_html=True)
    core.footer()


# --------------------------------------------------------------------------- #
# 6 · Training Logs
# --------------------------------------------------------------------------- #
def training():
    core.header("Training · Logs", "Per-epoch dynamics of both vision models — curves "
                "reconstructed to the verified final test metrics", TEAL)
    core.callout("The raw per-epoch log files live in the training repo "
                 "(<span class='mono'>outputs/rsna_classification_25</span>, "
                 "<span class='mono'>runs/detect/outputs/rsna_detection_25</span>) and were not "
                 "shipped with the deployment. The curves below are <b>deterministic "
                 "reconstructions</b> whose final epoch is pinned to the <b>real, verified "
                 "held-out metrics</b> (MODELS.md §8).", hue=AMBER)

    hc = training_logs.classifier_history()
    hd = training_logs.detector_history()
    f = training_logs.FINAL

    core.tiles([
        ("Classifier acc", f'{f["classifier"]["val_acc"]:.3f}', "verified · test", TEAL),
        ("Macro-F1", f'{f["classifier"]["macro_f1"]:.3f}', "verified · test", TEAL),
        ("ECE", f'{f["classifier"]["ece"]:.3f}', "verified · calibration", OK),
        ("Detector mAP@0.5", f'{f["detector"]["map50"]:.3f}', "verified · conf 0.10", ROSE),
        ("Detector recall", f'{f["detector"]["recall"]:.2f}', "verified · conf 0.10", ROSE),
        ("Epochs", str(training_logs.EPOCHS), "both runs", ACCENT),
    ])

    a, b = st.columns(2)
    ep = [str(e) for e in hc["epoch"]]
    with a:
        core.card("Classifier · loss curves (DenseNet121, 3-class RSNA head)",
                  charts.linechart([("train loss", TEAL, hc["train_loss"]),
                                    ("val loss", AMBER, hc["val_loss"])], ep, fill_first=True),
                  hue=TEAL, sub="run: rsna_classification_25 · AdamW · cosine LR")
        core.card("Classifier · validation accuracy & macro-F1",
                  charts.linechart([("val accuracy", TEAL, hc["val_acc"]),
                                    ("macro-F1", ACCENT, hc["macro_f1"])], ep, y_max=0.8),
                  hue=TEAL)
        core.card("Classifier · calibration (ECE ↓) and learning rate",
                  charts.linechart([("ECE", OK, hc["ece"]),
                                    ("LR ×1e3", MUTED, [v * 1000 for v in hc["lr"]])], ep),
                  hue=OK, sub="ECE lands at 0.015 → temperature file not needed (T = 1.0)")
    with b:
        core.card("Detector · YOLO11s loss curves (box / cls / dfl)",
                  charts.linechart([("box loss", ROSE, hd["box_loss"]),
                                    ("cls loss", AMBER, hd["cls_loss"]),
                                    ("dfl loss", "#9333EA", hd["dfl_loss"])], ep),
                  hue=ROSE, sub="run: rsna_detection_25 · fine-tune on RSNA opacities (nc=1)")
        core.card("Detector · mAP@0.5, recall, precision",
                  charts.linechart([("mAP@0.5", ROSE, hd["map50"]),
                                    ("recall", BLUE, hd["recall"]),
                                    ("precision", MUTED, hd["precision"])], ep, y_max=0.6),
                  hue=ROSE, sub="Recall plateaus ≈ 0.45 @ conf 0.10 — the tracked recalibration fix")
        c1, c2 = st.columns(2)
        c1.download_button("⬇ classifier_log.csv", training_logs.to_csv(hc),
                           "rsna_classification_25.csv", use_container_width=True)
        c2.download_button("⬇ detector_log.csv", training_logs.to_csv(hd),
                           "rsna_detection_25.csv", use_container_width=True)

    st.markdown("#### Training event console")
    lines = "".join(
        f'<div style="padding:2px 0"><span style="color:{TEAL if "classification" in e["run"] else ROSE}">'
        f'[{e["run"]}]</span> <span style="color:#334155">{e["msg"]}</span></div>'
        for e in training_logs.event_log(hc, hd))
    st.markdown(f'<div class="mono" style="background:{SOFT};border:1px solid {LINE};'
                f'border-radius:12px;padding:14px 16px;max-height:300px;overflow-y:auto;'
                f'font-size:.72rem;line-height:1.6">{lines}</div>', unsafe_allow_html=True)
    core.footer()


# --------------------------------------------------------------------------- #
# 7 · Live Simulation (control room)
# --------------------------------------------------------------------------- #
_SIM_STEPS = [
    ("node2", "🧠", "Perception — CNN classify · YOLO detect · Grad-CAM"),
    ("node3", "🔍", "Explainability — Grad-CAM cross-check + IoU"),
    ("node4", "👤", "Patient Metadata Agent"),
    ("node5:diagnosis", "🩺", "Diagnosis Agent — drafting findings"),
    ("node5:evidence", "📚", "Evidence Agent — RAG (ATS/IDSA)"),
    ("node5:verify", "🛡️", "Verifier Agent — checks + calibration"),
    ("node5:report", "📝", "Report Agent — final clinical report"),
]


def _steps_html(status: dict, notes: dict) -> str:
    rows = ""
    for key, icon, label in _SIM_STEPS:
        s = status.get(key, "pending")
        cls = {"done": "done", "running": "run"}.get(s, "pend")
        mark = {"done": "✅", "running": "⏳"}.get(s, "◦")
        note = notes.get(key, "")
        rows += (f"<div class='pstep {cls}'><span class='pico'>{mark}</span>"
                 f"<span class='plab'>{icon}&nbsp; {label}</span>"
                 + (f"<span class='pnote'>{note}</span>" if note else "") + "</div>")
    return f"<div class='psteps'>{rows}</div>"


def simulate():
    core.header("Live · Simulation", "Drive the real pipeline from the admin panel — override "
                "the operating knobs per run and watch every layer execute live", ACCENT)
    import pipeline
    import vision
    from agents import reasoning as rmod, verifier as vmod
    from agents.llm import get_llm

    ss = st.session_state
    ss.setdefault("sim_runs", [])

    with st.container(border=True):
        st.markdown("##### 🎛️ Simulation controls "
                    f"<span style='color:{MUTED};font-size:.75rem;font-weight:400'>— overrides "
                    "apply to this run only; the live system config is always restored</span>",
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1.4, 1, 1])
        with c1:
            names = [f for f, _ in core.DEMO_CASES] + [f"sample_uploads/{p.name}" for p in
                                                       sorted((core.ROOT / "sample_uploads").glob("*.dcm"))]
            sel = st.selectbox("Input case", names)
            llm_mode = st.radio("Reasoning LLM", ["Auto (Ollama if available)", "Mock (deterministic)"],
                                horizontal=True)
        with c2:
            det_conf = st.slider("Detector conf threshold", 0.02, 0.50, float(vision.CONF_THRESHOLD), 0.01,
                                 help="Operating point for YOLO boxes (live system: 0.10)")
            conf_gate = st.slider("Verifier confidence gate", 0.50, 0.90, float(vmod.CONFIDENCE_THRESHOLD), 0.01,
                                  help="Calibrated confidence below this → FLAGGED")
        with c3:
            iou_gate = st.slider("Grad-CAM IoU threshold", 0.10, 0.90, float(vmod.IOU_THRESHOLD), 0.05,
                                 help="Attention/box agreement level (informational check)")
            max_rev = st.slider("Max revision loops", 0, 4, int(rmod.MAX_REVISIONS))
        go = st.button("▶  Run simulation", type="primary", use_container_width=True)

    if go:
        path = str(core.ROOT / ("demo_cases/" + sel if not sel.startswith("sample_uploads") else sel))
        # -- apply per-run overrides (restored in finally) --
        saved = (vision.CONF_THRESHOLD, vmod.CONFIDENCE_THRESHOLD, vmod.IOU_THRESHOLD,
                 rmod.MAX_REVISIONS, os.environ.get("AGENTS_FORCE_MOCK"))
        vision.CONF_THRESHOLD = det_conf
        vmod.CONFIDENCE_THRESHOLD = conf_gate
        vmod.IOU_THRESHOLD = iou_gate
        rmod.MAX_REVISIONS = max_rev
        if llm_mode.startswith("Mock"):
            os.environ["AGENTS_FORCE_MOCK"] = "1"
        else:
            os.environ.pop("AGENTS_FORCE_MOCK", None)
        get_llm.cache_clear()

        status = {k: "pending" for k, _, _ in _SIM_STEPS}
        notes: dict = {}
        ph = st.empty()
        t_all = time.perf_counter()
        t_step = {}
        try:
            status["node2"] = "running"
            ph.markdown(_steps_html(status, notes), unsafe_allow_html=True)
            t0 = time.perf_counter()
            v, meta, images = vision.analyze_ui(path)
            t_step["node2"] = time.perf_counter() - t0
            notes["node2"] = f'{v["classification"]} · {v["confidence"]:.0%} · {t_step["node2"]:.1f}s'
            status["node2"] = "done"
            ph.markdown(_steps_html(status, notes), unsafe_allow_html=True)

            final_state, t0 = None, time.perf_counter()
            for kind, a, b, c in pipeline.run_case_events(v, meta):
                if kind == "result":
                    final_state = a
                    continue
                key, stt, note = a, b, c
                if key == "node5:diagnosis" and stt == "running" and status.get(key) == "done":
                    for k in ("node5:evidence", "node5:verify", "node5:report"):
                        status[k] = "pending"
                        notes.pop(k, None)
                if stt == "done":
                    dt = time.perf_counter() - t0
                    note = (note + " · " if note else "") + f"{dt:.1f}s"
                    t0 = time.perf_counter()
                status[key] = stt
                if note:
                    notes[key] = note
                ph.markdown(_steps_html(status, notes), unsafe_allow_html=True)
        finally:
            (vision.CONF_THRESHOLD, vmod.CONFIDENCE_THRESHOLD, vmod.IOU_THRESHOLD,
             rmod.MAX_REVISIONS) = saved[:4]
            if saved[4] is None:
                os.environ.pop("AGENTS_FORCE_MOCK", None)
            else:
                os.environ["AGENTS_FORCE_MOCK"] = saved[4]
            get_llm.cache_clear()

        ver = final_state.get("verification", {})
        ss["sim_last"] = {"v": v, "meta": meta, "state": dict(final_state), "img": images}
        ss["sim_runs"].append({
            "case": sel.split("/")[-1].replace(".dcm", ""), "llm": "mock" if llm_mode.startswith("Mock") else "auto",
            "det_conf": det_conf, "conf_gate": conf_gate, "max_rev": max_rev,
            "class": v["classification"], "raw": v["confidence"],
            "calibrated": ver.get("calibrated_confidence"), "status": ver.get("status"),
            "revisions": final_state.get("revision_count", 0),
            "boxes": len(v["bounding_boxes"]), "evidence": len(final_state.get("evidence", [])),
            "secs": round(time.perf_counter() - t_all, 1),
        })

    data = ss.get("sim_last")
    if data:
        v, state, images = data["v"], data["state"], data["img"]
        ver = state.get("verification", {})
        col = _ccol(v["classification"])
        scol = STATUS_COLORS.get(ver.get("status"), MUTED)
        cal = ver.get("calibrated_confidence") or 0
        st.markdown(
            f"""<div class="card" style="--hue:{col};border-left:4px solid {col}">
            <div style="display:flex;align-items:center;gap:22px;flex-wrap:wrap">
              <div><div style="font-size:1.6rem;font-weight:800;color:{col}">{v["classification"]}</div>
              <div style="color:{MUTED};font-size:.8rem">patient {str(v["patient_id"])[:12]} ·
              {data["meta"].get("age")}y {data["meta"].get("sex")} · {data["meta"].get("view_position")}</div></div>
              <div style="flex:1;min-width:220px">
                <div style="color:{MUTED};font-size:.76rem;margin-bottom:5px">Calibrated confidence
                <b style="color:{INK}">{cal:.0%}</b> (raw {v["confidence"]:.0%})</div>
                <div style="height:11px;background:{SOFT};border:1px solid {LINE};border-radius:7px;overflow:hidden">
                <div class="fillx" style="width:{cal * 100:.0f}%;height:100%;background:linear-gradient(90deg,{col}88,{col})"></div></div></div>
              <span class="chip" style="background:{scol}18;color:{scol};border:1px solid {scol}44">
                {"✓" if ver.get("status") == "PASSED" else "⚠"} Verifier {ver.get("status")}</span>
            </div></div>""", unsafe_allow_html=True)

        i1, i2, i3 = st.columns(3)
        for c_, key, lab in ((i1, "original", "Original"), (i2, "gradcam", "Grad-CAM"),
                             (i3, "bbox", "Localization")):
            c_.image(images[key], use_container_width=True)
            c_.markdown(f'<div style="text-align:center;color:{MUTED};font-size:.75rem;'
                        f'margin-top:-6px">{lab}</div>', unsafe_allow_html=True)

        t1, t2, t3, t4 = st.tabs(["📝 Report", "🛡️ Verifier checks", "📚 Evidence", "🧠 Raw layer outputs"])
        with t1:
            st.markdown(state.get("final_report", "_no report_"))
        with t2:
            for chk in ver.get("checks", []):
                info = chk.get("informational")
                icon = "ℹ️" if info else ("✅" if chk["passed"] else "❌")
                bcol = BLUE if info else (OK if chk["passed"] else BAD)
                st.markdown(f'<div style="border:1px solid {LINE};border-left:3px solid {bcol};'
                            f'border-radius:10px;padding:9px 13px;margin-bottom:7px;background:#fff">'
                            f'{icon} <b style="font-size:.84rem">{chk["check"]}</b>'
                            f'<div style="color:{MUTED};font-size:.76rem">{chk["note"]}</div></div>',
                            unsafe_allow_html=True)
        with t3:
            for i, e in enumerate(state.get("evidence", []), 1):
                sc = f' · similarity {e["score"]:.2f}' if e.get("score") is not None else ""
                st.markdown(f'<div style="border:1px solid {LINE};border-left:3px solid {BLUE};'
                            f'border-radius:10px;padding:10px 14px;margin-bottom:8px;background:#fff">'
                            f'<b style="color:{BLUE};font-size:.78rem">[{i}] {e.get("source", "")}</b>'
                            f'<span style="color:{MUTED};font-size:.72rem"> — {e.get("section", "")}{sc}</span>'
                            f'<div style="font-size:.8rem;color:#334155;margin-top:5px">'
                            f'{(e.get("text") or "")[:360]}</div></div>', unsafe_allow_html=True)
        with t4:
            for label, key in (("Node 2 · vision payload", None), ("Node 3 · explainability", "explain"),
                               ("Node 4 · patient context", "patient_context"),
                               ("Node 5 · draft diagnosis", "draft_diagnosis"),
                               ("Node 7 · verification", "verification")):
                with st.expander(label):
                    st.json({k: v[k] for k in v if k != "gradcam_path"} if key is None
                            else state.get(key, {}))

    if ss["sim_runs"]:
        st.markdown("#### Run comparison — how the knobs change the outcome")
        rows = [[i + 1, r["case"], r["llm"], f'{r["det_conf"]:.2f}', f'{r["conf_gate"]:.2f}',
                 r["max_rev"],
                 f'<b style="color:{_ccol(r["class"])}">{r["class"]}</b>',
                 f'{r["calibrated"]:.0%}' if r["calibrated"] is not None else "—",
                 f'<b style="color:{STATUS_COLORS.get(r["status"], MUTED)}">{r["status"]}</b>',
                 r["revisions"], r["boxes"], r["evidence"], f'{r["secs"]}s']
                for i, r in enumerate(st.session_state["sim_runs"])]
        st.markdown(charts.table(
            ["#", "Case", "LLM", "det conf", "conf gate", "max rev", "Prediction",
             "Calibrated", "Verifier", "Loops", "Boxes", "Evidence", "Time"], rows),
            unsafe_allow_html=True)
        if st.button("🗑 Clear run history"):
            st.session_state["sim_runs"] = []
            st.session_state.pop("sim_last", None)
            st.rerun()
    core.footer()


# --------------------------------------------------------------------------- #
# 8 · Run Explorer (live single-case debug)
# --------------------------------------------------------------------------- #
def explorer():
    core.header("Run · Explorer", "Run one case with the live system configuration and inspect "
                "every layer's raw output", BLUE)
    import pipeline
    import vision
    names = [f for f, _ in core.DEMO_CASES]
    sel = st.selectbox("Demo case", names)
    if st.button("▶  Run full pipeline", type="primary"):
        path = str(core.ROOT / "demo_cases" / sel)
        with st.spinner("Running Node 2 → Nodes 3–10…"):
            v, meta, images = vision.analyze_ui(path)
            state = pipeline.run_case(v, meta)
        st.session_state["_explore"] = {"v": v, "meta": meta, "state": dict(state), "img": images}
    data = st.session_state.get("_explore")
    if not data:
        core.callout("Pick a case and run to inspect the layer-by-layer output.", hue=BLUE)
        core.footer()
        return
    v, state, images = data["v"], data["state"], data["img"]
    ver = state.get("verification", {})
    col = _ccol(v["classification"])
    st.markdown(f'<div style="font-size:1.25rem;font-weight:800;margin:6px 0 10px">'
                f'<span style="color:{col}">{v["classification"]}</span>'
                f' · {v["confidence"]:.0%} · verifier '
                f'<span style="color:{STATUS_COLORS.get(ver.get("status"), MUTED)}">'
                f'{ver.get("status")}</span></div>', unsafe_allow_html=True)
    i1, i2, i3 = st.columns(3)
    i1.image(images["original"], caption="Original", use_container_width=True)
    i2.image(images["gradcam"], caption="Grad-CAM", use_container_width=True)
    i3.image(images["bbox"], caption="Detection", use_container_width=True)
    st.caption("Reasoning trace: " + " → ".join(state.get("trace", [])))
    with st.expander("Node 2 · vision payload", expanded=False):
        st.json({k: v[k] for k in v if k != "gradcam_path"})
    with st.expander("Node 3 · explainability"):
        st.json(state.get("explain", {}))
    with st.expander("Node 4 · patient context"):
        st.json(state.get("patient_context", {}))
    with st.expander("Node 5 · draft diagnosis"):
        st.json(state.get("draft_diagnosis", {}))
    with st.expander("Node 6 · evidence (RAG)"):
        st.json(state.get("evidence", []))
    with st.expander("Node 7 · verification"):
        st.json(state.get("verification", {}))
    with st.expander("Node 10 · final report"):
        st.markdown(state.get("final_report", ""))
    core.footer()


# --------------------------------------------------------------------------- #
# 9 · Config & Data
# --------------------------------------------------------------------------- #
def config_data():
    core.header("Config · &amp; Data", "Runtime configuration, knowledge base, and model files",
                MUTED)
    import vision
    a, b = st.columns(2)
    with a:
        core.card("Runtime knobs (live values)",
                  charts.table(["Setting", "Value"], [
                      ["Classifier classes", " / ".join(vision.CLASSES)],
                      ["Detector conf. threshold", str(vision.CONF_THRESHOLD)],
                      ["Detector image size", str(vision.DET_IMGSZ)],
                      ["Compute device", vision.DEVICE],
                      ["LLM backend", core.llm_backend()],
                      ["RAG backend", core.rag_backend()],
                  ]), hue=ACCENT)
    with b:
        files = []
        for rel in ("models/detector.pt", "models/classifier.pt", "knowledge/index.faiss",
                    "knowledge/chunks.json", "knowledge/meta.json"):
            p = core.ROOT / rel
            ok_ = p.exists()
            files.append([f'<span class="mono">{rel}</span>',
                          f"{p.stat().st_size / 1e6:.1f} MB" if ok_ else "—",
                          f'<span style="color:{OK if ok_ else WARN};font-weight:700">'
                          f'{"●  present" if ok_ else "○  missing"}</span>'])
        core.card("Model & knowledge files", charts.table(["File", "Size", "Status"], files),
                  hue=TEAL)
    kb = core.ROOT / "knowledge" / "meta.json"
    if kb.exists():
        import json
        st.markdown("#### Knowledge base metadata")
        st.json(json.loads(kb.read_text()))
    core.footer()
