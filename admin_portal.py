"""PneumoScan Admin — Poloclub-style monitoring & control portal for the
diagnosis pipeline.

A separate multi-page Streamlit app (does not touch app.py). Monitors every
layer/component with live metrics computed from the real pipeline, visualizes
the training runs, and drives live simulations with per-run knob overrides.

Run:  streamlit run admin_portal.py --server.port 8601
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="PneumoScan Admin", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="expanded")

from admin import core, views  # noqa: E402

core.inject_css()

PAGES = [
    st.Page(views.overview, title="System Overview", icon="🩺", default=True),
    st.Page(views.perception, title="Perception (Node 2)", icon="🧠"),
    st.Page(views.explainability, title="Explainability (Node 3)", icon="🔍"),
    st.Page(views.context, title="Patient Context (Node 4)", icon="👤"),
    st.Page(views.reasoning, title="Reasoning & Verify (5–7)", icon="🛡️"),
    st.Page(views.training, title="Training Logs", icon="📈"),
    st.Page(views.simulate, title="Live Simulation", icon="🎛️"),
    st.Page(views.explorer, title="Run Explorer", icon="🔬"),
    st.Page(views.config_data, title="Config & Data", icon="⚙️"),
]

with st.sidebar:
    st.markdown(
        """<div style="display:flex;gap:12px;align-items:center;padding:4px 2px 2px">
          <span style="font-size:1.6rem">🛰️</span>
          <div><div style="font-weight:800;font-size:1.02rem;letter-spacing:-.01em">
          PneumoScan <span style="color:#7C3AED">Admin</span></div>
          <div style="color:#64748B;font-size:.72rem">pipeline monitoring &amp; operations</div>
          </div></div>""", unsafe_allow_html=True)
    if st.button("↻ Refresh live metrics", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.divider()

st.navigation(PAGES).run()

with st.sidebar:
    st.divider()
    st.caption("Design inspired by Polo Club of Data Science · Georgia Tech")
