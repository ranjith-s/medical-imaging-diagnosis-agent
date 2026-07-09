from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from visualization.portal_utils import load_explainer_html, resolve_explainer_html

ROOT = Path(__file__).resolve().parent
HTML_PATH = resolve_explainer_html(ROOT)

st.set_page_config(
    page_title="PneumoScan Architecture Portal",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("PneumoScan Architecture Explainer")
st.caption(
    "A full Transformer-Explainer-style portal for the PneumoScan system. "
    "It shows the entire phased architecture, every layer, and the simulation flow from image input through reasoning, evidence retrieval, verification, and clinician sign-off."
)

col_a, col_b = st.columns(2)
with col_a:
    st.metric("Portal", "Layer-by-layer architecture walkthrough")
with col_b:
    st.metric("Scope", "Vision + reasoning + evidence + verification")

if st.button("Rebuild explainer artifact"):
    result = subprocess.run(
        [sys.executable, "visualization/build_explainer.py"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        st.success("Explainer artifact rebuilt successfully.")
        st.rerun()
    else:
        st.error("Explainer rebuild failed.")
        st.code(result.stderr or result.stdout)

if not HTML_PATH.exists():
    st.error("The explainer artifact is missing. Rebuild it to enable the portal.")
    st.stop()

st.markdown(
    "The portal below mirrors the Transformer Explainer experience for PneumoScan, with the full architecture, per-layer detail, and animated simulation steps."
)

html = load_explainer_html(ROOT)
components.html(html, height=4300, scrolling=True)
