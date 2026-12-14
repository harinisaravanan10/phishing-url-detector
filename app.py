"""
Stage 6: Streamlit Web App for the Phishing URL Detector Prototype.

Run with:
    streamlit run app.py

Safety guarantee:
    This app NEVER opens, fetches, or visits any URL submitted by the user.
    It analyzes URL text only (plus optional Layer 1 allowlist and Layer 2 threat feeds).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from html import escape

import pandas as pd
import streamlit as st

from features import _safe_parse_url
from layers import DetectionResult, PhishingDetectorPipeline


BASE_DIR = Path(__file__).resolve().parent
CHARTS_DIR = BASE_DIR / "charts"
RESULTS_PATH = BASE_DIR / "results.txt"

WHITESPACE_RE = re.compile(r"\s")


st.set_page_config(
    page_title="Phishing URL Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


@st.cache_resource
def get_pipeline() -> PhishingDetectorPipeline:
    """Load the trained model, allowlist, and optional threat feed once per session."""
    return PhishingDetectorPipeline()


def validate_url_input(raw_text: str) -> tuple[bool, str]:
    """
    Validate user-pasted URL text without making any network requests.
    Returns (is_valid, error_message).
    """
    cleaned = raw_text.strip()
    if not cleaned:
        return False, "Please enter or paste a URL above before clicking **Analyze URL**."
    if WHITESPACE_RE.search(cleaned):
        return False, "URLs cannot contain spaces or line breaks. Please paste a single URL (e.g., `https://example.com/login`)."
    if len(cleaned) < 4:
        return False, "Input is too short to be a valid URL. Example: `https://example.com`."

    _, hostname, _, _, _, _ = _safe_parse_url(cleaned)
    if not hostname or ("." not in hostname and hostname != "localhost" and ":" not in hostname):
        return (
            False,
            "That doesn't look like a valid domain or IP address (expected something like `https://example.com` or `example.com/login`).",
        )
    return True, ""


def render_verdict_banner(res: DetectionResult) -> None:
    """Render verdict and raw model score separately."""
    colors = {"Legitimate": "#4ADE80", "Phishing": "#F87171", "Uncertain": "#FBBF24"}
    color = colors.get(res.verdict, "#FBBF24")
    verdict = escape(str(res.verdict))
    with st.container(border=True):
        st.markdown(f'<h2 style="color:{color};margin:0">{verdict}</h2>', unsafe_allow_html=True)
        st.caption(f"Decision source: {res.deciding_layer}")
        if res.phishing_probability is not None:
            score = max(0.0, min(1.0, float(res.phishing_probability)))
            st.markdown("**ML phishing score**")
            st.markdown(f"""
            <div role="img" aria-label="ML phishing score {score:.1%}" style="max-width:340px;margin:auto;text-align:center">
              <svg viewBox="0 0 220 125" width="100%">
                <path d="M20 110 A90 90 0 0 1 200 110" fill="none" stroke="#334155" stroke-width="14" pathLength="100"/>
                <path d="M20 110 A90 90 0 0 1 200 110" fill="none" stroke="#38BDF8" stroke-width="14" pathLength="100" stroke-dasharray="{score*100:.2f} 100"/>
                <text x="110" y="91" text-anchor="middle" fill="#F1F5F9" font-size="32" font-weight="bold">{score:.1%}</text>
                <text x="20" y="124" fill="#94A3B8" font-size="10">0%</text><text x="180" y="124" fill="#94A3B8" font-size="10">100%</text>
              </svg>
            </div>""", unsafe_allow_html=True)
            st.caption("Raw model output, not a verified real-world probability of harm.")
        else:
            st.caption("No ML score available for this decision.")


def main() -> None:
    st.markdown("""<style>
    .block-container {padding-top: 3rem; max-width: 1200px;}
