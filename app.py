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
        return False, "Please enter or paste a URL above before clicking **Check URL**."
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
    """Render a color-coded Green / Red / Amber verdict card."""
    styles = {
        "Legitimate": {
            "bg": "#ecfdf5",
            "border": "#10b981",
            "text": "#065f46",
            "badge": "LEGITIMATE",
        },
        "Phishing": {
            "bg": "#fef2f2",
            "border": "#ef4444",
            "text": "#991b1b",
            "badge": "PHISHING",
        },
        "Uncertain": {
            "bg": "#fffbeb",
            "border": "#f59e0b",
            "text": "#92400e",
            "badge": "UNCERTAIN",
        },
    }
    st_cfg = styles.get(res.verdict, styles["Uncertain"])

    raw_ml_pct = f"{res.phishing_probability * 100:.1f}%" if res.phishing_probability is not None else "N/A"
    st.markdown(
        f"""
        <div style="
            background-color: {st_cfg['bg']};
