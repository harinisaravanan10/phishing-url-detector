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
            border-left: 8px solid {st_cfg['border']};
            border-radius: 8px;
            padding: 18px 22px;
            margin: 12px 0;
            color: {st_cfg['text']};
        ">
            <div style="font-size: 1.5rem; font-weight: 700; margin-bottom: 6px;">
                Verdict: {st_cfg['badge']}
            </div>
            <div style="font-size: 1.05rem;">
                <strong>Confidence:</strong> {res.confidence_pct:.1f}%
                &nbsp;|&nbsp;
                <strong>Deciding Layer:</strong> {res.deciding_layer}
                &nbsp;|&nbsp;
                <strong>Raw ML Phishing Prob:</strong> {raw_ml_pct}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    spacer_col, settings_col, info_col, more_col = st.columns([5, 1.4, 1.4, 0.7])

    with info_col:
        with st.popover("ⓘ Safety note"):
            st.markdown("**About this tool**")

            st.caption(
                "We analyze links without opening the websites. "
                "Results may not always be correct. "
                "Always verify unfamiliar links before sharing "
                "personal information."
            )

            st.caption(
                "If external threat checks are enabled, "
                "URLs may be shared with the security provider."
            )

    try:
        pipeline = get_pipeline()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    # Initialize session history and URL input state
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "url_input" not in st.session_state:
        st.session_state["url_input"] = ""

    # Advanced Settings
    with settings_col.popover("⚙️ Settings"):

        st.markdown("### Detection Settings")

        enable_l1 = st.checkbox(
            "Enable trusted domain checking",
            value=True
        )

        st.caption(
            f"{len(pipeline.allowlist)} trusted domains available."
        )

        l2_enabled, l2_status_text = pipeline.layer2_is_configured()

        enable_l2 = st.checkbox(
            "Enable external threat checking",
            value=l2_enabled,
            disabled=not l2_enabled
        )

        if l2_enabled:
            st.caption("External threat checking is available.")
        else:
            st.caption("External threat checking is unavailable.")

        st.divider()

        st.markdown("### Detection Sensitivity")

        low_thresh, high_thresh = st.slider(
            "Uncertainty range",
            min_value=0.10,
            max_value=0.90,
            value=(0.35, 0.65),
            step=0.05
        )

        st.caption(
            f"Below {low_thresh:.0%}: Legitimate | "
            f"{low_thresh:.0%}–{high_thresh:.0%}: Uncertain | "
            f"Above {high_thresh:.0%}: Phishing"
        )

        st.caption(
            "Recommended: Keep the default settings."
        )

        st.divider()

        st.markdown("### Model Information")

        st.caption(f"ML Model: {pipeline.model_name}")
        st.caption("Analysis method: URL text analysis")

    with more_col:
        with st.popover("⋮"):
            st.markdown("**More options**")
            st.caption("Share the application by copying this link:")
            st.code("https://phishing-url-detector-demo1.streamlit.app/", language=None)
            st.link_button("GitHub repository", "https://github.com/harinisaravanan10/phishing-url-detector")
            st.link_button("Star repository on GitHub", "https://github.com/harinisaravanan10/phishing-url-detector")

    st.title("🛡️ Phishing URL Detector")
    st.caption("Intelligent URL analysis powered by machine learning.")

    tab_single, tab_batch, tab_charts = st.tabs(
        ["🔍 URL Scanner", "📄 Batch Analysis", "📊 Model Performance"]
    )

    # ------------------------------------------------------------------
    # TAB 1: SINGLE URL CHECK + SESSION HISTORY
    # ------------------------------------------------------------------
    with tab_single:
        st.subheader("Check a Single URL")

        # Quick demo preset buttons
        c1, c2, c3, c4 = st.columns([1, 1, 1, 2])
        if c1.button("Try Legitimate URL"):
            st.session_state["url_input"] = "https://www.paypal.com/us/home"
        if c2.button("Try Phishing Lookalike"):
            st.session_state["url_input"] = "http://paypal.com.account-verify-alert.xyz/login"
        if c3.button("Try Ambiguous URL"):
            st.session_state["url_input"] = "https://www.local-bakery-shop-demo.org"

        url_text = st.text_input(
            "Paste a URL here (never opened or visited):",
            key="url_input",
            placeholder="https://example.com/login",
        )

        check_clicked = st.button("Check URL", type="primary")

        if check_clicked:
            is_valid, err_msg = validate_url_input(url_text)
            if not is_valid:
                st.info(err_msg)
            else:
                res = pipeline.predict_url(
                    url_text,
                    low_threshold=low_thresh,
                    high_threshold=high_thresh,
                    enable_layer1=enable_l1,
                    enable_layer2=enable_l2,
                )
                render_verdict_banner(res)

                col_left, col_right = st.columns([3, 2])
                with col_left:
                    st.markdown("#### Top 5 Reasons Behind the Decision")
                    st.caption(f"Explanation method: **{res.reason_method}**")
                    for i, reason in enumerate(res.top_reasons, start=1):
                        st.markdown(f"**{i}.** {reason}")

                with col_right:
                    st.markdown("#### Decision Layers")
                    for layer_name, status in res.layer_statuses.items():
                        st.markdown(f"- **{layer_name}:** {status}")
                    st.markdown(f"- **Parsed Hostname:** `{res.hostname or 'N/A'}`")
                    st.markdown(f"- **Registered Domain:** `{res.registered_domain or 'N/A'}`")

                with st.expander("Inspect all 35 extracted URL-text features"):
                    feat_df = pd.DataFrame(
                        [{"Feature": k, "Value": v} for k, v in res.features.items()]
                    )
                    st.dataframe(feat_df, width="stretch", hide_index=True)

                # Save to session history (newest first)
                st.session_state["history"].insert(
                    0,
                    {
                        "Time": datetime.now().strftime("%H:%M:%S"),
                        "URL": res.url,
                        "Verdict": res.verdict,
                        "Confidence (%)": round(res.confidence_pct, 1),
                        "ML Phish Prob (%)": round((res.phishing_probability or 0.0) * 100, 1),
                        "Deciding Layer": res.deciding_layer,
                    },
                )

        # Session History Table
        st.divider()
        hist_col1, hist_col2 = st.columns([4, 1])
        hist_col1.subheader("Session History")
        if st.session_state["history"]:
            if hist_col2.button("Clear History"):
                st.session_state["history"] = []
                st.rerun()
            hist_df = pd.DataFrame(st.session_state["history"])
            st.dataframe(hist_df,width="stretch", hide_index=True)
        else:
            st.caption("No URLs checked in this session yet.")

    # ------------------------------------------------------------------
    # TAB 2: BATCH CSV CHECK
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch URL Check (Upload CSV)")
        st.write("Upload a `.csv` file that has a column named **`url`**. You can download all predictions as a new CSV.")

        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
            except Exception as exc:
                st.error(f"Could not read the uploaded CSV file: {exc}")
                batch_df = None

            if batch_df is not None:
                if batch_df.empty:
                    st.warning("The uploaded CSV file is empty.")
                else:
                    # Case-insensitive lookup for 'url' column
                    url_cols = [c for c in batch_df.columns if str(c).strip().lower() == "url"]
                    if not url_cols:
                        st.error(
                            f"Your CSV must contain a column named `'url'`. "
                            f"Columns found: {list(batch_df.columns)}"
                        )
                    else:
                        url_col = url_cols[0]
                        st.info(f"Loaded **{len(batch_df):,}** rows using column `'{url_col}'`.")

                        if st.button("Run Batch Prediction", type="primary"):
                            progress = st.progress(0)
                            records = []
                            total = len(batch_df)

                            for idx, raw_val in enumerate(batch_df[url_col].tolist()):
                                url_str = "" if pd.isna(raw_val) else str(raw_val).strip()
                                valid, err = validate_url_input(url_str)
                                if not valid:
                                    records.append(
                                        {
                                            "url": url_str,
                                            "verdict": "Invalid Input",
                                            "confidence_pct": 0.0,
                                            "ml_phishing_prob": None,
                                            "deciding_layer": "Input Validation",
                                            "top_reason": err,
                                        }
                                    )
                                else:
                                    r = pipeline.predict_url(
                                        url_str,
                                        low_threshold=low_thresh,
                                        high_threshold=high_thresh,
                                        enable_layer1=enable_l1,
                                        enable_layer2=enable_l2,
                                    )
                                    records.append(
                                        {
                                            "url": r.url,
                                            "verdict": r.verdict,
                                            "confidence_pct": round(r.confidence_pct, 2),
                                            "ml_phishing_prob": round(r.phishing_probability or 0.0, 4),
                                            "deciding_layer": r.deciding_layer,
                                            "top_reason": r.top_reasons[0] if r.top_reasons else "",
                                        }
                                    )
                                if total > 0 and ((idx + 1) % max(1, total // 50) == 0 or idx + 1 == total):
                                    progress.progress((idx + 1) / total)

                            out_df = pd.DataFrame(records)
                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric("Total URLs", len(out_df))
                            m2.metric("Legitimate", int((out_df["verdict"] == "Legitimate").sum()))
                            m3.metric("Phishing", int((out_df["verdict"] == "Phishing").sum()))
                            m4.metric("Uncertain / Invalid", int(out_df["verdict"].isin(["Uncertain", "Invalid Input"]).sum()))

                            st.dataframe(out_df, width="stretch", hide_index=True)

                            csv_bytes = out_df.to_csv(index=False).encode("utf-8")
                            st.download_button(
                                label="Download Predictions CSV",
                                data=csv_bytes,
                                file_name="phishing_predictions.csv",
                                mime="text/csv",
                            )

    # ------------------------------------------------------------------
    # TAB 3: MODEL METRICS & CHARTS
    # ------------------------------------------------------------------
    with tab_charts:
        st.subheader("Model Evaluation & Charts (from Stage 3 Training)")
        if RESULTS_PATH.exists():
            with st.expander("View full training report (results.txt)", expanded=False):
                st.code(RESULTS_PATH.read_text(encoding="utf-8"), language="text")

        chart_files = [
            ("ROC Curves (Test Set)", CHARTS_DIR / "roc_curves.png"),
            ("Best Model Confusion Matrix", CHARTS_DIR / "confusion_matrix_best.png"),
            ("All Models Confusion Matrices", CHARTS_DIR / "confusion_matrices_all.png"),
            ("Top 15 Feature Importances", CHARTS_DIR / "feature_importance.png"),
        ]
        cols = st.columns(2)
        for idx, (title, path) in enumerate(chart_files):
            if path.exists():
                cols[idx % 2].image(str(path), caption=title, width="stretch")


if __name__ == "__main__":
    main()
