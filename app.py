"""
Stage 6: Streamlit Web App for the Phishing URL Detector Prototype.

Run with:
    streamlit run app.py

Safety guarantee:
    This app NEVER opens, fetches, or visits any URL submitted by the user.
    It analyzes URL text only (plus optional Layer 1 allowlist and Layer 2 threat feeds).
"""

from __future__ import annotations

import json
from urllib.parse import urlsplit
from datetime import datetime
from pathlib import Path
import re
from html import escape

import pandas as pd
import streamlit as st

from url_insights import inspect_url
from features import _safe_parse_url
from layers import DetectionResult, PhishingDetectorPipeline


BASE_DIR = Path(__file__).resolve().parent
CHARTS_DIR = BASE_DIR / "results_v3" / "charts"
RESULTS_PATH = BASE_DIR / "results_v3" / "final_evaluation.json"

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

    try:
        parsed = urlsplit(cleaned if "://" in cleaned else "http://" + cleaned)
        hostname = parsed.hostname
        _ = parsed.port
        if parsed.scheme not in ("http", "https") or "\\" in cleaned:
            return False, "Only HTTP(S) URLs are supported."
    except ValueError:
        return False, "Invalid URL."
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
    verdict = escape({"Legitimate": "Low risk (not verified safe)", "Phishing": "High risk"}.get(res.verdict, res.verdict))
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


def render_url_insights(url: str) -> None:
    try:
        info = inspect_url(url)
    except (ValueError, UnicodeError):
        st.warning("URL anatomy could not parse this address reliably.")
        return
    with st.container(border=True):
        st.subheader("URL Anatomy")
        st.caption("Find the actual domain rather than trusting familiar words in a link.")
        parts = [(info["scheme"] + "://", "#94A3B8")]
        if info["userinfo"]:
            parts.append(("[user info hidden]@", "#FBBF24"))
        if info["subdomain"]:
            parts.append((info["subdomain"] + ".", "#A78BFA"))
        parts.append((info["domain"] or info["host"], "#38BDF8"))
        if info["port"] is not None:
            parts.append((":" + str(info["port"]), "#94A3B8"))
        parts.append((info["path"], "#94A3B8"))
        if info["query"]:
            parts.append(("?[query hidden]", "#94A3B8"))
        if info["fragment"]:
            parts.append(("#[fragment hidden]", "#94A3B8"))
        html = "".join(f'<span style="color:{color}">{escape(value)}</span>' for value, color in parts)
        st.markdown('<div style="overflow-wrap:anywhere;font-family:monospace;font-size:1.1rem">'+html+'</div>', unsafe_allow_html=True)
        st.caption("Purple: subdomain | Cyan: registered domain or host | Grey: other parts")
        st.text("Registered domain: " + (info["domain"] or "Not identified"))
        st.text("Public suffix: " + (info["suffix"] or "Not identified"))
        if info["userinfo"]:
            st.warning("This URL contains user information before the hostname, which can be misleading.")
        if info["ip"]:
            st.info("This address uses an IP rather than a domain name.")
    with st.container(border=True):
        st.subheader("Lookalike Radar")
        match = info["match"]
        if match:
            st.warning(match["technique"])
            st.text("Resembles: " + match["brand"])
            st.caption(f"Domain-label similarity: {match['similarity']:.0%}. This is not a phishing probability.")
        else:
            st.info("No lookalike found in the current brand list.")
        st.caption("Limited offline heuristic check; absence of a match does not establish safety. This does not change the ML verdict.")


def main() -> None:
    st.markdown("""<style>
    .block-container {padding-top: 3rem; max-width: 1200px;}
    </style>""", unsafe_allow_html=True)
    title_col, settings_col, info_col, more_col = st.columns([5, 1.2, 1.3, 0.6])
    with title_col:
        st.title("🛡️ Phishing URL Detector")
        st.caption("Intelligent URL analysis powered by machine learning.")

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
            value=False,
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
            value=(0.35, pipeline.threshold),
            step=0.025
        )

        st.caption(
            f"At or below {low_thresh:.1%}: Low risk | "
            f"{low_thresh:.0%}–{high_thresh:.0%}: Uncertain | "
            f"At or above {high_thresh:.1%}: High risk"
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

    tab_single, tab_batch, tab_charts = st.tabs(
        ["🔍 URL Scanner", "📄 Batch Analysis", "📊 Model Performance"]
    )

    # ------------------------------------------------------------------
    # TAB 1: SINGLE URL CHECK + SESSION HISTORY
    # ------------------------------------------------------------------
    with tab_single:
        with st.container(border=True):
            st.subheader("Check before you click.")
            st.caption("Paste a suspicious link to check for potential phishing threats.")
            url_text = st.text_input(
                "Website URL", key="url_input",
                placeholder="https://example.com/login",
            )
            check_clicked = st.button("Analyze URL", type="primary", use_container_width=True)
            st.caption("Try an example")
            c1, c2, c3 = st.columns(3)
            c1.button("Legitimate example", use_container_width=True,
                      on_click=lambda: st.session_state.update(url_input="https://www.paypal.com/us/home"))
            c2.button("Phishing lookalike", use_container_width=True,
                      on_click=lambda: st.session_state.update(url_input="http://paypal.com.account-verify-alert.xyz/login"))
            c3.button("Ambiguous example", use_container_width=True,
                      on_click=lambda: st.session_state.update(url_input="https://www.local-bakery-shop-demo.org"))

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
                render_url_insights(url_text)

                col_left, col_right = st.columns([3, 2])
                with col_left:
                    st.markdown("#### Model indicators")
                    st.caption(f"Explanation method: **{res.reason_method}**")
                    for i, reason in enumerate(res.top_reasons, start=1):
                        st.markdown(f"**{i}.** {reason}")

                with col_right:
                    st.markdown("#### Decision Layers")
                    for layer_name, status in res.layer_statuses.items():
                        st.markdown(f"- **{layer_name}:** {status}")
                    st.markdown(f"- **Parsed Hostname:** `{res.hostname or 'N/A'}`")
                    st.markdown(f"- **Registered Domain:** `{res.registered_domain or 'N/A'}`")

                with st.expander(f"Inspect all {len(res.features)} extracted URL-text features"):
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
                        "ML Score (%)": round((res.phishing_probability or 0.0) * 100, 1),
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
                                            "ml_phishing_score": None,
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
                                            "ml_phishing_score": round(r.phishing_probability or 0.0, 4),
                                            "deciding_layer": r.deciding_layer,
                                            "top_reason": r.top_reasons[0] if r.top_reasons else "",
                                        }
                                    )
                                if total > 0 and ((idx + 1) % max(1, total // 50) == 0 or idx + 1 == total):
                                    progress.progress((idx + 1) / total)

                            out_df = pd.DataFrame(records)
                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric("Total URLs", len(out_df))
                            m2.metric("Low risk", int((out_df["verdict"] == "Legitimate").sum()))
                            m3.metric("High risk", int((out_df["verdict"] == "Phishing").sum()))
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
        st.subheader("Normalized model evaluation")
        st.caption("Development diagnostic benchmarks, not independent final validation of the layered system.")
        if RESULTS_PATH.exists():
            report = json.loads(RESULTS_PATH.read_text())
            metrics = report["internal_test"]
            cols = st.columns(4)
            for col, key in zip(cols, ["accuracy", "precision", "recall", "f1"]):
                col.metric(key.upper(), f"{metrics[key]:.2%}")
            st.write(f"Internal false-positive rate: {metrics['false_positive_rate']:.2%}")
            st.write(f"External phishing recall: {report['external_phishing_test']['recall']:.2%}")
            st.write("Practical legitimate examples incorrectly flagged: 6/20")
            st.caption("Scores are uncalibrated; these metrics use the binary model threshold, not the layered verdict.")
            with st.expander("Full evaluation report"):
                st.json(report)
        for name in ["confusion_matrix.png", "roc_curve.png"]:
            path = CHARTS_DIR / name
            if path.exists():
                st.image(str(path))


if __name__ == "__main__":
    main()
