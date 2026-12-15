from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd

from features import (
    FEATURE_DESCRIPTIONS,
    _safe_parse_url,
)

from features_v3 import extract_features
from features_v2 import get_domain_parts, parse_url

def get_registered_domain(host):
    return get_domain_parts(host)[0]

try:
    import shap  # type: ignore

    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "F_normalized.joblib"
DEFAULT_ALLOWLIST_PATH = BASE_DIR / "data" / "allowlist.txt"
DEFAULT_OPENPHISH_PATH = BASE_DIR / "data" / "openphish_feed.txt"

BINARY_RISK_FLAGS = frozenset(
    {
        "has_ip_host",
        "is_abused_tld",
        "is_shortener",
        "has_port",
        "has_double_slash_in_path",
        "has_punycode",
        "brand_in_non_brand_url",
    }
)


@dataclass
class DetectionResult:
    url: str
    verdict: str  # "Legitimate", "Phishing", or "Uncertain"
    confidence_pct: float | None
    phishing_probability: float | None
    deciding_layer: str
    registered_domain: str
    hostname: str
    layer_statuses: dict[str, str]
    top_reasons: list[str]
    reason_method: str
    features: dict[str, float]


def load_allowlist(path: Path = DEFAULT_ALLOWLIST_PATH) -> set[str]:
    """Load trusted registered domains from a text file (ignores comments/blanks)."""
    if not path.exists():
        return set()
    domains: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip().lower()
        if not cleaned or cleaned.startswith("#"):
            continue
        # Normalize in case someone wrote 'www.example.com'
        reg = get_registered_domain(cleaned) or cleaned
        domains.add(reg)
    return domains


def load_openphish_feed(path: Path = DEFAULT_OPENPHISH_PATH) -> set[str]:
    """Load a locally saved OpenPhish feed file (one URL per line), if present."""
    if not path.exists():
        return set()
    urls: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        cleaned = line.strip()
        if cleaned and not cleaned.startswith("#"):
            urls.add(cleaned)
    return urls


def check_google_safe_browsing(url: str, api_key: str, timeout: float = 3.0) -> tuple[bool, str]:
    """
    Query Google Safe Browsing v4 Lookup API (never fetches the target URL itself).
    Returns (is_threat_match, status_message).
    """
    endpoint = f"https://safebrowsing.googleapis.com/v4/threatMatches:find?key={api_key}"
    payload = {
        "client": {"clientId": "phishing-url-detector-demo", "clientVersion": "1.0"},
        "threatInfo": {
            "threatTypes": ["MALWARE", "SOCIAL_ENGINEERING", "UNWANTED_SOFTWARE", "POTENTIALLY_HARMFUL_APPLICATION"],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": url}],
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = Request(endpoint, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            matches = body.get("matches", [])
            if matches:
                threat_type = matches[0].get("threatType", "SOCIAL_ENGINEERING")
                return True, f"Matched threat ({threat_type})"
            return False, "Checked (no match)"
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        return False, f"Unavailable ({type(exc).__name__})"


def _format_feature_reason(fname: str, val: float, direction_hint: str = "") -> str:
    """Turn a feature name and numeric value into a plain-English reason string."""
    desc = FEATURE_DESCRIPTIONS.get(fname, fname)
    if fname == "is_https":
        text = "Uses HTTPS encryption (is_https = 1)" if val == 1.0 else "Does NOT use HTTPS (is_https = 0)"
    elif fname in BINARY_RISK_FLAGS:
        text = f"{desc} ({fname} = {int(val)})"
    elif fname.endswith("_ratio") or fname.endswith("_entropy") or fname == "brand_similarity_score":
        text = f"{desc}: {val:.2f} ({fname})"
    else:
        text = f"{desc}: {int(round(val))} ({fname})"

    if direction_hint:
        return f"{text} — {direction_hint}"
    return text


def explain_ml_prediction(
    model: Any,
    model_name: str,
    X_row: pd.DataFrame,
    feats: dict[str, float],
    top_k: int = 5,
) -> tuple[list[str], str]:
    """
    Generate top-K explanations for an ML prediction.
    Uses SHAP TreeExplainer if 'shap' is installed cleanly, otherwise falls back
    to XGBoost feature importances combined with the URL's actual feature values.
    """
    if HAS_SHAP and shap is not None:
        try:
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_row)
            if isinstance(shap_vals, list):
                contrib = np.asarray(shap_vals[-1][0], dtype=float)
            else:
                arr = np.asarray(shap_vals, dtype=float)
                contrib = arr[0] if arr.ndim == 2 else arr[0, :, -1]

            ranked = sorted(
                zip(X_row.columns, contrib),
                key=lambda x: abs(x[1]),
                reverse=True,
            )[:top_k]
            reasons = []
            for fname, sval in ranked:
                hint = "pushes toward Phishing" if sval > 0 else "pushes toward Legitimate"
                reasons.append(_format_feature_reason(fname, feats[fname], f"{hint} (SHAP {sval:+.2f})"))
            return reasons, "SHAP (TreeExplainer)"
        except Exception:
            pass  # Fall back cleanly to model importance + feature values

    # Fallback: model feature importance + actual feature values on this URL
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "named_steps") and hasattr(model.named_steps["clf"], "coef_"):
        importances = np.abs(model.named_steps["clf"].coef_[0])
    else:
        importances = np.ones(len(X_row.columns), dtype=float) / len(X_row.columns)

    # Prioritize features that are important globally AND informative for this specific URL
    # (hide zero-valued optional red flags like at_count=0 unless needed to reach 5 reasons)
    active_candidates: list[tuple[str, float]] = []
    inactive_candidates: list[tuple[str, float]] = []

    for fname, imp in zip(X_row.columns, importances):
        val = feats[fname]
        is_inactive_zero_flag = (
            fname in BINARY_RISK_FLAGS
            or fname in ("at_count", "question_count", "ampersand_count", "equals_count", "percent_count", "suspicious_keyword_count")
        ) and val == 0.0
        if is_inactive_zero_flag:
            inactive_candidates.append((fname, float(imp)))
        else:
            active_candidates.append((fname, float(imp)))

    active_candidates.sort(key=lambda x: x[1], reverse=True)
    inactive_candidates.sort(key=lambda x: x[1], reverse=True)
    selected = (active_candidates + inactive_candidates)[:top_k]

    reasons = [
        _format_feature_reason(fname, feats[fname], f"model weight {imp:.3f}")
        for fname, imp in selected
    ]
    return reasons, f"{model_name} Feature Importance + Feature Values"


class PhishingDetectorPipeline:
    """Three-layer phishing URL detector (Allowlist -> Optional Threat Feed -> ML Model)."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        allowlist_path: Path = DEFAULT_ALLOWLIST_PATH,
        openphish_path: Path = DEFAULT_OPENPHISH_PATH,
        gsb_api_key: str | None = None,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Trained model not found at {model_path}. Run 'python train.py' first.")

        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.model_name: str = bundle["model_name"]
        self.feature_names: list[str] = list(bundle["feature_names"])

        self.threshold = float(bundle["threshold"])
        if bundle.get("feature_version") != "v3" or list(self.model.classes_) != [0, 1]:
            raise ValueError("Unexpected model metadata")

        self.allowlist: set[str] = load_allowlist(allowlist_path)
        self.openphish_urls: set[str] = load_openphish_feed(openphish_path)
        self.openphish_path = openphish_path
        self.gsb_api_key = gsb_api_key if gsb_api_key is not None else os.environ.get("GOOGLE_SAFE_BROWSING_API_KEY", "").strip()

    def layer2_is_configured(self) -> tuple[bool, str]:
        """Describe whether Layer 2 threat feeds are active or disabled."""
        active_sources = []
        if self.openphish_urls:
            active_sources.append(f"Local OpenPhish ({len(self.openphish_urls):,} URLs)")
        if self.gsb_api_key:
            active_sources.append("Google Safe Browsing API")
        if active_sources:
            return True, " + ".join(active_sources)
        return False, "Disabled (no GOOGLE_SAFE_BROWSING_API_KEY or data/openphish_feed.txt)"

    def predict_url(self, raw_url: str, low_threshold: float = 0.35,
                    high_threshold: float | None = None, enable_layer1: bool = True,
                    enable_layer2: bool = False) -> DetectionResult:
        cleaned = raw_url.strip()
        high_threshold = self.threshold if high_threshold is None else high_threshold
        if not 0 <= low_threshold < high_threshold <= 1:
            raise ValueError("Invalid thresholds")
        parts, hostname = parse_url(cleaned)
        if parts.scheme not in ("http", "https") or not hostname:
            raise ValueError("Expected HTTP(S) URL")
        reg_domain = get_registered_domain(hostname)
        feats = extract_features(cleaned)
        X_row = pd.DataFrame([feats], columns=self.feature_names).astype("float32")
        if not np.isfinite(X_row.to_numpy()).all():
            raise ValueError("Invalid model features")
        score = float(self.model.predict_proba(X_row)[0, 1])
        trusted = bool(enable_layer1 and reg_domain and reg_domain in self.allowlist)
        statuses = {"Layer 1 (Allowlist)": "Trusted domain context (not a safety guarantee)" if trusted else "No match" if enable_layer1 else "Disabled"}
        configured, description = self.layer2_is_configured()
        hit = False
        if not enable_layer2 or not configured:
            statuses["Layer 2 (Threat Feed)"] = "Disabled by user" if not enable_layer2 else description
        else:
            hit = cleaned in self.openphish_urls
            message = "Local feed match" if hit else "Local feed: no match" if self.openphish_urls else "No local feed"
            if not hit and self.gsb_api_key:
                hit, status = check_google_safe_browsing(cleaned, self.gsb_api_key)
                message += "; Google Safe Browsing: " + status
            statuses["Layer 2 (Threat Feed)"] = message
        reasons, method = explain_ml_prediction(self.model, self.model_name, X_row, feats)
        source = "Layer 3: ML Model"
        if hit:
            verdict = "Phishing"
            source = "Layer 2: Threat Feed"
            reasons.insert(0, "URL matched a configured threat intelligence source.")
        elif score >= high_threshold:
            verdict = "Uncertain" if trusted else "Phishing"
            if trusted:
                source = "Conflicting domain and ML evidence"
                reasons.insert(0, "Trusted domain conflicts with high ML score; verify the specific page.")
        elif score <= low_threshold:
            verdict = "Legitimate"
        else:
            verdict = "Uncertain"
        statuses["Layer 3 (ML Model)"] = f"Raw score {score:.1%}; thresholds {low_threshold:.3f}, {high_threshold:.3f}"
        return DetectionResult(cleaned, verdict, None, score, source, reg_domain, hostname, statuses, reasons, method, feats)
