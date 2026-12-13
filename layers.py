"""
Stage 5: Three-layer reliability architecture for phishing URL classification.

Layer 1: Popular-domain allowlist (text file). Matched strictly on the registered
         domain (never a substring), so 'paypal.com.evil.xyz' is NOT allowed.
Layer 2: Optional threat-feed check via:
         - Local OpenPhish feed file (data/openphish_feed.txt), and/or
         - Google Safe Browsing API v4 (env var GOOGLE_SAFE_BROWSING_API_KEY).
         If neither is configured, Layer 2 skips gracefully and reports Disabled.
         Never opens or fetches the URL being checked.
Layer 3: Trained ML model (models/best_model.joblib) with a configurable
         'Uncertain' probability band (default 0.35 to 0.65).
"""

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
    FEATURE_NAMES,
    _safe_parse_url,
    extract_features,
    get_registered_domain,
)

try:
    import shap  # type: ignore

    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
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
    confidence_pct: float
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
            urls.add(cleaned.lower())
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
    elif fname.endswith("_ratio") or fname.endswith("_entropy"):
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
                zip(FEATURE_NAMES, contrib),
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
        importances = np.ones(len(FEATURE_NAMES), dtype=float) / len(FEATURE_NAMES)

    # Prioritize features that are important globally AND informative for this specific URL
    # (hide zero-valued optional red flags like at_count=0 unless needed to reach 5 reasons)
    active_candidates: list[tuple[str, float]] = []
    inactive_candidates: list[tuple[str, float]] = []

    for fname, imp in zip(FEATURE_NAMES, importances):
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

    def predict_url(
        self,
        raw_url: str,
        low_threshold: float = 0.35,
        high_threshold: float = 0.65,
        enable_layer1: bool = True,
        enable_layer2: bool = True,
    ) -> DetectionResult:
        """Analyze a single URL string through Layers 1 -> 2 -> 3 without fetching it."""
        cleaned = raw_url.strip()
        _, hostname, _, _, is_https, _ = _safe_parse_url(cleaned)
        reg_domain = get_registered_domain(hostname)

        feats = extract_features(cleaned)
        X_row = pd.DataFrame([feats], columns=self.feature_names)
        ml_prob = float(self.model.predict_proba(X_row)[0, 1])

        layer_statuses: dict[str, str] = {}

        # --- Layer 1: Registered-domain allowlist (never substring match) ---
        if not enable_layer1:
            layer_statuses["Layer 1 (Allowlist)"] = "Disabled by user"
        elif reg_domain and reg_domain in self.allowlist:
            layer_statuses["Layer 1 (Allowlist)"] = f"MATCHED registered domain '{reg_domain}'"
            layer_statuses["Layer 2 (Threat Feed)"] = "Skipped (decided at Layer 1)"
            layer_statuses["Layer 3 (ML Model)"] = f"Bypassed (raw ML P(phishing) would have been {ml_prob*100:.1f}%)"

            reasons = [
                f"Registered domain '{reg_domain}' exactly matches the trusted popular-domain allowlist",
                f"Extracted hostname is '{hostname}' (checked registered domain, not substring)",
                "Uses HTTPS encryption (is_https = 1)" if is_https else "Note: URL did not explicitly specify https://",
                f"URL length is {int(feats['url_length'])} characters with {int(feats['subdomain_count'])} subdomain(s)",
                f"Raw ML score ({ml_prob*100:.1f}%) is overridden because known domains often have long legitimate paths",
            ]
            return DetectionResult(
                url=cleaned,
                verdict="Legitimate",
                confidence_pct=99.0,
                phishing_probability=ml_prob,
                deciding_layer="Layer 1: Trusted Domain Allowlist",
                registered_domain=reg_domain,
                hostname=hostname,
                layer_statuses=layer_statuses,
                top_reasons=reasons,
                reason_method="Layer 1 Domain Allowlist + URL Structural Summary",
                features=feats,
            )
        else:
            layer_statuses["Layer 1 (Allowlist)"] = (
                f"Not in allowlist (registered domain: '{reg_domain or 'none'}')"
            )

        # --- Layer 2: Optional Threat Feeds (OpenPhish file and/or Google Safe Browsing) ---
        l2_enabled, l2_desc = self.layer2_is_configured()
        if not enable_layer2 or not l2_enabled:
            layer_statuses["Layer 2 (Threat Feed)"] = (
                "Disabled by user" if not enable_layer2 else l2_desc
            )
        else:
            normalized_for_feed = cleaned.lower()
            if normalized_for_feed in self.openphish_urls:
                layer_statuses["Layer 2 (Threat Feed)"] = "MATCHED local OpenPhish feed"
                layer_statuses["Layer 3 (ML Model)"] = f"Bypassed (raw ML P(phishing) = {ml_prob*100:.1f}%)"
                reasons = [
                    "Exact URL appears in the local OpenPhish known-phishing feed",
                    f"Hostname '{hostname}' (registered domain: '{reg_domain or 'IP/unknown'}')",
                    _format_feature_reason("is_https", feats["is_https"]),
                    _format_feature_reason("slash_count", feats["slash_count"]),
                    _format_feature_reason("suspicious_keyword_count", feats["suspicious_keyword_count"]),
                ]
                return DetectionResult(
                    url=cleaned,
                    verdict="Phishing",
                    confidence_pct=99.5,
                    phishing_probability=ml_prob,
                    deciding_layer="Layer 2: Threat Feed (OpenPhish)",
                    registered_domain=reg_domain,
                    hostname=hostname,
                    layer_statuses=layer_statuses,
                    top_reasons=reasons,
                    reason_method="Layer 2 OpenPhish Feed Match",
                    features=feats,
                )

            gsb_status = "OpenPhish checked (no match)" if self.openphish_urls else ""
            if self.gsb_api_key:
                gsb_hit, gsb_msg = check_google_safe_browsing(cleaned, self.gsb_api_key)
                if gsb_hit:
                    layer_statuses["Layer 2 (Threat Feed)"] = f"Google Safe Browsing: {gsb_msg}"
                    layer_statuses["Layer 3 (ML Model)"] = f"Bypassed (raw ML P(phishing) = {ml_prob*100:.1f}%)"
                    reasons = [
                        f"Flagged by Google Safe Browsing API ({gsb_msg})",
                        f"Hostname '{hostname}' (registered domain: '{reg_domain or 'IP/unknown'}')",
                        _format_feature_reason("is_https", feats["is_https"]),
                        _format_feature_reason("slash_count", feats["slash_count"]),
                        _format_feature_reason("suspicious_keyword_count", feats["suspicious_keyword_count"]),
                    ]
                    return DetectionResult(
                        url=cleaned,
                        verdict="Phishing",
                        confidence_pct=99.5,
                        phishing_probability=ml_prob,
                        deciding_layer="Layer 2: Threat Feed (Google Safe Browsing)",
                        registered_domain=reg_domain,
                        hostname=hostname,
                        layer_statuses=layer_statuses,
                        top_reasons=reasons,
                        reason_method="Layer 2 Google Safe Browsing Match",
                        features=feats,
                    )
                gsb_status = f"{gsb_status}; GSB: {gsb_msg}".strip("; ")

            layer_statuses["Layer 2 (Threat Feed)"] = gsb_status or "Checked (no match)"

        # --- Layer 3: ML Model with Uncertain Band ---
        if ml_prob >= high_threshold:
            verdict = "Phishing"
            confidence_pct = ml_prob * 100.0
        elif ml_prob <= low_threshold:
            verdict = "Legitimate"
            confidence_pct = (1.0 - ml_prob) * 100.0
        else:
            verdict = "Uncertain"
            # For Uncertain, express closeness to 50% or show phishing probability clearly
            confidence_pct = max(ml_prob, 1.0 - ml_prob) * 100.0

        layer_statuses["Layer 3 (ML Model)"] = (
            f"Decided '{verdict}' (P(phishing) = {ml_prob*100:.1f}%, "
            f"uncertain zone {low_threshold:.2f}-{high_threshold:.2f})"
        )

        reasons, reason_method = explain_ml_prediction(self.model, self.model_name, X_row, feats, top_k=5)

        return DetectionResult(
            url=cleaned,
            verdict=verdict,
            confidence_pct=round(confidence_pct, 2),
            phishing_probability=ml_prob,
            deciding_layer=f"Layer 3: ML Model ({self.model_name})",
            registered_domain=reg_domain,
            hostname=hostname,
            layer_statuses=layer_statuses,
            top_reasons=reasons,
            reason_method=reason_method,
            features=feats,
        )
