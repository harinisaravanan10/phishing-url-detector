"""
Stage 4: Honest out-of-sample testing of the raw ML model on 24 hand-picked URLs
(12 legitimate real-world URLs + 12 clearly fake lookalike phishing URLs) NOT in
the PhiUSIIL dataset.

Reports every prediction, overall score, False Positives, and False Negatives openly.

Run with:
    python stage4_honest_test.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import joblib
import pandas as pd

from features import extract_features_df


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
CLEAN_CSV = BASE_DIR / "data" / "phiusiil_clean.csv"
OUT_PATH = BASE_DIR / "honest_test_results.txt"

# 12 real legitimate URLs (mix of homepages and realistic deep URLs with paths/queries)
# 12 invented lookalike phishing URLs (clearly fake domains/patterns)
HAND_PICKED_URLS: list[tuple[str, int]] = [
    # Legitimate (true label = 0)
    ("https://en.wikipedia.org/wiki/Phishing", 0),
    ("https://docs.python.org/3/library/urllib.parse.html", 0),
    ("https://github.com/scikit-learn/scikit-learn", 0),
    ("https://www.amazon.com/dp/B09V3KXJPB", 0),
    ("https://www.nytimes.com/section/technology", 0),
    ("https://scholar.google.com/scholar?q=phishing+url+detection", 0),
    ("https://stackoverflow.com/questions/tagged/python", 0),
    ("https://www.paypal.com/us/home", 0),
    ("https://www.microsoft.com/en-us/security", 0),
    ("https://www.bbc.co.uk/news/technology", 0),
    ("https://www.khanacademy.org/computing/computer-science", 0),
    ("https://www.irs.gov/individuals", 0),
    # Phishing lookalikes (true label = 1)
    ("http://paypal.com.account-verify-alert.xyz/login", 1),
    ("https://apple-id-support.secure-update-check.top/confirm", 1),
    ("http://microsoft-365-password-reset.club/auth/login.php", 1),
    ("http://192.168.45.12/chase/bank/verify.html", 1),
    ("https://amazon.order-refund-9921.online/account/update", 1),
    ("http://netflix-billing-suspended.site/confirm-payment", 1),
    ("http://login-google-security-check.tk/verify?user=123", 1),
    ("https://accounts.google.com@evil-login-portal.xyz/signin", 1),
    ("http://wellsfargo.bank-verify-session.icu/secure/login", 1),
    ("https://dhl-express-parcel-fee.click/track/confirm?id=88421", 1),
    ("http://facebook-copyright-appeal-2026.work/password", 1),
    ("http://dropbox-shared-invoice-doc.pw/login/index.html", 1),
]


def main() -> None:
    if not MODEL_PATH.exists():
        print(f"ERROR: Could not find {MODEL_PATH}. Please run 'python train.py' first.")
        sys.exit(1)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    model_name = bundle["model_name"]
    feature_names = bundle["feature_names"]

    urls = [u for u, _ in HAND_PICKED_URLS]
    y_true = [lbl for _, lbl in HAND_PICKED_URLS]

    # Verify none of these test URLs exist in the training/test dataset
    overlap_count = 0
    if CLEAN_CSV.exists():
        dataset_urls = set(pd.read_csv(CLEAN_CSV, usecols=["url"])["url"].astype(str))
        overlap = [u for u in urls if u in dataset_urls]
        overlap_count = len(overlap)
    else:
        overlap = []

    X = extract_features_df(urls)[feature_names]
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)

    lines: list[str] = []
    lines.append("=" * 84)
    lines.append(f"STAGE 4: HONEST OUT-OF-SAMPLE TEST ({len(urls)} HAND-PICKED URLs)")
    lines.append("=" * 84)
    lines.append(f"Model tested          : {model_name} (raw ML layer only, threshold = 0.50)")
    lines.append(f"Overlap with dataset  : {overlap_count} of {len(urls)} URLs found in phiusiil_clean.csv")
    if overlap:
        lines.append(f"Overlapping URLs      : {overlap}")
    lines.append("")
    lines.append(f"{'#':>2} {'True':<10} {'Pred':<10} {'P(Phish)':>8} {'Status':<7} URL")
    lines.append("-" * 84)

    false_positives: list[tuple[str, float]] = []
    false_negatives: list[tuple[str, float]] = []
    correct = 0

    for idx, (url, true_lbl, pred_lbl, prob) in enumerate(zip(urls, y_true, preds, probs), start=1):
        true_str = "Phishing" if true_lbl == 1 else "Legitimate"
        pred_str = "Phishing" if pred_lbl == 1 else "Legitimate"
        is_ok = true_lbl == int(pred_lbl)
        if is_ok:
            correct += 1
            status = "OK"
        elif true_lbl == 0 and pred_lbl == 1:
            status = "FP"
            false_positives.append((url, float(prob)))
        else:
            status = "FN"
            false_negatives.append((url, float(prob)))

        lines.append(f"{idx:>2} {true_str:<10} {pred_str:<10} {prob*100:>7.1f}% {status:<7} {url}")

    total = len(urls)
    acc = correct / total
    tp = sum(1 for t, p in zip(y_true, preds) if t == 1 and p == 1)
    fp = len(false_positives)
    fn = len(false_negatives)
    tn = sum(1 for t, p in zip(y_true, preds) if t == 0 and p == 0)

    lines.append("")
    lines.append("-" * 84)
    lines.append(f"SUMMARY: {correct}/{total} correct ({acc*100:.1f}% accuracy)")
    lines.append(f"  True Negatives  (Legit -> Legit)   : {tn}")
    lines.append(f"  True Positives  (Phish -> Phish)   : {tp}")
    lines.append(f"  False Positives (Legit -> Phish)   : {fp}")
    lines.append(f"  False Negatives (Phish -> Legit)   : {fn}")
    lines.append("")
    lines.append("FALSE POSITIVES (Legitimate sites wrongly flagged as Phishing):")
    if false_positives:
        for u, p in false_positives:
            lines.append(f"  - [{p*100:5.1f}%] {u}")
    else:
        lines.append("  (None)")

    lines.append("")
    lines.append("FALSE NEGATIVES (Phishing sites missed as Legitimate):")
    if false_negatives:
        for u, p in false_negatives:
            lines.append(f"  - [{p*100:5.1f}%] {u}")
    else:
        lines.append("  (None)")

    lines.append("=" * 84)

    report = "\n".join(lines)
    OUT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved honest test report to: {OUT_PATH}")


if __name__ == "__main__":
    main()
