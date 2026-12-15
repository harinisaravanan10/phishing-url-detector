
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import tldextract

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "phiusiil_clean.csv"
REPORT_PATH = BASE_DIR / "dataset_audit_results.txt"

extract_domain = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)

report = []


def log(message):
    message = str(message)
    print(message)
    report.append(message)


def extract_features(url):
    url = str(url).strip()

    try:
        parsed = urlsplit(
            url if "://" in url else "//" + url
        )

        hostname = parsed.hostname or ""

        if not hostname:
            return None

        domain = extract_domain(hostname)

        registered_domain = (
            domain.top_domain_under_public_suffix
            or hostname
        )

        return {
            "url_length": len(url),
            "hostname_length": len(hostname),
            "path_length": len(parsed.path),
            "query_length": len(parsed.query),
            "slash_count": url.count("/"),
            "path_slash_count": parsed.path.count("/"),
            "dot_count": hostname.count("."),
            "digit_count": sum(c.isdigit() for c in url),
            "hyphen_count": hostname.count("-"),
            "is_https": int(parsed.scheme.lower() == "https"),
            "is_homepage": int(
                parsed.path in ("", "/")
                and not parsed.query
            ),
            "has_query": int(bool(parsed.query)),
            "subdomain_count": (
                len(domain.subdomain.split("."))
                if domain.subdomain else 0
            ),
            "registered_domain": registered_domain
        }

    except (ValueError, UnicodeError):
        return None


def main():
    if not DATA_PATH.exists():
        print("Dataset not found:", DATA_PATH)
        print("Run stage1_data.py first.")
        return

    df = pd.read_csv(DATA_PATH)

    if not {"url", "label"}.issubset(df.columns):
        raise ValueError("Expected url and label columns.")

    log("=" * 60)
    log("PHISHING URL DATASET AUDIT")
    log("=" * 60)

    log(f"\nTotal rows: {len(df):,}")
    log(f"Missing URLs: {df['url'].isna().sum()}")
    log(f"Missing labels: {df['label'].isna().sum()}")

    df = df.dropna(subset=["url", "label"]).copy()
    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"] != ""].reset_index(drop=True)

    log("\n1. CLASS DISTRIBUTION")

    distribution = pd.DataFrame({
        "Count": df["label"].value_counts(),
        "Percentage": (
            df["label"].value_counts(normalize=True) * 100
        ).round(2)
    })

    log(distribution.to_string())

    log("\n2. DUPLICATES AND CONFLICTING LABELS")

    log(f"Duplicate URLs: {df['url'].duplicated().sum()}")

    conflicts = df.groupby("url")["label"].nunique()

    log(f"URLs with conflicting labels: {(conflicts > 1).sum()}")

    log("\n3. EXTRACTING URL FEATURES")

    records = []

    for url, label in zip(df["url"], df["label"]):
        features = extract_features(url)

        if features is not None:
            features["label"] = label
            records.append(features)

    audit = pd.DataFrame(records)

    if audit.empty:
        raise ValueError("No valid URLs available for analysis.")

    log(f"Successfully analyzed: {len(audit):,}")
    log(f"Parsing failures: {len(df) - len(audit):,}")

    log("\n4. AVERAGE FEATURE VALUES BY CLASS")

    numeric_columns = [
        c for c in audit.select_dtypes("number").columns
        if c != "label"
    ]

    means = audit.groupby("label")[numeric_columns].mean()

    log(means.T.round(3).to_string())

    log("\n5. HTTPS USAGE BY CLASS (%)")

    https = pd.crosstab(
        audit["label"],
        audit["is_https"],
        normalize="index"
    ) * 100

    log(https.round(2).to_string())

    log("\n6. HOMEPAGE VS INTERNAL URL (%)")

    homepage = pd.crosstab(
        audit["label"],
        audit["is_homepage"],
        normalize="index"
    ) * 100

    log("0 = Internal URL, 1 = Homepage")
    log(homepage.round(2).to_string())

    log("\n7. SLASH COUNT DISTRIBUTION (%)")

    slashes = pd.crosstab(
        audit["label"],
        audit["slash_count"],
        normalize="index"
    ) * 100

    log(slashes.iloc[:, :15].round(2).to_string())

    log("\n8. PATH LENGTH DISTRIBUTION")

    log(
        audit.groupby("label")["path_length"]
        .describe()
        .round(2)
        .to_string()
    )

    log("\n9. DOMAIN DIVERSITY")

    log(
        audit.groupby("label")["registered_domain"]
        .nunique()
        .to_string()
    )

    domain_counts = audit["registered_domain"].value_counts()

    log(f"Total unique domains: {len(domain_counts):,}")
    log(f"Repeated domains: {(domain_counts > 1).sum():,}")

    shared = audit.groupby("registered_domain")["label"].nunique()

    log(f"Domains appearing in multiple classes: {(shared > 1).sum():,}")

    log("\n10. FEATURE CORRELATION WITH LABEL")

    numeric_labels = pd.to_numeric(
        audit["label"], errors="coerce"
    )

    if numeric_labels.notna().all():
        correlation = (
            audit[numeric_columns]
            .corrwith(numeric_labels)
            .dropna()
        )

        correlation = correlation.reindex(
            correlation.abs().sort_values(
                ascending=False
            ).index
        )

        log(correlation.round(4).to_string())
    else:
        log("Numeric label encoding required for correlation.")

    log("\n11. AUDIT COMPLETED")

    REPORT_PATH.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
