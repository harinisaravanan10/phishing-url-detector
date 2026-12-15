from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import tldextract


BASE_DIR = Path(__file__).resolve().parent

ORIGINAL_PATH = BASE_DIR / "data" / "phiusiil_clean.csv"
COLLECTED_PATH = BASE_DIR / "data" / "legitimate_urls.csv"
REPORT_PATH = BASE_DIR / "legitimate_validation_results.txt"

extract_domain = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)

report = []


def log(message):
    message = str(message)
    print(message)
    report.append(message)


def get_domain(url):
    try:
        hostname = urlsplit(url).hostname or ""
        return (
            extract_domain(hostname)
            .top_domain_under_public_suffix
        )
    except ValueError:
        return ""


def main():
    original = pd.read_csv(ORIGINAL_PATH)
    collected = pd.read_csv(COLLECTED_PATH)

    log("=" * 60)
    log("LEGITIMATE DATASET VALIDATION")
    log("=" * 60)

    log(f"\nTotal collected URLs: {len(collected):,}")

    log("\n1. DATA QUALITY")

    log(f"Missing URLs: {collected['url'].isna().sum()}")
    log(f"Missing labels: {collected['label'].isna().sum()}")
    log(f"Duplicate URLs: {collected['url'].duplicated().sum()}")
    log(f"Incorrect labels: {(collected['label'] != 1).sum()}")

    collected = collected.dropna(
        subset=["url", "label"]
    ).copy()

    collected["url"] = (
        collected["url"].astype(str).str.strip()
    )

    log("\n2. OVERLAP WITH ORIGINAL DATASET")

    original_legitimate = set(
        original.loc[
            original["label"] == 1, "url"
        ]
    )

    original_phishing = set(
        original.loc[
            original["label"] == 0, "url"
        ]
    )

    legitimate_overlap = collected["url"].isin(
        original_legitimate
    )

    phishing_overlap = collected["url"].isin(
        original_phishing
    )

    log(
        f"Already existing legitimate URLs: "
        f"{legitimate_overlap.sum():,}"
    )

    log(
        f"Conflicting phishing URLs: "
        f"{phishing_overlap.sum():,}"
    )

    log("\n3. DOMAIN VALIDATION")

    collected["registered_domain"] = (
        collected["url"].apply(get_domain)
    )

    mismatch = (
        collected["registered_domain"]
        != collected["source_domain"]
    )

    log(f"Domain mismatches: {mismatch.sum()}")

    log(
        f"Unique registered domains: "
        f"{collected['registered_domain'].nunique()}"
    )

    log("\n4. URL STRUCTURAL DIVERSITY")

    parsed = collected["url"].apply(urlsplit)

    collected["path_length"] = parsed.apply(
        lambda p: len(p.path)
    )

    collected["query_length"] = parsed.apply(
        lambda p: len(p.query)
    )

    collected["path_depth"] = parsed.apply(
        lambda p: len([
            part for part in p.path.split("/")
            if part
        ])
    )

    collected["is_https"] = parsed.apply(
        lambda p: int(p.scheme == "https")
    )

    log(
        f"HTTPS URLs: "
        f"{collected['is_https'].sum():,}"
    )

    log(
        f"HTTP URLs: "
        f"{(collected['is_https'] == 0).sum():,}"
    )

    log(
        f"URLs with query parameters: "
        f"{(collected['query_length'] > 0).sum():,}"
    )

    log("\nPath length statistics:")

    log(
        collected["path_length"]
        .describe()
        .round(2)
        .to_string()
    )

    log("\nPath depth distribution:")

    log(
        collected["path_depth"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    log("\n5. PATH LENGTH CATEGORIES")

    categories = pd.cut(
        collected["path_length"],
        bins=[-1, 0, 20, 50, 100, float("inf")],
        labels=[
            "Empty path",
            "1-20 characters",
            "21-50 characters",
            "51-100 characters",
            "Above 100 characters"
        ]
    )

    log(
        categories.value_counts()
        .sort_index()
        .to_string()
    )

    log("\n6. KEYWORD DIVERSITY")

    keywords = [
        "login",
        "signin",
        "sign-in",
        "account",
        "verify",
        "secure",
        "payment",
        "checkout",
        "password",
        "reset",
        "register",
        "support",
        "search",
        "download"
    ]

    for keyword in keywords:
        count = collected["url"].str.contains(
            keyword,
            case=False,
            regex=False
        ).sum()

        log(f"{keyword:15}: {count:,}")

    log("\n7. DOMAIN OVERLAP")

    original_domains = set(
        original["url"].astype(str).apply(get_domain)
    )

    collected_domains = set(
        collected["registered_domain"]
    )

    log(
        f"Domains already in original dataset: "
        f"{len(original_domains & collected_domains)}"
    )

    log(
        f"New registered domains: "
        f"{len(collected_domains - original_domains)}"
    )

    log("\n8. SAMPLE URL REVIEW")

    samples = collected.sample(
        n=min(15, len(collected)),
        random_state=42
    )

    for url in samples["url"]:
        log(url)

    log("\n9. VALIDATION COMPLETED")

    REPORT_PATH.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()