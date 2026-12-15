from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import tldextract


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

FILES = {
    "original": "phiusiil_clean.csv",
    "legitimate_v1": "legitimate_urls.csv",
    "legitimate_v2": "legitimate_urls_v2.csv",
    "dynamic": "legitimate_dynamic_urls.csv",
    "recent_phishing": "phishing_urls.csv"
}

extract_domain = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)


def get_domain(url):

    try:

        hostname = urlsplit(url).hostname or ""

        result = extract_domain(hostname)

        return (
            result.top_domain_under_public_suffix
            or hostname
        ).lower()

    except ValueError:

        return ""


def valid_url(url):

    try:

        parsed = urlsplit(url)

        return (
            parsed.scheme.lower() in ("http", "https")
            and bool(parsed.hostname)
            and not any(c.isspace() for c in url)
        )

    except ValueError:

        return False


def main():

    print("=" * 60)
    print("COMPLETE DATASET VALIDATION")
    print("=" * 60)

    datasets = []

    for source, filename in FILES.items():

        path = DATA_DIR / filename

        if not path.exists():

            print(f"Missing required file: {filename}")
            return

        df = pd.read_csv(path)

        df["dataset_source"] = source

        print(f"\nDataset: {filename}")
        print(f"Records: {len(df):,}")

        print(
            f"Missing URLs: "
            f"{df['url'].isna().sum()}"
        )

        print(
            f"Missing labels: "
            f"{df['label'].isna().sum()}"
        )

        print(
            f"Invalid labels: "
            f"{(~df['label'].isin([0, 1])).sum()}"
        )

        print(
            f"Internal duplicates: "
            f"{df['url'].duplicated().sum()}"
        )

        datasets.append(df)

    combined = pd.concat(
        datasets,
        ignore_index=True,
        sort=False
    )

    print("\n" + "=" * 60)
    print("COMBINED DATA QUALITY")
    print("=" * 60)

    print(
        f"Total records: {len(combined):,}"
    )

    combined = combined.dropna(
        subset=["url", "label"]
    ).copy()

    combined["url"] = (
        combined["url"].astype(str).str.strip()
    )

    invalid_labels = ~combined["label"].isin([0, 1])

    print(
        f"Invalid label records: "
        f"{invalid_labels.sum():,}"
    )

    combined = combined.loc[
        ~invalid_labels
    ].copy()

    valid_mask = combined["url"].apply(valid_url)

    print(
        f"Invalid URLs: "
        f"{(~valid_mask).sum():,}"
    )

    combined = combined.loc[
        valid_mask
    ].copy()

    print(
        f"Duplicate URL records: "
        f"{combined['url'].duplicated().sum():,}"
    )

    label_counts = combined.groupby(
        "url"
    )["label"].nunique()

    conflicting_urls = label_counts[
        label_counts > 1
    ].index

    print(
        f"Conflicting unique URLs: "
        f"{len(conflicting_urls):,}"
    )

    print("\nLABEL DISTRIBUTION")

    print(
        combined["label"]
        .value_counts()
        .sort_index()
        .rename(index={
            0: "Phishing",
            1: "Legitimate"
        })
        .to_string()
    )

    print("\nSOURCE AND LABEL DISTRIBUTION")

    print(
        pd.crosstab(
            combined["dataset_source"],
            combined["label"]
        ).rename(columns={
            0: "Phishing",
            1: "Legitimate"
        }).to_string()
    )

    print("\nDOMAIN ANALYSIS")

    combined["registered_domain"] = (
        combined["url"].apply(get_domain)
    )

    print(
        f"Total distinct domains or hosts: "
        f"{combined['registered_domain'].nunique():,}"
    )

    print("\nDomains per dataset:")

    print(
        combined.groupby("dataset_source")[
            "registered_domain"
        ].nunique().to_string()
    )

    legitimate_domains = set(
        combined.loc[
            combined["label"] == 1,
            "registered_domain"
        ]
    )

    phishing_domains = set(
        combined.loc[
            combined["label"] == 0,
            "registered_domain"
        ]
    )

    print(
        f"\nDomains shared by both classes: "
        f"{len(legitimate_domains & phishing_domains):,}"
    )

    print("\nRECENT PHISHING EVALUATION ANALYSIS")

    recent = combined[
        combined["dataset_source"] == "recent_phishing"
    ].copy()

    training_candidates = combined[
        combined["dataset_source"] != "recent_phishing"
    ]

    training_domains = set(
        training_candidates["registered_domain"]
    )

    recent_domains = set(
        recent["registered_domain"]
    )

    overlapping_domains = (
        recent_domains & training_domains
    )

    unseen_recent = recent[
        ~recent["registered_domain"].isin(
            training_domains
        )
    ]

    print(
        f"Recent phishing records: {len(recent):,}"
    )

    print(
        f"Recent domains overlapping training candidates: "
        f"{len(overlapping_domains):,}"
    )

    print(
        f"Recent phishing URLs with unseen domains: "
        f"{len(unseen_recent):,}"
    )

    print("\nDYNAMIC URL PROVENANCE")

    dynamic = combined[
        combined["dataset_source"] == "dynamic"
    ]

    print(
        dynamic["source"]
        .value_counts()
        .to_string()
    )

    print("\nURL STRUCTURAL ANALYSIS")

    parsed = combined["url"].apply(urlsplit)

    combined["is_https"] = parsed.apply(
        lambda p: int(p.scheme.lower() == "https")
    )

    combined["has_query"] = parsed.apply(
        lambda p: int(bool(p.query))
    )

    combined["path_length"] = parsed.apply(
        lambda p: len(p.path)
    )

    combined["is_homepage"] = parsed.apply(
        lambda p: int(
            p.path in ("", "/")
            and not p.query
        )
    )

    structural_summary = combined.groupby(
        "label"
    )[
        [
            "is_https",
            "has_query",
            "path_length",
            "is_homepage"
        ]
    ].mean().round(4)

    print(
        structural_summary.rename(index={
            0: "Phishing",
            1: "Legitimate"
        }).to_string()
    )

    print("\nVALIDATION COMPLETED")
    print("No dataset files were modified.")


if __name__ == "__main__":
    main()