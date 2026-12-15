from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import tldextract


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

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


def load_dataset(filename, dataset_source):

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    df["dataset_source"] = dataset_source

    df = df.dropna(
        subset=["url", "label"]
    ).copy()

    df["url"] = (
        df["url"].astype(str).str.strip()
    )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    df = df[
        df["label"].isin([0, 1])
    ].copy()

    df["label"] = df["label"].astype(int)

    df["registered_domain"] = (
        df["url"].apply(get_domain)
    )

    df = df[
        df["registered_domain"] != ""
    ].copy()

    return df


def clean_dataset(df):

    df = df.copy()

    conflicts = df.groupby(
        "url"
    )["label"].nunique()

    conflicting_urls = conflicts[
        conflicts > 1
    ].index

    df = df[
        ~df["url"].isin(conflicting_urls)
    ]

    df = df.drop_duplicates(
        subset=["url"]
    ).reset_index(drop=True)

    return df


def save_dataset(df, filename):

    path = DATA_DIR / filename

    df.to_csv(path, index=False)

    print(f"\nFile: {filename}")
    print(f"Records: {len(df):,}")

    print(
        f"Legitimate: "
        f"{df['label'].eq(1).sum():,}"
    )

    print(
        f"Phishing: "
        f"{df['label'].eq(0).sum():,}"
    )

    print(
        f"Unique domains or hosts: "
        f"{df['registered_domain'].nunique():,}"
    )

    print(f"Saved to: {path}")


def main():

    print("=" * 60)
    print("FINAL DATASET PREPARATION")
    print("=" * 60)

    original = load_dataset(
        "phiusiil_clean.csv",
        "original"
    )

    legitimate_v1 = load_dataset(
        "legitimate_urls.csv",
        "legitimate_v1"
    )

    legitimate_v2 = load_dataset(
        "legitimate_urls_v2.csv",
        "legitimate_v2"
    )

    dynamic = load_dataset(
        "legitimate_dynamic_urls.csv",
        "dynamic"
    )

    recent_phishing = load_dataset(
        "phishing_urls.csv",
        "recent_phishing"
    )

    all_records = pd.concat(
        [
            original,
            legitimate_v1,
            legitimate_v2,
            dynamic,
            recent_phishing
        ],
        ignore_index=True,
        sort=False
    )

    label_counts = all_records.groupby(
        "url"
    )["label"].nunique()

    conflicting_urls = label_counts[
        label_counts > 1
    ].index

    print(
        f"\nGlobal conflicting URLs: "
        f"{len(conflicting_urls):,}"
    )

    if len(conflicting_urls) > 0:

        raise ValueError(
            "Resolve conflicting labels before proceeding."
        )

    base_dataset = pd.concat(
        [
            original,
            legitimate_v1,
            legitimate_v2
        ],
        ignore_index=True,
        sort=False
    )

    base_dataset = clean_dataset(
        base_dataset
    )

    dynamic = clean_dataset(dynamic)

    dynamic = dynamic[
        ~dynamic["url"].isin(
            base_dataset["url"]
        )
    ].reset_index(drop=True)

    candidate_domains = set(
        base_dataset["registered_domain"]
    ) | set(
        dynamic["registered_domain"]
    )

    candidate_urls = set(
        base_dataset["url"]
    ) | set(dynamic["url"])

    recent_phishing = clean_dataset(
        recent_phishing
    )

    recent_phishing = recent_phishing[
        ~recent_phishing["url"].isin(
            candidate_urls
        )
    ].reset_index(drop=True)

    overlap_mask = recent_phishing[
        "registered_domain"
    ].isin(candidate_domains)

    external_phishing = recent_phishing[
        ~overlap_mask
    ].reset_index(drop=True)

    overlapping_phishing = recent_phishing[
        overlap_mask
    ].reset_index(drop=True)

    external_domains = set(
        external_phishing["registered_domain"]
    )

    domain_overlap = (
        external_domains & candidate_domains
    )

    assert not domain_overlap, (
        "External evaluation domain leakage detected."
    )

    assert set(
        base_dataset["url"]
    ).isdisjoint(
        external_phishing["url"]
    )

    assert set(
        dynamic["url"]
    ).isdisjoint(
        external_phishing["url"]
    )

    print("\n" + "=" * 60)
    print("GENERATED DATASETS")
    print("=" * 60)

    save_dataset(
        base_dataset,
        "combined_dataset.csv"
    )

    save_dataset(
        dynamic,
        "augmentation_candidates.csv"
    )

    save_dataset(
        external_phishing,
        "external_phishing_test.csv"
    )

    save_dataset(
        overlapping_phishing,
        "overlapping_phishing_test.csv"
    )

    print("\n" + "=" * 60)
    print("FINAL PREPARATION SUMMARY")
    print("=" * 60)

    print(
        f"Base dataset records: "
        f"{len(base_dataset):,}"
    )

    print(
        f"Optional augmentation records: "
        f"{len(dynamic):,}"
    )

    print(
        f"External phishing test records: "
        f"{len(external_phishing):,}"
    )

    print(
        f"Overlapping phishing test records: "
        f"{len(overlapping_phishing):,}"
    )

    total = (
        len(base_dataset)
        + len(dynamic)
        + len(external_phishing)
        + len(overlapping_phishing)
    )

    print(f"Total preserved records: {total:,}")

    print(
        f"External test domain leakage: "
        f"{len(domain_overlap)}"
    )

    print("\nBASE DATASET SOURCE DISTRIBUTION")

    print(
        base_dataset["dataset_source"]
        .value_counts()
        .to_string()
    )

    print("\nBASE DATASET LABEL DISTRIBUTION")

    print(
        base_dataset["label"]
        .value_counts()
        .sort_index()
        .rename(index={
            0: "Phishing",
            1: "Legitimate"
        })
        .to_string()
    )

    print("\nDATASET PREPARATION COMPLETED")
    print("Original dataset files remain unchanged.")


if __name__ == "__main__":
    main()