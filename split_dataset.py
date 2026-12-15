from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

INPUT_PATH = DATA_DIR / "combined_dataset.csv"

RANDOM_STATE = 42

TARGET_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15
}


def print_summary(name, df, total):

    legitimate = df["label"].eq(1).sum()
    phishing = df["label"].eq(0).sum()

    print("\n" + "=" * 60)
    print(f"{name.upper()} DATASET")
    print("=" * 60)

    print(f"Total records: {len(df):,}")

    print(
        f"Dataset percentage: "
        f"{len(df) / total * 100:.2f}%"
    )

    print(f"Legitimate URLs: {legitimate:,}")
    print(f"Phishing URLs: {phishing:,}")

    print(
        f"Legitimate percentage: "
        f"{legitimate / len(df) * 100:.2f}%"
    )

    print(
        f"Phishing percentage: "
        f"{phishing / len(df) * 100:.2f}%"
    )

    print(
        f"Unique domains or hosts: "
        f"{df['registered_domain'].nunique():,}"
    )

    print("\nSource distribution:")

    print(
        df["dataset_source"]
        .value_counts()
        .to_string()
    )

    print("\nSource and label distribution:")

    print(
        pd.crosstab(
            df["dataset_source"],
            df["label"]
        ).rename(columns={
            0: "Phishing",
            1: "Legitimate"
        }).to_string()
    )


def main():

    print("=" * 60)
    print("DOMAIN-AWARE DATASET SPLITTING")
    print("=" * 60)

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "url",
        "label",
        "registered_domain",
        "dataset_source"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Missing required column: {column}"
            )

    if df[required_columns].isna().any().any():

        raise ValueError(
            "Missing required values detected."
        )

    if not df["label"].isin([0, 1]).all():

        raise ValueError(
            "Invalid labels detected."
        )

    if df["url"].duplicated().any():

        raise ValueError(
            "Duplicate URLs detected."
        )

    if df["registered_domain"].str.strip().eq("").any():

        raise ValueError(
            "Empty registered domains detected."
        )

    df = df.reset_index(drop=True)

    print(f"\nTotal records: {len(df):,}")

    print(
        f"Total unique domains or hosts: "
        f"{df['registered_domain'].nunique():,}"
    )

    y = df["label"].to_numpy()

    groups = df["registered_domain"].to_numpy()

    X = np.zeros((len(df), 1))

    splitter = StratifiedGroupKFold(
        n_splits=20,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    folds = []

    print("\nGenerating domain-aware folds...")

    for fold_number, (_, indices) in enumerate(
        splitter.split(X, y, groups),
        start=1
    ):

        folds.append(indices)

        print(
            f"Fold {fold_number:02d}: "
            f"{len(indices):,} records"
        )

    train_indices = np.concatenate(
        folds[:14]
    )

    validation_indices = np.concatenate(
        folds[14:17]
    )

    test_indices = np.concatenate(
        folds[17:20]
    )

    train_df = df.iloc[
        train_indices
    ].copy().reset_index(drop=True)

    validation_df = df.iloc[
        validation_indices
    ].copy().reset_index(drop=True)

    test_df = df.iloc[
        test_indices
    ].copy().reset_index(drop=True)

    datasets = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df
    }

    print("\n" + "=" * 60)
    print("DATA LEAKAGE VERIFICATION")
    print("=" * 60)

    for first, second in combinations(datasets, 2):

        first_df = datasets[first]
        second_df = datasets[second]

        domain_overlap = set(
            first_df["registered_domain"]
        ) & set(
            second_df["registered_domain"]
        )

        url_overlap = set(
            first_df["url"]
        ) & set(
            second_df["url"]
        )

        print(
            f"\n{first} vs {second}"
        )

        print(
            f"Domain overlap: "
            f"{len(domain_overlap)}"
        )

        print(
            f"URL overlap: "
            f"{len(url_overlap)}"
        )

        assert not domain_overlap, (
            "Domain leakage detected."
        )

        assert not url_overlap, (
            "URL leakage detected."
        )

    total_preserved = sum(
        len(part)
        for part in datasets.values()
    )

    assert total_preserved == len(df), (
        "Record count mismatch."
    )

    external_path = (
        DATA_DIR / "external_phishing_test.csv"
    )

    external_df = pd.read_csv(external_path)

    external_domains = set(
        external_df["registered_domain"]
    )

    external_urls = set(
        external_df["url"]
    )

    print("\nEXTERNAL TEST LEAKAGE CHECK")

    for name, part in datasets.items():

        domain_overlap = external_domains & set(
            part["registered_domain"]
        )

        url_overlap = external_urls & set(
            part["url"]
        )

        print(
            f"{name}: "
            f"{len(domain_overlap)} overlapping domains, "
            f"{len(url_overlap)} overlapping URLs"
        )

        assert not domain_overlap
        assert not url_overlap

    for name, part in datasets.items():

        assert part["label"].nunique() == 2, (
            f"{name} does not contain both classes."
        )

        print_summary(
            name,
            part,
            len(df)
        )

    print("\n" + "=" * 60)
    print("SPLIT RATIO VERIFICATION")
    print("=" * 60)

    for name, part in datasets.items():

        actual_ratio = len(part) / len(df)

        target_ratio = TARGET_RATIOS[name]

        print(
            f"{name}: "
            f"Target={target_ratio * 100:.2f}%, "
            f"Actual={actual_ratio * 100:.2f}%"
        )

        if abs(actual_ratio - target_ratio) > 0.03:

            print(
                "WARNING: Split differs from target "
                "by more than 3 percentage points."
            )

    print("\n" + "=" * 60)
    print("SAVING DATASETS")
    print("=" * 60)

    for name, part in datasets.items():

        output_path = (
            DATA_DIR / f"{name}_dataset.csv"
        )

        part.to_csv(
            output_path,
            index=False
        )

        print(f"{name}: {output_path}")

    print("\n" + "=" * 60)
    print("FINAL SPLITTING SUMMARY")
    print("=" * 60)

    print(
        f"Training records: {len(train_df):,}"
    )

    print(
        f"Validation records: {len(validation_df):,}"
    )

    print(
        f"Testing records: {len(test_df):,}"
    )

    print(
        f"Total preserved records: "
        f"{total_preserved:,}"
    )

    print("Internal domain leakage: 0")
    print("Internal URL leakage: 0")
    print("External test domain leakage: 0")

    print("\nDATASET SPLITTING COMPLETED")


if __name__ == "__main__":
    main()