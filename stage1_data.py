"""
Stage 1: Load, inspect, verify labels, and deduplicate the PhiUSIIL Phishing URL dataset (UCI ID 967).

Run with:
    python stage1_data.py
"""

from pathlib import Path
import sys
import pandas as pd

try:
    from ucimlrepo import fetch_ucirepo
except ImportError:
    print("ERROR: 'ucimlrepo' is not installed. Run: pip install ucimlrepo")
    sys.exit(1)


DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_CSV = DATA_DIR / "phiusiil_clean.csv"


def load_uci_dataframe() -> tuple[pd.DataFrame, str, str]:
    """Fetch UCI dataset 967 and return (dataframe, url_col_name, label_col_name)."""
    print("Fetching PhiUSIIL Phishing URL dataset (UCI ID 967)...")
    dataset = fetch_ucirepo(id=967)

    # Show metadata and where columns live
    print("\n--- Dataset Metadata ---")
    print(f"Name: {dataset.metadata.get('name', 'Unknown')}")
    print(f"Num instances (metadata): {dataset.metadata.get('num_instances', 'Unknown')}")

    features = dataset.data.features
    targets = dataset.data.targets
    ids = dataset.data.ids
    original = dataset.data.original

    print("\n--- Raw ucimlrepo Shapes ---")
    print("features:", None if features is None else features.shape)
    print("targets :", None if targets is None else targets.shape)
    print("ids     :", None if ids is None else ids.shape)
    print("original:", None if original is None else original.shape)

    if original is not None and not original.empty:
        df = original.copy()
    else:
        parts = [p for p in (ids, features, targets) if p is not None and not p.empty]
        df = pd.concat(parts, axis=1)

    print(f"\nCombined DataFrame shape: {df.shape}")
    print("Columns:", list(df.columns))

    # Locate the URL column (case-insensitive)
    url_candidates = [c for c in df.columns if c.strip().lower() == "url"]
    if not url_candidates:
        raise ValueError(f"Could not find a 'URL' column in: {list(df.columns)}")
    url_col = url_candidates[0]

    # Locate the label column from targets if available
    if targets is not None and len(targets.columns) > 0:
        label_col = targets.columns[0]
    else:
        label_candidates = [c for c in df.columns if c.strip().lower() in ("label", "target", "class", "phishing")]
        if not label_candidates:
            raise ValueError(f"Could not find a label column in: {list(df.columns)}")
        label_col = label_candidates[0]

    print(f"Detected URL column  : '{url_col}'")
    print(f"Detected label column: '{label_col}'")

    if dataset.variables is not None:
        print("\n--- Variable Info (first 15 rows) ---")
        print(dataset.variables[["name", "role", "type", "description"]].head(15).to_string(index=False))

    return df, url_col, label_col


def main() -> None:
    df, url_col, label_col = load_uci_dataframe()

    # Keep only URL and label so we never accidentally leak UCI's HTML/network columns into training
    clean_df = df[[url_col, label_col]].copy()
    clean_df.columns = ["url", "label"]

    total_rows = len(clean_df)
    print(f"\n--- Cleaning & Deduplication ---")
    print(f"Total rows loaded          : {total_rows:,}")

    # Drop missing or blank URLs/labels
    clean_df["url"] = clean_df["url"].astype(str).str.strip()
    invalid_mask = clean_df["url"].isin(["", "nan", "None", "NaN"]) | clean_df["label"].isna()
    invalid_count = int(invalid_mask.sum())
    if invalid_count > 0:
        clean_df = clean_df[~invalid_mask].copy()
    print(f"Missing/blank rows removed : {invalid_count:,}")

    print("\nClass counts BEFORE duplicate removal:")
    print(clean_df["label"].value_counts().sort_index().to_string())

    # Remove duplicate URLs before any train/test split
    before_dedup = len(clean_df)
    clean_df = clean_df.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    after_dedup = len(clean_df)
    duplicates_removed = before_dedup - after_dedup

    print(f"\nDuplicate URLs removed     : {duplicates_removed:,}")
    print(f"Unique URLs remaining      : {after_dedup:,}")

    print("\nClass counts AFTER duplicate removal:")
    counts = clean_df["label"].value_counts().sort_index()
    for val, cnt in counts.items():
        pct = 100.0 * cnt / after_dedup
        print(f"  label == {val}: {cnt:,} ({pct:.2f}%)")

    # Show sample URLs per label so we can VERIFY with our own eyes what 0 vs 1 means
    print("\n--- Sample URLs by Label (Verify Which Class Is Phishing vs Legitimate) ---")
    for val in sorted(clean_df["label"].unique()):
        subset = clean_df[clean_df["label"] == val]
        sample_n = min(12, len(subset))
        samples = subset["url"].sample(n=sample_n, random_state=42).tolist()
        print(f"\nLabel == {val} (12 random sample URLs):")
        for i, u in enumerate(samples, start=1):
            print(f"  {i:2d}. {u}")

    # Save cleaned dataset locally for Stage 2 & 3
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved deduplicated (url, label) dataset to: {OUTPUT_CSV}")
    print("\nNEXT STEP: Paste the output above in chat and confirm which label is Legitimate vs Phishing!")


if __name__ == "__main__":
    main()
