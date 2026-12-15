from pathlib import Path
from urllib.parse import urlsplit
from datetime import datetime, timezone

import requests
import pandas as pd
import tldextract


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

OUTPUT_PATH = DATA_DIR / "phishing_urls.csv"

FEED_URL = (
    "https://raw.githubusercontent.com/"
    "openphish/public_feed/refs/heads/main/feed.txt"
)

MAX_RESPONSE_BYTES = 10 * 1024 * 1024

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
        )

    except ValueError:

        return ""


def valid_url(url):

    try:

        parsed = urlsplit(url)

        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.hostname)
            and not any(c.isspace() for c in url)
        )

    except ValueError:

        return False


def download_feed():

    with requests.get(
        FEED_URL,
        timeout=30,
        stream=True,
        allow_redirects=False
    ) as response:

        response.raise_for_status()

        if response.status_code != 200:
            raise ValueError("Unexpected feed response")

        content = bytearray()

        for chunk in response.iter_content(65536):

            content.extend(chunk)

            if len(content) > MAX_RESPONSE_BYTES:
                raise ValueError("Feed exceeds size limit")

    return content.decode(
        "utf-8-sig",
        errors="strict"
    ).splitlines()


def main():

    print("=" * 60)
    print("RECENT PHISHING URL COLLECTION")
    print("=" * 60)

    try:

        raw_urls = download_feed()

    except (requests.RequestException, ValueError) as error:

        print(f"Feed download failed: {error}")
        return

    print(f"\nFeed entries received: {len(raw_urls):,}")

    collection_date = datetime.now(
        timezone.utc
    ).isoformat()

    records = []
    invalid_count = 0

    for line in raw_urls:

        url = line.strip()

        if not url:
            continue

        if not valid_url(url):

            invalid_count += 1
            continue

        records.append({
            "url": url,
            "label": 0,
            "source": "OpenPhish",
            "source_domain": get_domain(url),
            "collected_at": collection_date,
            "verification_status": "feed_reported_phishing"
        })

    print(f"Invalid entries excluded: {invalid_count}")

    if not records:

        print("No valid URLs collected.")
        return

    df = pd.DataFrame(records)

    before = len(df)

    df = df.drop_duplicates(
        subset=["url"]
    ).reset_index(drop=True)

    print(
        f"Duplicate feed entries removed: "
        f"{before - len(df)}"
    )

    original = pd.read_csv(
        DATA_DIR / "phiusiil_clean.csv"
    )

    original_phishing = set(
        original.loc[
            original["label"] == 0,
            "url"
        ].astype(str)
    )

    legitimate_urls = set(
        original.loc[
            original["label"] == 1,
            "url"
        ].astype(str)
    )

    legitimate_files = [
        "legitimate_urls.csv",
        "legitimate_urls_v2.csv",
        "legitimate_dynamic_urls.csv"
    ]

    for filename in legitimate_files:

        path = DATA_DIR / filename

        if path.exists():

            legitimate_df = pd.read_csv(path)

            legitimate_urls.update(
                legitimate_df["url"]
                .dropna()
                .astype(str)
            )

    phishing_overlap = df["url"].isin(
        original_phishing
    )

    legitimate_conflicts = df["url"].isin(
        legitimate_urls
    )

    print(
        f"Already existing phishing URLs: "
        f"{phishing_overlap.sum():,}"
    )

    print(
        f"Conflicting legitimate URLs: "
        f"{legitimate_conflicts.sum():,}"
    )

    if legitimate_conflicts.any():

        conflict_path = (
            DATA_DIR / "phishing_label_conflicts.csv"
        )

        df.loc[legitimate_conflicts].to_csv(
            conflict_path,
            index=False
        )

        print(
            "Conflicting records saved separately."
        )

    df = df[
        ~(phishing_overlap | legitimate_conflicts)
    ].reset_index(drop=True)

    if df.empty:

        print("No new non-conflicting URLs found.")
        return

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    parsed = df["url"].apply(urlsplit)

    paths = parsed.apply(
        lambda p: p.path
    )

    print("\n" + "=" * 60)
    print("PHISHING COLLECTION SUMMARY")
    print("=" * 60)

    print(f"Total new phishing URLs: {len(df):,}")

    print(
        f"Unique registered domains or hosts: "
        f"{df['source_domain'].nunique()}"
    )

    print(
        f"HTTPS URLs: "
        f"{parsed.apply(lambda p: p.scheme == 'https').sum():,}"
    )

    print(
        f"HTTP URLs: "
        f"{parsed.apply(lambda p: p.scheme == 'http').sum():,}"
    )

    print(
        f"URLs with query parameters: "
        f"{parsed.apply(lambda p: bool(p.query)).sum():,}"
    )

    print(
        f"Average path length: "
        f"{paths.str.len().mean():.2f}"
    )

    print(
        f"Maximum path length: "
        f"{paths.str.len().max()}"
    )

    print(
        f"Collection date (UTC): "
        f"{collection_date}"
    )

    print(f"\nDataset saved to: {OUTPUT_PATH}")

    print("\nCOLLECTION COMPLETED")


if __name__ == "__main__":
    main()