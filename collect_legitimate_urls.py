from pathlib import Path
from urllib.parse import urlsplit
from collections import deque
import xml.etree.ElementTree as ET
import gzip
import time
import random

import requests
import pandas as pd
import tldextract


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / "data" / "legitimate_urls.csv"

MAX_URLS_PER_DOMAIN = 500
MAX_SITEMAPS_PER_DOMAIN = 20
TIMEOUT = 20
MAX_RESPONSE_BYTES = 20 * 1024 * 1024

SOURCES = [
    "python.org",
    "docs.python.org",
    "developer.mozilla.org",
    "w3schools.com",
    "microsoft.com",
    "apple.com",
    "github.com",
    "stackoverflow.com",
    "mit.edu",
    "harvard.edu",
    "stanford.edu",
    "nasa.gov",
    "who.int",
    "nhs.uk",
    "bbc.com",
    "reuters.com",
    "india.gov.in",
    "wordpress.org",
    "khanacademy.org",
    "apache.org",
    "ubuntu.com",
    "docker.com",
    "kubernetes.io",
    "oracle.com",
    "adobe.com",
    "cloudflare.com",
    "digitalocean.com",
    "ibm.com",
    "geeksforgeeks.org",
    "freecodecamp.org"
]

extract_domain = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)

session = requests.Session()

session.headers.update({
    "User-Agent": "AcademicURLDatasetCollector/1.0"
})

rng = random.Random(42)


def registered_domain(url):
    try:
        hostname = urlsplit(url).hostname or ""
        result = extract_domain(hostname)

        return result.top_domain_under_public_suffix

    except ValueError:
        return ""


def valid_url(url, expected_domain):
    try:
        parsed = urlsplit(url)

        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.hostname)
            and not parsed.username
            and not parsed.password
            and not parsed.fragment
            and registered_domain(url) == expected_domain
        )

    except ValueError:
        return False


def fetch(url, expected_domain):
    try:
        if not valid_url(url, expected_domain):
            return None

        time.sleep(0.5)

        with session.get(
            url,
            timeout=TIMEOUT,
            stream=True,
            allow_redirects=False
        ) as response:

            response.raise_for_status()

            if response.status_code != 200:
                return None

            content = bytearray()

            for chunk in response.iter_content(65536):
                content.extend(chunk)

                if len(content) > MAX_RESPONSE_BYTES:
                    return None

            return bytes(content)

    except requests.RequestException:
        return None


def discover_sitemaps(domain):
    expected_domain = registered_domain(
        f"https://{domain}"
    )

    sitemaps = set()

    for host in (domain, f"www.{domain}"):

        robots_url = f"https://{host}/robots.txt"

        content = fetch(
            robots_url,
            expected_domain
        )

        if content:
            text = content.decode(
                "utf-8",
                errors="ignore"
            )

            for line in text.splitlines():
                if line.lower().startswith("sitemap:"):

                    sitemap = line.split(
                        ":", 1
                    )[1].strip()

                    if valid_url(
                        sitemap,
                        expected_domain
                    ):
                        sitemaps.add(sitemap)

        sitemaps.add(
            f"https://{host}/sitemap.xml"
        )

    return sorted(sitemaps)


def parse_sitemap(content):
    try:
        if content.startswith(b"\x1f\x8b"):
            import io

            with gzip.GzipFile(
                fileobj=io.BytesIO(content)
            ) as compressed:

                content = compressed.read(
                    MAX_RESPONSE_BYTES + 1
                )

            if len(content) > MAX_RESPONSE_BYTES:
                return None, []

        root = ET.fromstring(content)

        root_type = root.tag.split("}")[-1]

        if root_type not in ("sitemapindex", "urlset"):
            return None, []

        locations = []

        for entry in root:
            for child in entry:
                if (
                    child.tag.split("}")[-1] == "loc"
                    and child.text
                ):
                    locations.append(
                        child.text.strip()
                    )

        return root_type, locations

    except (ET.ParseError, OSError, EOFError):
        return None, []


def collect_domain(domain, limit):
    expected_domain = registered_domain(
        f"https://{domain}"
    )

    queue = deque(discover_sitemaps(domain))

    visited = set()
    collected = {}

    while (
        queue
        and len(visited) < MAX_SITEMAPS_PER_DOMAIN
        and len(collected) < limit
    ):

        sitemap_url = queue.popleft()

        if sitemap_url in visited:
            continue

        visited.add(sitemap_url)

        content = fetch(
            sitemap_url,
            expected_domain
        )

        if content is None:
            continue

        sitemap_type, locations = parse_sitemap(
            content
        )

        rng.shuffle(locations)

        if sitemap_type == "sitemapindex":

            for location in locations:
                if (
                    location not in visited
                    and valid_url(
                        location,
                        expected_domain
                    )
                ):
                    queue.append(location)

        elif sitemap_type == "urlset":

            for url in locations:

                if not valid_url(
                    url,
                    expected_domain
                ):
                    continue

                parsed = urlsplit(url)

                if (
                    parsed.path in ("", "/")
                    and not parsed.query
                ):
                    continue

                if url not in collected:

                    collected[url] = {
                        "url": url,
                        "label": 1,
                        "source": "official_sitemap",
                        "source_domain": expected_domain,
                        "source_sitemap": sitemap_url,
                        "verification_status":
                            "candidate_legitimate"
                    }

                if len(collected) >= limit:
                    break

    return list(collected.values())


def main():
    print("=" * 60)
    print("LEGITIMATE URL COLLECTION")
    print("=" * 60)

    records = []
    domain_totals = {}

    for index, domain in enumerate(SOURCES, 1):

        print(
            f"\n[{index}/{len(SOURCES)}] "
            f"Collecting from {domain}"
        )

        root_domain = registered_domain(
            f"https://{domain}"
        )

        remaining = (
            MAX_URLS_PER_DOMAIN
            - domain_totals.get(root_domain, 0)
        )

        if remaining <= 0:
            print("Domain limit reached.")
            continue

        urls = collect_domain(
            domain,
            remaining
        )

        records.extend(urls)

        domain_totals[root_domain] = (
            domain_totals.get(root_domain, 0)
            + len(urls)
        )

        print(f"Collected: {len(urls)} URLs")
        print(f"Running total: {len(records):,}")

    if not records:
        print("\nNo URLs collected.")
        return

    df = pd.DataFrame(records)

    df = df.drop_duplicates(
        subset=["url"]
    ).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    paths = df["url"].apply(
        lambda url: urlsplit(url).path
    )

    queries = df["url"].apply(
        lambda url: urlsplit(url).query
    )

    print("\n" + "=" * 60)
    print("COLLECTION SUMMARY")
    print("=" * 60)

    print(f"Total unique URLs: {len(df):,}")

    print(
        f"Unique registered domains: "
        f"{df['source_domain'].nunique()}"
    )

    print(
        f"URLs with query parameters: "
        f"{queries.ne('').sum():,}"
    )

    print(
        f"Average path length: "
        f"{paths.str.len().mean():.2f}"
    )

    print(
        f"Maximum path length: "
        f"{paths.str.len().max()}"
    )

    print("\nURLs collected per domain:")

    print(
        df["source_domain"]
        .value_counts()
        .to_string()
    )

    print(f"\nDataset saved to: {OUTPUT_PATH}")

    print("\nCOLLECTION COMPLETED")


if __name__ == "__main__":
    main()