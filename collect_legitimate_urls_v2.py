from pathlib import Path
from urllib.parse import urlsplit
from collections import deque
import xml.etree.ElementTree as ET
import gzip
import io
import time
import random

import requests
import pandas as pd
import tldextract


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / "data" / "legitimate_urls_v2.csv"

MAX_URLS_PER_DOMAIN = 200
MAX_SITEMAPS_PER_DOMAIN = 15
TIMEOUT = 20
MAX_RESPONSE_BYTES = 20 * 1024 * 1024


SOURCES = [
    "google.com",
    "about.google",
    "support.google.com",
    "developers.google.com",
    "amazon.com",
    "flipkart.com",
    "ebay.com",
    "etsy.com",
    "walmart.com",
    "ikea.com",

    "coursera.org",
    "edx.org",
    "udemy.com",
    "open.edu",
    "cam.ac.uk",
    "ox.ac.uk",
    "berkeley.edu",
    "cmu.edu",
    "yale.edu",
    "princeton.edu",

    "gitlab.com",
    "atlassian.com",
    "jetbrains.com",
    "redhat.com",
    "mongodb.com",
    "postgresql.org",
    "mysql.com",
    "redis.io",
    "nginx.org",
    "tensorflow.org",

    "pytorch.org",
    "huggingface.co",
    "scikit-learn.org",
    "numpy.org",
    "pandas.pydata.org",
    "react.dev",
    "angular.dev",
    "vuejs.org",
    "nodejs.org",
    "spring.io",

    "gov.uk",
    "usa.gov",
    "isro.gov.in",
    "nic.in",
    "un.org",
    "unesco.org",
    "worldbank.org",
    "cdc.gov",
    "medlineplus.gov",
    "mayoclinic.org",

    "theguardian.com",
    "nytimes.com",
    "forbes.com",
    "nationalgeographic.com",
    "britannica.com",
    "spotify.com",
    "netflix.com",
    "zoom.us",
    "notion.so",
    "figma.com"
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
            bool(expected_domain)
            and parsed.scheme in ("http", "https")
            and bool(parsed.hostname)
            and not parsed.username
            and not parsed.password
            and not parsed.fragment
            and parsed.port in (None, 80, 443)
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

    hosts = [domain]

    if domain == expected_domain:
        hosts.append(f"www.{domain}")

    for host in hosts:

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

                line = line.strip()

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


def collect_domain(domain, limit, existing_urls):

    expected_domain = registered_domain(
        f"https://{domain}"
    )

    if not expected_domain:
        return []

    queue = deque(
        discover_sitemaps(domain)
    )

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

                if url in existing_urls:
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
    print("LEGITIMATE URL COLLECTION - VERSION 2")
    print("=" * 60)

    records = []
    domain_totals = {}
    existing_urls = set()

    previous_path = (
        BASE_DIR / "data" / "legitimate_urls.csv"
    )

    if previous_path.exists():

        previous_df = pd.read_csv(previous_path)

        existing_urls.update(
            previous_df["url"].dropna().astype(str)
        )

        print(
            f"\nPrevious collection loaded: "
            f"{len(existing_urls):,} URLs"
        )

    successful_sources = 0
    unsuccessful_sources = 0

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
            remaining,
            existing_urls
        )

        records.extend(urls)

        existing_urls.update(
            record["url"] for record in urls
        )

        domain_totals[root_domain] = (
            domain_totals.get(root_domain, 0)
            + len(urls)
        )

        if urls:
            successful_sources += 1
        else:
            unsuccessful_sources += 1

        print(f"Collected: {len(urls)} URLs")

        print(
            f"Running total: {len(records):,}"
        )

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

    schemes = df["url"].apply(
        lambda url: urlsplit(url).scheme
    )

    print("\n" + "=" * 60)
    print("COLLECTION SUMMARY - VERSION 2")
    print("=" * 60)

    print(
        f"Total unique URLs: {len(df):,}"
    )

    print(
        f"Unique registered domains: "
        f"{df['source_domain'].nunique()}"
    )

    print(
        f"Successful sources: "
        f"{successful_sources}"
    )

    print(
        f"Unsuccessful sources: "
        f"{unsuccessful_sources}"
    )

    print(
        f"Skipped sources: "
        f"{len(SOURCES) - successful_sources - unsuccessful_sources}"
    )

    print(
        f"HTTPS URLs: "
        f"{schemes.eq('https').sum():,}"
    )

    print(
        f"HTTP URLs: "
        f"{schemes.eq('http').sum():,}"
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