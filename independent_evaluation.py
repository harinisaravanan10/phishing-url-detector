from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlsplit
import json

import pandas as pd
import requests
import tldextract

from layers import PhishingDetectorPipeline
from features_v3 import normalize_for_features


DATA = Path("data")
RESULTS = Path("results_independent")

RESULTS.mkdir(exist_ok=True)

extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)

FEED_URL = (
    "https://raw.githubusercontent.com/"
    "openphish/public_feed/refs/heads/main/feed.txt"
)

LEGITIMATE_CANDIDATES = [
    "https://www.nasa.gov/",
    "https://www.nasa.gov/missions/",
    "https://www.noaa.gov/",
    "https://www.noaa.gov/weather",
    "https://www.usgs.gov/",
    "https://www.usgs.gov/programs",
    "https://www.cdc.gov/",
    "https://www.cdc.gov/health-topics.html",
    "https://www.nih.gov/",
    "https://www.nih.gov/about-nih",
    "https://www.unicef.org/",
    "https://www.unicef.org/education",
    "https://www.unesco.org/",
    "https://www.unesco.org/en/education",
    "https://www.imf.org/",
    "https://www.imf.org/en/About",
    "https://www.oecd.org/",
    "https://www.oecd.org/en/topics.html",
    "https://www.esa.int/",
    "https://www.esa.int/Science_Exploration",
    "https://www.isro.gov.in/",
    "https://www.rbi.org.in/",
    "https://www.sebi.gov.in/",
    "https://www.indiapost.gov.in/",
    "https://www.britannica.com/",
    "https://www.britannica.com/science",
    "https://www.si.edu/",
    "https://www.loc.gov/",
    "https://www.bl.uk/",
    "https://www.nature.com/",
    "https://www.nature.com/articles",
    "https://www.science.org/",
    "https://www.pnas.org/",
    "https://www.acm.org/",
    "https://www.ieee.org/",
    "https://www.rust-lang.org/",
    "https://www.rust-lang.org/learn",
    "https://go.dev/",
    "https://go.dev/doc/",
    "https://www.php.net/",
    "https://www.php.net/docs.php",
    "https://www.ruby-lang.org/",
    "https://www.r-project.org/",
    "https://www.gnu.org/",
    "https://www.gnu.org/software/",
    "https://www.apache.org/",
    "https://www.apache.org/licenses/",
    "https://www.eclipse.org/",
    "https://www.linuxfoundation.org/",
    "https://www.w3.org/",
    "https://www.w3.org/standards/",
    "https://www.ietf.org/",
    "https://www.iana.org/",
    "https://www.iana.org/domains",
    "https://www.khanacademy.org/",
    "https://www.codecademy.com/",
    "https://www.datacamp.com/",
    "https://www.futurelearn.com/",
    "https://www.open.edu/",
    "https://www.mit.edu/",
    "https://www.princeton.edu/",
    "https://www.ox.ac.uk/",
    "https://www.ucl.ac.uk/",
    "https://www.cornell.edu/",
    "https://www.caltech.edu/",
    "https://www.nus.edu.sg/",
    "https://www.iitm.ac.in/",
    "https://www.iitb.ac.in/",
    "https://www.iisc.ac.in/",
    "https://www.nptel.ac.in/"
]


def registered_domain(url):

    try:
        host = urlsplit(url).hostname

        if not host:
            return ""

        result = extractor(host.lower())

        return (
            result.top_domain_under_public_suffix
            or host.lower()
        )

    except ValueError:
        return ""


def valid_url(url):

    try:
        parts = urlsplit(url)

        return (
            parts.scheme in ("http", "https")
            and bool(parts.hostname)
            and not any(c.isspace() for c in url)
        )

    except ValueError:
        return False


def load_development_data():

    files = [
        "combined_dataset.csv",
        "augmentation_candidates.csv",
        "phishing_urls.csv",
        "external_phishing_test.csv",
        "overlapping_phishing_test.csv"
    ]

    domains = set()
    urls = set()

    for name in files:

        df = pd.read_csv(
            DATA / name,
            low_memory=False
        )

        for url in df["url"].dropna().astype(str):

            domain = registered_domain(url)

            if domain:
                domains.add(domain)

            urls.add(
                normalize_for_features(url)
            )

    practical = pd.read_csv(
        "results_v2/practical_url_results.csv"
    )

    for url in practical["url"].astype(str):

        domains.add(registered_domain(url))

        urls.add(normalize_for_features(url))

    print("Development domains:", len(domains))
    print("Development URL representations:", len(urls))

    return domains, urls


def filter_candidates(candidates, domains, urls):

    selected = []
    seen = set()

    for url in candidates:

        url = url.strip()

        if not valid_url(url):
            continue

        domain = registered_domain(url)

        normalized = normalize_for_features(url)

        if not domain:
            continue

        if domain in domains:
            continue

        if normalized in urls:
            continue

        if normalized in seen:
            continue

        selected.append(url)

        seen.add(normalized)

    return selected


def collect_phishing():

    print("\nDownloading latest OpenPhish feed...")

    with requests.get(
        FEED_URL,
        timeout=30,
        stream=True,
        allow_redirects=False
    ) as response:

        if response.status_code != 200:
            raise RuntimeError(
                f"Feed returned HTTP {response.status_code}"
            )

        content = bytearray()

        for chunk in response.iter_content(8192):

            content.extend(chunk)

            if len(content) > 10_000_000:
                raise ValueError("Feed exceeds size limit")

    return content.decode(
        "utf-8",
        errors="replace"
    ).splitlines()


def evaluate(pipeline, urls, category):

    rows = []

    for i, url in enumerate(urls, start=1):

        try:

            result = pipeline.predict_url(
                url,
                low_threshold=0.35,
                high_threshold=pipeline.threshold,
                enable_layer1=True,
                enable_layer2=False
            )

            rows.append({
                "url": url,
                "registered_domain": registered_domain(url),
                "expected_category": category,
                "verdict": result.verdict,
                "ml_score": result.phishing_probability,
                "deciding_layer": result.deciding_layer,
                "error": ""
            })

        except Exception as exc:

            rows.append({
                "url": url,
                "registered_domain": registered_domain(url),
                "expected_category": category,
                "verdict": "Error",
                "ml_score": None,
                "deciding_layer": "",
                "error": str(exc)
            })

        if i % 25 == 0:

            print(
                f"{category}: {i}/{len(urls)}"
            )

    return rows


def summarize(df, category):

    subset = df[
        df["expected_category"] == category
    ]

    total = len(subset)

    if total == 0:
        return {
            "total": 0,
            "status": "No eligible fresh URLs"
        }

    counts = subset["verdict"].value_counts()

    low = int(counts.get("Legitimate", 0))
    high = int(counts.get("Phishing", 0))
    uncertain = int(counts.get("Uncertain", 0))
    errors = int(counts.get("Error", 0))

    report = {
        "total": total,
        "unique_domains": int(
            subset["registered_domain"].nunique()
        ),
        "low_risk": low,
        "high_risk": high,
        "uncertain": uncertain,
        "errors": errors,
        "uncertainty_rate": uncertain / total,
        "decisive_coverage": (low + high) / total
    }

    if category == "legitimate_candidate":

        report["high_risk_flag_rate"] = high / total
        report["low_risk_rate"] = low / total

    else:

        report["high_risk_detection_rate"] = high / total
        report["low_risk_miss_rate"] = low / total
        report["warning_rate"] = (
            high + uncertain
        ) / total

    return report


def main():

    print("=" * 65)
    print("INDEPENDENT LAYERED SYSTEM EVALUATION")
    print("=" * 65)

    domains, urls = load_development_data()

    legitimate = filter_candidates(
        LEGITIMATE_CANDIDATES,
        domains,
        urls
    )

    feed = collect_phishing()

    phishing = filter_candidates(
        feed,
        domains,
        urls
    )

    phishing_domains = {
        registered_domain(url)
        for url in phishing
    }

    legitimate = [
        url for url in legitimate
        if registered_domain(url)
        not in phishing_domains
    ]

    print("\nEligible legitimate candidates:", len(legitimate))
    print("Downloaded feed entries:", len(feed))
    print("Fresh phishing candidates:", len(phishing))

    pipeline = PhishingDetectorPipeline(
        model_path=Path("models/F_normalized.joblib"),
        gsb_api_key=""
    )

    print("\nLow threshold: 0.35")
    print("High threshold:", pipeline.threshold)
    print("Allowlist: enabled")
    print("Threat feed lookup: disabled")

    rows = evaluate(
        pipeline,
        legitimate,
        "legitimate_candidate"
    )

    rows.extend(
        evaluate(
            pipeline,
            phishing,
            "feed_reported_phishing"
        )
    )

    if not rows:
        print("No eligible evaluation records.")
        return

    df = pd.DataFrame(rows)

    df.to_csv(
        RESULTS / "independent_predictions.csv",
        index=False
    )

    report = {
        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "experiment": "F_normalized",
        "low_threshold": 0.35,
        "high_threshold": pipeline.threshold,
        "allowlist_enabled": True,
        "threat_lookup_enabled": False,
        "legitimate_candidates": summarize(
            df,
            "legitimate_candidate"
        ),
        "external_phishing": summarize(
            df,
            "feed_reported_phishing"
        )
    }

    with open(
        RESULTS / "evaluation_summary.json",
        "w"
    ) as file:

        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("FINAL INDEPENDENT EVALUATION SUMMARY")
    print("=" * 65)

    print(json.dumps(report, indent=4))

    print("\nReports saved in results_independent/")


if __name__ == "__main__":
    main()