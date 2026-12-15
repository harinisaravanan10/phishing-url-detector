from pathlib import Path
from urllib.parse import urlsplit, urlencode

import pandas as pd
import tldextract


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

OUTPUT_PATH = DATA_DIR / "legitimate_dynamic_urls.csv"

extract_domain = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)


OFFICIAL_ENDPOINTS = {
    "login": [
        "https://github.com/login",
        "https://gitlab.com/users/sign_in",
        "https://stackoverflow.com/users/login",
        "https://accounts.google.com/",
        "https://login.microsoftonline.com/",
        "https://www.linkedin.com/login",
        "https://www.netflix.com/login",
        "https://accounts.spotify.com/en/login",
        "https://www.paypal.com/signin",
        "https://www.reddit.com/login/",
        "https://www.dropbox.com/login",
        "https://www.figma.com/login",
        "https://zoom.us/signin",
        "https://www.coursera.org/login",
        "https://www.udemy.com/join/login-popup/",
        "https://huggingface.co/login",
        "https://www.kaggle.com/account/login",
        "https://account.apple.com/",
        "https://www.canva.com/login/",
        "https://www.notion.so/login"
    ],

    "registration": [
        "https://github.com/signup",
        "https://gitlab.com/users/sign_up",
        "https://stackoverflow.com/users/signup",
        "https://accounts.google.com/signup",
        "https://www.linkedin.com/signup",
        "https://www.spotify.com/signup/",
        "https://www.reddit.com/register/",
        "https://www.dropbox.com/register",
        "https://zoom.us/signup",
        "https://huggingface.co/join"
    ],

    "password_reset": [
        "https://github.com/password_reset",
        "https://gitlab.com/users/password/new",
        "https://accounts.google.com/signin/recovery",
        "https://account.live.com/password/reset",
        "https://www.netflix.com/loginhelp",
        "https://www.spotify.com/password-reset/",
        "https://www.dropbox.com/forgot",
        "https://zoom.us/forgot_password",
        "https://huggingface.co/password_reset"
    ],

    "account_support": [
        "https://support.google.com/accounts/",
        "https://support.apple.com/",
        "https://account.microsoft.com/",
        "https://support.microsoft.com/",
        "https://help.netflix.com/",
        "https://support.spotify.com/",
        "https://help.dropbox.com/",
        "https://support.zoom.com/",
        "https://support.github.com/",
        "https://help.figma.com/",
        "https://www.paypal.com/us/cshelp/personal"
    ]
}


SEARCH_ENDPOINTS = [
    ("https://www.google.com/search", "q"),
    ("https://www.bing.com/search", "q"),
    ("https://duckduckgo.com/", "q"),
    ("https://github.com/search", "q"),
    ("https://stackoverflow.com/search", "q"),
    ("https://en.wikipedia.org/w/index.php", "search"),
    ("https://www.amazon.com/s", "k"),
    ("https://www.ebay.com/sch/i.html", "_nkw"),
    ("https://www.youtube.com/results", "search_query"),
    ("https://www.google.com/maps/search/", "api"),
    ("https://pypi.org/search/", "q"),
    ("https://www.npmjs.com/search", "q"),
    ("https://developer.mozilla.org/en-US/search", "q"),
    ("https://docs.python.org/3/search.html", "q"),
    ("https://www.reddit.com/search/", "q"),
    ("https://huggingface.co/models", "search")
]


SEARCH_TERMS = [
    "java",
    "python",
    "machine learning",
    "data structures",
    "web development",
    "cloud computing",
    "cyber security",
    "database management",
    "software engineering",
    "spring boot",
    "computer networks",
    "operating systems",
    "artificial intelligence",
    "REST API",
    "SQL tutorial",
    "online courses",
    "account security",
    "password reset",
    "payment methods",
    "login help"
]


def get_domain(url):
    try:
        hostname = urlsplit(url).hostname or ""

        return (
            extract_domain(hostname)
            .top_domain_under_public_suffix
        )

    except ValueError:
        return ""


def make_record(url, category, source):

    return {
        "url": url,
        "label": 1,
        "source": source,
        "source_domain": get_domain(url),
        "category": category,
        "verification_status": "candidate_legitimate"
    }


def main():

    print("=" * 60)
    print("DYNAMIC LEGITIMATE URL COLLECTION")
    print("=" * 60)

    records = []

    for category, urls in OFFICIAL_ENDPOINTS.items():

        for url in urls:

            records.append(
                make_record(
                    url,
                    category,
                    "curated_official_endpoint"
                )
            )

    for endpoint, parameter in SEARCH_ENDPOINTS:

        for term in SEARCH_TERMS:

            if parameter == "api":

                params = {
                    "api": 1,
                    "query": term
                }

            else:

                params = {
                    parameter: term
                }

            url = (
                endpoint
                + "?"
                + urlencode(params)
            )

            records.append(
                make_record(
                    url,
                    "search",
                    "constructed_official_query"
                )
            )

    df = pd.DataFrame(records)

    df = df.drop_duplicates(
        subset=["url"]
    )

    existing_urls = set()

    existing_files = [
        "phiusiil_clean.csv",
        "legitimate_urls.csv",
        "legitimate_urls_v2.csv"
    ]

    for filename in existing_files:

        path = DATA_DIR / filename

        if path.exists():

            existing_df = pd.read_csv(path)

            existing_urls.update(
                existing_df["url"]
                .dropna()
                .astype(str)
            )

    before = len(df)

    df = df[
        ~df["url"].isin(existing_urls)
    ].reset_index(drop=True)

    print(
        f"\nExisting URLs excluded: "
        f"{before - len(df)}"
    )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    parsed = df["url"].apply(urlsplit)

    print("\n" + "=" * 60)
    print("DYNAMIC COLLECTION SUMMARY")
    print("=" * 60)

    print(f"Total URLs: {len(df):,}")

    print(
        f"Unique registered domains: "
        f"{df['source_domain'].nunique()}"
    )

    print(
        f"URLs with query parameters: "
        f"{parsed.apply(lambda p: bool(p.query)).sum()}"
    )

    print("\nCategory distribution:")

    print(
        df["category"]
        .value_counts()
        .to_string()
    )

    print("\nSource distribution:")

    print(
        df["source"]
        .value_counts()
        .to_string()
    )

    print("\nSample URLs:")

    for url in df["url"].head(10):
        print(url)

    print(f"\nDataset saved to: {OUTPUT_PATH}")

    print("\nCOLLECTION COMPLETED")


if __name__ == "__main__":
    main()