from urllib.parse import urlsplit, urlunsplit

import pandas as pd

from features_v2 import (
    extract_features as extract_v2,
    FEATURE_NAMES as V2_FEATURE_NAMES
)


EXCLUDED_FEATURES = {
    "is_https",
    "slash_count",
    "path_length"
}


FEATURE_NAMES = [
    name for name in V2_FEATURE_NAMES
    if name not in EXCLUDED_FEATURES
]


HOST_FEATURE_NAMES = [
    "hostname_length",
    "hostname_dot_count",
    "hostname_hyphen_count",
    "hostname_digit_count",
    "hostname_entropy",
    "has_ip_host",
    "subdomain_count",
    "tld_length",
    "is_abused_tld",
    "is_shortener",
    "has_port",
    "has_punycode",
    "registered_label_length",
    "registered_label_entropy",
    "registered_label_digit_ratio",
    "registered_label_hyphen_count",
    "public_suffix_depth",
    "max_subdomain_length",
    "hostname_digit_ratio",
    "hostname_token_count",
    "has_userinfo",
    "has_non_ascii_host",
    "hostname_keyword_count",
    "brand_similarity_score",
    "has_brand_lookalike",
    "brand_in_subdomain"
]


def normalize_for_features(url):

    url = str(url).strip()

    if "://" not in url:
        url = "http://" + url

    try:

        parts = urlsplit(url)

        hostname = parts.hostname

        if not hostname:
            return url

        hostname = hostname.lower()

        if hostname.startswith("www."):
            hostname = hostname[4:]

        if ":" in hostname:
            hostname = f"[{hostname}]"

        netloc = hostname

        if parts.port is not None:
            netloc += f":{parts.port}"

        if "@" in parts.netloc:

            userinfo = parts.netloc.rsplit(
                "@", 1
            )[0]

            netloc = userinfo + "@" + netloc

        path = parts.path

        if path == "/":
            path = ""

        return urlunsplit((
            parts.scheme.lower(),
            netloc,
            path,
            parts.query,
            parts.fragment
        ))

    except ValueError:

        return url


def extract_features(url):

    normalized = normalize_for_features(url)

    features = extract_v2(normalized)

    return {
        name: float(features[name])
        for name in FEATURE_NAMES
    }


def extract_features_df(urls):

    rows = [
        extract_features(url)
        for url in urls
    ]

    return pd.DataFrame(
        rows,
        columns=FEATURE_NAMES
    )