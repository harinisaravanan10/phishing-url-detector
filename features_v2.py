from __future__ import annotations

import ipaddress
import re

from difflib import SequenceMatcher
from functools import lru_cache
from typing import Iterable
from urllib.parse import urlsplit, unquote

import pandas as pd
import tldextract

from features import (
    FEATURE_NAMES as LEGACY_FEATURE_NAMES,
    extract_features as extract_legacy_features,
    shannon_entropy,
    SUSPICIOUS_KEYWORDS,
    URL_SHORTENERS,
    ABUSED_TLDS
)


DOMAIN_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)


BRAND_DOMAINS = {
    "paypal": {"paypal.com"},
    "apple": {"apple.com", "icloud.com"},
    "icloud": {"icloud.com", "apple.com"},
    "microsoft": {
        "microsoft.com",
        "microsoftonline.com",
        "live.com",
        "outlook.com",
        "office.com"
    },
    "google": {
        "google.com",
        "google.co.in",
        "google.co.uk",
        "gmail.com",
        "youtube.com"
    },
    "gmail": {"gmail.com", "google.com"},
    "amazon": {
        "amazon.com",
        "amazon.in",
        "amazon.co.uk",
        "amazonaws.com"
    },
    "netflix": {"netflix.com"},
    "facebook": {"facebook.com", "meta.com"},
    "instagram": {"instagram.com"},
    "whatsapp": {"whatsapp.com"},
    "linkedin": {"linkedin.com"},
    "dropbox": {"dropbox.com"},
    "github": {"github.com", "github.io"},
    "spotify": {"spotify.com"},
    "chase": {"chase.com"},
    "wellsfargo": {"wellsfargo.com"},
    "bankofamerica": {"bankofamerica.com"},
    "citibank": {"citibank.com", "citi.com"},
    "dhl": {"dhl.com"},
    "fedex": {"fedex.com"},
    "usps": {"usps.com"}
}


LOOKALIKE_TRANSLATION = str.maketrans({
    "0": "o",
    "1": "l",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "8": "b"
})


TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")

ENCODED_RE = re.compile(r"%[0-9a-fA-F]{2}")


NEW_FEATURE_NAMES = [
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
    "path_depth",
    "path_keyword_count",
    "hostname_keyword_count",
    "query_parameter_count",
    "encoded_character_count",
    "brand_similarity_score",
    "has_brand_lookalike",
    "brand_in_subdomain"
]


FEATURE_NAMES = (
    list(LEGACY_FEATURE_NAMES)
    + NEW_FEATURE_NAMES
)


SHORTCUT_FEATURES = {
    "is_https",
    "slash_count",
    "path_length"
}


ABLATION_FEATURE_NAMES = [
    name for name in FEATURE_NAMES
    if name not in SHORTCUT_FEATURES
]


def safe_ratio(numerator, denominator):

    return (
        float(numerator / denominator)
        if denominator else 0.0
    )


def is_ip_address(hostname):

    try:

        ipaddress.ip_address(hostname)

        return True

    except ValueError:

        return False


def parse_url(url):

    text = url.strip()

    if "://" not in text:

        text = "http://" + text

    parsed = urlsplit(text)

    hostname = (
        parsed.hostname or ""
    ).lower().rstrip(".")

    return parsed, hostname


@lru_cache(maxsize=100000)
def get_domain_parts(hostname):

    if not hostname or is_ip_address(hostname):

        return "", "", "", ""

    result = DOMAIN_EXTRACTOR(hostname)

    registered_domain = (
        result.top_domain_under_public_suffix
        or hostname
    )

    return (
        registered_domain,
        result.domain,
        result.subdomain,
        result.suffix
    )


def keyword_count(text):

    text = text.lower()

    return sum(
        text.count(keyword)
        for keyword in SUSPICIOUS_KEYWORDS
    )


def normalize_brand_text(text):

    return (
        text.lower()
        .translate(LOOKALIKE_TRANSLATION)
        .replace("-", "")
    )


@lru_cache(maxsize=100000)
def brand_analysis(
    registered_domain,
    registered_label,
    subdomain
):

    if not registered_label:

        return 0.0, 0.0, 0.0

    normalized_label = normalize_brand_text(
        registered_label
    )

    subdomain_tokens = set(
        TOKEN_RE.findall(subdomain.lower())
    )

    max_similarity = 0.0
    has_lookalike = 0.0
    brand_in_subdomain = 0.0

    for brand, official_domains in BRAND_DOMAINS.items():

        if registered_domain in official_domains:

            continue

        if brand in subdomain_tokens:

            brand_in_subdomain = 1.0

        normalized_brand = normalize_brand_text(
            brand
        )

        if abs(
            len(normalized_label)
            - len(normalized_brand)
        ) > 3:

            continue

        similarity = SequenceMatcher(
            None,
            normalized_label,
            normalized_brand,
            autojunk=False
        ).ratio()

        max_similarity = max(
            max_similarity,
            similarity
        )

        if similarity >= 0.85:

            has_lookalike = 1.0

    return (
        round(max_similarity, 6),
        has_lookalike,
        brand_in_subdomain
    )


def extract_features(url: object):

    if not isinstance(url, str) or not url.strip():

        return {
            name: 0.0
            for name in FEATURE_NAMES
        }

    features = extract_legacy_features(url)

    features.update({
        name: 0.0
        for name in NEW_FEATURE_NAMES
    })

    try:

        parsed, hostname = parse_url(url)

        (
            registered_domain,
            registered_label,
            subdomain,
            suffix
        ) = get_domain_parts(hostname)

    except ValueError:

        return features

    path = parsed.path or ""
    query = parsed.query or ""

    subdomain_parts = [
        part
        for part in subdomain.split(".")
        if part
    ]

    tld = suffix.split(".")[-1] if suffix else ""

    features["subdomain_count"] = float(
        len(subdomain_parts)
    )

    features["tld_length"] = float(
        len(tld)
    )

    features["is_abused_tld"] = float(
        tld in ABUSED_TLDS
    )

    features["is_shortener"] = float(
        hostname in URL_SHORTENERS
        or registered_domain in URL_SHORTENERS
    )

    label_digits = sum(
        c.isdigit()
        for c in registered_label
    )

    host_digits = sum(
        c.isdigit()
        for c in hostname
    )

    (
        brand_similarity,
        brand_lookalike,
        brand_subdomain
    ) = brand_analysis(
        registered_domain,
        registered_label,
        subdomain
    )

    features.update({

        "registered_label_length": float(
            len(registered_label)
        ),

        "registered_label_entropy": shannon_entropy(
            registered_label
        ),

        "registered_label_digit_ratio": safe_ratio(
            label_digits,
            len(registered_label)
        ),

        "registered_label_hyphen_count": float(
            registered_label.count("-")
        ),

        "public_suffix_depth": float(
            len(suffix.split(".")) if suffix else 0
        ),

        "max_subdomain_length": float(
            max(
                (len(part) for part in subdomain_parts),
                default=0
            )
        ),

        "hostname_digit_ratio": safe_ratio(
            host_digits,
            len(hostname)
        ),

        "hostname_token_count": float(
            len(TOKEN_RE.findall(hostname))
        ),

        "has_userinfo": float(
            "@" in parsed.netloc
        ),

        "has_non_ascii_host": float(
            any(ord(c) > 127 for c in hostname)
        ),

        "path_depth": float(
            len([
                part for part in path.split("/")
                if part
            ])
        ),

        "path_keyword_count": float(
            keyword_count(unquote(path))
        ),

        "hostname_keyword_count": float(
            keyword_count(hostname)
        ),

        "query_parameter_count": float(
            sum(
                bool(part)
                for part in query.split("&")
            )
        ),

        "encoded_character_count": float(
            len(ENCODED_RE.findall(url))
        ),

        "brand_similarity_score": brand_similarity,

        "has_brand_lookalike": brand_lookalike,

        "brand_in_subdomain": brand_subdomain
    })

    return {
        name: float(features[name])
        for name in FEATURE_NAMES
    }


def extract_features_df(
    urls: Iterable[object]
) -> pd.DataFrame:

    rows = [
        extract_features(url)
        for url in urls
    ]

    return pd.DataFrame(
        rows,
        columns=FEATURE_NAMES
    )