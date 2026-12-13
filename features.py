"""
Stage 2: Text-only URL feature extraction (NO network calls).

Both model training (train.py) and the Streamlit web app (app.py) import
`extract_features` and `FEATURE_NAMES` from this module so features stay
100% consistent.
"""

from __future__ import annotations

from collections import Counter
import ipaddress
import math
import re
from typing import Iterable
from urllib.parse import urlparse

import pandas as pd


SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    "login",
    "verify",
    "secure",
    "account",
    "update",
    "bank",
    "confirm",
    "password",
)

URL_SHORTENERS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "adf.ly",
        "bit.do",
        "cutt.ly",
        "rb.gy",
        "rebrand.ly",
        "shorturl.at",
        "tiny.cc",
        "v.gd",
        "s.id",
        "lnkd.in",
        "trib.al",
        "short.io",
        "bl.ink",
    }
)

ABUSED_TLDS: frozenset[str] = frozenset(
    {
        "xyz",
        "top",
        "club",
        "online",
        "site",
        "info",
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "work",
        "click",
        "link",
        "pw",
        "icu",
        "buzz",
        "rest",
        "cfd",
        "sbs",
        "live",
        "vip",
        "win",
        "loan",
        "bid",
        "stream",
        "support",
        "shop",
        "cc",
        "ru",
    }
)

# Common two-part public suffixes so subdomain counting handles e.g. bbc.co.uk accurately
TWO_PART_SUFFIXES: frozenset[str] = frozenset(
    {
        "co.uk",
        "org.uk",
        "ac.uk",
        "gov.uk",
        "com.au",
        "net.au",
        "org.au",
        "co.in",
        "co.jp",
        "ne.jp",
        "or.jp",
        "com.br",
        "com.mx",
        "co.za",
        "co.nz",
        "com.sg",
        "com.hk",
        "com.tw",
        "com.tr",
    }
)

# Well-known brands frequently impersonated inside subdomains or paths of phishing URLs
TARGET_BRANDS: tuple[str, ...] = (
    "paypal",
    "apple",
    "icloud",
    "microsoft",
    "outlook",
    "office365",
    "google",
    "gmail",
    "amazon",
    "netflix",
    "facebook",
    "instagram",
    "whatsapp",
    "chase",
    "wellsfargo",
    "bankofamerica",
    "citibank",
    "dropbox",
    "linkedin",
    "dhl",
    "fedex",
    "usps",
)

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

FEATURE_NAMES: list[str] = [
    # Lengths (5)
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "longest_token_length",
    # Character & symbol counts (14)
    "dot_count",
    "hostname_dot_count",
    "hyphen_count",
    "hostname_hyphen_count",
    "underscore_count",
    "slash_count",
    "digit_count",
    "hostname_digit_count",
    "special_char_count",
    "at_count",
    "question_count",
    "ampersand_count",
    "equals_count",
    "percent_count",
    # Ratios & entropy (5)
    "digit_ratio",
    "letter_ratio",
    "special_char_ratio",
    "url_entropy",
    "hostname_entropy",
    # Domain, structure & security (9)
    "is_https",
    "has_ip_host",
    "subdomain_count",
    "tld_length",
    "is_abused_tld",
    "is_shortener",
    "has_port",
    "has_double_slash_in_path",
    "has_punycode",
    # Suspicious keyword & impersonation signals (2)
    "suspicious_keyword_count",
    "brand_in_non_brand_url",
]

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "url_length": "Total URL length",
    "hostname_length": "Hostname (domain) length",
    "path_length": "URL path length",
    "query_length": "Query string length",
    "longest_token_length": "Longest continuous word/number in URL",
    "dot_count": "Number of dots (.) in URL",
    "hostname_dot_count": "Number of dots (.) in hostname",
    "hyphen_count": "Number of hyphens (-) in URL",
    "hostname_hyphen_count": "Number of hyphens (-) in hostname",
    "underscore_count": "Number of underscores (_) in URL",
    "slash_count": "Number of slashes (/) in URL",
    "digit_count": "Number of digits in URL",
    "hostname_digit_count": "Number of digits in hostname",
    "special_char_count": "Number of non-alphanumeric characters",
    "at_count": "Number of '@' symbols (can hide real destination)",
    "question_count": "Number of '?' characters",
    "ampersand_count": "Number of '&' characters",
    "equals_count": "Number of '=' characters",
    "percent_count": "Number of '%' characters (URL encoding)",
    "digit_ratio": "Share of characters that are digits",
    "letter_ratio": "Share of characters that are letters",
    "special_char_ratio": "Share of characters that are symbols",
    "url_entropy": "Randomness (Shannon entropy) of full URL",
    "hostname_entropy": "Randomness (Shannon entropy) of hostname",
    "is_https": "Uses HTTPS scheme (1 = yes, 0 = no)",
    "has_ip_host": "Uses a raw IP address instead of a domain name",
    "subdomain_count": "Number of subdomains before the main domain",
    "tld_length": "Length of top-level domain (e.g. .com = 3)",
    "is_abused_tld": "Top-level domain is on a commonly abused TLD list",
    "is_shortener": "Domain is a known URL shortener",
    "has_port": "Includes an explicit port number in the URL",
    "has_double_slash_in_path": "Contains '//' inside the path (redirect trick)",
    "has_punycode": "Contains 'xn--' punycode in hostname (lookalike chars)",
    "suspicious_keyword_count": "Count of suspicious words (login, verify, bank, etc.)",
    "brand_in_non_brand_url": "Mentions a major brand outside its own domain",
}


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits per character) of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return round(entropy, 6)


def _safe_parse_url(raw_url: str) -> tuple[str, str, str, str, int, int]:
    """
    Safely parse a URL without crashing on missing schemes or malformed ports/IPv6.

    Returns:
        (normalized_url, hostname, path, query, is_https, has_port)
    """
    text = raw_url.strip()
    lower = text.lower()
    is_https = 1 if lower.startswith("https://") else 0

    # If scheme is missing (e.g., "example.com/login"), prepend http:// only for parsing
    parse_target = text if "://" in text else f"http://{text}"

    try:
        parsed = urlparse(parse_target)
        netloc = parsed.netloc or ""
        path = parsed.path or ""
        query = parsed.query or ""
    except ValueError:
        # Fallback for severely malformed bracketed URLs
        netloc = parse_target.split("://", 1)[-1].split("/", 1)[0]
        path = ""
        query = ""

    # Strip optional userinfo (user:pass@host)
    if "@" in netloc:
        netloc = netloc.rsplit("@", 1)[-1]

    hostname = ""
    has_port = 0

    if netloc.startswith("["):
        # IPv6 literal like [2001:db8::1]:8080
        end_bracket = netloc.find("]")
        if end_bracket != -1:
            hostname = netloc[1:end_bracket].lower()
            remainder = netloc[end_bracket + 1 :]
            if remainder.startswith(":") and len(remainder) > 1:
                has_port = 1
        else:
            hostname = netloc.lstrip("[").lower()
    else:
        if ":" in netloc:
            host_part, port_part = netloc.rsplit(":", 1)
            hostname = host_part.lower()
            if port_part:
                has_port = 1
        else:
            hostname = netloc.lower()

    hostname = hostname.strip(".")
    return text, hostname, path, query, is_https, has_port


def _is_ip_address(hostname: str) -> int:
    """Return 1 if hostname is an IPv4 or IPv6 address, else 0."""
    if not hostname:
        return 0
    try:
        ipaddress.ip_address(hostname)
        return 1
    except ValueError:
        return 0


def get_registered_domain(hostname: str) -> str:
    """
    Approximate the registered domain (e.g. 'sub.paypal.co.uk' -> 'paypal.co.uk').
    Returns empty string if hostname is an IP address or empty.
    """
    if not hostname or _is_ip_address(hostname):
        return ""
    parts = [p for p in hostname.lower().split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)
    last_two = f"{parts[-2]}.{parts[-1]}"
    if last_two in TWO_PART_SUFFIXES and len(parts) >= 3:
        return ".".join(parts[-3:])
    return last_two


def _domain_parts_info(hostname: str, is_ip: int) -> tuple[int, str]:
    """Return (subdomain_count, tld) for a hostname."""
    if not hostname or is_ip:
        return 0, ""
    parts = [p for p in hostname.split(".") if p]
    if len(parts) < 2:
        return 0, ""

    last_two = f"{parts[-2]}.{parts[-1]}"
    if last_two in TWO_PART_SUFFIXES and len(parts) >= 3:
        subdomain_count = max(0, len(parts) - 3)
        tld = parts[-1]
    else:
        subdomain_count = max(0, len(parts) - 2)
        tld = parts[-1]
    return subdomain_count, tld


def extract_features(url: object) -> dict[str, float]:
    """
    Extract 35 numeric text-only features from a single URL string.
    Never performs network requests and never crashes on malformed/missing input.
    """
    if not isinstance(url, str) or not url.strip():
        return {name: 0.0 for name in FEATURE_NAMES}

    text, hostname, path, query, is_https, has_port = _safe_parse_url(url)
    lower_text = text.lower()

    url_len = len(text)
    host_len = len(hostname)
    path_len = len(path)
    query_len = len(query)

    tokens = TOKEN_RE.findall(text)
    longest_token_len = max((len(t) for t in tokens), default=0)

    digit_count = sum(1 for c in text if c.isdigit())
    letter_count = sum(1 for c in text if c.isalpha())
    special_char_count = url_len - digit_count - letter_count

    host_digit_count = sum(1 for c in hostname if c.isdigit())

    is_ip = _is_ip_address(hostname)
    subdomain_count, tld = _domain_parts_info(hostname, is_ip)
    reg_domain = get_registered_domain(hostname)

    # Strip leading 'www.' when checking shorteners
    host_no_www = hostname[4:] if hostname.startswith("www.") else hostname
    is_shortener = 1 if (host_no_www in URL_SHORTENERS or reg_domain in URL_SHORTENERS) else 0

    suspicious_kw_count = sum(lower_text.count(kw) for kw in SUSPICIOUS_KEYWORDS)

    # Flag if a well-known brand appears in the URL outside the registered domain's main label
    reg_label = reg_domain.split(".")[0] if reg_domain else ""
    brand_in_non_brand_url = 0
    for brand in TARGET_BRANDS:
        if brand in lower_text and brand != reg_label:
            brand_in_non_brand_url = 1
            break

    features: dict[str, float] = {
        "url_length": float(url_len),
        "hostname_length": float(host_len),
        "path_length": float(path_len),
        "query_length": float(query_len),
        "longest_token_length": float(longest_token_len),
        "dot_count": float(text.count(".")),
        "hostname_dot_count": float(hostname.count(".")),
        "hyphen_count": float(text.count("-")),
        "hostname_hyphen_count": float(hostname.count("-")),
        "underscore_count": float(text.count("_")),
        "slash_count": float(text.count("/")),
        "digit_count": float(digit_count),
        "hostname_digit_count": float(host_digit_count),
        "special_char_count": float(special_char_count),
        "at_count": float(text.count("@")),
        "question_count": float(text.count("?")),
        "ampersand_count": float(text.count("&")),
        "equals_count": float(text.count("=")),
        "percent_count": float(text.count("%")),
        "digit_ratio": round(digit_count / url_len, 6) if url_len else 0.0,
        "letter_ratio": round(letter_count / url_len, 6) if url_len else 0.0,
        "special_char_ratio": round(special_char_count / url_len, 6) if url_len else 0.0,
        "url_entropy": shannon_entropy(text),
        "hostname_entropy": shannon_entropy(hostname),
        "is_https": float(is_https),
        "has_ip_host": float(is_ip),
        "subdomain_count": float(subdomain_count),
        "tld_length": float(len(tld)),
        "is_abused_tld": 1.0 if tld in ABUSED_TLDS else 0.0,
        "is_shortener": float(is_shortener),
        "has_port": float(has_port),
        "has_double_slash_in_path": 1.0 if "//" in path else 0.0,
        "has_punycode": 1.0 if "xn--" in hostname else 0.0,
        "suspicious_keyword_count": float(suspicious_kw_count),
        "brand_in_non_brand_url": float(brand_in_non_brand_url),
    }
    return features


def extract_features_df(urls: Iterable[object]) -> pd.DataFrame:
    """Convert an iterable of URL strings into a DataFrame ordered by FEATURE_NAMES."""
    rows = [extract_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)
