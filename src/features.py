"""
Lexical feature extraction for phishing URL detection.

This module turns a raw URL string into a fixed-size, ordered vector of
purely *lexical* features (no network calls, no external lookups). This makes
feature extraction fast, deterministic, and safe to run on untrusted input.

The feature order is defined once in ``FEATURE_NAMES`` and reused everywhere
(training, evaluation, and prediction) so the model never sees mismatched
columns.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlparse, parse_qs

# ---------------------------------------------------------------------------
# Canonical, ordered list of features. EVERYTHING depends on this order.
# ---------------------------------------------------------------------------
FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_slashes",
    "num_question_marks",
    "num_equals",
    "num_at",
    "num_ampersand",
    "num_percent",
    "num_digits",
    "num_letters",
    "num_special_chars",
    "digit_ratio",
    "letter_ratio",
    "num_subdomains",
    "has_ip_address",
    "uses_https",
    "has_port",
    "num_params",
    "has_at_symbol",
    "has_double_slash_in_path",
    "shortening_service",
    "suspicious_tld",
    "num_suspicious_words",
    "hostname_entropy",
    "longest_token_length",
    "tld_length",
    "has_punycode",
]

# Common URL shortening services (lexical signal of obfuscation).
_SHORTENERS = {
    "bit.ly", "goo.gl", "tinyurl.com", "ow.ly", "t.co", "is.gd", "buff.ly",
    "adf.ly", "bit.do", "cutt.ly", "rebrand.ly", "shorte.st", "rb.gy",
    "tiny.cc", "lnkd.in", "soo.gd", "s2r.co", "clck.ru", "v.gd", "x.co",
}

# TLDs frequently abused for phishing/malware campaigns.
_SUSPICIOUS_TLDS = {
    "zip", "review", "country", "kim", "cricket", "science", "work", "party",
    "gq", "link", "tk", "ml", "ga", "cf", "top", "xyz", "club", "click",
    "loan", "download", "racing", "win", "bid", "stream", "men", "date",
    "fit", "mom", "lol", "rest",
}

# Words commonly used in phishing URLs to impersonate trust / urgency.
_SUSPICIOUS_WORDS = {
    "login", "signin", "verify", "account", "update", "secure", "banking",
    "confirm", "password", "credential", "ebayisapi", "webscr", "paypal",
    "wallet", "billing", "invoice", "suspended", "unlock", "recover",
    "security", "support", "authenticate", "validation", "submit",
}

# Pre-compiled regex for an IPv4 address used as a hostname.
_IPV4_RE = re.compile(
    r"^(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$"
)


def _shannon_entropy(text: str) -> float:
    """Return the Shannon entropy (in bits) of a string.

    Higher entropy often indicates random-looking, machine-generated
    hostnames used by malicious infrastructure.
    """
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _normalize_url(url: str) -> str:
    """Ensure the URL has a scheme so ``urlparse`` populates netloc.

    ``urlparse("example.com/login")`` puts everything in ``path`` because
    there is no scheme. We default to ``http://`` so the hostname is parsed
    correctly. This does NOT change the lexical content we measure elsewhere
    because length-based features are computed on the original string.
    """
    url = url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", url):
        return "http://" + url
    return url


def extract_features(url: str) -> dict:
    """Extract lexical features from a single URL.

    Parameters
    ----------
    url:
        The raw URL string. May or may not include a scheme.

    Returns
    -------
    dict
        Mapping of feature name -> numeric value, containing exactly the
        keys in ``FEATURE_NAMES``.
    """
    if url is None:
        url = ""
    url = str(url).strip()

    normalized = _normalize_url(url) if url else ""
    parsed = urlparse(normalized)

    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""

    # ``parsed.port`` raises ValueError on malformed netlocs (e.g. the
    # "port" in "javascript:alert(1)" or a non-numeric port). Access it
    # defensively so feature extraction never crashes on hostile input.
    try:
        has_port = parsed.port is not None
    except ValueError:
        has_port = False

    # Character-class counts computed on the full original URL string.
    num_digits = sum(c.isdigit() for c in url)
    num_letters = sum(c.isalpha() for c in url)
    num_special = sum((not c.isalnum()) and (not c.isspace()) for c in url)
    url_len = len(url)

    # Subdomain count: total dotted labels minus the registrable domain (2).
    # e.g. "a.b.example.com" -> labels=4 -> subdomains=2.
    host_labels = [lbl for lbl in hostname.split(".") if lbl]
    num_subdomains = max(0, len(host_labels) - 2)

    # TLD (last label) info.
    tld = host_labels[-1].lower() if host_labels else ""

    # Longest "token" when splitting on common delimiters.
    tokens = re.split(r"[\/\-_.?=&]", url)
    longest_token = max((len(t) for t in tokens), default=0)

    suspicious_word_count = sum(
        1 for w in _SUSPICIOUS_WORDS if w in url.lower()
    )

    features = {
        "url_length": url_len,
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),
        "num_question_marks": url.count("?"),
        "num_equals": url.count("="),
        "num_at": url.count("@"),
        "num_ampersand": url.count("&"),
        "num_percent": url.count("%"),
        "num_digits": num_digits,
        "num_letters": num_letters,
        "num_special_chars": num_special,
        "digit_ratio": (num_digits / url_len) if url_len else 0.0,
        "letter_ratio": (num_letters / url_len) if url_len else 0.0,
        "num_subdomains": num_subdomains,
        "has_ip_address": int(bool(_IPV4_RE.match(hostname))),
        "uses_https": int(parsed.scheme == "https"),
        "has_port": int(has_port),
        "num_params": len(parse_qs(query)),
        "has_at_symbol": int("@" in url),
        "has_double_slash_in_path": int("//" in path),
        "shortening_service": int(hostname.lower() in _SHORTENERS),
        "suspicious_tld": int(tld in _SUSPICIOUS_TLDS),
        "num_suspicious_words": suspicious_word_count,
        "hostname_entropy": _shannon_entropy(hostname),
        "longest_token_length": longest_token,
        "tld_length": len(tld),
        "has_punycode": int("xn--" in hostname.lower()),
    }

    # Safety check: guarantee the contract is always satisfied.
    assert set(features.keys()) == set(FEATURE_NAMES), (
        "Feature keys drifted from FEATURE_NAMES"
    )
    return features


def features_to_vector(url: str) -> list:
    """Return features for a URL as a list ordered by ``FEATURE_NAMES``."""
    feats = extract_features(url)
    return [feats[name] for name in FEATURE_NAMES]
