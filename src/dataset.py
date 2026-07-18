"""
Synthetic but realistic URL dataset generation.

Real phishing datasets (e.g. PhishTank, the UCI phishing set) require network
downloads and licensing. To keep this project fully self-contained and
reproducible, we generate a labeled dataset that mimics the lexical
characteristics that separate benign URLs from phishing URLs.

If you have a real CSV with columns ``url,label`` (label: 0=safe, 1=phishing),
use ``load_csv`` instead and skip generation entirely.
"""

from __future__ import annotations

import random
import pandas as pd

# Deterministic vocabulary for building URLs.
_LEGIT_DOMAINS = [
    "google.com", "wikipedia.org", "github.com", "stackoverflow.com",
    "amazon.com", "microsoft.com", "apple.com", "nytimes.com", "bbc.co.uk",
    "python.org", "mozilla.org", "cloudflare.com", "linkedin.com",
    "reddit.com", "netflix.com", "spotify.com", "dropbox.com", "adobe.com",
    "wordpress.com", "medium.com", "yahoo.com", " ebay.com".strip(),
    "paypal.com", "cnn.com", "harvard.edu", "mit.edu", "nasa.gov",
]

_LEGIT_PATHS = [
    "", "/", "/about", "/contact", "/blog/post-123", "/products/item",
    "/search?q=python", "/user/profile", "/docs/getting-started",
    "/news/2024/05/article", "/help/faq", "/account/settings",
    "/category/electronics", "/watch?v=abc123", "/wiki/Machine_learning",
]

_PHISH_BRANDS = [
    "paypal", "apple", "amazon", "microsoft", "netflix", "bankofamerica",
    "wellsfargo", "chase", "ebay", "instagram", "facebook", "google",
    "dropbox", "linkedin", "coinbase", "binance", "icloud", "office365",
]

_PHISH_WORDS = [
    "secure", "login", "verify", "account", "update", "confirm", "signin",
    "webscr", "billing", "suspended", "unlock", "recover", "validation",
    "authenticate", "security-alert", "password-reset",
]

_PHISH_TLDS = ["tk", "ml", "ga", "cf", "gq", "xyz", "top", "click", "zip",
               "work", "loan", "info", "link", "online"]

_SHORTENERS = ["bit.ly", "tinyurl.com", "ow.ly", "cutt.ly", "rb.gy", "is.gd"]


def _rand_string(rng: random.Random, n: int, alphabet: str) -> str:
    return "".join(rng.choice(alphabet) for _ in range(n))


def _make_legit_url(rng: random.Random) -> str:
    domain = rng.choice(_LEGIT_DOMAINS)
    scheme = "https" if rng.random() < 0.85 else "http"
    # Occasionally add a common subdomain.
    if rng.random() < 0.3:
        domain = rng.choice(["www", "mail", "blog", "shop", "app"]) + "." + domain
    path = rng.choice(_LEGIT_PATHS)
    return f"{scheme}://{domain}{path}"


def _make_phish_url(rng: random.Random) -> str:
    style = rng.randint(0, 4)
    scheme = "http" if rng.random() < 0.6 else "https"
    brand = rng.choice(_PHISH_BRANDS)
    word = rng.choice(_PHISH_WORDS)

    if style == 0:
        # IP-address host with brand in path.
        ip = ".".join(str(rng.randint(1, 254)) for _ in range(4))
        port = f":{rng.choice([8080, 8000, 443, 80, 8443])}" if rng.random() < 0.5 else ""
        return f"{scheme}://{ip}{port}/{brand}/{word}/index.php?id={_rand_string(rng, 8, '0123456789abcdef')}"

    if style == 1:
        # Brand as subdomain of a random junk domain with suspicious TLD.
        junk = _rand_string(rng, rng.randint(8, 16), "abcdefghijklmnopqrstuvwxyz0123456789")
        tld = rng.choice(_PHISH_TLDS)
        return f"{scheme}://{brand}-{word}.{junk}.{tld}/{word}?token={_rand_string(rng, 12, 'abcdef0123456789')}"

    if style == 2:
        # @-symbol trick (real host after @).
        evil = _rand_string(rng, rng.randint(10, 20), "abcdefghijklmnopqrstuvwxyz")
        tld = rng.choice(_PHISH_TLDS)
        return f"{scheme}://{brand}.com@{evil}.{tld}/{word}/{word}"

    if style == 3:
        # Many hyphens and deep subdomains.
        parts = [brand, word, "secure", _rand_string(rng, 6, "abcdef0123456789")]
        host = "-".join(parts) + "." + ".".join(
            _rand_string(rng, 5, "abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2, 4))
        ) + "." + rng.choice(_PHISH_TLDS)
        return f"{scheme}://{host}/{word}.php?account={_rand_string(rng, 10, '0123456789')}"

    # style == 4: shortener-style or punycode.
    if rng.random() < 0.5:
        sh = rng.choice(_SHORTENERS)
        return f"http://{sh}/{_rand_string(rng, rng.randint(6, 9), 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJ0123456789')}"
    puny = "xn--" + _rand_string(rng, rng.randint(8, 14), "abcdefghijklmnopqrstuvwxyz0123456789")
    return f"{scheme}://{puny}.{rng.choice(_PHISH_TLDS)}/{brand}/{word}"


def generate_dataset(n_samples: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Generate a balanced synthetic dataset of URLs with labels.

    Returns a DataFrame with columns ``url`` and ``label``
    (0 = safe, 1 = phishing).
    """
    rng = random.Random(seed)
    rows = []
    half = n_samples // 2
    for _ in range(half):
        rows.append((_make_legit_url(rng), 0))
    for _ in range(n_samples - half):
        rows.append((_make_phish_url(rng), 1))
    rng.shuffle(rows)
    return pd.DataFrame(rows, columns=["url", "label"])


def load_csv(path: str) -> pd.DataFrame:
    """Load a real dataset with columns ``url`` and ``label``."""
    df = pd.read_csv(path)
    if not {"url", "label"}.issubset(df.columns):
        raise ValueError("CSV must contain 'url' and 'label' columns")
    df = df.dropna(subset=["url", "label"]).copy()
    df["label"] = df["label"].astype(int)
    return df[["url", "label"]]


if __name__ == "__main__":
    import os
    df = generate_dataset()
    out = os.path.join(os.path.dirname(__file__), "..", "data", "urls.csv")
    out = os.path.abspath(out)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")
    print(df["label"].value_counts().to_dict())
