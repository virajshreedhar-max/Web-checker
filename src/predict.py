"""
Classify a URL as safe or malicious using a trained model bundle.

Usage
-----
    python -m src.predict "http://paypal-secure.login.tk/verify?id=123"
    python -m src.predict        # interactive mode (reads URLs from stdin)
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import joblib

try:
    from .features import extract_features
except ImportError:  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from features import extract_features  # type: ignore

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
_DEFAULT_MODEL = os.path.join(_ROOT, "models", "phishing_model.joblib")

# Cache of loaded bundles keyed by path (avoids reloading on each call).
_CACHE: dict = {}


def load_bundle(path: str = _DEFAULT_MODEL) -> dict:
    """Load (and cache) a trained model bundle."""
    path = os.path.abspath(path)
    if path in _CACHE:
        return _CACHE[path]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at {path}. Train one first:\n"
            f"    python -m src.train --model rf"
        )
    bundle = joblib.load(path)
    # Validate the bundle has what we need.
    for key in ("model", "feature_names"):
        if key not in bundle:
            raise ValueError(f"Invalid model bundle: missing '{key}'")
    _CACHE[path] = bundle
    return bundle


def predict_url(url: str, bundle: dict | None = None,
                threshold: float = 0.5) -> dict:
    """Classify a single URL.

    Returns a dict with keys: url, label ('safe'/'phishing'),
    is_phishing (bool), probability (float in [0,1]).
    """
    if bundle is None:
        bundle = load_bundle()

    model = bundle["model"]
    feature_names = bundle["feature_names"]

    feats = extract_features(url)
    vector = np.asarray([[feats[name] for name in feature_names]], dtype=float)

    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(vector)[0, 1])
    else:  # pragma: no cover
        proba = float(model.predict(vector)[0])

    is_phishing = proba >= threshold
    return {
        "url": url,
        "label": "phishing" if is_phishing else "safe",
        "is_phishing": bool(is_phishing),
        "probability": round(proba, 4),
    }


# Human-readable explanations for the most informative lexical signals.
# Each entry maps a feature name -> (predicate, message) where predicate
# decides whether the signal is "firing" for the given feature value.
_RISK_RULES = [
    ("has_ip_address", lambda v: v == 1, "Uses a raw IP address instead of a domain name"),
    ("has_at_symbol", lambda v: v == 1, "Contains an '@' symbol (can hide the real destination)"),
    ("shortening_service", lambda v: v == 1, "Uses a URL shortening service (obscures the target)"),
    ("suspicious_tld", lambda v: v == 1, "Uses a top-level domain often abused for phishing"),
    ("has_punycode", lambda v: v == 1, "Uses punycode (xn--), a homograph-attack technique"),
    ("uses_https", lambda v: v == 0, "Does not use HTTPS"),
    ("has_port", lambda v: v == 1, "Specifies an explicit network port"),
    ("num_subdomains", lambda v: v >= 3, "Has an unusually high number of subdomains"),
    ("num_suspicious_words", lambda v: v >= 2, "Contains multiple suspicious words (login, verify, secure...)"),
    ("url_length", lambda v: v >= 75, "URL is unusually long"),
    ("num_hyphens", lambda v: v >= 4, "Contains many hyphens"),
    ("digit_ratio", lambda v: v >= 0.25, "Has a high proportion of digits"),
    ("hostname_entropy", lambda v: v >= 3.5, "Hostname looks random (high entropy)"),
]

# Positive (trustworthy) signals shown when a URL looks safe.
_SAFE_RULES = [
    ("uses_https", lambda v: v == 1, "Uses HTTPS"),
    ("has_ip_address", lambda v: v == 0, "Uses a proper domain name (not a raw IP)"),
    ("shortening_service", lambda v: v == 0, "Not a shortened URL"),
    ("suspicious_tld", lambda v: v == 0, "Uses a common, reputable top-level domain"),
    ("has_at_symbol", lambda v: v == 0, "No '@' redirection trick"),
    ("num_suspicious_words", lambda v: v == 0, "No suspicious keywords"),
]


def explain_url(url: str, bundle: dict | None = None,
                threshold: float = 0.5) -> dict:
    """Classify a URL and return a rich, UI-friendly explanation.

    Adds to ``predict_url`` output:
      - ``reasons``      : list of firing risk signals (strings)
      - ``safe_signals`` : list of reassuring signals (strings)
      - ``features``     : the full raw feature dict
    """
    if bundle is None:
        bundle = load_bundle()

    result = predict_url(url, bundle, threshold)
    feats = extract_features(url)

    reasons = [msg for name, pred, msg in _RISK_RULES if pred(feats.get(name, 0))]
    safe_signals = [msg for name, pred, msg in _SAFE_RULES if pred(feats.get(name, 0))]

    result["reasons"] = reasons
    result["safe_signals"] = safe_signals
    result["features"] = feats
    return result


def _print_result(res: dict) -> None:
    icon = "🔴" if res["is_phishing"] else "🟢"
    print(f"{icon} [{res['label'].upper():>8}] "
          f"p(phishing)={res['probability']:.4f}  {res['url']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Classify URL(s) as safe/phishing")
    parser.add_argument("urls", nargs="*", help="One or more URLs to classify")
    parser.add_argument("--model", default=_DEFAULT_MODEL, help="Model bundle path")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Decision threshold for phishing (default 0.5)")
    args = parser.parse_args()

    bundle = load_bundle(args.model)
    print(f"[model] {bundle.get('model_kind', '?')} | "
          f"trained_at={bundle.get('trained_at', '?')}\n")

    if args.urls:
        for url in args.urls:
            _print_result(predict_url(url, bundle, args.threshold))
        return 0

    # Interactive / piped mode.
    print("Enter URLs (one per line, Ctrl-D to quit):")
    for line in sys.stdin:
        url = line.strip()
        if not url:
            continue
        _print_result(predict_url(url, bundle, args.threshold))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
