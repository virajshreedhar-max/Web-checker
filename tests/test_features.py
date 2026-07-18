"""Unit tests for feature extraction and the prediction pipeline."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features import (
    FEATURE_NAMES,
    extract_features,
    features_to_vector,
    _shannon_entropy,
)
from src.dataset import generate_dataset


# --------------------------- feature contract ---------------------------

def test_feature_names_unique():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))


def test_extract_returns_all_features():
    feats = extract_features("https://example.com/path")
    assert set(feats.keys()) == set(FEATURE_NAMES)


def test_vector_matches_feature_order():
    url = "https://example.com/login"
    feats = extract_features(url)
    vec = features_to_vector(url)
    assert vec == [feats[n] for n in FEATURE_NAMES]
    assert len(vec) == len(FEATURE_NAMES)


# --------------------------- edge cases ---------------------------

@pytest.mark.parametrize("url", [
    "javascript:alert(1)",        # non-numeric "port" -> urlparse.port raises
    "http://host:notaport/x",     # malformed port
    "ftp://1.2.3.4",
    "https://例え.テスト/パス",     # unicode / IDN
    "http://" + "a" * 500 + ".com",
    "not a url",
    "://broken",
])
def test_malformed_urls_do_not_crash(url):
    feats = extract_features(url)
    assert set(feats.keys()) == set(FEATURE_NAMES)
    for v in feats.values():
        assert isinstance(v, (int, float))
        assert not (isinstance(v, float) and np.isnan(v))


@pytest.mark.parametrize("url", ["", " ", None])
def test_empty_or_none_url_does_not_crash(url):
    feats = extract_features(url)
    assert set(feats.keys()) == set(FEATURE_NAMES)
    # All values must be numeric (no NaN from division by zero).
    for v in feats.values():
        assert isinstance(v, (int, float))
        assert not (isinstance(v, float) and np.isnan(v))


def test_url_without_scheme_parses_host():
    feats = extract_features("example.com/login")
    assert feats["hostname_length"] == len("example.com")


def test_ratios_in_range():
    feats = extract_features("https://abc123.com/123abc")
    assert 0.0 <= feats["digit_ratio"] <= 1.0
    assert 0.0 <= feats["letter_ratio"] <= 1.0


# --------------------------- specific signals ---------------------------

def test_ip_address_detected():
    feats = extract_features("http://192.168.0.1/login")
    assert feats["has_ip_address"] == 1


def test_non_ip_not_flagged():
    feats = extract_features("https://google.com")
    assert feats["has_ip_address"] == 0


def test_https_flag():
    assert extract_features("https://x.com")["uses_https"] == 1
    assert extract_features("http://x.com")["uses_https"] == 0


def test_at_symbol():
    feats = extract_features("http://safe.com@evil.tk/login")
    assert feats["has_at_symbol"] == 1
    assert feats["num_at"] == 1


def test_port_detection():
    assert extract_features("http://1.2.3.4:8080/x")["has_port"] == 1
    assert extract_features("http://example.com/x")["has_port"] == 0


def test_shortener_detection():
    assert extract_features("http://bit.ly/abc123")["shortening_service"] == 1


def test_suspicious_tld():
    assert extract_features("http://login.example.tk")["suspicious_tld"] == 1
    assert extract_features("https://example.com")["suspicious_tld"] == 0


def test_subdomain_count():
    assert extract_features("http://a.b.example.com")["num_subdomains"] == 2
    assert extract_features("http://example.com")["num_subdomains"] == 0


def test_suspicious_words():
    feats = extract_features("http://secure-login-verify.tk/account")
    assert feats["num_suspicious_words"] >= 3


def test_punycode():
    assert extract_features("http://xn--abc.tk")["has_punycode"] == 1


def test_entropy_monotonic():
    low = _shannon_entropy("aaaaaa")
    high = _shannon_entropy("ax9q2z")
    assert high > low
    assert _shannon_entropy("") == 0.0


# --------------------------- dataset ---------------------------

def test_dataset_balanced_and_reproducible():
    d1 = generate_dataset(n_samples=200, seed=7)
    d2 = generate_dataset(n_samples=200, seed=7)
    assert d1.equals(d2)  # reproducible
    assert set(d1["label"].unique()) == {0, 1}
    counts = d1["label"].value_counts()
    assert abs(counts[0] - counts[1]) <= 1  # balanced
