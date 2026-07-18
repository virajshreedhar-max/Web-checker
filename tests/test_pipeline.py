"""End-to-end tests: train a small model, save, load, and predict."""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset import generate_dataset
from src.train import build_feature_matrix, make_model
from src.predict import predict_url, load_bundle
from src.features import FEATURE_NAMES


@pytest.fixture(scope="module")
def trained_bundle(tmp_path_factory):
    """Train a small RF model into a temp bundle."""
    import joblib
    df = generate_dataset(n_samples=600, seed=1)
    X = build_feature_matrix(df["url"].tolist())
    y = df["label"].to_numpy()
    model = make_model("rf")
    model.fit(X, y)
    bundle = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "model_kind": "rf",
        "trained_at": "test",
    }
    path = tmp_path_factory.mktemp("models") / "m.joblib"
    joblib.dump(bundle, str(path))
    return str(path)


def test_feature_matrix_shape():
    df = generate_dataset(n_samples=100, seed=2)
    X = build_feature_matrix(df["url"].tolist())
    assert X.shape == (100, len(FEATURE_NAMES))


def test_load_bundle_round_trip(trained_bundle):
    bundle = load_bundle(trained_bundle)
    assert bundle["feature_names"] == FEATURE_NAMES
    assert hasattr(bundle["model"], "predict")


def test_predict_output_schema(trained_bundle):
    bundle = load_bundle(trained_bundle)
    res = predict_url("https://google.com", bundle)
    assert set(res.keys()) == {"url", "label", "is_phishing", "probability"}
    assert res["label"] in {"safe", "phishing"}
    assert 0.0 <= res["probability"] <= 1.0
    assert isinstance(res["is_phishing"], bool)


def test_model_separates_obvious_cases(trained_bundle):
    """A correctly trained model should rank an obvious phish above an
    obvious legit site."""
    bundle = load_bundle(trained_bundle)
    legit = predict_url("https://www.wikipedia.org/wiki/Machine_learning", bundle)
    phish = predict_url("http://paypal-secure.login-verify.tk/account?id=999", bundle)
    assert phish["probability"] > legit["probability"]


def test_missing_model_raises():
    with pytest.raises(FileNotFoundError):
        load_bundle("/nonexistent/path/model.joblib")
