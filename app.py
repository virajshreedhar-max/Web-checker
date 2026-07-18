"""
Phishing URL Detector — web interface (Flask).

Run:
    cd phishing_url_detector
    python app.py
Then open http://127.0.0.1:5000 in your browser.

The app loads the trained model bundle from models/phishing_model.joblib.
If no model exists yet, it shows a friendly message telling you to train one.
"""

from __future__ import annotations

import os
import sys

from flask import Flask, render_template, request, jsonify

# Make "src" importable whether run as "python app.py" or via flask CLI.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.predict import explain_url, load_bundle  # noqa: E402

app = Flask(__name__)

# Try to load the model once at startup. Keep the error (if any) so the UI
# can show a helpful message instead of crashing.
_BUNDLE = None
_LOAD_ERROR = None
try:
    _BUNDLE = load_bundle()
except Exception as exc:  # noqa: BLE001
    _LOAD_ERROR = str(exc)


@app.route("/")
def index():
    model_info = None
    if _BUNDLE is not None:
        model_info = {
            "kind": _BUNDLE.get("model_kind", "?"),
            "trained_at": _BUNDLE.get("trained_at", "?"),
        }
    return render_template("index.html", model_info=model_info,
                           load_error=_LOAD_ERROR)


@app.route("/api/check", methods=["POST"])
def api_check():
    """JSON endpoint: {"url": "..."} -> classification + explanation."""
    if _BUNDLE is None:
        return jsonify({
            "error": "No trained model found. Run: python -m src.train --model rf",
            "detail": _LOAD_ERROR,
        }), 503

    data = request.get_json(silent=True) or {}
    url = (data.get("url") or "").strip()
    if not url:
        return jsonify({"error": "Please enter a URL."}), 400

    try:
        result = explain_url(url, _BUNDLE)
    except Exception as exc:  # noqa: BLE001 - never 500 on weird input
        return jsonify({"error": f"Could not analyze URL: {exc}"}), 400

    # Keep the payload light: don't dump the full feature dict by default,
    # but include a few interesting numbers the UI can show.
    feats = result.get("features", {})
    highlights = {
        "url_length": feats.get("url_length"),
        "num_subdomains": feats.get("num_subdomains"),
        "num_special_chars": feats.get("num_special_chars"),
        "uses_https": feats.get("uses_https"),
        "has_ip_address": feats.get("has_ip_address"),
        "hostname_entropy": round(float(feats.get("hostname_entropy", 0.0)), 2),
    }

    return jsonify({
        "url": result["url"],
        "label": result["label"],
        "is_phishing": result["is_phishing"],
        "probability": result["probability"],
        "reasons": result["reasons"],
        "safe_signals": result["safe_signals"],
        "highlights": highlights,
    })


@app.route("/health")
def health():
    return jsonify({"ok": True, "model_loaded": _BUNDLE is not None})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"\n  Phishing URL Detector running at: http://127.0.0.1:{port}\n")
    app.run(host="127.0.0.1", port=port, debug=True)
