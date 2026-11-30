# 🛡️ Phishing URL Detector

Classify a URL as **safe** or **malicious** using *lexical* features
(URL length, special characters, subdomains, suspicious TLDs, entropy, …)
plus a **Random Forest** or **XGBoost** classifier.

A compact Cybersecurity + ML project that runs fully offline — no network
calls during feature extraction or prediction, so it's safe to point at
untrusted URLs.

---

## 📁 Project structure

```
phishing_url_detector/
├── src/
│   ├── features.py     # Lexical feature extraction (32 features)
│   ├── dataset.py      # Synthetic dataset generator + real-CSV loader
│   ├── train.py        # Train RF/XGBoost, evaluate, save model bundle
│   └── predict.py      # Load model, classify URLs (CLI + importable API)
├── tests/
│   ├── test_features.py   # Feature-extraction unit tests
│   └── test_pipeline.py   # End-to-end train→save→load→predict tests
├── data/urls.csv       # Generated dataset (url,label)
├── models/             # Saved model bundle + metrics JSON
├── requirements.txt
└── README.md
```

---

## 🚀 Quick start

```bash
cd phishing_url_detector
pip install -r requirements.txt -r requirements-dev.txt   # runtime deps + training/test deps

# 1. (Optional) regenerate the synthetic dataset
python -m src.dataset

# 2. Train a model  (rf = Random Forest, xgb = XGBoost)
python -m src.train --model rf
python -m src.train --model xgb

# 3. Classify URLs
python -m src.predict "http://paypal-secure.login.tk/verify?id=123"
python -m src.predict   # interactive: type URLs, Ctrl-D to quit
```

Example output:

```
🟢 [    SAFE] p(phishing)=0.0001  https://www.google.com/search?q=python
🔴 [PHISHING] p(phishing)=0.9993  http://192.168.1.5:8080/paypal/verify/index.php?id=abc123
🔴 [PHISHING] p(phishing)=0.9894  http://paypal.com@evil-login.tk/account
```

---

## 🖥️ Web interface

A clean, single-page web UI is included (`app.py` + `templates/index.html`). The
template is fully self-contained — inline CSS, vanilla JS, system fonts and
inline SVG icons, with no CDN, font download or build step — so it loads
instantly and renders consistently everywhere.

```bash
cd phishing_url_detector
pip install -r requirements.txt -r requirements-dev.txt
python -m src.train --model rf      # make sure a model exists first
python app.py                       # starts the server
```

Then open **http://127.0.0.1:5000** in your browser. As you type, the URL is broken
down live (scheme · host · path) and classic tricks are flagged immediately —
`paypal.com@evil-login.tk` shows *evil-login.tk* as the real host, raw-IP and
punycode hosts get a warning badge. Press **Analyze** (or `Enter`) and you'll get:

- a clear **Likely phishing / No phishing indicators** verdict,
- the model's **phishing probability**, with the 50 % decision threshold marked,
- the **risk signals** and **positive signals** that drove the decision,
- and a table of the key **lexical features** (URL length, subdomains, HTTPS, host entropy…), each with an explanatory tooltip.

Keyboard: `/` focuses the search box, `Esc` clears it. Recent checks are listed
for the current page session only (never stored) and can be re-run with one click.

> In VS Code you can also just press **F5** and pick **"0) Web app (Flask UI)"**.

| Safe result | Phishing result |
|-------------|-----------------|
| ![safe](preview_safe.png) | ![phishing](preview_phishing.png) |

---

## ☁️ Deploy on Vercel

The Flask app deploys to Vercel as a Python serverless function with **zero
config**: Vercel detects `flask` in `requirements.txt` and the `app` object in
`app.py`, and routes every request to it.

1. Push this repository to GitHub.
2. Go to <https://vercel.com/new>, import the repo and click **Deploy** — leave
   all settings at their defaults.

| File | Why it exists |
|------|---------------|
| `requirements.txt` | **Runtime-only** dependencies (flask, numpy, scikit-learn, joblib). Vercel bundles *every* package listed here into the function and the uncompressed bundle must stay under **500 MB**, so training-only packages must not appear here. |
| `requirements-dev.txt` | pandas, xgboost, pytest — only for training/testing locally. Never installed on Vercel. |
| `.python-version` | Pins the Vercel Python runtime to 3.12. |
| `vercel.json` | `excludeFiles` keeps tests, training data, screenshots and editor config out of the function bundle. |

> **If you ever see**
> `Error: [LAMBDA_SIZE_EXCEEDED] Total bundle size (530.90 MB) exceeds the maximum function size (500 MB)`
> — it means a heavy package (`xgboost` ≈ 200 MB, `pandas` ≈ 90 MB) was added to
> `requirements.txt`. Move it to `requirements-dev.txt` unless the web app really
> imports it at runtime.

---

## 🧪 Run the tests

```bash
python -m pytest -q          # 25 tests, all should pass
```

---

## 🔍 Features used (32 lexical signals)

| Group | Examples |
|-------|----------|
| **Length** | url_length, hostname_length, path_length, query_length, longest_token_length |
| **Character counts** | num_dots, num_hyphens, num_slashes, num_at, num_percent, num_digits, num_special_chars |
| **Ratios** | digit_ratio, letter_ratio |
| **Structure** | num_subdomains, has_ip_address, uses_https, has_port, num_params, has_double_slash_in_path |
| **Obfuscation** | has_at_symbol, shortening_service, has_punycode, hostname_entropy |
| **Reputation hints** | suspicious_tld, num_suspicious_words, tld_length |

The exact ordered list lives in `src.features.FEATURE_NAMES` and is stored
inside every saved model bundle, so training and prediction can never use
mismatched columns.

---

## 🔌 Use it from Python

```python
from src.predict import predict_url, load_bundle

bundle = load_bundle("models/phishing_model.joblib")
print(predict_url("http://bit.ly/3xKp9z", bundle))
# {'url': 'http://bit.ly/3xKp9z', 'label': 'phishing',
#  'is_phishing': True, 'probability': 0.9976}
```

---

## 📊 Train on your own data

Provide a CSV with two columns, `url` and `label` (0 = safe, 1 = phishing):

```bash
python -m src.train --model xgb --data path/to/your_urls.csv
```

---

## ⚠️ Notes & limitations

- The bundled dataset is **synthetic** (generated to mimic real lexical
  patterns) so the project is self-contained and reproducible. The near-perfect
  scores reflect that synthetic separability — **retrain on a real dataset**
  (e.g. PhishTank, UCI Phishing Websites, Kaggle) for production-grade results.
- Detection is purely lexical: it never resolves DNS, fetches pages, or checks
  blocklists. This is fast and safe, but a determined attacker can craft URLs
  that look benign. Combine with host/content-based signals for defense in depth.
