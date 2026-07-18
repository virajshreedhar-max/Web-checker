"""
Train a phishing-URL classifier (Random Forest or XGBoost).

Usage
-----
    python -m src.train --model rf
    python -m src.train --model xgb --data data/urls.csv

The trained model is saved as a single artifact bundle (model + feature
names + metadata) so prediction is always consistent with training.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# Support both "python -m src.train" and "python src/train.py".
try:
    from .features import FEATURE_NAMES, extract_features
    from .dataset import generate_dataset, load_csv
except ImportError:  # pragma: no cover - fallback for direct execution
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from features import FEATURE_NAMES, extract_features  # type: ignore
    from dataset import generate_dataset, load_csv  # type: ignore

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
_MODEL_DIR = os.path.join(_ROOT, "models")
_MODEL_PATH = os.path.join(_MODEL_DIR, "phishing_model.joblib")


def build_feature_matrix(urls) -> np.ndarray:
    """Vectorize a sequence of URLs into a 2D numpy array."""
    rows = []
    for u in urls:
        feats = extract_features(u)
        rows.append([feats[name] for name in FEATURE_NAMES])
    return np.asarray(rows, dtype=float)


def make_model(kind: str):
    """Instantiate the requested classifier."""
    kind = kind.lower()
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
            class_weight="balanced",
        )
    if kind == "xgb":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:  # pragma: no cover
            raise SystemExit(
                "xgboost is not installed. Run: pip install xgboost\n"
                "Or train with --model rf"
            ) from exc
        return XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
    raise ValueError(f"Unknown model kind: {kind!r}. Use 'rf' or 'xgb'.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train phishing URL classifier")
    parser.add_argument("--model", choices=["rf", "xgb"], default="rf",
                        help="Classifier type: rf=RandomForest, xgb=XGBoost")
    parser.add_argument("--data", default=None,
                        help="Path to CSV with columns url,label. "
                             "If omitted, a synthetic dataset is generated.")
    parser.add_argument("--n-samples", type=int, default=4000,
                        help="Synthetic dataset size (used only if --data omitted)")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--no-cv", action="store_true",
                        help="Skip cross-validation (faster)")
    parser.add_argument("--out", default=_MODEL_PATH, help="Output model path")
    args = parser.parse_args()

    # ----- Load data -----
    if args.data:
        print(f"[data] Loading {args.data}")
        df = load_csv(args.data)
    else:
        print(f"[data] Generating synthetic dataset (n={args.n_samples})")
        df = generate_dataset(n_samples=args.n_samples)

    if len(df) < 20:
        raise SystemExit("Dataset too small to train/evaluate meaningfully.")

    print(f"[data] {len(df)} rows | class balance: "
          f"{df['label'].value_counts().to_dict()}")

    # ----- Features -----
    print("[features] Extracting lexical features ...")
    X = build_feature_matrix(df["url"].tolist())
    y = df["label"].to_numpy(dtype=int)

    # Guard: stratified split needs at least 2 of each class.
    stratify = y if len(np.unique(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=stratify
    )

    # ----- Train -----
    model = make_model(args.model)
    print(f"[train] Fitting {args.model} on {len(X_train)} samples ...")
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0
    print(f"[train] Done in {train_time:.2f}s")

    # ----- Evaluate -----
    y_pred = model.predict(X_test)
    # predict_proba may be absent for some configs; guard it.
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:  # pragma: no cover
        y_proba = y_pred.astype(float)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
    }
    if len(np.unique(y_test)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))

    print("\n===== Evaluation (held-out test set) =====")
    for k, v in metrics.items():
        print(f"  {k:>10}: {v:.4f}")
    print("\nConfusion matrix [rows=true, cols=pred]:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["safe", "phishing"],
                                zero_division=0))

    # ----- Cross-validation -----
    if not args.no_cv and len(np.unique(y)) > 1:
        print("[cv] Running 5-fold cross-validation (f1) ...")
        cv_scores = cross_val_score(make_model(args.model), X, y, cv=5,
                                    scoring="f1", n_jobs=-1)
        print(f"[cv] f1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        metrics["cv_f1_mean"] = float(cv_scores.mean())
        metrics["cv_f1_std"] = float(cv_scores.std())

    # ----- Feature importances -----
    if hasattr(model, "feature_importances_"):
        importances = sorted(
            zip(FEATURE_NAMES, model.feature_importances_),
            key=lambda x: x[1], reverse=True,
        )
        print("\nTop 10 features:")
        for name, imp in importances[:10]:
            print(f"  {name:>24}: {imp:.4f}")

    # ----- Persist -----
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    bundle = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "model_kind": args.model,
        "metrics": metrics,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    joblib.dump(bundle, args.out)
    print(f"\n[save] Model bundle written to {args.out}")

    # Also save metrics as JSON for convenience.
    metrics_path = os.path.splitext(args.out)[0] + "_metrics.json"
    with open(metrics_path, "w") as fh:
        json.dump({k: v for k, v in bundle.items()
                   if k in {"model_kind", "metrics", "trained_at",
                            "n_train", "n_test"}}, fh, indent=2)
    print(f"[save] Metrics written to {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
