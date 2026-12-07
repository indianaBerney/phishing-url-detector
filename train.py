"""Train the phishing URL classifier on the PhiUSIIL dataset (UCI id 967).

Usage:
    python train.py                       # downloads the dataset from UCI
    python train.py --csv PhiUSIIL.csv    # or use a local copy of the CSV

Writes model/model.joblib (the model and its feature names) and
model/metrics.json (the evaluation on a held-out test set).
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_NAMES, extract_features

SEED = 42


def load_dataset(csv_path: str | None) -> pd.DataFrame:
    """Return a DataFrame with two columns: url, is_phishing (1 = phishing)."""
    if csv_path:
        raw = pd.read_csv(csv_path, usecols=["URL", "label"])
    else:
        from ucimlrepo import fetch_ucirepo
        data = fetch_ucirepo(id=967).data
        raw = pd.concat([data.features[["URL"]], data.targets], axis=1)
    # In PhiUSIIL, label 1 means legitimate and 0 means phishing: invert it.
    df = pd.DataFrame({"url": raw["URL"].astype(str), "is_phishing": 1 - raw["label"].astype(int)})
    before = len(df)
    df = df.drop_duplicates(subset="url").reset_index(drop=True)
    print(f"Loaded {before} URLs, {before - len(df)} duplicates removed, {len(df)} kept")
    return df


def evaluate(model, X, y) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "roc_auc": round(roc_auc_score(y, proba), 4),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="local copy of PhiUSIIL_Phishing_URL_Dataset.csv")
    parser.add_argument("--out", default="model", help="output directory")
    args = parser.parse_args()

    df = load_dataset(args.csv)
    print(f"Phishing share: {df['is_phishing'].mean():.1%}")

    start = time.time()
    X = np.array([extract_features(u) for u in df["url"]])
    y = df["is_phishing"].to_numpy()
    print(f"Features computed in {time.time() - start:.1f} s, shape {X.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "gradient_boosting": HistGradientBoostingClassifier(random_state=SEED),
    }
    results = {}
    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        results[name] = evaluate(model, X_test, y_test)
        results[name]["train_seconds"] = round(time.time() - start, 1)
        print(f"{name}: {results[name]}")

    best = models["gradient_boosting"]

    # Which features does the model rely on? Permutation importance on a sample.
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_test), size=min(5000, len(X_test)), replace=False)
    imp = permutation_importance(best, X_test[idx], y_test[idx], scoring="f1",
                                 n_repeats=5, random_state=SEED)
    importance = sorted(zip(FEATURE_NAMES, imp.importances_mean), key=lambda t: -t[1])

    # Dataset bias check: how often is the URL just a domain, with no path?
    no_path = df["url"].str.replace(r"^[a-zA-Z]+://", "", regex=True).str.rstrip("/").str.count("/") == 0
    bias = {
        "legitimate_urls_without_path": round(float(no_path[df["is_phishing"] == 0].mean()), 4),
        "phishing_urls_without_path": round(float(no_path[df["is_phishing"] == 1].mean()), 4),
    }

    metrics = {
        "dataset": {"name": "PhiUSIIL Phishing URL (UCI id 967)", "urls": len(df),
                    "phishing_share": round(float(y.mean()), 4),
                    "train_size": len(y_train), "test_size": len(y_test)},
        "models": results,
        "selected_model": "gradient_boosting",
        "top_features": [{"feature": f, "importance": round(float(v), 4)} for f, v in importance[:8]],
        "bias_check": bias,
    }

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    joblib.dump({"model": best, "feature_names": FEATURE_NAMES}, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ("top_features", "bias_check")}, indent=2))
    print(f"Saved {out / 'model.joblib'} and {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
