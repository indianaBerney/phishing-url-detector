"""Train the phishing URL classifier on the PhiUSIIL dataset (UCI id 967).

Usage:
    python train.py                       # downloads the dataset from UCI
    python train.py --csv PhiUSIIL.csv    # or use a local copy of the CSV

Writes model/model.joblib (the served model and its feature names) and
model/metrics.json (test-set scores, feature importance, bias checks).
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

from features import FEATURE_NAMES, HOST_FEATURE_NAMES, extract_features

SEED = 42
SERVED_MODEL = "domain_only_gradient_boosting"

# Sanity check outside the dataset. Legitimate URLs *with a path* never occur
# in PhiUSIIL, so the test set cannot reveal how the model treats them.
REAL_WORLD_LEGITIMATE = [
    "https://github.com/indianaBerney/phishing-url-detector",
    "https://en.wikipedia.org/wiki/Phishing",
    "https://docs.python.org/3/library/urllib.parse.html",
    "https://cloud.google.com/run/docs",
    "https://stackoverflow.com/questions/tagged/python",
    "https://www.admin.ch/gov/fr/accueil.html",
    "https://www.unil.ch/hec/home.html",
    "http://example.com/",
]
# Hand-written URLs that follow common phishing patterns (not real sites).
TYPICAL_PHISHING = [
    "http://paypal-login-verify.xyz/account/update",
    "http://192.168.10.5/secure/login.php",
    "https://secure-update-account.com-verify.info/signin",
    "http://appleid.apple.com.verify-account-security.top/",
    "http://xn--pypal-4ve.com/login",
    "https://bank-secure-confirm-4821.online/webscr?cmd=login",
]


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
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
    }


def real_world_check(model, names: list[str]) -> dict:
    def flagged(urls):
        X = np.array([extract_features(u, names) for u in urls])
        return [u for u, p in zip(urls, model.predict_proba(X)[:, 1]) if p >= 0.5]

    wrongly_flagged = flagged(REAL_WORLD_LEGITIMATE)
    caught = flagged(TYPICAL_PHISHING)
    return {
        "legitimate_flagged_as_phishing": f"{len(wrongly_flagged)}/{len(REAL_WORLD_LEGITIMATE)}",
        "typical_phishing_caught": f"{len(caught)}/{len(TYPICAL_PHISHING)}",
        "legitimate_urls_wrongly_flagged": wrongly_flagged,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="local copy of PhiUSIIL_Phishing_URL_Dataset.csv")
    parser.add_argument("--out", default="model", help="output directory")
    args = parser.parse_args()

    df = load_dataset(args.csv)
    print(f"Phishing share: {df['is_phishing'].mean():.1%}")

    start = time.time()
    X_full = np.array([extract_features(u) for u in df["url"]])
    X_host = np.array([extract_features(u, HOST_FEATURE_NAMES) for u in df["url"]])
    y = df["is_phishing"].to_numpy()
    print(f"Features computed in {time.time() - start:.1f} s")

    idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.2,
                                           stratify=y, random_state=SEED)
    y_train, y_test = y[idx_train], y[idx_test]

    experiments = {
        "full_url_logistic_regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), X_full, FEATURE_NAMES),
        "full_url_gradient_boosting": (
            HistGradientBoostingClassifier(random_state=SEED), X_full, FEATURE_NAMES),
        "domain_only_gradient_boosting": (
            HistGradientBoostingClassifier(random_state=SEED), X_host, HOST_FEATURE_NAMES),
    }
    results, fitted = {}, {}
    for name, (model, X, names) in experiments.items():
        start = time.time()
        model.fit(X[idx_train], y_train)
        results[name] = evaluate(model, X[idx_test], y_test)
        results[name]["train_seconds"] = round(time.time() - start, 1)
        results[name]["features"] = len(names)
        results[name]["real_world_check"] = real_world_check(model, names)
        fitted[name] = (model, X, names)
        r = results[name]
        print(f"\n{name}: accuracy {r['accuracy']}, precision {r['precision']}, "
              f"recall {r['recall']}, f1 {r['f1']}, roc_auc {r['roc_auc']}")
        print(f"  real-world check: {r['real_world_check']}")

    # Which features does each gradient boosting model rely on?
    rng = np.random.default_rng(SEED)
    sample = rng.choice(idx_test, size=min(5000, len(idx_test)), replace=False)
    importance = {}
    for name in ("full_url_gradient_boosting", SERVED_MODEL):
        model, X, names = fitted[name]
        imp = permutation_importance(model, X[sample], y[sample], scoring="f1",
                                     n_repeats=5, random_state=SEED)
        ranked = sorted(zip(names, imp.importances_mean), key=lambda t: -t[1])[:8]
        importance[name] = [{"feature": f, "importance": round(float(v), 4)} for f, v in ranked]

    # Dataset bias check: share of bare domains (no path) and of HTTPS per class.
    stripped = df["url"].str.replace(r"^[a-zA-Z]+://", "", regex=True).str.rstrip("/")
    no_path = stripped.str.count("/") == 0
    https = df["url"].str.lower().str.startswith("https://")
    legit, phish = df["is_phishing"] == 0, df["is_phishing"] == 1
    bias = {
        "legitimate_urls_without_path": round(float(no_path[legit].mean()), 4),
        "phishing_urls_without_path": round(float(no_path[phish].mean()), 4),
        "legitimate_urls_https": round(float(https[legit].mean()), 4),
        "phishing_urls_https": round(float(https[phish].mean()), 4),
    }

    metrics = {
        "dataset": {"name": "PhiUSIIL Phishing URL (UCI id 967)", "urls": len(df),
                    "phishing_share": round(float(y.mean()), 4),
                    "train_size": len(idx_train), "test_size": len(idx_test)},
        "models": results,
        "served_model": SERVED_MODEL,
        "top_features": importance,
        "bias_check": bias,
    }

    model, _, names = fitted[SERVED_MODEL]
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    joblib.dump({"model": model, "feature_names": names, "name": SERVED_MODEL}, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\n" + json.dumps({"top_features": importance, "bias_check": bias}, indent=2))
    print(f"\nServed model: {SERVED_MODEL}. Saved {out / 'model.joblib'} and {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
