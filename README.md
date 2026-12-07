# Phishing URL Detector on Google Cloud

A machine learning API that estimates whether a URL is phishing, using only the URL string.
The model is trained with scikit-learn on 235,000 labelled URLs, stored in **Cloud Storage**,
and served by a FastAPI container on **Cloud Run** (region `europe-west6`, Zurich).

**Live demo:** https://phishing-url-detector-752111515663.europe-west6.run.app/docs

```bash
$ curl "https://phishing-url-detector-752111515663.europe-west6.run.app/predict?url=http://paypal-login-verify.xyz/account/update"
{"url":"http://paypal-login-verify.xyz/account/update","verdict":"phishing","phishing_probability":0.9868}
```

The most interesting part of this project is not the model, but **why the model with 99.6% accuracy
is not the one being served** (see [Results](#results)).

## Architecture

```
                 Cloud Shell                         Google Cloud (europe-west6, Zurich)
┌────────────────────────────────────┐     ┌──────────────────────────────────────────────┐
│ PhiUSIIL dataset (UCI, 235k URLs)  │     │  Cloud Storage bucket (private)              │
│   → features.py (URL features)     │     │    model.joblib, metrics.json                │
│   → train.py (scikit-learn)        │────>│              │ read-only                     │
│   → model.joblib + metrics.json    │     │              ▼                               │
└────────────────────────────────────┘     │  Cloud Run service (FastAPI container)       │
                                           │    dedicated service account,                │
User ── GET/POST /predict ────────────────>│    storage.objectViewer on the bucket only   │
                                           └──────────────────────────────────────────────┘
```

1. **Features** (`features.py`): lexical features computed from the URL alone, such as length,
   dots, hyphens, digits, IP address as host, `@` sign, punycode, URL shorteners, suspicious words
   (`login`, `verify`, `account`...) and the entropy of the domain name.
   The page is never downloaded, so a prediction is fast and never touches a malicious site.
   The API and the training script import the same module, so features cannot drift apart.
2. **Training** (`train.py`): duplicates removed, stratified 80/20 split, three models compared,
   permutation feature importance, a dataset bias check and a check on URLs outside the dataset.
3. **Serving** (`main.py`): the container downloads the model from Cloud Storage at startup
   and exposes `/predict` and `/health`.

## Results

### Three models, two ways of measuring them

| Model | Features | Test accuracy | Test F1 | ROC AUC | Real legitimate URLs flagged as phishing | Typical phishing URLs caught |
|---|---|---|---|---|---|---|
| Logistic regression, full URL | 22 | 99.38% | 0.993 | 0.996 | **8 / 8** | 6 / 6 |
| Gradient boosting, full URL | 22 | **99.58%** | **0.995** | **0.998** | **8 / 8** | 6 / 6 |
| **Gradient boosting, domain only (served)** | 13 | 80.90% | 0.737 | 0.843 | **3 / 8** | 6 / 6 |

Test set: 47,074 URLs (20%, stratified). The "real" legitimate URLs are 8 everyday pages that are
*not* in the dataset, such as `github.com/...`, `en.wikipedia.org/wiki/...`, `www.admin.ch/gov/...`
and `www.unil.ch/hec/...`. The phishing URLs are 6 hand-written examples of common patterns
(IP address as host, look-alike domains, punycode, `paypal-login-verify.xyz`...).

### Why the 99.6% model is useless in practice

The full-URL models score almost perfectly on the test set, yet flag **every** real legitimate URL
with a path as phishing. The bias check in `train.py` explains why:

| In the PhiUSIIL dataset | Legitimate URLs | Phishing URLs |
|---|---|---|
| URL is a bare domain, without a path | **100%** | 72% |
| URL uses HTTPS | **100%** | 49% |

Every legitimate URL in the dataset is a home page such as `https://www.example.com`. The two most
important features of the full-URL model are `is_https` (permutation importance 0.28) and
`num_slashes` (0.21): the model learned "has a path, or no HTTPS, means phishing". This holds in the
dataset, so the test set cannot reveal it, but it is false on the real web.

### What I changed

1. **Domain-only model**: ignore the scheme and the path, and compute features on the host name only.
   This removed most errors (8/8 → 3/8), but the remaining errors were the three domains *without*
   `www.` (`github.com`, `stackoverflow.com`, `example.com`): the dataset's legitimate URLs almost
   always start with `www.`.
2. **Strip `www.`** before computing the domain features. The remaining errors are now domains with
   a subdomain (`en.wikipedia.org`, `docs.python.org`, `cloud.google.com`): the dataset contains
   no legitimate subdomains at all.

Each fix revealed the next artefact of the dataset. Going further needs **better data**
(legitimate URLs with paths and subdomains), not a better model. The served model loses 19 points of
test accuracy but behaves much more sensibly on real URLs, which is what matters for a deployed service.

Most important features of the served model: number of dots in the domain (0.12), domain length (0.06),
number of digits (0.06), TLD length (0.06), entropy (0.03) and hyphens (0.02).

### Live API

```
GET /predict?url=http://paypal-login-verify.xyz/account/update  → phishing    (0.9868)
GET /predict?url=http://192.168.10.5/secure/login.php           → phishing    (0.9997)
GET /predict?url=https://www.unil.ch/hec/home.html              → legitimate  (0.2806)
GET /predict?url=https://github.com/indianaBerney               → legitimate  (0.2297)
POST /predict {"url": "https://www.admin.ch"}                   → legitimate  (0.2845)
GET /predict?url=<3,000 characters>                             → HTTP 422
```

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Service status and the name of the loaded model |
| `GET /predict?url=...` | Score a URL (easy to try in a browser) |
| `POST /predict` with `{"url": "..."}` | Same, as JSON |
| `GET /docs` | Interactive documentation (Swagger UI), generated by FastAPI |

URLs are limited to 2,048 characters; empty or longer input returns `422`.

## Run it yourself

### Locally

```bash
pip install -r requirements-train.txt
python -m pytest            # unit tests of the feature extraction
python train.py             # downloads the dataset from UCI, writes model/
MODEL_PATH=model/model.joblib uvicorn main:app --reload
```

### On Google Cloud (from Cloud Shell)

```bash
PROJECT_ID=$(gcloud config get-value project)
PROJECT_NUMBER=$(gcloud projects describe $PROJECT_ID --format='value(projectNumber)')
REGION=europe-west6
BUCKET=gs://$PROJECT_ID-phishing-model

# 1. Enable the services
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
    artifactregistry.googleapis.com storage.googleapis.com

# 2. Train and store the model in a private bucket
python train.py
gcloud storage buckets create $BUCKET --location=$REGION --uniform-bucket-level-access
gcloud storage cp model/model.joblib model/metrics.json $BUCKET/

# 3. A dedicated runtime service account that can only read this bucket
gcloud iam service-accounts create phishing-api
SA=phishing-api@$PROJECT_ID.iam.gserviceaccount.com
gcloud storage buckets add-iam-policy-binding $BUCKET \
    --member=serviceAccount:$SA --role=roles/storage.objectViewer

# 4. Allow Cloud Build to build from source (needed on recent projects)
gcloud projects add-iam-policy-binding $PROJECT_ID \
    --member=serviceAccount:$PROJECT_NUMBER-compute@developer.gserviceaccount.com \
    --role=roles/run.builder

# 5. Build and deploy the container
gcloud run deploy phishing-url-detector --source . --region=$REGION \
    --service-account=$SA --set-env-vars=MODEL_URI=$BUCKET/model.joblib \
    --memory=512Mi --max-instances=2 --allow-unauthenticated
```

## Security choices

- **Least privilege**: the service runs with its own service account, which can only read the
  model bucket. It does not use the default Compute Engine service account, which often has the
  broad Editor role.
- **Private bucket** with uniform bucket-level access: the model is not public.
- **No secrets** in the code or the image: Cloud Run authenticates to Cloud Storage with its
  service account identity.
- **Input validation**: URL length limited, schema checked by Pydantic.
- **Unprivileged container**: the app runs as a non-root user.
- **Cost and abuse limit**: `--max-instances=2`; Cloud Run scales to zero when idle.
- **No fetching**: the URL to analyse is never opened, so the service cannot be used to reach
  internal addresses (no SSRF) and never downloads malicious content.

## Limitations

- **Dataset bias.** See [Results](#results). Legitimate URLs with a subdomain are still often
  flagged; the fix is more representative training data.
- **URL only.** Phishing pages on legitimate hosting (Google Docs, compromised sites) or with a
  clean-looking domain will be missed. Page content, domain age or reputation lists would help.
- **Small real-world check.** 8 legitimate and 6 phishing URLs show the problem clearly, but are far
  too few to measure real-world accuracy.
- **Snapshot.** Phishing evolves quickly; a production system would retrain regularly on fresh data.
- This is a learning project, not a security product.

## Dataset

Prasad, A. & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)* [Dataset].
UCI Machine Learning Repository, id 967. 134,850 legitimate and 100,945 phishing URLs
(235,370 after removing duplicates; 42.7% phishing).

## Repository layout

| File | Purpose |
|---|---|
| `features.py` | URL feature extraction, shared by training and API |
| `train.py` | Training, evaluation, feature importance, bias and real-world checks |
| `main.py` | FastAPI service |
| `Dockerfile` | Container image for Cloud Run |
| `tests/` | Unit tests of the features |
| `requirements.txt` / `requirements-train.txt` | Serving / training dependencies (pinned) |
