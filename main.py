"""FastAPI service that scores a URL with the trained model.

The model is downloaded from Cloud Storage at startup (MODEL_URI=gs://...),
or read from a local file (MODEL_PATH) when running on a laptop.
"""

import os
import tempfile
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from features import FEATURE_NAMES, HOST_FEATURE_NAMES, extract_features

MAX_URL_LENGTH = 2048
state: dict = {}


def load_model() -> dict:
    uri = os.environ.get("MODEL_URI")
    if uri:
        from google.cloud import storage
        bucket_name, _, blob_name = uri.removeprefix("gs://").partition("/")
        path = os.path.join(tempfile.gettempdir(), "model.joblib")
        storage.Client().bucket(bucket_name).blob(blob_name).download_to_filename(path)
    else:
        path = os.environ.get("MODEL_PATH", "model/model.joblib")
    bundle = joblib.load(path)
    unknown = set(bundle["feature_names"]) - set(FEATURE_NAMES) - set(HOST_FEATURE_NAMES)
    if unknown:
        raise RuntimeError(f"The model uses features that features.py does not know: {unknown}")
    return bundle


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = load_model()
    state["model"] = bundle["model"]
    state["feature_names"] = bundle["feature_names"]
    state["model_name"] = bundle.get("name", "unknown")
    yield


app = FastAPI(title="Phishing URL detector", version="1.0", lifespan=lifespan)


class UrlIn(BaseModel):
    url: str = Field(min_length=1, max_length=MAX_URL_LENGTH,
                     examples=["http://secure-login.paypa1-account.com/verify"])


class Prediction(BaseModel):
    url: str
    verdict: str
    phishing_probability: float


def predict(url: str) -> Prediction:
    features = extract_features(url, state["feature_names"])
    proba = float(state["model"].predict_proba([features])[0, 1])
    return Prediction(url=url, verdict="phishing" if proba >= 0.5 else "legitimate",
                      phishing_probability=round(proba, 4))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in state, "model": state.get("model_name")}


@app.post("/predict", response_model=Prediction)
def predict_post(body: UrlIn) -> Prediction:
    return predict(body.url)


@app.get("/predict", response_model=Prediction)
def predict_get(url: str = Query(min_length=1, max_length=MAX_URL_LENGTH)) -> Prediction:
    if not url.strip():
        raise HTTPException(status_code=422, detail="url is empty")
    return predict(url)
