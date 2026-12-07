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

from features import FEATURE_NAMES, extract_features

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
    if bundle["feature_names"] != FEATURE_NAMES:
        raise RuntimeError("The model was trained with different features than features.py")
    return bundle


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model()["model"]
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
    proba = float(state["model"].predict_proba([extract_features(url)])[0, 1])
    return Prediction(url=url, verdict="phishing" if proba >= 0.5 else "legitimate",
                      phishing_probability=round(proba, 4))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction)
def predict_post(body: UrlIn) -> Prediction:
    return predict(body.url)


@app.get("/predict", response_model=Prediction)
def predict_get(url: str = Query(min_length=1, max_length=MAX_URL_LENGTH)) -> Prediction:
    if not url.strip():
        raise HTTPException(status_code=422, detail="url is empty")
    return predict(url)
