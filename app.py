"""Vercel-compatible API for the email spam detector."""

import os
from functools import lru_cache
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

if os.environ.get("VERCEL") == "1":
    nltk_data_directory = Path("/tmp/nltk_data")
    nltk_data_directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NLTK_DATA", str(nltk_data_directory))

from email_spam_detector import (  # noqa: E402
    MODEL_PATH,
    VECTORIZER_PATH,
    download_nltk_resources,
    predict_email,
)


app = FastAPI(
    title="Email Spam Detector API",
    description="Classify email text as spam or ham.",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    email: str = Field(min_length=1, description="Email text to classify.")


@lru_cache(maxsize=1)
def load_model_assets():
    """Load the committed model files once per serverless instance."""
    if not MODEL_PATH.is_file() or not VECTORIZER_PATH.is_file():
        raise RuntimeError(
            "The trained model and vectorizer files must be present in models/."
        )

    download_nltk_resources()
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)


@app.get("/")
def root():
    return {
        "message": "Email Spam Detector API",
        "docs": "/docs",
        "prediction_endpoint": "POST /api/predict",
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict")
def classify_email(request: PredictionRequest):
    if not request.email.strip():
        raise HTTPException(
            status_code=422,
            detail="Enter an email containing readable words.",
        )

    model, vectorizer = load_model_assets()
    result = predict_email(request.email, model, vectorizer)
    if result is None:
        raise HTTPException(
            status_code=422,
            detail="No readable words remain after preprocessing.",
        )
    return result
