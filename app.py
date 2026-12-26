"""Vercel-compatible web interface and API for the email spam detector."""

import os
from functools import lru_cache
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

if os.environ.get("VERCEL") == "1":
    nltk_data_directory = Path("/tmp/nltk_data")
    nltk_data_directory.mkdir(parents=True, exist_ok=True)
    # NLTK rejects resource directories writable by other accounts.
    os.chmod(nltk_data_directory, 0o700)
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


HOME_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#f5f7fb">
  <title>Email Spam Detector</title>
  <style>
    :root {
      color-scheme: light;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: #172033;
      background: #f5f7fb;
    }
    * { box-sizing: border-box; }
    body {
      min-height: 100vh;
      margin: 0;
      display: grid;
      place-items: center;
      padding: 32px 16px;
      background: radial-gradient(ellipse at top, #e8f0ff 0, #f5f7fb 55%);
    }
    main { width: min(100%, 680px); }
    .brand {
      margin: 0 0 18px;
      color: #395a91;
      font-size: 14px;
      font-weight: 700;
      letter-spacing: .08em;
      text-align: center;
      text-transform: uppercase;
    }
    .panel {
      padding: clamp(24px, 6vw, 48px);
      border: 1px solid #e3e8f1;
      border-radius: 20px;
      background: #fff;
      box-shadow: 0 20px 60px #25365a12;
    }
    h1 { margin: 0; font-size: clamp(30px, 6vw, 42px); letter-spacing: -.04em; }
    .intro { margin: 12px 0 28px; color: #5b667a; line-height: 1.6; }
    label { display: block; margin-bottom: 9px; font-size: 14px; font-weight: 650; }
    textarea {
      display: block;
      width: 100%;
      min-height: 190px;
      padding: 14px 15px;
      resize: vertical;
      border: 1px solid #cfd7e5;
      border-radius: 12px;
      color: inherit;
      font: inherit;
      line-height: 1.55;
    }
    textarea:focus { border-color: #356bd1; outline: 3px solid #356bd126; }
    button {
      width: 100%;
      min-height: 48px;
      margin-top: 16px;
      border: 0;
      border-radius: 11px;
      background: #2457a7;
      color: #fff;
      cursor: pointer;
      font: inherit;
      font-weight: 700;
    }
    button:hover { background: #1d498f; }
    button:disabled { cursor: wait; opacity: .7; }
    .status, .result { margin-top: 20px; padding: 16px; border-radius: 12px; }
    .status { background: #f0f4fb; color: #394a68; }
    .status.error { background: #fff0ef; color: #9c2e28; }
    .result.spam { border: 1px solid #f3c9c5; background: #fff4f2; }
    .result.ham { border: 1px solid #c9e8d7; background: #f1fbf5; }
    .category { margin: 0; font-size: 21px; font-weight: 750; }
    .confidence { margin: 8px 0 0; color: #4c586c; }
    details { margin-top: 18px; color: #4c586c; }
    summary { cursor: pointer; font-weight: 650; }
    pre {
      overflow-wrap: anywhere;
      white-space: pre-wrap;
      font: inherit;
      font-size: 14px;
    }
    footer { margin-top: 20px; color: #6a7485; font-size: 13px; text-align: center; }
    a { color: #2457a7; }
    [hidden] { display: none !important; }
  </style>
</head>
<body>
  <main>
    <p class="brand">Email Spam Detector</p>
    <section class="panel" aria-labelledby="page-title">
      <h1 id="page-title">Check an email</h1>
      <p class="intro">Paste a message below to estimate whether it is spam or a legitimate email. The classifier uses NLP and a trained Naive Bayes model.</p>
      <form id="prediction-form">
        <label for="email">Email message</label>
        <textarea id="email" name="email" placeholder="Paste the subject and body of an email here..." required></textarea>
        <button id="submit-button" type="submit">Detect spam</button>
      </form>
      <p id="status" class="status" role="status" aria-live="polite" hidden></p>
      <section id="result" class="result" aria-live="polite" hidden>
        <p id="category" class="category"></p>
        <p id="confidence" class="confidence"></p>
        <details>
          <summary>Text analyzed by the model</summary>
          <pre id="cleaned-text"></pre>
        </details>
      </section>
    </section>
    <footer>
      Model confidence is an estimate, not a guarantee.
      <a href="/docs">API documentation</a>
    </footer>
  </main>
  <script>
    const form = document.querySelector("#prediction-form");
    const emailInput = document.querySelector("#email");
    const submitButton = document.querySelector("#submit-button");
    const statusMessage = document.querySelector("#status");
    const resultPanel = document.querySelector("#result");

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      statusMessage.hidden = false;
      statusMessage.className = "status";
      statusMessage.textContent = "Analyzing your message...";
      resultPanel.hidden = true;
      submitButton.disabled = true;

      try {
        const response = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email: emailInput.value }),
        });
        const contentType = response.headers.get("content-type") || "";
        const data = contentType.includes("application/json")
          ? await response.json()
          : null;
        if (!response.ok) {
          throw new Error(data && typeof data.detail === "string"
            ? data.detail
            : `Prediction request failed (${response.status}).`);
        }
        if (!data || typeof data !== "object") {
          throw new Error("The prediction service returned an invalid response.");
        }

        document.querySelector("#category").textContent = data.category;
        document.querySelector("#confidence").textContent =
          `Estimated model confidence: ${Number(data.confidence).toFixed(2)}%`;
        document.querySelector("#cleaned-text").textContent =
          data.cleaned_text || "(No words remain.)";
        resultPanel.className =
          `result ${data.prediction === 1 ? "spam" : "ham"}`;
        resultPanel.hidden = false;
        statusMessage.hidden = true;
      } catch (error) {
        statusMessage.className = "status error";
        statusMessage.textContent = error instanceof Error
          ? error.message
          : "The message could not be classified.";
      } finally {
        submitButton.disabled = false;
      }
    });
  </script>
</body>
</html>"""


@lru_cache(maxsize=1)
def load_model_assets():
    """Load the committed model files once per serverless instance."""
    if not MODEL_PATH.is_file() or not VECTORIZER_PATH.is_file():
        raise RuntimeError(
            "The trained model and vectorizer files must be present in models/."
        )

    download_nltk_resources()
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)


@app.get("/", response_class=HTMLResponse)
def root():
    return HOME_PAGE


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
