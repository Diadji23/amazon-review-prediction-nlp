"""REST API serving the trained sentiment pipeline.

Run locally::

    uvicorn review_sentiment.api:app --reload

Configuration (environment variables):
    MODEL_PATH    path to the joblib pipeline   (default: models/sentiment_pipeline.joblib)
    METRICS_PATH  path to the training metrics  (default: reports/metrics.json)
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from review_sentiment import __version__
from review_sentiment.data import LABEL_NAMES
from review_sentiment.modeling import explain, load_model

logger = logging.getLogger("review_sentiment.api")

STATIC_DIR = Path(__file__).parent / "static"
MAX_TEXT_LENGTH = 5_000
MAX_BATCH_SIZE = 100

ReviewText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT_LENGTH)
]


class ReviewIn(BaseModel):
    text: ReviewText = Field(
        description="Raw review text (English).",
        examples=["The coffee tastes stale and the bag arrived torn. Would not buy again."],
    )


class BatchIn(BaseModel):
    texts: list[ReviewText] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        examples=[["Delicious, my kids love it!", "Way too salty, total waste of money."]],
    )


class TermWeight(BaseModel):
    term: str
    weight: float = Field(description="Signed contribution: > 0 pushes towards positive.")


class Prediction(BaseModel):
    sentiment: Literal["positive", "negative"]
    confidence: float = Field(ge=0.5, le=1.0, description="Probability of the predicted class.")
    probability_positive: float = Field(ge=0.0, le=1.0)


class ExplainedPrediction(Prediction):
    explanation: list[TermWeight] = Field(
        description="Terms of the review that weighed most in the decision."
    )


class BatchOut(BaseModel):
    predictions: list[Prediction]


def _settings() -> tuple[Path, Path]:
    model_path = Path(os.getenv("MODEL_PATH", "models/sentiment_pipeline.joblib"))
    metrics_path = Path(os.getenv("METRICS_PATH", "reports/metrics.json"))
    return model_path, metrics_path


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path, metrics_path = _settings()
    app.state.model = None
    app.state.metrics = None
    try:
        app.state.model = load_model(model_path)
        logger.info("Model loaded from %s", model_path)
    except FileNotFoundError:
        logger.error("No model at %s - run `python -m review_sentiment.train` first", model_path)
    if metrics_path.exists():
        app.state.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    yield


app = FastAPI(
    title="Amazon Review Sentiment API",
    description=(
        "Classifies English product reviews as positive or negative and explains "
        "which words drove each decision."
    ),
    version=__version__,
    lifespan=lifespan,
)


def _model(request: Request):
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return model


def _to_prediction(p_pos: float) -> dict:
    label = int(p_pos >= 0.5)
    return {
        "sentiment": LABEL_NAMES[label],
        "confidence": round(float(max(p_pos, 1 - p_pos)), 4),
        "probability_positive": round(float(p_pos), 4),
    }


@app.get("/", include_in_schema=False)
def demo_page() -> FileResponse:
    """Minimal browser demo of the API."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", tags=["ops"])
def health(request: Request) -> dict:
    """Liveness/readiness probe: 200 only once the model is in memory."""
    _model(request)
    return {"status": "ok", "model_loaded": True, "version": __version__}


@app.get("/model", tags=["ops"])
def model_info(request: Request) -> dict:
    """Model card: what is deployed and how it scored on the held-out test set."""
    _model(request)
    metrics = request.app.state.metrics
    if metrics is None:
        raise HTTPException(status_code=404, detail="Metrics file not found")
    return {
        "model": metrics["model"],
        "dataset": metrics["dataset"],
        "test": {k: v for k, v in metrics["test"].items() if k != "confusion_matrix"},
        "baseline_majority_class_test": metrics["baseline_majority_class_test"],
    }


@app.post("/predict", response_model=ExplainedPrediction, tags=["prediction"])
def predict(review: ReviewIn, request: Request) -> dict:
    """Predict the sentiment of one review, with a word-level explanation."""
    model = _model(request)
    p_pos = float(model.predict_proba([review.text])[0, 1])
    explanation = [{"term": t, "weight": w} for t, w in explain(model, review.text, top_k=6)]
    return {**_to_prediction(p_pos), "explanation": explanation}


@app.post("/predict/batch", response_model=BatchOut, tags=["prediction"])
def predict_batch(batch: BatchIn, request: Request) -> dict:
    """Predict up to 100 reviews in one vectorised call."""
    model = _model(request)
    probas = np.asarray(model.predict_proba(batch.texts))[:, 1]
    return {"predictions": [_to_prediction(p) for p in probas]}
