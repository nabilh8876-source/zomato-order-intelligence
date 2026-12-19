"""FastAPI service: the ETA model, the cancel-risk model and the support assistant.

Run from the repo root: PYTHONPATH=. uvicorn app.main:app --port 8000
"""
import hashlib
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

from app.assistant import answer
from mlops.monitoring import MONITOR
from src.features import CATEGORICAL_FEATURES, INPUT_COLUMNS, NUMERIC_FEATURES

ETA_PATH = "models/eta_pipeline.joblib"
CANCEL_PATH = "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"
LOG_PATH = Path("logs/predictions.jsonl")
STATE = {}


def short_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


@asynccontextmanager
async def lifespan(app):
    """Load both pipelines and the threshold once, when the service starts."""
    STATE["eta"] = joblib.load(ETA_PATH)
    STATE["cancel"] = joblib.load(CANCEL_PATH)
    with open(THRESHOLD_PATH, encoding="utf-8") as f:
        STATE["threshold_info"] = json.load(f)
    STATE["eta_version"] = "eta-" + short_hash(ETA_PATH)
    STATE["cancel_version"] = "cancel-" + short_hash(CANCEL_PATH)
    # The ETA model's test RMSE, used to express each estimate's confidence (see predict_eta)
    test = pd.read_csv("data/test.csv")
    residual = test["delivery_time_min"] - STATE["eta"].predict(test)
    STATE["eta_rmse"] = float(np.sqrt((residual ** 2).mean()))
    LOG_PATH.parent.mkdir(exist_ok=True)
    yield
    STATE.clear()


app = FastAPI(title="Zomato Order Intelligence API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def count_invalid_requests(request: Request, exc: RequestValidationError):
    MONITOR.record_error()
    return await request_validation_exception_handler(request, exc)


class Order(BaseModel):
    """One order, with exactly the raw columns in INPUT_COLUMNS."""
    restaurant_id: int = Field(ge=1)
    order_ts: datetime
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: Optional[float] = Field(default=None, gt=0)
    weather: Optional[Literal["clear", "rain", "heavy_rain"]] = None
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def order_frame(order):
    """A one-row DataFrame in the same shape as the training data; blanks become NaN."""
    row = order.model_dump()
    row["order_ts"] = row["order_ts"].strftime("%Y-%m-%d %H:%M:%S")
    frame = pd.DataFrame([row], columns=INPUT_COLUMNS)
    for column in ("order_value_inr", "distance_km"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    frame["weather"] = frame["weather"].astype(object).where(frame["weather"].notna(), np.nan)
    return frame


def log_prediction(endpoint, model_version, prediction, confidence, latency_ms):
    """Append one JSON line per prediction. Never the request body or anything personal."""
    record = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
              "model_version": model_version, "endpoint": endpoint, "prediction": prediction,
              "confidence": confidence, "latency_ms": round(latency_ms, 3)}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@app.get("/")
def welcome():
    return {"message": "Zomato Order Intelligence API: delivery-time estimates, cancellation risk and support answers."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "models": {
            "eta": {"name": type(STATE["eta"].named_steps["model"]).__name__, "version": STATE["eta_version"]},
            "cancel_risk": {"name": type(STATE["cancel"].named_steps["model"]).__name__,
                            "version": STATE["cancel_version"], "threshold": STATE["threshold_info"]["threshold"]},
        },
        "input_columns": INPUT_COLUMNS,
        "features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
    }


@app.get("/metrics")
def metrics():
    return MONITOR.snapshot()


@app.post("/predict/eta")
def predict_eta(order: Order):
    start = time.perf_counter()
    eta = float(STATE["eta"].predict(order_frame(order))[0])
    latency = (time.perf_counter() - start) * 1000
    # Confidence for an ETA: 1 - (typical error / estimate), using the model's test RMSE, kept between 0 and 1
    confidence = round(min(max(1 - STATE["eta_rmse"] / eta, 0.0), 1.0), 4) if eta > 0 else 0.0
    MONITOR.record(latency)
    log_prediction("/predict/eta", STATE["eta_version"], round(eta, 4), confidence, latency)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel_risk(order: Order):
    start = time.perf_counter()
    probability = float(STATE["cancel"].predict_proba(order_frame(order))[0, 1])
    threshold = STATE["threshold_info"]["threshold"]
    flag = probability >= threshold
    latency = (time.perf_counter() - start) * 1000
    MONITOR.record(latency, flagged=flag)
    log_prediction("/predict/cancel-risk", STATE["cancel_version"], round(probability, 6),
                   round(max(probability, 1 - probability), 6), latency)
    return {"cancel_probability": probability, "flag": flag, "threshold": threshold,
            "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support_ask(body: Question):
    start = time.perf_counter()
    result = answer(body.question)
    latency = (time.perf_counter() - start) * 1000
    MONITOR.record(latency)
    similarity = result["guardrails"].get("similarity", {}).get("top_dense_similarity")
    log_prediction("/support/ask", "assistant-stub", "refused" if result["refused"] else "answered", similarity, latency)
    return result
