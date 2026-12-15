"""Lab 10, task 2: REST service for the Fashion-MNIST CNN (ONNX Runtime, CPU).

    uvicorn app:app --app-dir lab10/src --port 8010         (from the repo root)

Endpoints
  GET  /health   -> {"status": "ok", "model_version", "model_sha256", "uptime_s"}
  POST /predict  <- {"image": [[28 floats] x 28]}  normalised pixels, (x/255 - 0.2860) / 0.3530
                 -> {"label", "class_name", "confidence", "probabilities"[10], "model_version", "latency_ms"}
Every input problem (wrong shape, out of range, NaN, non-numeric, missing field, bad JSON) is a
400 with a readable message; FastAPI's default 422 is replaced by a 400.
The model is loaded once at startup (lifespan). Every /predict is appended to logs/requests.jsonl
(or $LAB10_LOG): time, input sha256, prediction, confidence, latency, plus input summary statistics
for drift monitoring (no raw pixels are stored).
"""
import hashlib
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from inference import Predictor
from preprocessing import LAB_DIR, Schema, load_cfg

CFG = load_cfg()
SCHEMA = Schema(CFG)
log = logging.getLogger("lab10")


class RequestLogger:
    """Append-only JSONL request log (one line per prediction), safe for concurrent requests."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def write(self, rec):
        line = json.dumps(rec, separators=(",", ":"))
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def log_path():
    p = os.environ.get("LAB10_LOG") or CFG["logging"]["path"]
    return Path(p) if Path(p).is_absolute() else LAB_DIR / p


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor(CFG)            # loaded once, shared by all requests
    app.state.req_log = RequestLogger(log_path())
    app.state.started = time.time()
    log.info("model %s loaded from %s", app.state.predictor.version, app.state.predictor.path)
    yield


app = FastAPI(title="Fashion-MNIST classifier (Lab 10)", version="1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")      # strict: "0.5" (a string) is not a number
    image: List[List[float]] = Field(..., description="28 x 28 normalised pixels, (x/255 - 0.2860) / 0.3530")

    @field_validator("image")
    @classmethod
    def check_image(cls, v):
        SCHEMA.validate(v)          # shape, NaN / inf, value range -> ValueError -> 400
        return v


class PredictResponse(BaseModel):
    label: int
    class_name: str
    confidence: float
    probabilities: List[float]
    model_version: str
    latency_ms: float


@app.exception_handler(RequestValidationError)
async def validation_400(request: Request, exc: RequestValidationError):
    detail = [{"loc": [str(p) for p in e.get("loc", ())], "msg": e.get("msg", ""), "type": e.get("type", "")}
              for e in exc.errors()]
    return JSONResponse(status_code=400, content={"error": "invalid input", "detail": detail[:5]})


@app.middleware("http")
async def process_time(request: Request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    resp.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.3f}"
    return resp


@app.get("/health")
def health():
    p = getattr(app.state, "predictor", None)
    if p is None:
        return JSONResponse(status_code=503, content={"status": "model not loaded"})
    return {"status": "ok", "model_version": p.version, "model_sha256": p.sha256,
            "uptime_s": round(time.time() - app.state.started, 1)}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    x = SCHEMA.validate(req.image)
    probs = app.state.predictor.probabilities(x)[0]
    k = int(probs.argmax())
    lat = (time.perf_counter() - t0) * 1000
    resp = PredictResponse(label=k, class_name=SCHEMA.classes[k], confidence=float(probs[k]),
                           probabilities=[float(p) for p in probs], model_version=app.state.predictor.version,
                           latency_ms=lat)
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
           "input_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
           "prediction": k, "class_name": resp.class_name, "confidence": round(resp.confidence, 6),
           "latency_ms": round(lat, 4), "model_version": resp.model_version,
           "input_mean": round(float(x.mean()), 6), "input_std": round(float(x.std()), 6),
           "pixel_hist": SCHEMA.pixel_histogram(x, CFG["logging"]["hist_bins"]).tolist()}
    try:
        app.state.req_log.write(rec)
    except OSError:
        log.exception("could not write the request log")   # the prediction is still returned
    return resp
