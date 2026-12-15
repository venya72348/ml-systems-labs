"""KWS project, deployed prototype (Lab 10 milestone): FastAPI service for the 12-class DS-CNN.

    uvicorn serve:app --app-dir project/src --port 8020          (from the repo root)

POST /predict accepts either
  - multipart/form-data with a WAV file in the field "file": 16 kHz, mono, 0.25 - 1.0 s, or
  - JSON {"samples": [float, ...]}: 16 kHz mono waveform in [-1, 1], 4000 - 16000 samples.
Clips shorter than 1 s are zero-padded at the end, exactly as in the data pipeline. Any other input
(wrong rate, stereo, too long / short, not a WAV, NaN, out of range, non-numeric) -> 400.
The model (log-mel front-end + DS-CNN) is loaded once at startup and runs on the CPU with 1 thread,
the deployment setting of the proposal. Every prediction is appended to project/logs/requests.jsonl
($KWS_LOG overrides): time, input sha256, prediction, confidence, latency, duration, RMS.
"""
import hashlib
import io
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
import soundfile as sf
import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from kws_common import KWS, MODELS, PROJ, labels, load_cfg

CKPT = MODELS / "kws_dscnn_fp32_hardened.pt"      # Lab 11 hardened model (HARDENING.md); original: kws_dscnn_fp32.pt
SR = 16000
MIN_SAMPLES, MAX_SAMPLES = 4000, 16000          # 0.25 s .. 1.0 s
log = logging.getLogger("kws.serve")


class BadInput(ValueError):
    pass


class SamplesRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    samples: List[float]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_waveform(w):
    """Validate a mono 16 kHz waveform and zero-pad it to 1 s. Returns (16000 float32, original length)."""
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 1:
        raise BadInput(f"expected a mono waveform (1-D), got shape {tuple(w.shape)}")
    if not MIN_SAMPLES <= len(w) <= MAX_SAMPLES:
        raise BadInput(f"expected {MIN_SAMPLES}-{MAX_SAMPLES} samples at 16 kHz (0.25-1.0 s), got {len(w)}")
    if not np.isfinite(w).all():
        raise BadInput("waveform contains NaN or infinite values")
    if np.abs(w).max() > 1.0:
        raise BadInput(f"samples must be in [-1, 1], got max |x| = {float(np.abs(w).max()):.3f}")
    out = np.zeros(SR, dtype=np.float32)
    out[:len(w)] = w                                  # zero-pad at the end, as in data_pipeline.py
    return out, len(w)


def decode_wav(data):
    try:
        w, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as e:                           # soundfile raises several error types for bad files
        raise BadInput(f"could not decode audio file ({e.__class__.__name__})") from None
    if sr != SR:
        raise BadInput(f"expected a 16 kHz recording, got {sr} Hz")
    if w.shape[1] != 1:
        raise BadInput(f"expected mono audio, got {w.shape[1]} channels")
    return w[:, 0]


class RequestLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def write(self, rec):
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_cfg()
    ck = torch.load(CKPT, map_location="cpu")
    model = KWS(cfg, ck["logmel_stats"]["mean"], ck["logmel_stats"]["std"])
    model.load_state_dict(ck["state_dict"])
    torch.set_num_threads(cfg["latency"]["threads"])
    app.state.model = model.eval()
    app.state.labels = ck.get("labels", labels(cfg))
    app.state.sha256 = sha256_file(CKPT)
    app.state.req_log = RequestLogger(os.environ.get("KWS_LOG") or PROJ / "logs" / "requests.jsonl")
    app.state.lock = threading.Lock()                  # one inference at a time on the single thread
    app.state.started = time.time()
    yield


app = FastAPI(title="Keyword spotting prototype (EN, 12 classes)", version="0.1", lifespan=lifespan)


def bad(msg):
    return JSONResponse(status_code=400, content={"error": "invalid input", "detail": msg})


@app.get("/health")
def health():
    if getattr(app.state, "model", None) is None:
        return JSONResponse(status_code=503, content={"status": "model not loaded"})
    return {"status": "ok", "model_version": app.state.sha256[:12], "classes": app.state.labels,
            "uptime_s": round(time.time() - app.state.started, 1)}


@app.post("/predict")
async def predict(request: Request):
    ctype = request.headers.get("content-type", "")
    try:
        if ctype.startswith("multipart/form-data"):
            form = await request.form()
            f = form.get("file")
            if f is None or not hasattr(f, "read"):
                raise BadInput('multipart request needs a WAV file in the field "file"')
            raw = decode_wav(await f.read())
        elif ctype.startswith("application/json"):
            try:
                body = SamplesRequest.model_validate_json(await request.body())
            except ValidationError as e:
                errs = [f"{'.'.join(str(p) for p in er['loc'])}: {er['msg']}" for er in e.errors()[:3]]
                raise BadInput("; ".join(errs)) from None
            raw = body.samples
        else:
            raise BadInput("send multipart/form-data (field 'file', WAV) or application/json {'samples': [...]}")
        wav, n = check_waveform(raw)
    except BadInput as e:
        return bad(str(e))
    t0 = time.perf_counter()
    with app.state.lock, torch.inference_mode():
        probs = torch.softmax(app.state.model(torch.from_numpy(wav)[None]), dim=1)[0].numpy()
    lat = (time.perf_counter() - t0) * 1000
    k = int(probs.argmax())
    resp = {"label": k, "keyword": app.state.labels[k], "confidence": float(probs[k]),
            "probabilities": {c: float(p) for c, p in zip(app.state.labels, probs)},
            "latency_ms": lat, "model_version": app.state.sha256[:12]}
    try:
        app.state.req_log.write({
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "input_sha256": hashlib.sha256(wav.tobytes()).hexdigest(), "prediction": resp["keyword"],
            "confidence": round(resp["confidence"], 6), "latency_ms": round(lat, 3), "samples": n,
            "rms": round(float(np.sqrt(np.mean(wav[:n] ** 2))), 6), "model_version": resp["model_version"]})
    except OSError:
        log.exception("could not write the request log")   # the prediction is still returned
    return resp
