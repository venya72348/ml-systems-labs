"""Tests of the KWS serving prototype (project/src/serve.py) with FastAPI's TestClient.
Needs the served checkpoint project/models/kws_dscnn_fp32_hardened.pt (see project/HARDENING.md)."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
CKPT = SRC.parent / "models" / "kws_dscnn_fp32_hardened.pt"   # the served checkpoint (serve.CKPT)
pytestmark = pytest.mark.skipif(not CKPT.exists(), reason="trained KWS checkpoint missing (run train.py)")


@pytest.fixture(scope="module")
def log_path(tmp_path_factory):
    return tmp_path_factory.mktemp("kws") / "requests.jsonl"


@pytest.fixture(scope="module")
def client(log_path):
    mp = pytest.MonkeyPatch()
    mp.setenv("KWS_LOG", str(log_path))
    from fastapi.testclient import TestClient
    import serve
    with TestClient(serve.app) as c:
        yield c
    mp.undo()


def wav_bytes(seconds=1.0, sr=16000, channels=1, freq=440.0):
    t = np.arange(int(seconds * sr)) / sr
    w = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    if channels > 1:
        w = np.stack([w] * channels, axis=1)
    buf = io.BytesIO()
    sf.write(buf, w, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and len(r.json()["classes"]) == 12


def test_predict_wav_upload(client):
    r = client.post("/predict", files={"file": ("tone.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 200
    b = r.json()
    assert sum(b["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert b["keyword"] in b["probabilities"] and b["latency_ms"] > 0


def test_predict_float_array_short_clip_is_padded(client):
    r = client.post("/predict", json={"samples": [0.0] * 8000})
    assert r.status_code == 200


@pytest.mark.parametrize("files,msg", [
    ({"file": ("a.wav", wav_bytes(sr=8000), "audio/wav")}, "16 kHz"),
    ({"file": ("a.wav", wav_bytes(channels=2), "audio/wav")}, "mono"),
    ({"file": ("a.wav", wav_bytes(seconds=2.0), "audio/wav")}, "samples"),
    ({"file": ("a.wav", b"not a wav file", "audio/wav")}, "decode"),
])
def test_bad_wav_is_400(client, files, msg):
    r = client.post("/predict", files=files)
    assert r.status_code == 400 and msg in r.json()["detail"]


@pytest.mark.parametrize("body", [
    {"samples": [2.0] * 16000},            # out of [-1, 1]
    {"samples": [0.0] * 100},              # too short
    {"samples": ["x"] * 16000},            # non-numeric
    {"wrong_field": [0.0] * 16000},
])
def test_bad_json_is_400(client, body):
    assert client.post("/predict", json=body).status_code == 400


def test_unsupported_content_type_is_400(client):
    assert client.post("/predict", content=b"abc", headers={"Content-Type": "text/plain"}).status_code == 400


def test_request_is_logged(client, log_path):
    client.post("/predict", json={"samples": [0.0] * 16000})
    rec = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    for k in ("ts", "input_sha256", "prediction", "confidence", "latency_ms"):
        assert k in rec
