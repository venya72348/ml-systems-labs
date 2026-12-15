"""API tests with FastAPI's TestClient (the lifespan runs, so the real ONNX model is loaded)."""
import json

import numpy as np
import pytest


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and len(body["model_sha256"]) == 64


def test_model_file_matches_model_card(client, cfg):
    from preprocessing import LAB_DIR
    card = json.loads((LAB_DIR / cfg["model"]["card"]).read_text(encoding="utf-8"))
    assert client.get("/health").json()["model_sha256"] == card["files"]["onnx"]["sha256"]


def test_predict_valid(client, valid_image):
    r = client.post("/predict", json={"image": valid_image})
    assert r.status_code == 200
    b = r.json()
    assert len(b["probabilities"]) == 10
    assert sum(b["probabilities"]) == pytest.approx(1.0, abs=1e-5)
    assert b["label"] == int(np.argmax(b["probabilities"]))
    assert b["confidence"] == pytest.approx(max(b["probabilities"]))
    assert 0 <= b["label"] <= 9 and isinstance(b["class_name"], str)


def test_predict_accepts_integers(client):
    """JSON integers inside the valid range are numbers too (e.g. an all-zero image)."""
    r = client.post("/predict", json={"image": [[0] * 28 for _ in range(28)]})
    assert r.status_code == 200


@pytest.mark.parametrize("image", [
    [[0.0] * 28 for _ in range(27)],                 # 27 rows
    [[0.0] * 27 for _ in range(28)],                 # 27 columns
    [0.0] * 784,                                     # flat list
    [[[0.0] * 28 for _ in range(28)]],               # extra dimension
])
def test_predict_wrong_shape_is_400(client, image):
    r = client.post("/predict", json={"image": image})
    assert r.status_code == 400
    assert r.json()["error"] == "invalid input"


def test_predict_wrong_shape_message(client):
    r = client.post("/predict", json={"image": [[0.0] * 28 for _ in range(27)]})
    assert "expected shape (28, 28), got (27, 28)" in json.dumps(r.json())


@pytest.mark.parametrize("value", [5.0, -3.0, 255])
def test_predict_out_of_range_is_400(client, value):
    img = [[0.0] * 28 for _ in range(28)]
    img[10][10] = value
    r = client.post("/predict", json={"image": img})
    assert r.status_code == 400
    assert "normalised pixels" in json.dumps(r.json())


@pytest.mark.parametrize("bad", ["abc", "0.5", None, [0.1], {"v": 1}, True])
def test_predict_non_numeric_is_400(client, bad):
    img = [[0.0] * 28 for _ in range(28)]
    img[0][0] = bad
    r = client.post("/predict", json={"image": img})
    assert r.status_code == 400


def test_predict_nan_is_400(client):
    body = '{"image": [' + ",".join(["[" + ",".join(["NaN"] + ["0.0"] * 27) + "]"] + ["[" + ",".join(["0.0"] * 28) + "]"] * 27) + "]}"
    r = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 400


def test_predict_missing_field_and_extra_field_are_400(client, valid_image):
    assert client.post("/predict", json={}).status_code == 400
    assert client.post("/predict", json={"image": valid_image, "foo": 1}).status_code == 400


def test_predict_malformed_json_is_400(client):
    r = client.post("/predict", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400


def test_every_prediction_is_logged(client, request_log, valid_image):
    n0 = len(request_log.read_text(encoding="utf-8").splitlines()) if request_log.exists() else 0
    client.post("/predict", json={"image": valid_image})
    client.post("/predict", json={"image": [[0.0] * 28 for _ in range(27)]})   # rejected: not logged
    lines = request_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == n0 + 1
    rec = json.loads(lines[-1])
    for k in ("ts", "input_sha256", "prediction", "confidence", "latency_ms", "model_version", "input_mean",
              "input_std", "pixel_hist"):
        assert k in rec
    assert len(rec["input_sha256"]) == 64 and rec["latency_ms"] > 0
