"""Regression test: accuracy of the served model on a fixed set of 1000 test images (seed 42)
must stay >= Lab 8 accuracy - 0.02 (configs/lab10.yaml, regression.threshold)."""
import csv
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_threshold_comes_from_lab08(cfg):
    """The threshold in the config is the Lab 8 FP32 baseline accuracy minus the margin."""
    with open(ROOT / "lab08" / "results" / "variants_table.csv", encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["key"] == "fp32_baseline")
    R = cfg["regression"]
    assert R["lab08_accuracy"] == pytest.approx(float(row["accuracy"]))
    assert R["threshold"] == pytest.approx(float(row["accuracy"]) - R["margin"])


def test_accuracy_on_fixed_1000_images(cfg, schema, fashion_test):
    from inference import Predictor
    R = cfg["regression"]
    xs, ys = fashion_test
    idx = np.random.default_rng(R["seed"]).choice(len(xs), R["n_images"], replace=False)
    x = schema.normalize_raw(xs[idx])[:, None, :, :]          # same preprocessing as the API clients
    probs = Predictor(cfg).probabilities(x)
    acc = float((probs.argmax(1) == ys[idx]).mean())
    print(f"accuracy on {R['n_images']} fixed test images: {acc:.4f} (threshold {R['threshold']})")
    assert acc >= R["threshold"]


def test_api_and_runtime_agree(client, cfg, schema, fashion_test):
    """The HTTP path gives the same answer as calling the runtime directly (no hidden preprocessing)."""
    from inference import Predictor
    xs, _ = fashion_test
    x = schema.normalize_raw(xs[:20])
    direct = Predictor(cfg).probabilities(x[:, None, :, :])
    for i in range(20):
        r = client.post("/predict", json={"image": x[i].tolist()}).json()
        assert r["label"] == int(direct[i].argmax())
        np.testing.assert_allclose(r["probabilities"], direct[i], atol=1e-5)
