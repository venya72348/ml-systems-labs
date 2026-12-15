"""Unit tests of the drift statistics and the retraining trigger (synthetic data, fast)."""
import numpy as np
import pytest

from drift import detect, psi, psi_counts, retrain_decision


def _recs(rng, n, shift=0.0):
    return [{"input_mean": float(rng.normal(shift, 1)), "input_std": float(rng.normal(1, 0.1)),
             "pixel_hist": [10, 10, 10, 10, 10, 10, 10, 10, 10, 10]} for _ in range(n)]


@pytest.fixture()
def ref():
    rng = np.random.default_rng(0)
    return {"input_mean": rng.normal(0, 1, 5000).tolist(), "input_std": rng.normal(1, 0.1, 5000).tolist(),
            "pixel_hist": [1000] * 10}


def test_psi_identical_is_zero():
    x = np.random.default_rng(1).normal(size=10000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)
    assert psi_counts([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)


def test_psi_grows_with_shift():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=5000)
    assert psi(ref, rng.normal(0.1, 1, 2000)) < psi(ref, rng.normal(1.0, 1, 2000))
    assert psi(ref, rng.normal(1.0, 1, 2000)) > 0.2


def test_no_alert_on_same_distribution(ref, cfg):
    out = detect(_recs(np.random.default_rng(3), 300), ref, cfg)
    assert not out["alert"], out["reasons"]


def test_alert_on_shift(ref, cfg):
    out = detect(_recs(np.random.default_rng(4), 300, shift=1.0), ref, cfg)
    assert out["alert"] and out["ks_p_input_mean"] < 0.01 and out["psi_input_mean"] > 0.2


def test_retrain_after_three_consecutive_alert_days():
    assert retrain_decision({"2026-12-01": True, "2026-12-02": True, "2026-12-03": True})[0]
    assert not retrain_decision({"2026-12-01": True, "2026-12-02": False, "2026-12-03": True})[0]
    assert not retrain_decision({"2026-12-02": True, "2026-12-03": True})[0]


def test_retrain_on_accuracy_drop():
    assert retrain_decision({}, accuracy_drop=0.06)[0]
    assert not retrain_decision({}, accuracy_drop=0.04)[0]
