"""Unit tests of the input schema / preprocessing (no model, no network)."""
import re
from pathlib import Path

import numpy as np
import pytest

from preprocessing import softmax

ROOT = Path(__file__).resolve().parents[2]


def test_normalisation_constants_match_training(schema):
    """The serving constants must be the training constants (lab07/src/common.py load_data)."""
    src = (ROOT / "lab07" / "src" / "common.py").read_text(encoding="utf-8")
    m = re.search(r"div\(255\.0\)\.sub\(([\d.]+)\)\.div\(([\d.]+)\)", src)
    assert m, "training normalisation not found in lab07/src/common.py"
    assert schema.mean == pytest.approx(float(m.group(1)))
    assert schema.std == pytest.approx(float(m.group(2)))


def test_normalize_raw_uint8_and_float_agree(schema):
    raw = np.arange(784, dtype=np.int64).reshape(28, 28) % 256
    a = schema.normalize_raw(raw.astype(np.uint8))
    b = schema.normalize_raw(raw.astype(np.float32) / 255.0)
    assert a.dtype == np.float32
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_normalize_raw_end_points(schema):
    x = schema.normalize_raw(np.array([[0, 255]], dtype=np.uint8))
    assert x[0, 0] == pytest.approx(schema.lo, abs=1e-6)
    assert x[0, 1] == pytest.approx(schema.hi, abs=1e-6)
    assert schema.lo == pytest.approx(-0.8102, abs=1e-4)
    assert schema.hi == pytest.approx(2.0227, abs=1e-4)


def test_denormalize_inverts_normalize(schema):
    raw = np.random.default_rng(0).random((28, 28)).astype(np.float32)
    np.testing.assert_allclose(schema.denormalize(schema.normalize_raw(raw)), raw, atol=1e-6)


def test_validate_accepts_valid_image_and_reshapes(schema, valid_image):
    x = schema.validate(valid_image)
    assert x.shape == (1, 1, 28, 28) and x.dtype == np.float32


@pytest.mark.parametrize("shape", [(27, 28), (28, 27), (784,), (1, 28, 28), (28, 28, 1)])
def test_validate_rejects_wrong_shape(schema, shape):
    with pytest.raises(ValueError, match="expected shape"):
        schema.validate(np.zeros(shape, dtype=np.float32))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_validate_rejects_non_finite(schema, bad):
    x = np.zeros((28, 28), dtype=np.float32)
    x[3, 4] = bad
    with pytest.raises(ValueError, match="NaN or infinite"):
        schema.validate(x)


@pytest.mark.parametrize("value", [-1.0, 2.1, 255.0])
def test_validate_rejects_out_of_range(schema, value):
    x = np.zeros((28, 28), dtype=np.float32)
    x[0, 0] = value
    with pytest.raises(ValueError, match="normalised pixels"):
        schema.validate(x)


def test_validate_rejects_unnormalised_raw_pixels(schema):
    """The most likely client bug: sending raw 0..255 pixels instead of normalised values."""
    with pytest.raises(ValueError):
        schema.validate(np.full((28, 28), 200.0))


def test_validate_rejects_non_numeric(schema):
    with pytest.raises(ValueError, match="numeric"):
        schema.validate([["a"] * 28] * 28)


def test_pixel_histogram_counts_every_pixel(schema, valid_image):
    h = schema.pixel_histogram(np.asarray(valid_image), 10)
    assert h.sum() == 784 and len(h) == 10


def test_softmax_is_a_distribution():
    p = softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 0.0, -1000.0]]))
    np.testing.assert_allclose(p.sum(1), 1.0)
    assert (p >= 0).all() and p[1, 0] == pytest.approx(1.0)
