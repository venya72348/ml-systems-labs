"""pytest setup for Lab 10: put lab10/src on the path and give every test session its own request log."""
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def cfg():
    from preprocessing import load_cfg
    return load_cfg()


@pytest.fixture(scope="session")
def schema(cfg):
    from preprocessing import Schema
    return Schema(cfg)


@pytest.fixture(scope="session")
def request_log(tmp_path_factory):
    return tmp_path_factory.mktemp("logs") / "requests.jsonl"


@pytest.fixture(scope="session")
def client(request_log):
    """TestClient with the lifespan run (model loaded once), logging to a temporary file."""
    mp = pytest.MonkeyPatch()
    mp.setenv("LAB10_LOG", str(request_log))
    from fastapi.testclient import TestClient
    import app as service
    with TestClient(service.app) as c:
        yield c
    mp.undo()


@pytest.fixture(scope="session")
def fashion_test(cfg):
    """FashionMNIST test set via torchvision (downloads into data/ on first use, also in CI)."""
    from torchvision import datasets
    from preprocessing import LAB_DIR
    te = datasets.FashionMNIST((LAB_DIR / cfg["data"]["root"]).resolve(), train=False, download=True)
    return te.data.numpy(), te.targets.numpy()


@pytest.fixture()
def valid_image(schema):
    """A valid normalised 28 x 28 image as nested lists (a mid-grey square on black)."""
    raw = np.zeros((28, 28), dtype=np.uint8)
    raw[8:20, 8:20] = 128
    return schema.normalize_raw(raw).tolist()
