"""Lab 10, task 4: Locust load test of POST /predict (run headless by load_test.py).

Every simulated user sends requests back to back (no think time: closed-loop load, so the number of
users = number of requests in flight). Payloads are `payload_images` real Fashion-MNIST test images,
normalised exactly like the training data, prepared once by load_test.py in results/locust_payloads.json.

    locust -f lab10/src/locustfile.py --headless -u 10 -r 10 -t 30s --host http://127.0.0.1:8010
"""
import itertools
import json
import os
from pathlib import Path

from locust import HttpUser, constant, task

PAYLOADS = Path(os.environ.get("LAB10_PAYLOADS", Path(__file__).resolve().parents[1] / "results" / "locust_payloads.json"))
_images = json.loads(PAYLOADS.read_text(encoding="utf-8"))
_cycle = itertools.cycle(range(len(_images)))


class PredictUser(HttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        img = _images[next(_cycle)]
        with self.client.post("/predict", json={"image": img}, catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
