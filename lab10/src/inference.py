"""Lab 10: the model runtime (ONNX Runtime, CPU). Used by the API, the regression test and the drift demo,
so all three run exactly the same artifact and session settings."""
import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort

from preprocessing import LAB_DIR, softmax


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Predictor:
    def __init__(self, cfg):
        M = cfg["model"]
        self.path = Path(LAB_DIR / M["onnx"])
        so = ort.SessionOptions()
        so.intra_op_num_threads = M["ort_threads"]
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(self.path), so, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.sha256 = sha256_file(self.path)
        self.version = self.sha256[:12]

    def probabilities(self, x):
        """x: float32 (N, 1, 28, 28), normalised -> class probabilities (N, 10)."""
        logits = self.sess.run(None, {self.input_name: np.ascontiguousarray(x, dtype=np.float32)})[0]
        return softmax(logits)
