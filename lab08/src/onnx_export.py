"""Lab 8, task 4: ONNX export, validation and ONNX Runtime latency.

For the FP32 baseline, pruned and distilled models:
  1. torch.onnx.export with a dynamic batch axis (opset from the config, >= 13)
  2. onnx.checker.check_model (full check)
  3. ORT (CPUExecutionProvider, same thread count) vs PyTorch on one test batch:
     assert max |diff| of the logits < atol (1e-4) and print it; also prediction agreement
  4. full test-set accuracy through ORT, and ORT latency with the same protocol as PyTorch
Extra: ORT's own static int8 quantization (QDQ, per-channel, calibrated on the same 500 images).

    python lab08/src/onnx_export.py      (skips cached variants; --force to redo)
Outputs: results/onnx/*.onnx, results/variants/ort_*.json, results/onnx_validation.csv
"""
import argparse

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch

from common import (RES, cached, calibration_set, evaluate_fn, file_mb, load_cfg, load_data, load_fp32,
                    n_params, ort_latency, set_seed, setup_cpu, store)

ONNX_DIR = RES / "onnx"
BASES = ["baseline", "pruned", "distilled"]


def session(path, cfg):
    so = ort.SessionOptions()
    so.intra_op_num_threads = cfg["latency"]["threads"]
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def export(model, path, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.randn(1, 1, 28, 28), str(path), opset_version=cfg["onnx"]["opset"],
                      input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, do_constant_folding=True)
    m = onnx.load(str(path))
    onnx.checker.check_model(m, full_check=True)
    return m


class Calib:
    """onnxruntime.quantization CalibrationDataReader over the 500 calibration images."""

    def __init__(self, x, bs=100):
        self.it = iter([{"input": x[i:i + bs].numpy()} for i in range(0, len(x), bs)])

    def get_next(self):
        return next(self.it, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    set_seed(cfg["seed"])
    setup_cpu(cfg)
    data = load_data(cfg)
    xte, yte = data["test"]
    B = cfg["onnx"]["check_batch"]
    xb = xte[:B]
    val_rows = []
    for base in BASES:
        name = f"ort_{base}"
        rec = None if args.force else cached(name)
        if rec is None:
            fp32 = load_fp32(cfg, base)
            path = ONNX_DIR / f"{base}_fp32.onnx"
            m = export(fp32, path, cfg)
            sess = session(path, cfg)
            with torch.inference_mode():
                ref = fp32(xb).numpy()
            out = sess.run(None, {"input": xb.numpy()})[0]
            diff = float(np.abs(out - ref).max())
            print(f"{base}: ONNX vs PyTorch on {B} test images: max |diff| = {diff:.3e}  "
                  f"(atol {cfg['onnx']['atol']:.0e})", flush=True)
            assert diff < cfg["onnx"]["atol"], f"{base}: ORT output differs by {diff}"
            rec = {"variant": name, "base": base, "method": "fp32 ONNX", "backend": "ONNX Runtime CPU (FP32)",
                   "opset": cfg["onnx"]["opset"], "ir_version": m.ir_version,
                   "dynamic_batch": True, "checker": "passed (full_check)",
                   "max_abs_diff": diff, "pred_agreement_batch": float((out.argmax(1) == ref.argmax(1)).mean()),
                   "check_batch": B,
                   "test_acc": evaluate_fn(lambda x: sess.run(None, {"input": x.numpy()})[0], xte, yte),
                   "size_mb": file_mb(path), "params_fp32": n_params(fp32), **ort_latency(sess, cfg),
                   "dynamic_batch_ok": sess.run(None, {"input": xte[:7].numpy()})[0].shape[0] == 7}
            store(name, rec)
        else:
            print(f"cached: {name}")
        val_rows.append({k: rec[k] for k in ["base", "opset", "checker", "check_batch", "max_abs_diff",
                                             "pred_agreement_batch", "dynamic_batch_ok", "test_acc"]})
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)

    # ---- extra: ORT static int8 (QDQ) of the baseline, same calibration images
    name = "ort_int8_baseline"
    if args.force or not cached(name):
        from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
        from onnxruntime.quantization.shape_inference import quant_pre_process
        src, pre, dst = (ONNX_DIR / "baseline_fp32.onnx", ONNX_DIR / "baseline_fp32_pre.onnx",
                         ONNX_DIR / "baseline_int8_qdq.onnx")
        quant_pre_process(str(src), str(pre))
        calib, _ = calibration_set(cfg, data["train"][0])
        quantize_static(str(pre), str(dst), Calib(calib), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax)
        pre.unlink()
        sess = session(dst, cfg)
        rec = {"variant": name, "base": "baseline", "method": "static int8 (ORT QDQ)",
               "backend": "ONNX Runtime CPU (int8 QDQ)", "calibration": "500 random train images, MinMax",
               "test_acc": evaluate_fn(lambda x: sess.run(None, {"input": x.numpy()})[0], xte, yte),
               "size_mb": file_mb(dst), **ort_latency(sess, cfg)}
        store(name, rec)
        print(rec, flush=True)
    pd.DataFrame(val_rows).to_csv(RES / "onnx_validation.csv", index=False)


if __name__ == "__main__":
    main()
