"""Lab 10, task 1: build the final model artifact.

  1. copy the Lab 7 FP32 baseline checkpoint (the Lab 9 model) to lab10/models/baseline.pt
  2. export it to ONNX (opset 17, dynamic batch) -> lab10/models/baseline.onnx (the file the service loads)
  3. check ONNX Runtime against PyTorch on 256 test images (max |logit diff| < 1e-4) and measure
     the full test accuracy through ONNX Runtime
  4. write models/model_card.json: sha256 of both files, accuracy, input / output schema, provenance

Needs torch / torchvision (run locally once; CI and Docker only use the committed ONNX file).

    python lab10/src/export_model.py [--force]
"""
import argparse
import importlib.util
import json
import shutil
import sys
from datetime import date

import numpy as np
import torch

from inference import Predictor, sha256_file
from preprocessing import LAB_DIR, Schema, load_cfg

ROOT = LAB_DIR.parent


def lab08_common():
    spec = importlib.util.spec_from_file_location("lab08_common", ROOT / "lab08" / "src" / "common.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    M = cfg["model"]
    card_path = LAB_DIR / M["card"]
    if card_path.exists() and not args.force:
        print(f"{card_path} exists (use --force)")
        return
    lab08 = lab08_common()
    src, ckpt, onnx_path = (LAB_DIR / M["source_checkpoint"]).resolve(), LAB_DIR / M["checkpoint"], LAB_DIR / M["onnx"]
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, ckpt)
    ck = torch.load(ckpt, map_location="cpu")
    model = lab08.Net(ck["widths"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    torch.onnx.export(model, torch.randn(1, 1, 28, 28), str(onnx_path), opset_version=M["opset"],
                      input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})

    # same numbers as PyTorch, and full test accuracy through the serving runtime
    data = lab08.lab07.load_data({"data": {"root": cfg["data"]["root"], "val_size": 5000, "split_seed": 42}},
                                 device=torch.device("cpu"))
    xte, yte = data["test"]
    pred = Predictor(cfg)
    with torch.inference_mode():
        lt = model(xte[:256]).numpy()
    lo = pred.sess.run(None, {pred.input_name: xte[:256].numpy()})[0]
    max_diff = float(np.abs(lt - lo).max())
    assert max_diff < 1e-4, max_diff
    probs = np.concatenate([pred.probabilities(xte[i:i + 1000].numpy()) for i in range(0, len(xte), 1000)])
    acc = float((probs.argmax(1) == yte.numpy()).mean())

    sch = Schema(cfg)
    card = {
        "name": "fashion-mnist-cnn-baseline",
        "version": sha256_file(onnx_path)[:12],
        "created": date.today().isoformat(),
        "source": "lab07/models/baseline.pt (Lab 7 FP32 baseline, Net([32, 64, 128, 144])); Lab 8 Cloud choice, "
                  "Lab 9 benchmark model",
        "files": {"onnx": {"path": M["onnx"], "sha256": sha256_file(onnx_path), "bytes": onnx_path.stat().st_size},
                  "checkpoint": {"path": M["checkpoint"], "sha256": sha256_file(ckpt), "bytes": ckpt.stat().st_size}},
        "params": int(sum(p.numel() for p in model.parameters())),
        "runtime": "onnxruntime CPUExecutionProvider, opset %d" % M["opset"],
        "test_accuracy_onnxruntime_10k": acc,
        "max_abs_logit_diff_vs_pytorch_256": max_diff,
        "input_schema": {"shape": [sch.h, sch.w], "dtype": "float32",
                         "normalisation": f"(x/255 - {sch.mean}) / {sch.std}",
                         "valid_range": [round(sch.lo, 4), round(sch.hi, 4)]},
        "output_schema": {"probabilities": "10 floats, softmax, sum 1", "label": "argmax 0..9",
                          "classes": sch.classes},
        "python": sys.version.split()[0], "torch": torch.__version__,
    }
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
