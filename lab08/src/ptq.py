"""Lab 8, tasks 2, 3 and the quantized half of task 5: post-training quantization on the CPU.

Variants (each cached in results/variants/<name>.json, state_dict in results/models/<name>.pt):
    fp32_<base>      the Lab 7 model as is                                  base in {baseline, pruned, distilled}
    dynamic_<base>   torch.ao.quantization.quantize_dynamic on nn.Linear (int8 weights, activations
                     quantized on the fly per batch; convs stay FP32). The model has no LSTM.
    static_<base>    FX graph-mode static PTQ: conv+relu / linear+relu fused, int8 weights (per-channel)
                     and int8 activations, calibrated on 500 random training images in ONE no_grad pass.
Calibration ablation (baseline only): the same static recipe calibrated on 500 images of a single
class, and on 500 Gaussian-noise images, to show why the calibration set has to look like real data.

FX mode instead of eager QuantStub/DeQuantStub: Net.forward uses functional F.relu / F.max_pool2d,
which eager-mode fuse_modules cannot see without rewriting the model; FX traces the graph, finds
the conv->relu and linear->relu patterns itself and inserts the quant/dequant stubs at the edges.

    python lab08/src/ptq.py            (skips every variant whose JSON exists; --force to redo)
"""
import argparse
import copy

import torch
import torch.nn as nn
from torch.ao.quantization import get_default_qconfig_mapping, quantize_dynamic
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

from common import (QMODELS, RES, cached, calibration_set, evaluate, hardware_info, load_cfg, load_data,
                    load_fp32, n_params, save_json, save_state_dict_mb, set_seed, setup_cpu, store,
                    torch_latency)

BASES = ["baseline", "pruned", "distilled"]


def static_quantize(model, calib, engine):
    qmap = get_default_qconfig_mapping(engine)   # fbgemm: per-channel weights, histogram activations
    prepared = prepare_fx(copy.deepcopy(model).eval(), qmap, example_inputs=(calib[:1],))
    with torch.no_grad():
        prepared(calib)                           # one calibration pass over all 500 images
    return convert_fx(prepared)


def dynamic_quantize(model):
    return quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear, nn.LSTM}, dtype=torch.qint8)


@torch.inference_mode()
def agreement(m, ref_pred, x):
    return float((torch.cat([m(x[i:i + 1000]).argmax(1) for i in range(0, len(x), 1000)]) == ref_pred)
                 .float().mean())


def measure(name, model, base, method, backend, cfg, data, ref_pred, extra=None):
    acc, loss = evaluate(model, *data["test"])
    rec = {"variant": name, "base": base, "method": method, "backend": backend, "test_acc": acc,
           "test_loss": loss, "agreement_with_fp32": agreement(model, ref_pred, data["test"][0]),
           "params_fp32": None, "size_mb": save_state_dict_mb(model, QMODELS / f"{name}.pt"),
           **torch_latency(model, cfg), "engine": torch.backends.quantized.engine, **(extra or {})}
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    set_seed(cfg["seed"])
    engine = setup_cpu(cfg)
    save_json({**hardware_info(), "engine_used": engine}, RES / "hardware.json")
    data = load_data(cfg)
    calib, calib_idx = calibration_set(cfg, data["train"][0])
    save_json({"size": len(calib_idx), "seed": cfg["quant"]["calib_seed"], "indices": calib_idx.tolist(),
               "class_counts": torch.bincount(data["train"][1][calib_idx], minlength=10).tolist()},
              RES / "calibration_set.json")

    for base in BASES:
        fp32 = load_fp32(cfg, base)
        with torch.inference_mode():
            ref_pred = torch.cat([fp32(data["test"][0][i:i + 1000]).argmax(1) for i in range(0, 10000, 1000)])
        P = n_params(fp32)
        jobs = [
            (f"fp32_{base}", lambda: fp32, "fp32", "PyTorch FP32 (CPU, MKL/oneDNN)", {}),
            (f"dynamic_{base}", lambda: dynamic_quantize(fp32), "dynamic int8",
             f"PyTorch int8 dynamic ({engine})", {"quantized_layers": "Linear (fc1, fc2)"}),
            (f"static_{base}", lambda: static_quantize(fp32, calib, engine), "static int8",
             f"PyTorch int8 static FX ({engine})", {"quantized_layers": "all conv + linear",
                                                    "calibration": "500 random train images"}),
        ]
        if base == "baseline":   # calibration ablation
            g = torch.Generator().manual_seed(cfg["quant"]["calib_seed"])
            ytr = data["train"][1]
            one_class = data["train"][0][(ytr == 0).nonzero().squeeze(1)[:cfg["quant"]["calib_size"]]]
            noise = torch.randn(cfg["quant"]["calib_size"], 1, 28, 28, generator=g)
            raw = (calib * 0.3530 + 0.2860) * 255.0          # pipeline bug: normalisation forgotten
            blank = torch.full_like(calib, (0 - 0.2860) / 0.3530)   # all-black images (normalised 0)
            for tag, cset, desc in [("oneclass", one_class, "500 train images of class 0 (T-shirt) only"),
                                    ("noise", noise, "500 N(0,1) noise images"),
                                    ("rawpixels", raw, "the same 500 images NOT normalised (0..255)"),
                                    ("blank", blank, "500 all-black images")]:
                jobs.append((f"static_baseline_calib_{tag}", lambda c=cset: static_quantize(fp32, c, engine),
                             "static int8", f"PyTorch int8 static FX ({engine})",
                             {"quantized_layers": "all conv + linear", "calibration": desc, "ablation": True}))
        for name, build, method, backend, extra in jobs:
            if not args.force and cached(name):
                print(f"cached: {name}")
                continue
            rec = measure(name, build(), base, method, backend, cfg, data, ref_pred, extra)
            rec["params_fp32"] = P
            store(name, rec)


if __name__ == "__main__":
    main()
