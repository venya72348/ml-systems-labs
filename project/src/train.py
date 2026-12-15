"""KWS project: train the FP32 DS-CNN baseline and write results/metrics.json.

    python project/src/data_pipeline.py     # once, builds the arrays
    python project/src/train.py             # trains (skipped if models/kws_dscnn_fp32.pt exists), evaluates
    python project/src/train.py --force     # retrain
    KWS_CFG=project/configs/kws_hardened.yaml python project/src/train.py --tag hardened --init kws_dscnn_fp32.pt
                                            # variant: models/kws_dscnn_fp32_<tag>.pt, results in results/<tag>/

Training: GPU if available, mixed precision (AMP, fp16 autocast for the network; the log-mel
front-end stays FP32), AdamW + cosine, label smoothing, early stopping on validation accuracy
(best checkpoint kept). Data: DataLoader workers (augmentation runs there) + pinned memory.
Evaluation and latency: CPU, torch.inference_mode. Latency follows the proposal: 1 thread,
batch 1, raw waveform in (feature extraction included), warm-up then the median.
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import platform
import psutil
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score

from kws_common import (KWS, MODELS, RES, ClipDataset, labels, load_cfg, n_params, path, read_json, save_json,
                        set_seed, time_fn, worker_init)

CKPT = MODELS / "kws_dscnn_fp32.pt"
OUT = RES                                     # results folder of this run (results/<tag>/ for a variant)


def loaders(cfg, proc):
    T = cfg["train"]
    g = torch.Generator().manual_seed(cfg["seed"])
    common = dict(num_workers=T["num_workers"], pin_memory=torch.cuda.is_available(),
                  persistent_workers=T["num_workers"] > 0, worker_init_fn=worker_init)
    tr = torch.utils.data.DataLoader(ClipDataset(proc, "train", cfg, augment=True), batch_size=T["batch_size"],
                                     shuffle=True, drop_last=True, generator=g, **common)
    va = torch.utils.data.DataLoader(ClipDataset(proc, "val"), batch_size=512, shuffle=False, **common)
    return tr, va


@torch.inference_mode()
def predict(model, dl, device):
    model.eval()
    logits, ys = [], []
    for wav, y in dl:
        logits.append(model(wav.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(logits), torch.cat(ys)


def train(cfg, model, proc, device):
    T = cfg["train"]
    tr, va = loaders(cfg, proc)
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T["max_epochs"])
    amp = T["amp"] and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    best, best_ep, best_state, hist = -1.0, 0, None, []
    t_start = time.perf_counter()
    for ep in range(1, T["max_epochs"] + 1):
        model.train()
        t0 = time.perf_counter()
        loss_sum = correct = n = 0
        for wav, y in tr:
            wav, y = wav.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.no_grad():
                feats = model.frontend(wav)                     # FP32 STFT / mel
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = model.net(feats)
                loss = F.cross_entropy(out, y, label_smoothing=T["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
        sched.step()
        lv, yv = predict(model, va, device)
        va_acc = float((lv.argmax(1) == yv).float().mean())
        row = {"epoch": ep, "train_loss": loss_sum / n, "train_acc": correct / n, "val_loss": float(F.cross_entropy(lv, yv)),
               "val_acc": va_acc, "lr": opt.param_groups[0]["lr"], "epoch_time_s": time.perf_counter() - t0}
        hist.append(row)
        print(f"epoch {ep}/{T['max_epochs']} loss {row['train_loss']:.4f} train_acc {row['train_acc']:.4f} "
              f"val_acc {va_acc:.4f} ({row['epoch_time_s']:.1f}s)", flush=True)
        if va_acc > best:
            best, best_ep = va_acc, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= T["patience"]:
            print(f"early stop: no val improvement for {T['patience']} epochs (best {best:.4f} @ {best_ep})")
            break
    model.load_state_dict(best_state)
    info = {"epochs_run": len(hist), "best_epoch": best_ep, "best_val_acc": best, "amp": amp,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "train_time_s": time.perf_counter() - t_start, "early_stopped": len(hist) < T["max_epochs"]}
    pd.DataFrame(hist).to_csv(OUT / "train_history.csv", index=False)
    return info


def latency(cfg, model):
    L = cfg["latency"]
    m = model.cpu().eval()
    x1 = torch.randn(1, cfg["dataset"]["clip_samples"], generator=torch.Generator().manual_seed(0)) * 0.1
    xb = torch.randn(L["big_batch"], cfg["dataset"]["clip_samples"], generator=torch.Generator().manual_seed(0)) * 0.1
    out = {}
    with torch.inference_mode():
        torch.set_num_threads(L["threads"])
        feats = m.frontend(x1)
        out["frontend_b1_1thread_ms"] = time_fn(lambda: m.frontend(x1), L["warmup"], L["runs"])["median_ms"]
        out["network_b1_1thread_ms"] = time_fn(lambda: m.net(feats), L["warmup"], L["runs"])["median_ms"]
        r = time_fn(lambda: m(x1), L["warmup"], L["runs"])
        out["end_to_end_b1_1thread_ms"], out["end_to_end_b1_1thread_p90_ms"] = r["median_ms"], r["p90_ms"]
        torch.set_num_threads(L["big_threads"])
        out[f"end_to_end_b{L['big_batch']}_{L['big_threads']}threads_ms"] = \
            time_fn(lambda: m(xb), L["warmup"], L["runs"])["median_ms"]
    out["protocol"] = (f"CPU, raw 1 s waveform in (log-mel included), {L['warmup']} warm-up + {L['runs']} timed "
                       f"runs, median; batch 1 with {L['threads']} thread, batch {L['big_batch']} with "
                       f"{L['big_threads']} threads")
    return out


def plot(cfg, cm, hist):
    lab = labels(cfg)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    cmn = cm / cm.sum(1, keepdims=True)
    ax[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax[0].set_xticks(range(len(lab)), lab, rotation=60, fontsize=8)
    ax[0].set_yticks(range(len(lab)), lab, fontsize=8)
    for i in range(len(lab)):
        for j in range(len(lab)):
            if cm[i, j]:
                ax[0].text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                           color="white" if cmn[i, j] > 0.5 else "black")
    ax[0].set_xlabel("predicted"); ax[0].set_ylabel("true"); ax[0].set_title("Test confusion matrix (counts)")
    if hist is not None:
        ax[1].plot(hist["epoch"], hist["train_acc"], "o-", label="train acc (augmented)")
        ax[1].plot(hist["epoch"], hist["val_acc"], "s-", label="val acc")
        ax[1].set_xlabel("epoch"); ax[1].grid(alpha=0.3); ax[1].legend(); ax[1].set_title("Training curve")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_and_curve.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--init", default="", help="fine-tune: start from this checkpoint in models/ instead of random weights")
    ap.add_argument("--tag", default="", help="variant name: separate checkpoint and results/<tag>/ (original untouched)")
    args = ap.parse_args()
    global CKPT, OUT
    if args.tag:
        CKPT, OUT = MODELS / f"kws_dscnn_fp32_{args.tag}.pt", RES / args.tag
        OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    set_seed(cfg["seed"])
    proc = path(cfg, "processed_dir")
    stats = read_json(proc / "stats.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    model = KWS(cfg, stats["mean"], stats["std"])
    if CKPT.exists() and not args.force:
        ck = torch.load(CKPT, map_location="cpu")
        model.load_state_dict(ck["state_dict"])
        train_info = ck["train_info"]
        print(f"loaded {CKPT.name} (training skipped; --force to retrain)")
    else:
        if args.init:
            model.load_state_dict(torch.load(MODELS / args.init, map_location="cpu")["state_dict"])
        model.to(device)
        train_info = train(cfg, model, proc, device)
        train_info["init"] = args.init or "random"
        MODELS.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.cpu().state_dict(), "labels": labels(cfg), "logmel_stats": stats,
                    "model_cfg": cfg["model"], "features": cfg["features"], "train_info": train_info}, CKPT)

    # ---- test evaluation on the CPU (deployment target)
    torch.set_num_threads(psutil.cpu_count(logical=False))
    model.cpu().eval()
    te = torch.utils.data.DataLoader(ClipDataset(proc, "test"), batch_size=512, num_workers=cfg["train"]["num_workers"])
    lt, yt = predict(model, te, torch.device("cpu"))
    pred = lt.argmax(1).numpy()
    lab = labels(cfg)
    cm = confusion_matrix(yt.numpy(), pred, labels=range(len(lab)))
    acc = float((pred == yt.numpy()).mean())
    sd_path = OUT / "_state_dict_only.pt"
    torch.save(model.state_dict(), sd_path)
    size_sd = sd_path.stat().st_size / 2**20
    sd_path.unlink()
    lat = latency(cfg, model)
    val = read_json(RES / "validation_report.json")
    C = cfg["constraints"]
    size_mb = CKPT.stat().st_size / 2**20
    hist = pd.read_csv(OUT / "train_history.csv") if (OUT / "train_history.csv").exists() else None
    metrics = {
        "model": "DS-CNN-S (64 ch, 4 DS blocks) + log-mel front-end, FP32",
        "test_accuracy": acc,
        "test_loss": float(F.cross_entropy(lt, yt)),
        "test_macro_f1": float(f1_score(yt.numpy(), pred, average="macro")),
        "per_class_accuracy": {lab[i]: float(cm[i, i] / cm[i].sum()) for i in range(len(lab))},
        "best_val_accuracy": train_info["best_val_acc"],
        "params": n_params(model),
        "size_mb_checkpoint": size_mb,
        "size_mb_state_dict": size_sd,
        "latency": lat,
        "constraints": {"accuracy>=0.90": acc >= C["accuracy_min"],
                        "latency<=50ms": lat["end_to_end_b1_1thread_ms"] <= C["latency_ms_max"],
                        "size<=5MB": size_mb <= C["size_mb_max"]},
        "training": train_info,
        "dataset": {"name": "Google Speech Commands v2", "classes": lab,
                    "split": "official validation_list.txt / testing_list.txt, train = rest (speaker-disjoint)",
                    "class_counts": val["class_counts"], "split_info": val["split_info"],
                    "validation_status": val["status"], "manifest_sha256": val["dataset"]["manifest_sha256"]},
        "hardware": {"cpu": platform.processor(), "cpu_physical": psutil.cpu_count(logical=False),
                     "torch": torch.__version__, "train_device": train_info["device"]},
        "seed": cfg["seed"],
    }
    metrics["checkpoint"] = CKPT.name
    metrics["augment"] = cfg["augment"]
    save_json(metrics, OUT / "metrics.json")
    pd.DataFrame(cm, index=lab, columns=lab).to_csv(OUT / "confusion_matrix.csv")
    plot(cfg, cm, hist)
    print({k: v for k, v in metrics.items() if k in ("test_accuracy", "test_macro_f1", "params", "size_mb_checkpoint",
                                                    "constraints")}, lat, flush=True)


if __name__ == "__main__":
    main()
