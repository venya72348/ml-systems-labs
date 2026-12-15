"""Lab 11 task 2: FGSM attack and adversarial training.

    python lab11/src/fgsm.py            # trains the two fine-tuned models if missing, then evaluates
    python lab11/src/fgsm.py --force    # retrain and re-evaluate

FGSM (Goodfellow et al., 2015), white-box, untargeted, on [0, 1] pixels:
    x_adv = clip(x + eps * sign(grad_x CE(f(x), y)), 0, 1)
Defence: adversarial training. Both comparison models are fine-tuned from the Lab 7 baseline with the
SAME recipe (Adam, lr, cosine, epochs, batch, seed, batch order); the only difference is that in the
adversarial run the second half of every batch is replaced by its FGSM version (eps = train_eps),
generated on the fly from the current weights.
Outputs: results/fgsm.csv, results/fgsm.json, results/fgsm.png, models/{clean_ft,adv_ft}.pt.
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F

from common import (DEVICE, RES, accuracy, cached, lab07, load_cfg, load_model, load_pixels, model_path, save_json,
                    save_model, set_seed)

LABEL = {"baseline": "baseline (Lab 7)", "clean_ft": "clean fine-tuned", "adv_ft": "adversarially trained"}


def fgsm(model, x, y, eps):
    if eps == 0:
        return x
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    (g,) = torch.autograd.grad(loss, x)
    return (x + eps * g.sign()).clamp(0, 1).detach()


def fgsm_accuracy(model, x, y, eps, bs=1000):
    model.eval()
    correct = 0
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs].to(DEVICE), y[i:i + bs].to(DEVICE)
        xa = fgsm(model, xb, yb, eps)
        with torch.no_grad():
            correct += (model(xa).argmax(1) == yb).sum().item()
    return correct / len(x)


def finetune(cfg, data, adversarial):
    """Fine-tune the baseline; adversarial=True replaces the second half of each batch by FGSM(train_eps)."""
    A = cfg["fgsm"]
    set_seed(cfg["seed"])
    model = load_model(cfg, "baseline", DEVICE)
    xtr, ytr = data["train"]
    opt = torch.optim.Adam(model.parameters(), lr=A["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=A["epochs"])
    hist, t0 = [], time.perf_counter()
    for ep in range(1, A["epochs"] + 1):
        model.train()
        te = time.perf_counter()
        loss_sum = n = 0
        for xb, yb in lab07.batches(xtr, ytr, A["batch_size"], shuffle=True, seed=cfg["seed"] + ep):
            if adversarial:
                k = int(len(xb) * (1 - A["adv_fraction"]))
                model.eval()                                   # no dropout / BN in Net, kept for clarity
                xadv = fgsm(model, xb[k:], yb[k:], A["train_eps"])
                model.train()
                xb = torch.cat([xb[:k], xadv])
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(yb)
            n += len(yb)
        sched.step()
        va = accuracy(model, *data["val"])
        hist.append({"epoch": ep, "train_loss": loss_sum / n, "val_acc": va, "epoch_time_s": time.perf_counter() - te})
        print(f"{'adv' if adversarial else 'clean'} epoch {ep}: loss {loss_sum / n:.4f} val {va:.4f} "
              f"({hist[-1]['epoch_time_s']:.1f}s)", flush=True)
    info = {"init": "lab07/models/baseline.pt", "adversarial": adversarial, "epochs": A["epochs"], "lr": A["lr"],
            "batch_size": A["batch_size"], "train_eps": A["train_eps"] if adversarial else None,
            "adv_fraction": A["adv_fraction"] if adversarial else 0.0, "history": hist,
            "train_time_s": time.perf_counter() - t0,
            "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu"}
    return model, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    out = RES / "fgsm.json"
    res = cached(out, args.force)
    if res is None:
        data = load_pixels(cfg, DEVICE)
        train_info = {}
        for key, adv in (("clean_ft", False), ("adv_ft", True)):
            if args.force or not model_path(cfg, key).exists():
                m, info = finetune(cfg, data, adv)
                save_model(m, model_path(cfg, key), info)
            train_info[key] = torch.load(model_path(cfg, key), map_location="cpu")["train_info"]
        x, y = data["test"]
        rows = []
        for key in ("baseline", "clean_ft", "adv_ft"):
            m = load_model(cfg, key, DEVICE)
            for eps in cfg["fgsm"]["eps"]:
                rows.append({"model": key, "eps": eps, "accuracy": fgsm_accuracy(m, x, y, eps)})
                print(rows[-1], flush=True)
        res = {"rows": rows, "train_info": train_info,
               "attack": "FGSM, white-box, untargeted, on the 10k test set, [0,1] pixels, eps in pixel units",
               "device": str(DEVICE)}
        save_json(res, out)
    df = pd.DataFrame(res["rows"])
    tab = df.pivot(index="model", columns="eps", values="accuracy").loc[["baseline", "clean_ft", "adv_ft"]]
    tab.to_csv(RES / "fgsm.csv")
    print((100 * tab).round(2).to_string())

    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    for key in tab.index:
        ax.plot(tab.columns, 100 * tab.loc[key], "o-", label=LABEL[key])
    ax.axvline(cfg["fgsm"]["train_eps"], color="grey", ls=":", lw=1)
    ax.text(cfg["fgsm"]["train_eps"], 5, " training eps", color="grey", fontsize=8)
    ax.set_xlabel("FGSM epsilon (pixel units, images in [0, 1])")
    ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("FGSM robustness: baseline vs clean vs adversarial fine-tuning")
    fig.tight_layout()
    fig.savefig(RES / "fgsm.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
