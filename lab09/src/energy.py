"""Lab 9, task 6: energy and carbon of one training run and one inference run (CodeCarbon 2.4.2).

Uses the Lab 7 wrapper `energy_meter` (OfflineEmissionsTracker, country POL, measure every 1 s),
so the method is identical to Lab 7. Both runs are on the CPU (6 threads), with GPU tracking off:
  - training: the baseline architecture Net([32, 64, 128, 144]) trained from scratch for
    `train_epochs` epoch(s) on the 55k training images (Adam, lr 1e-3, batch 128, seed 42) with the
    Lab 7 training loop
  - inference: the trained Lab 7 baseline over the 10k test set, `inference_passes` times, batch 1000
Outputs: results/energy.json

    python lab09/src/energy.py [--force]
"""
import argparse

import torch

from common import (CPU, RES, Net, conditions, high_priority, lab08, load_cfg, load_data, load_model, save_json, set_seed,
                    setup_cpu)

OUT = RES / "energy.json"
lab07 = lab08.lab07


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print(f"{OUT.name} exists (use --force)")
        return
    prio = high_priority()
    cfg = load_cfg()
    E = cfg["energy"]
    set_seed(cfg["seed"])
    setup_cpu(cfg["protocol"]["threads"])
    lab07.DEVICE = CPU            # the Lab 7 loop moves batches to lab07.DEVICE; keep everything on the CPU
    data = load_data(cfg)
    cond = conditions()

    model = Net([32, 64, 128, 144])
    with lab07.energy_meter(cfg, "training", gpu_active=False) as tr:
        hist = lab07.train(model, data, E["train_epochs"], E["train_lr"], E["train_batch"], cfg["seed"],
                           cosine=False, tag="energy")
    tr["epochs"] = E["train_epochs"]
    tr["train_images_seen"] = E["train_epochs"] * len(data["train"][0])
    tr["val_acc_after"] = hist[-1]["val_acc"]

    model = load_model(cfg)
    xte, yte = data["test"]
    with lab07.energy_meter(cfg, "inference", gpu_active=False) as inf:
        for _ in range(E["inference_passes"]):
            acc, _ = lab08.evaluate(model, xte, yte, bs=1000)
    n_img = E["inference_passes"] * len(xte)
    inf.update(images=n_img, passes=E["inference_passes"], test_acc=acc,
               energy_per_image_j=inf["energy_kwh"] * 3.6e6 / n_img,
               co2_per_image_mg=inf["co2_kg"] * 1e6 / n_img)
    tr["energy_per_train_image_j"] = tr["energy_kwh"] * 3.6e6 / tr["train_images_seen"]
    res = {"process_priority": prio, "training": tr, "inference": inf, "threads": torch.get_num_threads(), "conditions": cond,
           "conditions_at_end": conditions(),
           "training_to_inference_energy_ratio_per_image": tr["energy_per_train_image_j"] / inf["energy_per_image_j"]}
    save_json(res, OUT)
    for k in ("training", "inference"):
        r = res[k]
        print(f"{k}: {r['time_s']:.1f} s, {r['energy_kwh']:.3e} kWh, {r['co2_kg'] * 1000:.3f} g CO2eq, "
              f"source: {r['energy_source']}")


if __name__ == "__main__":
    main()
