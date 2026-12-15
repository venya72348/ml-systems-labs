"""Lab 10, task 6: drift detection on the request log (KS test + PSI) and a drift simulation.

Features compared with the TRAINING reference (`reference_sample` training images, seed 42):
  - per-image mean of the normalised pixels   -> KS test (scipy.stats.ks_2samp) + PSI (10 reference-quantile bins)
  - per-image std of the normalised pixels    -> KS test + PSI
  - pixel intensity distribution              -> PSI over the 10 fixed bins of the logged `pixel_hist`
Alert if any KS p < ks_p_alert (0.01) or any PSI > psi_alert (0.2). The service never logs raw pixels,
only these summaries, so monitoring works from the request log alone.

    python lab10/src/drift.py --simulate          # demo: sends clean and shifted inputs through the API
    python lab10/src/drift.py --check lab10/logs/requests.jsonl --window 300   # check the live log
Outputs (--simulate): results/drift_reference.json, results/demo_requests.jsonl, results/drift_alerts.log,
results/drift_table.csv, results/drift.png
"""
import argparse
import json
import logging
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from preprocessing import LAB_DIR, Schema, load_cfg

RES = LAB_DIR / "results"
REF = RES / "drift_reference.json"
log = logging.getLogger("lab10.drift")


# ---------------------------------------------------------------- statistics
def psi(ref, cur, bins=10, eps=1e-4):
    """Population Stability Index of `cur` against `ref`, bins = quantiles of the reference."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return psi_counts(np.histogram(ref, edges)[0], np.histogram(cur, edges)[0], eps)


def psi_counts(ref_counts, cur_counts, eps=1e-4):
    p = np.asarray(ref_counts, float)
    q = np.asarray(cur_counts, float)
    p = np.clip(p / p.sum(), eps, None)
    q = np.clip(q / q.sum(), eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def build_reference(cfg):
    from torchvision import datasets
    tr = datasets.FashionMNIST((LAB_DIR / cfg["data"]["root"]).resolve(), train=True, download=True)
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.choice(len(tr), cfg["drift"]["reference_sample"], replace=False)
    sch = Schema(cfg)
    x = sch.normalize_raw(tr.data[idx].numpy())
    ref = {"source": f"{len(idx)} FashionMNIST training images, seed {cfg['seed']}",
           "input_mean": x.reshape(len(x), -1).mean(1).round(6).tolist(),
           "input_std": x.reshape(len(x), -1).std(1).round(6).tolist(),
           "pixel_hist": sum(sch.pixel_histogram(im, cfg["logging"]["hist_bins"]) for im in x).tolist()}
    REF.parent.mkdir(parents=True, exist_ok=True)
    REF.write_text(json.dumps(ref), encoding="utf-8")
    return ref


def load_reference(cfg):
    return json.loads(REF.read_text(encoding="utf-8")) if REF.exists() else build_reference(cfg)


def read_log(path, last=None):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    recs = [json.loads(l) for l in lines if l.strip()]
    return recs[-last:] if last else recs


def detect(records, ref, cfg):
    D = cfg["drift"]
    out = {"n": len(records)}
    for f in ("input_mean", "input_std"):
        cur = [r[f] for r in records]
        ks = ks_2samp(ref[f], cur)
        out[f"ks_stat_{f}"], out[f"ks_p_{f}"] = float(ks.statistic), float(ks.pvalue)
        out[f"psi_{f}"] = psi(ref[f], cur, D["psi_bins"])
    out["psi_pixels"] = psi_counts(ref["pixel_hist"], np.sum([r["pixel_hist"] for r in records], axis=0))
    reasons = [f"KS p({f})={out[f'ks_p_{f}']:.2e}<{D['ks_p_alert']}" for f in ("input_mean", "input_std")
               if out[f"ks_p_{f}"] < D["ks_p_alert"]]
    reasons += [f"PSI({k[4:]})={out[k]:.3f}>{D['psi_alert']}" for k in ("psi_input_mean", "psi_input_std", "psi_pixels")
                if out[k] > D["psi_alert"]]
    out["alert"] = bool(reasons)
    out["reasons"] = reasons
    return out


# ---------------------------------------------------------------- retraining trigger (RETRAINING_POLICY.md)
def retrain_decision(daily_alerts, accuracy_drop=None, days_needed=3, max_drop=0.05):
    """daily_alerts: {date: bool} in date order. Retrain if the last `days_needed` days all alerted,
    or if a labelled accuracy check dropped by more than `max_drop` (absolute)."""
    flags = list(OrderedDict(sorted(daily_alerts.items())).values())
    streak = 0
    for a in reversed(flags):
        if not a:
            break
        streak += 1
    if accuracy_drop is not None and accuracy_drop > max_drop:
        return True, f"accuracy drop {accuracy_drop:.3f} > {max_drop}"
    if streak >= days_needed:
        return True, f"drift alert on {streak} consecutive days"
    return False, f"{streak} consecutive alert day(s)"


def daily_alerts(records, ref, cfg, min_requests=50):
    by_day = {}
    for r in records:
        by_day.setdefault(r["ts"][:10], []).append(r)
    return {d: detect(rs, ref, cfg)["alert"] for d, rs in by_day.items() if len(rs) >= min_requests}


# ---------------------------------------------------------------- simulation through the real API
def shift(raw01, spec, rng):
    x = raw01.copy()
    if spec.get("brightness"):
        x = x + spec["brightness"]
    if spec.get("noise_std"):
        x = x + rng.normal(0, spec["noise_std"], x.shape)
    if spec.get("invert"):
        x = 1.0 - x
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def simulate(cfg):
    import pandas as pd
    from fastapi.testclient import TestClient
    from torchvision import datasets

    demo_log = RES / "demo_requests.jsonl"
    demo_log.write_text("", encoding="utf-8")
    os.environ["LAB10_LOG"] = str(demo_log)
    import app as service                         # imported after LAB10_LOG is set

    fh = logging.FileHandler(RES / "drift_alerts.log", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.setLevel(logging.INFO)

    ref = build_reference(cfg)
    te = datasets.FashionMNIST((LAB_DIR / cfg["data"]["root"]).resolve(), train=False, download=True)
    sch = Schema(cfg)
    D = cfg["drift"]
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    with TestClient(service.app) as client:
        for name, spec in D["scenarios"].items():
            idx = rng.choice(len(te), D["window"], replace=False)
            raw = te.data[idx].numpy().astype(np.float32) / 255.0
            x = sch.normalize_raw(shift(raw, spec, rng))
            correct = 0
            for img, y in zip(x, te.targets[idx].numpy()):
                r = client.post("/predict", json={"image": img.tolist()})
                r.raise_for_status()
                correct += int(r.json()["label"] == int(y))
            res = detect(read_log(demo_log, last=D["window"]), ref, cfg)
            msg = (f"scenario={name} window={res['n']} ks_p_mean={res['ks_p_input_mean']:.2e} "
                   f"psi_mean={res['psi_input_mean']:.3f} ks_p_std={res['ks_p_input_std']:.2e} "
                   f"psi_std={res['psi_input_std']:.3f} psi_pixels={res['psi_pixels']:.3f}")
            if res["alert"]:
                log.warning("DRIFT ALERT %s reasons=[%s]", msg, "; ".join(res["reasons"]))
            else:
                log.info("no drift %s", msg)
            rows.append({"scenario": name, "shift": json.dumps(spec), "accuracy": correct / len(idx), **res,
                         "reasons": "; ".join(res["reasons"])})
            print(f"{name:16s} alert={res['alert']}  acc={correct / len(idx):.3f}  {res['reasons']}", flush=True)
    df = pd.DataFrame(rows)
    base = df.loc[df.scenario == "no_drift", "accuracy"].iloc[0]
    df["accuracy_drop"] = base - df["accuracy"]
    df.to_csv(RES / "drift_table.csv", index=False)
    log.removeHandler(fh)
    fh.close()
    plot(ref, read_log(demo_log), df, cfg)
    return df


def plot(ref, recs, df, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    W = cfg["drift"]["window"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].hist(ref["input_mean"], bins=50, density=True, color="lightgrey", label="training reference")
    for i, name in enumerate(df["scenario"]):
        v = [r["input_mean"] for r in recs[i * W:(i + 1) * W]]
        ax[0].hist(v, bins=40, density=True, histtype="step", lw=1.5, label=name)
    ax[0].set_xlabel("per-image mean of normalised pixels")
    ax[0].set_ylabel("density")
    ax[0].set_title("Per-image mean: reference vs request windows")
    ax[0].legend(fontsize=8)
    c = ["#c0392b" if a else "#3a9a5b" for a in df["alert"]]
    ax[1].bar(df["scenario"], df["psi_input_mean"], color=c)
    ax[1].axhline(cfg["drift"]["psi_alert"], color="k", ls="--", lw=1, label="PSI alert threshold 0.2")
    ax[1].set_yscale("symlog", linthresh=0.01)
    ax[1].set_ylabel("PSI of per-image mean (symlog)")
    ax[1].set_title("PSI per scenario (red = alert raised)")
    ax[1].tick_params(axis="x", rotation=20)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "drift.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--check", type=str, help="request log to check (JSONL)")
    ap.add_argument("--window", type=int, default=None)
    args = ap.parse_args()
    cfg = load_cfg()
    if args.check:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        ref = load_reference(cfg)
        recs = read_log(args.check)
        res = detect(recs[-(args.window or cfg["drift"]["window"]):], ref, cfg)
        (log.warning if res["alert"] else log.info)("drift check: %s", json.dumps(res))
        print("retrain:", retrain_decision(daily_alerts(recs, ref, cfg)))
    else:
        print(simulate(cfg).drop(columns=["reasons"]).to_string(index=False))


if __name__ == "__main__":
    main()
