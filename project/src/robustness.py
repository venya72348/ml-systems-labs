"""KWS project hardening (Lab 11 task 5): corruption test and error-slice analysis of a trained checkpoint.

    python project/src/robustness.py                                   # original model (tag "baseline")
    python project/src/robustness.py --ckpt kws_dscnn_fp32_hardened.pt --tag hardened
    python project/src/robustness.py --compare                         # before/after table + plots
    (--force recomputes a tag whose results exist)

Corruptions, each applied alone to the 4,888 test clips (1 s, 16 kHz, seeded):
  white noise / real background noise at SNR inf, 20, 10, 5, 0 dB. Background noise = the TEST time
      region (last 10%) of every _background_noise_ file, cut exactly as data_pipeline.noise_regions does,
      so no sample was seen in training. SNR = 10 log10(P_clip / P_noise), power over the 1 s clip.
  volume gain 0.1, 0.5, 1, 2 (clipped to [-1, 1]);  time shift -200, -100, +100, +200 ms (zero fill);
  speed / pitch 0.9, 1.1 (resampling, centre crop / pad to 1 s);  phone band (16 -> 8 -> 16 kHz, 4 kHz band);
  hard clipping at 50% / 25% of the clip peak.
Slices (clean test set): per-class accuracy and top confusion pairs, per-speaker accuracy (speakers with
>= MIN_CLIPS clips), accuracy by RMS quintile and by clip length (zero padding), and per class at low SNR.
Outputs in results/hardening/: corruptions_<tag>.csv, slices_<tag>.json, speakers_<tag>.csv;
--compare: before_after.csv, corruptions.png, slices.png.
Inference on the GPU when available (accuracy does not depend on the device).
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as AF

from kws_common import KWS, MODELS, RES, labels, load_cfg, path, read_json, save_json

OUT = RES / "hardening"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SNRS = [None, 20, 10, 5, 0]                 # None = clean (inf dB)
MIN_CLIPS = 10                              # per-speaker slice: speakers with at least this many test clips


def load_model(cfg, ckpt):
    ck = torch.load(MODELS / ckpt, map_location="cpu")
    m = KWS(cfg, ck["logmel_stats"]["mean"], ck["logmel_stats"]["std"])
    m.load_state_dict(ck["state_dict"])
    return m.to(DEV).eval()


def test_noise(cfg):
    """Concatenated TEST region of every background-noise file (float32 in [-1, 1])."""
    root, (a, b, _) = path(cfg, "raw_dir") / "_background_noise_", cfg["dataset"]["noise_split"]
    parts = []
    for f in sorted(root.glob("*.wav")):
        x, sr = sf.read(f, dtype="int16")
        assert sr == cfg["dataset"]["sample_rate"], f
        parts.append(x[int((a + b) * len(x)):].astype(np.float32) / 32768.0)
    return np.concatenate(parts)


@torch.inference_mode()
def predict(model, x, bs=512):
    return torch.cat([model(x[i:i + bs].to(DEV)).argmax(1).cpu() for i in range(0, len(x), bs)])


def power(x):
    return x.pow(2).mean(1, keepdim=True).clamp_min(1e-10)


def add_at_snr(x, noise, snr):
    return (x + noise * (power(x) / power(noise) / 10 ** (snr / 10)).sqrt()).clamp(-1, 1)


def fit_len(x, n):
    """centre crop or centre zero-pad every row to n samples."""
    L = x.shape[1]
    if L >= n:
        s = (L - n) // 2
        return x[:, s:s + n]
    p = n - L
    return torch.nn.functional.pad(x, (p // 2, p - p // 2))


def shift(x, s):
    y = torch.zeros_like(x)
    if s > 0:
        y[:, s:] = x[:, :-s]
    else:
        y[:, :s] = x[:, -s:]
    return y


def corruptions(cfg, x, seed):
    """yield (family, level label, numeric severity for the x axis, corrupted batch)."""
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    bg = test_noise(cfg)
    n = x.shape[1]
    white = torch.randn(x.shape, generator=g)
    offs = rng.integers(0, len(bg) - n, len(x))
    bgn = torch.from_numpy(np.stack([bg[o:o + n] for o in offs]))
    for snr in SNRS:
        lab, sev = ("clean", 40) if snr is None else (f"{snr} dB", snr)       # 40 = plotted position of "inf"
        yield "white_noise_snr", lab, sev, x if snr is None else add_at_snr(x, white, snr)
        yield "background_noise_snr", lab, sev, x if snr is None else add_at_snr(x, bgn, snr)
    for gain in [0.1, 0.5, 1.0, 2.0]:
        yield "gain", f"x{gain}", gain, (x * gain).clamp(-1, 1)
    sr = cfg["dataset"]["sample_rate"]
    for ms in [-200, -100, 0, 100, 200]:
        yield "time_shift_ms", f"{ms:+d} ms", ms, shift(x, int(sr * ms / 1000)) if ms else x
    for f in [0.9, 1.0, 1.1]:
        y = x if f == 1.0 else fit_len(AF.resample(x, int(round(f * 100)), 100), n)
        yield "speed", f"x{f}", f, y
    yield "phone_band", "16 kHz (clean)", 0, x
    yield "phone_band", "8 kHz band (4 kHz)", 1, AF.resample(AF.resample(x, sr, 8000), 8000, sr)[:, :n]
    peak = x.abs().amax(1, keepdim=True).clamp_min(1e-6)
    for c in [1.0, 0.5, 0.25]:
        yield "clipping", f"at {int(100 * c)}% of peak", c, torch.maximum(torch.minimum(x, c * peak), -c * peak)


def per_class(y, p, lab):
    return {lab[k]: float((p[y == k] == k).float().mean()) for k in range(len(lab)) if (y == k).any()}


def slices(y, p, meta, lab, low_snr_preds):
    yn, pn = y.numpy(), p.numpy()
    ok = (yn == pn)
    nw = len(meta)                                         # word clips first, then the _silence_ crops
    out = {"accuracy": float(ok.mean()), "n": int(len(yn)), "per_class": per_class(y, p, lab)}
    cm = pd.crosstab(pd.Series([lab[i] for i in yn], name="true"), pd.Series([lab[i] for i in pn], name="pred"))
    pairs = [(t, q, int(cm.loc[t, q])) for t in cm.index for q in cm.columns if t != q and cm.loc[t, q] > 0]
    out["top_confusions"] = [{"true": t, "pred": q, "count": c} for t, q, c in sorted(pairs, key=lambda r: -r[2])[:12]]
    m = meta.assign(correct=ok[:nw])
    spk = m.groupby("speaker").correct.agg(["size", "mean"]).rename(columns={"size": "n", "mean": "accuracy"})
    big = spk[spk.n >= MIN_CLIPS].sort_values("accuracy")
    out["speakers"] = {"n_speakers": int(len(spk)), "min_clips": MIN_CLIPS, "n_with_min_clips": int(len(big)),
                       "accuracy_quantiles": {str(q): float(big.accuracy.quantile(q)) for q in (0.0, 0.1, 0.25, 0.5, 0.75)},
                       "share_below_90": float((big.accuracy < 0.9).mean()),
                       "worst": [{"speaker": s, "n": int(r.n), "accuracy": float(r.accuracy)}
                                 for s, r in big.head(8).iterrows()]}
    m["rms_q"] = pd.qcut(m.rms, 5, labels=["Q1 (quietest)", "Q2", "Q3", "Q4", "Q5 (loudest)"])
    r = m.groupby("rms_q", observed=True).agg(n=("correct", "size"), accuracy=("correct", "mean"),
                                              rms_min=("rms", "min"), rms_max=("rms", "max"))
    out["by_rms_quintile"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in r.to_dict("index").items()}
    m["len_bin"] = pd.cut(m.frames / 16000, [0, 0.75, 0.999, 1.0], labels=["< 0.75 s", "0.75-1 s", "1 s (no padding)"])
    r = m.groupby("len_bin", observed=True).correct.agg(["size", "mean"])
    out["by_length"] = {k: {"n": int(v["size"]), "accuracy": float(v["mean"])} for k, v in r.to_dict("index").items()}
    out["per_class_low_snr"] = {name: per_class(y, pp, lab) for name, pp in low_snr_preds.items()}
    out["low_snr_share_predicted_as"] = {name: {lab[k]: float((pp == k).float().mean()) for k in range(len(lab))}
                                         for name, pp in low_snr_preds.items()}
    return out, spk.reset_index()


def evaluate(cfg, ckpt, tag, force):
    if (OUT / f"slices_{tag}.json").exists() and not force:
        print(f"cached: {tag}")
        return
    model = load_model(cfg, ckpt)
    proc = path(cfg, "processed_dir")
    x = torch.from_numpy(np.load(proc / "test_x.npy").astype(np.float32) / 32768.0)
    y = torch.from_numpy(np.load(proc / "test_y.npy"))
    meta = pd.read_csv(proc / "test_meta.csv")
    lab = labels(cfg)
    rows, keep = [], {}
    for fam, lvl, sev, xc in corruptions(cfg, x, cfg["seed"]):
        p = predict(model, xc)
        rows.append({"model": tag, "corruption": fam, "level": lvl, "severity": sev,
                     "accuracy": float((p == y).float().mean()),
                     "keyword_accuracy": float((p[y < 10] == y[y < 10]).float().mean())})
        if fam == "background_noise_snr" and lvl in ("clean", "5 dB", "0 dB"):
            keep[f"background {lvl}"] = p
        print(f"{fam:22s} {lvl:20s} {rows[-1]['accuracy']:.4f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"corruptions_{tag}.csv", index=False)
    sl, spk = slices(y, keep["background clean"], meta, lab, {k: v for k, v in keep.items() if k != "background clean"})
    sl.update(model=tag, checkpoint=ckpt)
    save_json(sl, OUT / f"slices_{tag}.json")
    spk.sort_values("accuracy").to_csv(OUT / f"speakers_{tag}.csv", index=False)


def compare():
    tags = [t for t in ("baseline", "hardened") if (OUT / f"slices_{t}.json").exists()]
    c = pd.concat([pd.read_csv(OUT / f"corruptions_{t}.csv") for t in tags])
    s = {t: read_json(OUT / f"slices_{t}.json") for t in tags}
    piv = c.pivot_table(index=["corruption", "level", "severity"], columns="model", values="accuracy").reset_index()
    piv = piv.sort_values(["corruption", "severity"])
    if len(tags) == 2:
        piv["delta_pp"] = 100 * (piv["hardened"] - piv["baseline"])
    piv.to_csv(OUT / "before_after.csv", index=False)
    print(piv.round(4).to_string(index=False))

    fams = ["white_noise_snr", "background_noise_snr", "gain", "time_shift_ms", "speed", "clipping"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5), sharey=True)
    for a, f in zip(ax.flat, fams):
        for t in tags:
            d = c[(c.model == t) & (c.corruption == f)].sort_values("severity")
            a.plot(d.severity, 100 * d.accuracy, "o-", label=t)
        if "snr" in f:
            a.set_xticks([0, 5, 10, 20, 40], ["0", "5", "10", "20", "clean"])
            a.invert_xaxis()
            a.set_xlabel("SNR (dB)")
        a.set_title(f.replace("_", " ")); a.grid(alpha=0.3)
    ph = c[c.corruption == "phone_band"]
    for i, t in enumerate(tags):
        v = ph[(ph.model == t) & (ph.severity == 1)].accuracy.iloc[0]
        ax.flat[5].axhline(100 * v, ls=":", color=f"C{i}", lw=1, label=f"{t}: phone band 4 kHz")
    ax[0, 0].set_ylabel("test accuracy (%)"); ax[1, 0].set_ylabel("test accuracy (%)")
    ax.flat[5].legend(fontsize=8); ax[0, 0].legend()
    fig.suptitle("KWS DS-CNN: accuracy vs corruption severity (4,888 test clips)")
    fig.tight_layout()
    fig.savefig(OUT / "corruptions.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    cls = list(s[tags[0]]["per_class"].keys())
    w = 0.8 / (2 * len(tags))
    for i, t in enumerate(tags):
        ax[0].bar(np.arange(len(cls)) + (2 * i) * w, [100 * s[t]["per_class"][k] for k in cls], w, label=f"{t} clean")
        ax[0].bar(np.arange(len(cls)) + (2 * i + 1) * w, [100 * s[t]["per_class_low_snr"]["background 0 dB"][k]
                                                          for k in cls], w, label=f"{t} bg noise 0 dB", alpha=0.6)
    ax[0].set_xticks(np.arange(len(cls)) + 0.4 - w / 2, cls, rotation=60, fontsize=8)
    ax[0].set_title("per-class accuracy"); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3, axis="y")
    for t in tags:
        r = s[t]["by_rms_quintile"]
        ax[1].plot(list(r), [100 * v["accuracy"] for v in r.values()], "o-", label=t)
        sp = pd.read_csv(OUT / f"speakers_{t}.csv")
        sp = sp[sp.n >= MIN_CLIPS]
        ax[2].hist(100 * sp.accuracy, bins=np.arange(50, 101, 2.5), alpha=0.5, label=t)
    ax[1].set_title("clean accuracy by clip RMS quintile"); ax[1].tick_params(axis="x", labelsize=8)
    ax[1].grid(alpha=0.3); ax[1].legend()
    ax[2].set_title(f"per-speaker clean accuracy (speakers with >= {MIN_CLIPS} clips)")
    ax[2].set_xlabel("accuracy (%)"); ax[2].legend()
    fig.tight_layout()
    fig.savefig(OUT / "slices.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="kws_dscnn_fp32.pt")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not a.compare:
        evaluate(load_cfg(), a.ckpt, a.tag, a.force)
    compare()
