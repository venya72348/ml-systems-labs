"""KWS project data pipeline (Google Speech Commands v2 -> 12-class arrays), in the style of Lab 4.

One command:  python project/src/data_pipeline.py      (re-runs are skipped if the hashes file exists;
                                                        --force to rebuild)
Steps: ingest (manifest of the extracted archive + SHA256) -> split (official validation_list.txt /
       testing_list.txt; train = the rest) -> label mapping (10 keywords, _unknown_ subsampled,
       _silence_ from background-noise crops with time-disjoint regions per split) -> read + validate
       every selected clip (sample rate, channels, length, near-silence, clipping, speaker leakage,
       duplicate audio across splits) -> write int16 arrays -> train-only log-mel normalisation stats
       -> SHA256 of every output + config + library versions.

Principles carried over from Lab 4: the raw archive is never modified; validation REPORTS problems
and never silently drops clips; every learned statistic (log-mel mean/std) comes from train only.
"""
import argparse
import hashlib
import logging
import platform
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml

from kws_common import KWS, RES, labels, load_cfg, path, save_json

SPLITS = ["train", "val", "test"]
log = logging.getLogger("kws_pipeline")


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- 1. ingest
def ingest(cfg):
    root = path(cfg, "raw_dir")
    if not (root / "testing_list.txt").exists():
        sys.exit(f"Speech Commands not found in {root}. Download {cfg['dataset']['url']} and extract it there.")
    words = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("_"))
    rows = [{"path": f"{w}/{f.name}", "word": w, "speaker": f.name.split("_nohash_")[0]}
            for w in words for f in sorted((root / w).glob("*.wav"))]
    man = pd.DataFrame(rows)
    val = set((root / "validation_list.txt").read_text().split())
    test = set((root / "testing_list.txt").read_text().split())
    man["split"] = np.where(man["path"].isin(test), "test", np.where(man["path"].isin(val), "val", "train"))
    h = hashlib.sha256("\n".join(man["path"]).encode()).hexdigest()
    log.info("ingest: %d clips, %d words, %d speakers; manifest sha256 %s", len(man), len(words),
             man["speaker"].nunique(), h[:16])
    return man, words, h


# ---------------------------------------------------------------- 2. split + labels
def select(cfg, man, rng):
    kws = cfg["dataset"]["keywords"]
    lab = labels(cfg)
    out, info = {}, {}
    for s in SPLITS:
        d = man[man["split"] == s]
        kw = d[d["word"].isin(kws)].copy()
        kw["label"] = kw["word"].map(lab.index)
        mean_kw = kw.groupby("word").size().mean()
        unk_all = d[~d["word"].isin(kws)]
        n_unk = int(round(cfg["dataset"]["unknown_ratio"] * mean_kw))
        unk = unk_all.iloc[np.sort(rng.choice(len(unk_all), n_unk, replace=False))].copy()
        unk["label"] = lab.index("_unknown_")
        out[s] = pd.concat([kw, unk], ignore_index=True)
        info[s] = {"keyword_clips": len(kw), "unknown_available": len(unk_all), "unknown_used": n_unk,
                   "silence": int(round(cfg["dataset"]["silence_ratio"] * mean_kw))}
        log.info("split %s: %d keyword clips, unknown %d of %d, silence %d", s, len(kw), n_unk,
                 len(unk_all), info[s]["silence"])
    return out, info


# ---------------------------------------------------------------- 3. read + validate
def read_clip(p, n):
    a, sr = sf.read(p, dtype="int16", always_2d=True)
    ch, frames = a.shape[1], a.shape[0]
    x = a[:, 0]
    peak = int(np.abs(x.astype(np.int32)).max()) if frames else 0
    rms = float(np.sqrt(np.mean((x.astype(np.float32) / 32768.0) ** 2))) if frames else 0.0
    clip = np.zeros(n, dtype=np.int16)
    clip[:min(n, frames)] = x[:n]
    return clip, {"sr": sr, "channels": ch, "frames": frames, "peak": peak, "rms": rms}


def write_split(cfg, split, sel, n_sil, noise, proc, rng):
    root, n = path(cfg, "raw_dir"), cfg["dataset"]["clip_samples"]
    N = len(sel) + n_sil
    X = np.lib.format.open_memmap(proc / f"{split}_x.npy", mode="w+", dtype=np.int16, shape=(N, n))
    stats = []
    with ThreadPoolExecutor(8) as ex:
        for i, (clip, st) in enumerate(ex.map(lambda p: read_clip(root / p, n), sel["path"], chunksize=64)):
            X[i] = clip
            stats.append(st)
    # silence: random 1 s crops of this split's time region of each noise file, random gain U(0, 1)
    sil_lab = labels(cfg).index("_silence_")
    for k in range(n_sil):
        seg = noise[split][rng.integers(len(noise[split]))]
        j = rng.integers(0, len(seg) - n)
        X[len(sel) + k] = (seg[j:j + n].astype(np.float32) * rng.uniform(0, 1)).astype(np.int16)
    X.flush()
    y = np.concatenate([sel["label"].to_numpy(), np.full(n_sil, sil_lab)]).astype(np.int64)
    np.save(proc / f"{split}_y.npy", y)
    st = pd.DataFrame(stats)
    meta = pd.concat([sel.reset_index(drop=True), st], axis=1)
    meta.to_csv(proc / f"{split}_meta.csv", index=False)
    # content hash per clip for the cross-split duplicate check
    meta["audio_sha1"] = [hashlib.sha1(np.asarray(X[i]).tobytes()).hexdigest() for i in range(len(sel))]
    del X
    return meta, y


def noise_regions(cfg):
    root, (a, b, _) = path(cfg, "raw_dir") / "_background_noise_", cfg["dataset"]["noise_split"]
    reg = {s: [] for s in SPLITS}
    files = sorted(root.glob("*.wav"))
    for f in files:
        x, sr = sf.read(f, dtype="int16")
        assert sr == cfg["dataset"]["sample_rate"], f
        i1, i2 = int(a * len(x)), int((a + b) * len(x))
        reg["train"].append(x[:i1]); reg["val"].append(x[i1:i2]); reg["test"].append(x[i2:])
    log.info("noise: %d files, %.1f s total, cut %s per file", len(files),
             sum(len(r) for s in reg.values() for r in s) / 16000, cfg["dataset"]["noise_split"])
    return reg, [f.name for f in files]


def validate(cfg, metas, ys, info):
    n = cfg["dataset"]["clip_samples"]
    lab = labels(cfg)
    rep = {"checks": {}, "class_counts": {}}
    allm = pd.concat([m.assign(_split=s) for s, m in metas.items()])
    c = rep["checks"]
    c["sample_rate_16k"] = {"violations": int((allm["sr"] != 16000).sum())}
    c["mono"] = {"violations": int((allm["channels"] != 1).sum())}
    c["longer_than_1s"] = {"count": int((allm["frames"] > n).sum()), "action": "trimmed to 1 s"}
    c["shorter_than_1s"] = {"count": int((allm["frames"] < n).sum()),
                            "share": float((allm["frames"] < n).mean()), "action": "zero-padded at the end"}
    kwm = allm[allm["label"] < len(cfg["dataset"]["keywords"])]
    c["near_silent_keyword_clips"] = {"count": int((kwm["rms"] < 1e-3).sum()), "threshold_rms": 1e-3,
                                      "action": "reported, kept (label noise candidates)"}
    c["clipped_clips"] = {"count": int((allm["peak"] >= 32767).sum()), "action": "reported, kept"}
    spk = {s: set(m["speaker"]) for s, m in metas.items()}
    c["speaker_overlap"] = {f"{a}-{b}": len(spk[a] & spk[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    hs = {s: set(m["audio_sha1"]) for s, m in metas.items()}
    c["identical_audio_across_splits"] = {f"{a}-{b}": len(hs[a] & hs[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    c["identical_audio_within_train"] = int(metas["train"]["audio_sha1"].duplicated().sum())
    for s, y in ys.items():
        rep["class_counts"][s] = {lab[k]: int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    hard_fail = (c["sample_rate_16k"]["violations"] or c["mono"]["violations"]
                 or any(c["speaker_overlap"].values()))
    rep["status"] = "FAIL" if hard_fail else "PASS"
    rep["split_info"] = info
    return rep


def report_md(rep):
    L = ["# KWS data validation report", "", f"**Status: {rep['status']}**", "", "| check | result |", "|---|---|"]
    for k, v in rep["checks"].items():
        L.append(f"| {k} | {v} |")
    L += ["", "## Class counts", "", "| class | " + " | ".join(rep["class_counts"]) + " |",
          "|---|" + "---|" * len(rep["class_counts"])]
    for cl in rep["class_counts"]["train"]:
        L.append(f"| {cl} | " + " | ".join(str(rep["class_counts"][s].get(cl, 0)) for s in rep["class_counts"]) + " |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- 4. normalisation stats (train only)
@torch.inference_mode()
def logmel_stats(cfg, proc):
    x = np.load(proc / "train_x.npy", mmap_mode="r")
    rng = np.random.default_rng(cfg["seed"])
    idx = np.sort(rng.choice(len(x), cfg["features"]["stats_clips"], replace=False))
    fe = KWS(cfg).frontend
    feats = fe(torch.from_numpy(x[idx].astype(np.float32) / 32768.0))
    return {"mean": float(feats.mean()), "std": float(feats.std()), "clips": len(idx), "source": "train only"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    proc = path(cfg, "processed_dir")
    RES.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(RES / "pipeline.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    if (RES / "processed_data.yaml").exists() and (proc / "test_y.npy").exists() and not args.force:
        log.info("processed data exists (results/processed_data.yaml); use --force to rebuild")
        return
    proc.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    man, words, man_hash = ingest(cfg)
    sel, info = select(cfg, man, rng)
    noise, noise_files = noise_regions(cfg)
    np.save(proc / "noise_train.npy", np.concatenate(noise["train"]).astype(np.float32) / 32768.0)
    metas, ys = {}, {}
    for s in SPLITS:
        metas[s], ys[s] = write_split(cfg, s, sel[s], info[s]["silence"], noise, proc, rng)
        log.info("wrote %s: %d clips", s, len(ys[s]))
    rep = validate(cfg, metas, ys, info)
    rep["dataset"] = {"clips_in_archive": len(man), "words": words, "speakers": int(man["speaker"].nunique()),
                      "official_split_sizes": man["split"].value_counts().to_dict(),
                      "noise_files": noise_files, "manifest_sha256": man_hash}
    save_json(rep, RES / "validation_report.json")
    (RES / "validation_report.md").write_text(report_md(rep), encoding="utf-8")
    log.info("validation: %s %s", rep["status"], rep["checks"])
    st = logmel_stats(cfg, proc)
    save_json(st, proc / "stats.json")
    log.info("log-mel stats (train only): %s", st)
    out = {"config": cfg, "manifest_sha256": man_hash, "logmel_stats": st,
           "files": {f.name: {"sha256": sha256_file(f), "bytes": f.stat().st_size}
                     for f in sorted(proc.glob("*.npy"))},
           "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
                        "soundfile": sf.__version__, "pandas": pd.__version__}}
    (RES / "processed_data.yaml").write_text(yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
    log.info("done; hashes in results/processed_data.yaml")


if __name__ == "__main__":
    main()
