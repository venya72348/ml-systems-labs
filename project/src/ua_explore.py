"""Ukrainian data exploration for the KWS project (no audio download).

Step 1 of the Ukrainian part: decide which 10 Ukrainian command words to use and
whether Common Voice accent labels are rich enough to build the dialect test set
without own recordings.

What it does:
  1. Finds and downloads only the Ukrainian MSWC split/metadata CSV(s) from the
     Hugging Face mirror (MLCommons/ml_spoken_words) - a few MB, no audio.
  2. Counts clips and distinct speakers for every candidate command word.
  3. Optional: if a Common Voice Ukrainian metadata file (validated.tsv) is given,
     joins MSWC clips to it and counts how many keyword clips carry an accent label,
     per accent value.

Outputs (in project/results/):
  ua_word_counts.csv     candidate word, clips, speakers, per-split clips
  ua_top_words.csv       the 50 most frequent Ukrainian words in MSWC (for alternatives)
  ua_accent_counts.csv   (only with --cv-tsv) accent label -> keyword clips, speakers

Usage (from the repo root, with .venv active):
  pip install huggingface_hub pandas
  python project/src/ua_explore.py
  python project/src/ua_explore.py --cv-tsv path/to/cv-corpus-uk/validated.tsv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

CANDIDATES = ["так", "ні", "стоп", "вперед", "назад", "ліворуч", "праворуч",
              "увімкни", "вимкни", "далі",
              # spare candidates in case some of the above are too rare
              "вгору", "вниз", "старт", "один", "два", "три", "добре", "відкрий", "закрий"]

REPO = "MLCommons/ml_spoken_words"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT.parent / "data" / "mswc_uk_meta"
OUT = ROOT / "results"


def find_meta_files():
    from huggingface_hub import list_repo_files
    files = list_repo_files(REPO, repo_type="dataset")
    uk = [f for f in files if re.search(r"(^|[/_.-])uk([/_.-]|$)", f)]
    meta = [f for f in uk if f.endswith((".csv", ".tsv", ".json", ".jsonl"))]
    # the current mirror ships the split CSVs as one small archive (data/splits/uk/splits.tar.gz, ~1.4 MB);
    # audio archives (data/wav/..., data/opus/...) are never selected
    meta += [f for f in uk if "/splits/" in f and f.endswith(".tar.gz")]
    if not meta:
        print("No Ukrainian metadata files found automatically. Ukrainian files in the repo:")
        for f in uk[:100]:
            print("  ", f)
        raise SystemExit("Pick the splits file from the list above and pass it with --meta-file.")
    return meta


def download(files):
    from huggingface_hub import hf_hub_download
    CACHE.mkdir(parents=True, exist_ok=True)
    out = []
    for f in files:
        p = Path(hf_hub_download(REPO, f, repo_type="dataset", local_dir=CACHE))
        out += extract(p) if p.name.endswith(".tar.gz") else [p]
    return out


def extract(archive):
    """Unpack only the metadata files of a split archive into its own folder (tarfile 'data' filter:
    no absolute paths, links or files outside the target)."""
    import tarfile
    dest = archive.parent / (archive.name[: -len(".tar.gz")] + "_extracted")
    dest.mkdir(exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith((".csv", ".tsv", ".json", ".jsonl"))]
        tar.extractall(dest, members=members, filter="data")
    return sorted(p for p in dest.rglob("*") if p.is_file())


def load_meta(paths):
    frames = []
    for p in paths:
        if p.suffix in (".csv", ".tsv"):
            df = pd.read_csv(p, sep="\t" if p.suffix == ".tsv" else ",")
        else:
            df = pd.read_json(p, lines=p.suffix == ".jsonl")
        df.columns = [c.strip().upper() for c in df.columns]
        if "WORD" in df.columns:
            frames.append(df)
            print(f"loaded {p.name}: {len(df)} rows, columns {list(df.columns)}")
    if not frames:
        raise SystemExit("Downloaded files have no WORD column; check them in " + str(CACHE))
    return pd.concat(frames, ignore_index=True)


def word_counts(meta):
    meta["WORD"] = meta["WORD"].astype(str).str.strip().str.lower()
    spk = "SPEAKER" if "SPEAKER" in meta.columns else None
    rows = []
    for w in CANDIDATES:
        sub = meta[meta["WORD"] == w]
        row = {"word": w, "clips": len(sub),
               "speakers": sub[spk].nunique() if spk else None}
        if "SET" in meta.columns:
            for s, n in sub["SET"].str.upper().value_counts().items():
                row[f"clips_{s.lower()}"] = n
        rows.append(row)
    wc = pd.DataFrame(rows).sort_values("clips", ascending=False)
    top = meta["WORD"].value_counts().head(50).rename_axis("word").reset_index(name="clips")
    return wc, top


def accent_counts(meta, cv_tsv):
    cv = pd.read_csv(cv_tsv, sep="\t", usecols=lambda c: c in ("client_id", "path", "accents"),
                     quoting=3, low_memory=False)
    cv["clip_id"] = cv["path"].str.replace(r"\.mp3$", "", regex=True)
    link = "LINK" if "LINK" in meta.columns else None
    if link is None:
        raise SystemExit("MSWC metadata has no LINK column, cannot join to Common Voice.")
    meta["clip_id"] = meta[link].astype(str).str.split("/").str[-1].str.replace(r"\.(opus|wav)$", "", regex=True)
    kw = meta[meta["WORD"].isin(CANDIDATES[:10])].merge(cv, on="clip_id", how="left")
    kw["accents"] = kw["accents"].fillna("").replace("", "(no label)")
    out = (kw.groupby("accents")
             .agg(keyword_clips=("clip_id", "size"), speakers=("client_id", "nunique"))
             .sort_values("keyword_clips", ascending=False).reset_index())
    matched = kw["client_id"].notna().mean()
    print(f"joined to Common Voice: {matched:.0%} of keyword clips matched")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-file", action="append", help="repo path of a metadata file (skip auto-search)")
    ap.add_argument("--cv-tsv", help="Common Voice Ukrainian validated.tsv for accent labels")
    a = ap.parse_args()

    files = a.meta_file or find_meta_files()
    print("metadata files:", files)
    meta = load_meta(download(files))

    OUT.mkdir(parents=True, exist_ok=True)
    wc, top = word_counts(meta)
    wc.to_csv(OUT / "ua_word_counts.csv", index=False)
    top.to_csv(OUT / "ua_top_words.csv", index=False)
    print("\nCandidate command words:\n", wc.to_string(index=False))

    if a.cv_tsv:
        acc = accent_counts(meta, a.cv_tsv)
        acc.to_csv(OUT / "ua_accent_counts.csv", index=False)
        print("\nAccent labels on keyword clips:\n", acc.head(30).to_string(index=False))

    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
