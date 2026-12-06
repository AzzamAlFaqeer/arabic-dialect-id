"""Dataset loading, cleaning and leakage checks.

All data comes from public Hugging Face repositories and is downloaded on
demand. Nothing is redistributed in this repository. See docs/DATA.md for the
licence statements verified for each source.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from . import LABELS
from .text import normalize

ELHAJ_REPO = "drelhaj/Arabic-Dialects"  # El-Haj, Rayson & Aboelezz (LREC 2018)
ARSARCASM_REPO = "iabufarha/ar_sarcasm"  # Abu Farha & Magdy (2020), used only as an external test
ARSARCASM_LABELS = {0: "EGY", 1: "GLF", 2: "LAV", 3: "NOR", 4: "MSA"}  # 'magreb' -> NOR


def _hub(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, repo_type="dataset")


def _fingerprint(text: str) -> str:
    return hashlib.md5(normalize(text, "heavy").encode("utf-8")).hexdigest()


def load_elhaj_raw() -> dict[str, pd.DataFrame]:
    """The official train/dev/test CSVs exactly as published."""
    out = {}
    for split in ("train", "dev", "test"):
        df = pd.read_csv(_hub(ELHAJ_REPO, f"arabic_dialects_{split}.csv"))
        df = df.rename(columns={"sentence": "text", "dialect": "label"})
        out[split] = df[["text", "label"]].dropna().reset_index(drop=True)
    return out


def clean_elhaj(max_chars: int = 1000, min_chars: int = 3) -> tuple[dict[str, pd.DataFrame], dict]:
    """Remove leakage from the published splits and return an audit report.

    Steps (all counted in the report):
      1. drop empty/very short and extremely long rows;
      2. drop within-split duplicates (after heavy normalisation);
      3. drop any dev/test row whose fingerprint also occurs in train
         (dev/test are also de-duplicated against each other, test wins);
      4. report label conflicts (same text, different labels).
    """
    raw = load_elhaj_raw()
    report: dict = {"raw_sizes": {k: len(v) for k, v in raw.items()}}
    seen_train: set[str] = set()
    cleaned: dict[str, pd.DataFrame] = {}
    for split in ("train", "dev", "test"):
        df = raw[split].copy()
        n0 = len(df)
        df["fp"] = df["text"].map(_fingerprint)
        df["len"] = df["text"].str.len()
        df = df[(df["len"] >= min_chars) & (df["len"] <= max_chars)]
        n_len = n0 - len(df)
        conflicts = int(df.groupby("fp")["label"].nunique().gt(1).sum())
        df = df.drop_duplicates("fp")
        n_dup_within = n0 - n_len - len(df)
        n_cross = 0
        if split == "train":
            seen_train = set(df["fp"])
        else:
            keep = ~df["fp"].isin(seen_train)
            n_cross = int((~keep).sum())
            df = df[keep]
        cleaned[split] = df.drop(columns=["fp", "len"]).reset_index(drop=True)
        report[split] = {
            "rows_raw": n0,
            "dropped_length": n_len,
            "dropped_within_split_duplicates": n_dup_within,
            "dropped_overlap_with_train": n_cross,
            "label_conflicts_within_split": conflicts,
            "rows_clean": len(cleaned[split]),
            "label_counts": cleaned[split]["label"].value_counts().reindex(LABELS).fillna(0).astype(int).to_dict(),
        }
    # dev vs test overlap
    dev_fp = set(cleaned["dev"]["text"].map(_fingerprint))
    test_fp = cleaned["test"]["text"].map(_fingerprint)
    report["dev_test_overlap"] = int(test_fp.isin(dev_fp).sum())
    cleaned["test"] = cleaned["test"][~test_fp.isin(dev_fp)].reset_index(drop=True)
    report["test"]["rows_clean"] = len(cleaned["test"])
    return cleaned, report


def load_arsarcasm_external() -> pd.DataFrame:
    """ArSarcasm tweets with a dialect label, mapped to our five classes.

    Used ONLY as an out-of-domain test set (never trained on). Its dialect
    labels come from a different annotation process, so numbers on it measure
    robustness to domain shift, not an in-domain score.
    """
    df = pd.read_parquet(_hub(ARSARCASM_REPO, "data/train-00000-of-00001.parquet"))
    df = df.rename(columns={"tweet": "text"})
    df["label"] = df["dialect"].map(ARSARCASM_LABELS)
    df = df[["text", "label"]].dropna()
    df["fp"] = df["text"].map(_fingerprint)
    df = df.drop_duplicates("fp").drop(columns="fp")
    return df[df["text"].str.len() >= 3].reset_index(drop=True)


def save_splits(cleaned: dict[str, pd.DataFrame], outdir: str | Path) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for k, v in cleaned.items():
        v.to_csv(outdir / f"{k}.csv", index=False)
