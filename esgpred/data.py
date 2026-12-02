"""Dataset index, company metadata, cross-validation folds and labels."""
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import config as C


def to_class(grades):
    """LSEG grade -> class letter (A+, A, A- -> A); anything else -> NaN."""
    s = grades.astype(str).str.strip().str.upper().str[0]
    return s.where(s.isin(C.CLASSES))


def read_text(path, max_chars=None):
    with open(path, "r", errors="ignore") as fh:
        text = " ".join(fh.read().split())          # whitespace normalization
    return text[:max_chars] if max_chars else text


def build_index():
    """One row per report with an LSEG ESG grade and a non-empty extracted text."""
    parts = []
    for year in C.YEARS:
        d = pd.read_csv(C.GRADES_CSV.format(year=year))
        d["year"] = year
        d["txt_path"] = [os.path.join(C.TXT_DIR.format(year=year), str(f)) for f in d[C.COL_FILE]]
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    for target, col in C.GRADE_COLS.items():
        df[f"class_{target}"] = to_class(df[col]) if col in df else np.nan
    exists = df["txt_path"].map(os.path.isfile)
    df["n_chars"] = [len(read_text(p)) if ok else 0 for p, ok in zip(df["txt_path"], exists)]
    keep = df["class_ESG"].notna() & exists & df[C.COL_RIC].notna() & (df["n_chars"] > C.MIN_CHARS)
    df = df[keep].copy()
    df["company"] = df[C.COL_RIC].astype(str)
    df["doc_id"] = df["year"].astype(str) + "/" + df[C.COL_FILE].astype(str)
    df = df.drop_duplicates("doc_id").reset_index(drop=True)
    cols = ["doc_id", "company", "year", "txt_path", "n_chars"] + [f"class_{t}" for t in C.GRADE_COLS]
    return df[cols]


def build_metadata(index):
    """Sector and description of the company of each report (same order as the index)."""
    cmap = pd.read_csv(C.COMPANY_MAP_CSV).drop_duplicates(C.COL_MAP_RIC)[[C.COL_MAP_RIC, C.COL_MAP_NAME]]
    comp = pd.read_csv(C.COMPANIES_CSV).replace("--None--", np.nan)
    comp["key"] = comp[C.COL_COMPANY].astype(str).str.upper().str.strip()
    comp = comp.drop_duplicates("key")[["key", C.COL_SECTOR, C.COL_DESCRIPTION]]
    meta = index[["doc_id", "company"]].merge(cmap, left_on="company", right_on=C.COL_MAP_RIC, how="left")
    meta["key"] = meta[C.COL_MAP_NAME].astype(str).str.upper().str.strip()
    meta = meta.merge(comp, on="key", how="left")
    assert meta["doc_id"].tolist() == index["doc_id"].tolist(), "metadata not aligned with the index"
    meta["sector"] = meta[C.COL_SECTOR].fillna("Unknown").astype(str)
    meta["description"] = meta[C.COL_DESCRIPTION].fillna("").astype(str).str.replace("… More", " ", regex=False)
    return meta[["doc_id", "company", "sector", "description"]]


def build_splits(index):
    """Stratified 5-fold cross-validation at the report level.

    Test = one fold (20%); the rest is split again, stratifying by class, into
    training (70%) and validation (10%); the training set is further split into
    N_INNER stratified parts for the out-of-fold FinBERT embeddings.
    """
    ids = index["doc_id"].values
    y = index["class_ESG"].values
    n_val_split = round((1 - 1 / C.N_FOLDS) / C.VAL_FRACTION)
    outer = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED)
    folds = []
    for k, (trval, test) in enumerate(outer.split(ids, y)):
        inner = StratifiedKFold(n_val_split, shuffle=True, random_state=C.SEED + k)
        tr_rel, va_rel = next(inner.split(trval, y[trval]))
        train, val = trval[tr_rel], trval[va_rel]
        oof = StratifiedKFold(C.N_INNER, shuffle=True, random_state=C.SEED + 100 + k)
        parts = [ids[train[h]].tolist() for _, h in oof.split(train, y[train])]
        folds.append({"fold": k, "train": ids[train].tolist(), "val": ids[val].tolist(),
                      "test": ids[test].tolist(), "train_oof_parts": parts})
    all_test = [d for f in folds for d in f["test"]]
    assert len(all_test) == len(set(all_test)) == len(ids), "each report must be tested exactly once"
    return {"seed": C.SEED, "n_folds": C.N_FOLDS, "n_inner": C.N_INNER, "folds": folds}


# ----------------------------------------------------------------------------
# Loading helpers used by the other scripts
# ----------------------------------------------------------------------------
def work(*p):
    return os.path.join(C.WORK_DIR, *p)


def load_index():
    return pd.read_csv(work("dataset_index.csv"))


def load_metadata():
    return pd.read_csv(work("metadata.csv"), keep_default_na=False)


def load_folds():
    with open(work("splits.json")) as fh:
        return json.load(fh)["folds"]


def labels(index, target):
    """Integer labels (A=0, ..., D=3) for the overall ESG rating or one pillar."""
    cls = index[f"class_{target}"]
    assert cls.notna().all(), f"{cls.isna().sum()} reports have no {target} grade"
    return cls.map({c: i for i, c in enumerate(C.CLASSES)}).astype(int).values


def masks(fold, doc_ids):
    pos = {d: i for i, d in enumerate(doc_ids)}
    out = {}
    for split in ("train", "val", "test"):
        m = np.zeros(len(doc_ids), bool)
        m[[pos[d] for d in fold[split]]] = True
        out[split] = m
    return out
