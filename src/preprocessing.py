import glob
import os

import pandas as pd
from tqdm.auto import tqdm

from config import GRADE_MAP, YEARLY_PATHS


def _load_year(txt_folder: str, csv_path: str, year_label: str) -> pd.DataFrame:
    try:
        df_csv = pd.read_csv(csv_path, sep=None, engine="python")
    except FileNotFoundError:
        return pd.DataFrame()

    df_csv.columns = df_csv.columns.str.strip()
    if "ESG Score Grade" not in df_csv.columns:
        return pd.DataFrame()

    company_col = next(
        (c for c in ["Company Name", "Company", "Entity Name", "Name"] if c in df_csv.columns),
        "Unknown",
    )
    df_csv["label"] = df_csv["ESG Score Grade"].astype(str).str.strip().str[0].map(GRADE_MAP)
    df_csv = df_csv.dropna(subset=["label"]).astype({"label": int})

    files = {os.path.basename(f): f for f in glob.glob(os.path.join(txt_folder, "*.txt"))}
    existing = set(df_csv["Extracted TXT File"].values)

    data = []
    for fname in tqdm(existing, desc=f"Load {year_label}", leave=False):
        if fname in files:
            try:
                with open(files[fname], "r", errors="ignore") as f:
                    text = " ".join(f.read().split())[:50000]
                    if len(text) > 50:
                        data.append({"Extracted TXT File": fname, "text": text})
            except OSError:
                pass

    merged = pd.merge(pd.DataFrame(data), df_csv, on="Extracted TXT File")
    if company_col != "Unknown":
        merged = merged.rename(columns={company_col: "Company_Name"})
    return merged


def load_raw_data() -> pd.DataFrame:
    frames = [
        _load_year(paths["txt"], paths["csv"], year)
        for year, paths in YEARLY_PATHS.items()
    ]
    df = pd.concat(frames, ignore_index=True).reset_index(drop=True)
    print(f"Documenti totali: {len(df)}")
    if "label" in df.columns:
        print(f"Class distribution: {df['label'].value_counts().sort_index().to_dict()}")
    return df
