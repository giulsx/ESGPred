"""Builds the dataset index, the company metadata, the cross-validation folds and the FinBERT tokens.

Outputs (in WORK_DIR): dataset_index.csv, metadata.csv, splits.json, tokens.pt, description_entities.pt
"""
import json
import os

import torch

import config as C
from esgpred.data import build_index, build_metadata, build_splits, read_text, work
from esgpred.finbert import load_tokenizer, tokenize
from esgpred.graphs import description_entities


def main():
    os.makedirs(C.WORK_DIR, exist_ok=True)

    index = build_index()
    index.to_csv(work("dataset_index.csv"), index=False)
    print(f"{len(index)} reports | {index['company'].nunique()} companies")
    for t in C.GRADE_COLS:
        print(f"  {t}:", index[f"class_{t}"].value_counts().sort_index().to_dict())

    meta = build_metadata(index)
    meta.to_csv(work("metadata.csv"), index=False)
    print(f"Sector available for {(meta['sector'] != 'Unknown').mean():.1%} of the reports, "
          f"description for {(meta['description'] != '').mean():.1%}")

    with open(work("splits.json"), "w") as fh:
        json.dump(build_splits(index), fh)
    print(f"{C.N_FOLDS} folds written to splits.json")

    doc_ids = index["doc_id"].tolist()
    texts = [read_text(p, C.MAX_CHARS) for p in index["txt_path"]]
    torch.save({"doc_ids": doc_ids, "tokens": tokenize(texts, load_tokenizer())}, work("tokens.pt"))
    print("FinBERT tokens written to tokens.pt")

    torch.save({"doc_ids": doc_ids, "entities": description_entities(meta["description"].tolist())},
               work("description_entities.pt"))
    print("Description entities written to description_entities.pt")


if __name__ == "__main__":
    main()
