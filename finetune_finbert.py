"""Step 1-2: out-of-fold fine-tuning of FinBERT and document embeddings.

In each fold, the training set is split into N_INNER parts and N_INNER FinBERT models are fine-tuned,
each on all parts but one, with early stopping on the validation set of the fold. Each model embeds
the part it excluded, so every training report receives its embedding from a model that has never
seen it; validation and test embeddings are averaged over the N_INNER models.

Usage:  python finetune_finbert.py --target ESG          (or E, S, G)
Output: WORK_DIR/embeddings_<target>[_<segmentation>]/fold<k>.npz   (resumable)
"""
import argparse
import gc
import os
import time

import numpy as np
import torch

import config as C
from esgpred.data import labels, load_folds, load_index, work
from esgpred.finbert import FinBERTTrainer


def emb_dir(target, segmentation):
    return work(f"embeddings_{target}" + ("" if segmentation == "dynamic" else f"_{segmentation}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="ESG", choices=list(C.GRADE_COLS))
    ap.add_argument("--segmentation", default=C.SEGMENTATION, help='"dynamic" or "fixedN", e.g. "fixed10"')
    args = ap.parse_args()

    index = load_index()
    doc_ids = index["doc_id"].tolist()
    pos = {d: i for i, d in enumerate(doc_ids)}
    y = labels(index, args.target)
    ck = torch.load(work("tokens.pt"), weights_only=False)
    assert ck["doc_ids"] == doc_ids, "tokens.pt is not aligned with dataset_index.csv"
    trainer = FinBERTTrainer(ck["tokens"], y, doc_ids)
    out = emb_dir(args.target, args.segmentation)
    os.makedirs(out, exist_ok=True)

    for fold in load_folds():
        k = fold["fold"]
        if os.path.exists(f"{out}/fold{k}.npz"):
            print(f"fold {k}: done"); continue
        val, test, parts = fold["val"], fold["test"], fold["train_oof_parts"]
        for j, part in enumerate(parts):
            pfile = f"{out}/fold{k}_part{j}.npz"
            if os.path.exists(pfile):
                continue
            t0 = time.time()
            excluded = set(part)
            model, vf1 = trainer.finetune([d for d in fold["train"] if d not in excluded], val, f"fold {k} model {j + 1}")
            E_part, _ = trainer.embed(model, part, args.segmentation)
            E_val, P_val = trainer.embed(model, val, args.segmentation)
            E_test, P_test = trainer.embed(model, test, args.segmentation)
            np.savez(pfile, E_part=E_part, E_val=E_val, P_val=P_val, E_test=E_test, P_test=P_test, val_f1=vf1)
            del model; gc.collect(); torch.cuda.empty_cache()
            print(f"fold {k} model {j + 1}/{len(parts)}: val macro-F1 {vf1:.4f} | {(time.time() - t0) / 60:.1f} min")

        zs = [np.load(f"{out}/fold{k}_part{j}.npz") for j in range(len(parts))]
        X = np.zeros((len(doc_ids), zs[0]["E_part"].shape[1]), np.float32)
        filled = np.zeros(len(doc_ids), bool)
        for z, part in zip(zs, parts):
            r = [pos[d] for d in part]; X[r] = z["E_part"]; filled[r] = True
        for split, key in ((val, "E_val"), (test, "E_test")):
            r = [pos[d] for d in split]; X[r] = np.mean([z[key] for z in zs], 0); filled[r] = True
        assert filled.all(), "reports without embedding"
        np.savez(f"{out}/fold{k}.npz", X=X, doc_ids=np.array(doc_ids),
                 P_val=np.mean([z["P_val"] for z in zs], 0), P_test=np.mean([z["P_test"] for z in zs], 0))
        print(f"fold {k}: embeddings written")


if __name__ == "__main__":
    main()
