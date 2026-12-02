"""Runs the graph-based predictive models over the five folds and stores their test predictions."""
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import RobustScaler

import config as C
from esgpred.data import labels, load_folds, load_index, load_metadata, masks, work
from esgpred.evaluation import metrics
from esgpred.graphs import description_graph, graph_statistics, jaccard_matrix, sector_graph, semantic_graph


class Experiment:
    def __init__(self, target="ESG", segmentation="dynamic"):
        self.target, self.segmentation = target, segmentation
        self.index, self.meta = load_index(), load_metadata()
        self.doc_ids = self.index["doc_id"].tolist()
        assert self.meta["doc_id"].tolist() == self.doc_ids, "metadata.csv is not aligned with dataset_index.csv"
        self.y = labels(self.index, target)
        self.folds = load_folds()
        self.companies = self.index["company"].astype(str).values
        self.sectors = self.meta["sector"].astype(str).values
        self._jaccard = None
        suffix = "" if segmentation == "dynamic" else f"_{segmentation}"
        self.emb_dir = work(f"embeddings_{target}{suffix}")
        self.out_dir = work(f"results_{target}{suffix}")
        os.makedirs(f"{self.out_dir}/preds", exist_ok=True)

    # --- inputs --------------------------------------------------------------------------
    def embeddings(self, k):
        z = np.load(f"{self.emb_dir}/fold{k}.npz", allow_pickle=True)
        assert list(z["doc_ids"]) == self.doc_ids, "embeddings not aligned with dataset_index.csv"
        return z["X"].astype(np.float32)

    def graph(self, name, threshold, X):
        if name == "semantic":
            return semantic_graph(X, threshold)
        if name == "description":
            if self._jaccard is None:
                ck = torch.load(work("description_entities.pt"), weights_only=False)
                assert ck["doc_ids"] == self.doc_ids, "description_entities.pt not aligned"
                self._jaccard = jaccard_matrix(ck["entities"])
            return description_graph(self._jaccard, threshold, self.companies)
        if name == "sector":
            return sector_graph(self.sectors)
        raise ValueError(name)

    @staticmethod
    def run_name(model, graph, threshold):
        return f"{model}__{graph}" + ("" if threshold is None else f"_{threshold:g}")

    # --- training --------------------------------------------------------------------------
    def run(self, specs, models):
        """specs: list of (graph name, threshold). Resumable: finished (run, fold) pairs are skipped."""
        from esgpred.gnn import to_torch, train_and_predict
        res_file = f"{self.out_dir}/results.csv"
        done = set()
        if os.path.exists(res_file):
            r = pd.read_csv(res_file)
            done = set(zip(r["run"], r["fold"]))
        for fold in self.folds:
            k = fold["fold"]
            todo = [(g, t, m) for g, t in specs for m in models if (self.run_name(m, g, t), k) not in done]
            if not todo:
                continue
            m_ = masks(fold, self.doc_ids)
            X = self.embeddings(k)
            Xs = RobustScaler().fit(X[m_["train"]]).transform(X)          # scaler fitted on training reports only
            for g, t in dict.fromkeys((g, t) for g, t, _ in todo):
                u, v, w = self.graph(g, t, X)
                x, ei, ea = to_torch(Xs, u, v, w)
                for gg, tt, model in todo:
                    if (gg, tt) != (g, t):
                        continue
                    run, t0 = self.run_name(model, g, t), time.time()
                    P, val_f1 = train_and_predict(model, x, ei, ea, self.y, m_)
                    te = np.where(m_["test"])[0]
                    row = {"run": run, "model": model, "graph": g, "threshold": t, "fold": k,
                           "edges": len(u), "val_f1": val_f1, **metrics(self.y[te], P[te].argmax(1)),
                           "seconds": round(time.time() - t0)}
                    pd.DataFrame([row]).to_csv(res_file, mode="a", header=not os.path.exists(res_file), index=False)
                    pred = pd.DataFrame({"doc_id": [self.doc_ids[i] for i in te], "fold": k,
                                         "y_true": self.y[te], "y_pred": P[te].argmax(1)})
                    for c, name in enumerate(C.CLASSES):
                        pred[f"prob_{name}"] = P[te, c]
                    pred.to_csv(f"{self.out_dir}/preds/{run}__fold{k}.csv", index=False)
                    print(f"fold {k} | {run}: val F1 {val_f1:.3f} | test F1 {row['f1']:.3f}", flush=True)
                del x, ei, ea
                torch.cuda.empty_cache()

    # --- outputs ---------------------------------------------------------------------------
    def results(self):
        return pd.read_csv(f"{self.out_dir}/results.csv").drop_duplicates(["run", "fold"], keep="last")

    def predictions(self, runs=None):
        files = sorted(os.listdir(f"{self.out_dir}/preds"))
        frames = []
        for fn in files:
            run = fn.rsplit("__fold", 1)[0]
            if runs is None or run in runs:
                frames.append(pd.read_csv(f"{self.out_dir}/preds/{fn}").assign(run=run))
        return pd.concat(frames, ignore_index=True)

    def statistics(self, name, threshold):
        """Graph statistics; for the semantic graph, averaged over the five folds."""
        if name == "semantic":
            rows = [graph_statistics(*self.graph(name, threshold, self.embeddings(f["fold"]))[:2], self.y, len(self.y))
                    for f in self.folds]
            return pd.DataFrame(rows).mean().to_dict()
        u, v, _ = self.graph(name, threshold, None)
        return graph_statistics(u, v, self.y, len(self.y))
