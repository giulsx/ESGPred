"""Step 4: trains the graph-based predictive models on the three sustainability graphs (five folds).

Usage:
  python train_gnn.py --target ESG                                  # all graphs, all models
  python train_gnn.py --target G --models graph_transformer         # one pillar, one model
Thresholds: those in results_ESG/thresholds.json if available (select_thresholds.py), otherwise config.THRESHOLDS.
Output: WORK_DIR/results_<target>/results.csv and preds/   (resumable)
"""
import argparse
import json
import os

import config as C
from esgpred.data import work
from esgpred.runner import Experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="ESG", choices=list(C.GRADE_COLS))
    ap.add_argument("--graphs", nargs="+", default=["semantic", "description", "sector"])
    ap.add_argument("--models", nargs="+", default=C.MODELS, choices=C.MODELS)
    ap.add_argument("--segmentation", default=C.SEGMENTATION)
    args = ap.parse_args()

    thresholds = dict(C.THRESHOLDS)
    selected = work("results_ESG", "thresholds.json")
    if os.path.exists(selected):
        thresholds.update(json.load(open(selected)))
    specs = [(g, thresholds.get(g)) for g in args.graphs]
    print("Graphs:", specs)
    Experiment(args.target, args.segmentation).run(specs, args.models)


if __name__ == "__main__":
    main()
