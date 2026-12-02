"""Selects the thresholds of the semantic and description-based graphs on the validation sets.

For every threshold of the grid, the Graph Transformer is trained on the five folds; the threshold
with the highest mean validation macro-F1 is selected. The test sets are never used.

Usage:  python select_thresholds.py            (overall ESG rating, as in the paper)
Output: WORK_DIR/results_ESG/thresholds.csv and thresholds.json
"""
import argparse
import json

import pandas as pd

import config as C
from esgpred.runner import Experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="ESG", choices=list(C.GRADE_COLS))
    args = ap.parse_args()
    exp = Experiment(args.target)
    specs = [(g, t) for g, grid in C.THRESHOLD_GRID.items() for t in grid]
    exp.run(specs, ["graph_transformer"])

    res = exp.results()
    rows, selected = [], {}
    for g, grid in C.THRESHOLD_GRID.items():
        for t in grid:
            r = res[res.run == exp.run_name("graph_transformer", g, t)]
            rows.append({"graph": g, "threshold": t, "val_f1": r["val_f1"].mean(), **exp.statistics(g, t)})
        best = max((row for row in rows if row["graph"] == g), key=lambda row: row["val_f1"])
        selected[g] = best["threshold"]
    rows.append({"graph": "sector", "threshold": None, "val_f1": None, **exp.statistics("sector", None)})
    table = pd.DataFrame(rows)
    table.to_csv(f"{exp.out_dir}/thresholds.csv", index=False)
    with open(f"{exp.out_dir}/thresholds.json", "w") as fh:
        json.dump(selected, fh, indent=1)
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    print("\nSelected on the validation sets:", selected)


if __name__ == "__main__":
    main()
