"""Results tables: mean ± SD over the five folds, class-wise metrics and confusion matrices.

Usage:  python evaluate.py --target ESG
Output: WORK_DIR/results_<target>/table_folds.csv, table_classwise.csv, table_confusion.csv
"""
import argparse

import pandas as pd

import config as C
from esgpred.evaluation import classwise_table, confusion_table, per_fold_table
from esgpred.runner import Experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="ESG", choices=list(C.GRADE_COLS))
    ap.add_argument("--segmentation", default=C.SEGMENTATION)
    args = ap.parse_args()
    exp = Experiment(args.target, args.segmentation)
    preds = exp.predictions()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for name, table in [("folds", per_fold_table(preds)), ("classwise", classwise_table(preds)),
                        ("confusion", confusion_table(preds))]:
        table.to_csv(f"{exp.out_dir}/table_{name}.csv", index=False)
        print(f"\n=== {name} ===\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()
