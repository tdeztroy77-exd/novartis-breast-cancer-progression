"""Train the Cox baseline on the Novartis breast cancer data and write a submission.

Usage:
    python run_baseline.py --data-root data --out submission.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.data import ID_COL, find_data_root, load_main, load_tables
from src.evaluate import harrell_c
from src.features import build_feature_frame, feature_columns
from src.model import cross_validate, fit_cox, predict_risk


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None, help="Folder with train.csv and test.csv")
    parser.add_argument("--out", default="submission.csv", help="Output submission CSV")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--penalizers",
        type=float,
        nargs="+",
        default=[0.01, 0.1, 1.0],
        help="Cox penalizer values to compare with cross-validation",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root = find_data_root(args.data_root)
    print(f"Data root: {root}")

    train = load_main(root, "train")
    test = load_main(root, "test")
    if not train[ID_COL].is_unique:
        raise ValueError("train.csv has duplicate USUBJID values")
    if not test[ID_COL].is_unique:
        raise ValueError("test.csv has duplicate USUBJID values")
    print(f"Train rows: {len(train)}  Test rows: {len(test)}")

    train_full = build_feature_frame(train, load_tables(root, "train"))
    test_full = build_feature_frame(test, load_tables(root, "test"))
    test_full = test_full.reindex(columns=train_full.columns)

    feats = feature_columns(train_full)
    X = train_full[feats]
    X_test = test_full[feats]
    time = train["PROGRESSDAY"].to_numpy(dtype=float)
    event = train["PROGRESS"].to_numpy(dtype=int)
    print(f"Feature columns: {len(feats)}  Event rate: {event.mean():.3f}")

    best_pen, best_score = None, -np.inf
    for pen in args.penalizers:
        print(f"\nPenalizer = {pen:g}")
        oof, fold_scores = cross_validate(
            X, time, event, penalizer=pen, n_splits=args.folds, seed=args.seed
        )
        score = harrell_c(time, event, oof)
        print(
            f"  OOF C-index = {score:.4f}  "
            f"(mean fold {np.mean(fold_scores):.4f} +/- {np.std(fold_scores):.4f})"
        )
        if score > best_score:
            best_pen, best_score = pen, score

    print(f"\nBest penalizer: {best_pen:g}  OOF C-index: {best_score:.4f}")

    pre, model = fit_cox(X, time, event, penalizer=best_pen)
    test_risk = predict_risk(pre, model, X_test)
    if not np.all(np.isfinite(test_risk)):
        raise ValueError("Non-finite predictions produced")

    submission = pd.DataFrame({ID_COL: test[ID_COL].to_numpy(), "prediction": test_risk})
    submission.to_csv(args.out, index=False)
    print(
        f"Wrote {args.out}: {len(submission)} rows, "
        f"{len(pre.features_) + len(pre.indicator_cols_)} model columns"
    )

    if "STUDYTYPE" in test.columns:
        for study, part in test.assign(prediction=test_risk).groupby("STUDYTYPE"):
            print(f"  STUDYTYPE={study}: n={len(part)}  mean risk={part['prediction'].mean():.4f}")


if __name__ == "__main__":
    main()
