"""Compare survival models on the same cross-validation folds.

Usage:
    python run_model_compare.py --data-root data
"""
from __future__ import annotations

import argparse

import numpy as np

from src.data import find_data_root, load_main, load_tables
from src.features import build_feature_frame, feature_columns
from src.model import cross_validate
from src.boosting import cross_validate_boosted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--penalizer", type=float, default=0.01)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = find_data_root(args.data_root)
    train = load_main(root, "train")
    full = build_feature_frame(train, load_tables(root, "train"))
    feats = feature_columns(full)
    X = full[feats]
    time = train["PROGRESSDAY"].to_numpy(dtype=float)
    event = train["PROGRESS"].to_numpy(dtype=int)
    print(f"Data root: {root}  rows={len(train)}  features={len(feats)}  events={int(event.sum())}")

    print("\n=== Cox PH (ridge) ===")
    oof_cox, folds_cox = cross_validate(
        X, time, event, penalizer=args.penalizer, n_splits=args.n_splits, seed=args.seed
    )
    oof_cox_score = None
    from src.evaluate import harrell_c
    oof_cox_score = harrell_c(time, event, oof_cox)
    print(f"  folds: {[round(s, 4) for s in folds_cox]}  mean={np.mean(folds_cox):.4f}")

    print("\n=== Boosted survival (HistGradientBoosting) ===")
    oof_boost, folds_boost, oof_boost_score = cross_validate_boosted(
        X, time, event, n_splits=args.n_splits, seed=args.seed,
    )
    print(f"  folds: {[round(s, 4) for s in folds_boost]}  mean={np.mean(folds_boost):.4f}")

    print("\n=== Summary ===")
    print(f"  Cox PH   OOF={oof_cox_score:.4f}  mean fold={np.mean(folds_cox):.4f}")
    print(f"  Boosted  OOF={oof_boost_score:.4f}  mean fold={np.mean(folds_boost):.4f}")


if __name__ == "__main__":
    main()