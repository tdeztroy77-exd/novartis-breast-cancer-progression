"""Domain-adapted Cox model for the Novartis breast cancer data.

The training data is registry-only (STUDYTYPE = 2); the hidden test also has
trial patients (STUDYTYPE = 1). This script uses test features only (no test
labels) to adapt the model:

  1. features that are stable across study types are kept (on by default),
  2. trial test patients are segmented by medication profile (CMATC_* columns);
     an optional segment prior can nudge the risk score between segments,
  3. domain classifier weights pull training rows toward the trial distribution
     (off by default: they hurt C-index in the pseudo-domain CV; enable with --weights).

It writes a local CSV only. It does not submit anything to Kaggle.
Falls back to the plain baseline when the local test has too few trial rows.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.data import ID_COL, find_data_root, load_main, load_tables
from src.domain import (
    apply_segment_prior,
    domain_weights,
    feature_stability,
    medication_segments,
    segment_prior_offsets,
    segment_summary,
)
from src.features import build_feature_frame, feature_columns
from src.model import fit_cox, predict_risk


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None, help="Folder with train.csv and test.csv")
    parser.add_argument("--out", default="submission_domain_shift.csv", help="Output CSV (local only)")
    parser.add_argument("--penalizer", type=float, default=0.1, help="Cox penalizer")
    parser.add_argument(
        "--weights",
        action="store_true",
        help="Enable domain-classifier weights (off by default: they hurt in the pseudo-domain CV)",
    )
    parser.add_argument("--no-stability", action="store_true", help="Disable the stable-feature filter")
    parser.add_argument(
        "--segment-prior",
        action="store_true",
        help="Add the experimental medication-segment risk prior for trial test patients",
    )
    parser.add_argument("--segment-shrinkage", type=float, default=0.5)
    parser.add_argument("--segment-neighbors", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    root = find_data_root(args.data_root)
    train = load_main(root, "train")
    test = load_main(root, "test")
    print(f"Data root: {root}")
    print(f"Train rows: {len(train)}  Test rows: {len(test)}")

    train_full = build_feature_frame(train, load_tables(root, "train"))
    test_full = build_feature_frame(test, load_tables(root, "test"))
    test_full = test_full.reindex(columns=train_full.columns)

    feats = feature_columns(train_full)
    X = train_full[feats]
    X_test = test_full[feats]
    time = train["PROGRESSDAY"].to_numpy(dtype=float)
    event = train["PROGRESS"].to_numpy(dtype=int)

    if "STUDYTYPE" in test.columns:
        target_mask = (pd.to_numeric(test["STUDYTYPE"], errors="coerce") == 1).to_numpy()
    else:
        target_mask = np.ones(len(test), dtype=bool)
    print(f"Target (STUDYTYPE=1) test rows: {int(target_mask.sum())}")
    X_target = X_test.loc[target_mask]

    # 1. Stable-feature filter (on by default).
    if args.no_stability:
        mask, sinfo = pd.Series(True, index=X.columns), {"status": "disabled"}
    else:
        mask, sinfo = feature_stability(X, X_target)
    cols = [c for c in feats if c in mask.index and bool(mask[c])]
    if not cols:
        cols = list(feats)
    print(f"Stable features: {len(cols)}/{len(feats)}  ({sinfo.get('status')})")
    if sinfo.get("unstable"):
        print("  Most unstable:", ", ".join(f"{c} [{r}]" for c, r in sinfo["unstable"][:8]))

    # 2. Domain-classifier weights (off by default).
    if args.weights:
        weights, winfo = domain_weights(X, X_target, seed=args.seed)
    else:
        weights, winfo = None, {"status": "disabled (default)"}
    print(
        f"Domain weights: {winfo.get('status')}  AUC={winfo.get('domain_auc')}  "
        f"max={winfo.get('weight_max')}  ESS={winfo.get('weight_ess')}"
    )

    # 3. Fit and predict.
    pre, model = fit_cox(X[cols], time, event, penalizer=args.penalizer, weights=weights)
    test_risk = predict_risk(pre, model, X_test[cols])
    if not np.all(np.isfinite(test_risk)):
        raise ValueError("Non-finite predictions produced")

    # 4. Medication segments for trial test patients.
    target_main = test.loc[target_mask].reset_index(drop=True)
    labels, seginfo = medication_segments(target_main, seed=args.seed)
    print(f"Medication segments: {seginfo.get('status')}  sizes={seginfo.get('sizes')}  "
          f"active med classes={seginfo.get('n_active_med_classes')}/{seginfo.get('n_med_classes')}")
    if len(target_main):
        print(segment_summary(target_main, labels).to_string(index=False))

    if args.segment_prior and seginfo.get("n_segments", 1) >= 2:
        target_idx = np.where(target_mask)[0]
        target_cols = test_full.iloc[target_idx][cols]
        train_risk = predict_risk(pre, model, X[cols])
        offsets = segment_prior_offsets(
            X[cols],
            train_risk,
            target_cols,
            labels,
            stable_cols=cols,
            k_neighbors=args.segment_neighbors,
            shrinkage=args.segment_shrinkage,
        )
        print(f"Segment prior offsets: { {k: round(v, 4) for k, v in offsets.items()} }")
        test_risk[target_idx] = apply_segment_prior(test_risk[target_idx], labels, offsets)

    submission = pd.DataFrame({ID_COL: test[ID_COL].to_numpy(), "prediction": test_risk})
    submission.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {len(submission)} rows (local file only, not submitted)")

    if "STUDYTYPE" in test.columns:
        part = test.assign(prediction=test_risk).groupby("STUDYTYPE")
        for study, group in part:
            print(f"  STUDYTYPE={study}: n={len(group)}  mean risk={group['prediction'].mean():.4f}")


if __name__ == "__main__":
    main()
