"""Measure the domain-shift tools with a pseudo-domain CV on the training data.

Train has only STUDYTYPE = 2, so this script clusters the training rows into
pseudo study types and checks whether domain-classifier weights and stable
features improve the C-index on a held-out pseudo-domain.

Usage:
    python run_domain_cv.py --data-root data --penalizer 0.1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data import find_data_root, load_main, load_tables
from src.domain_cv import domain_shift_cv
from src.features import build_feature_frame, feature_columns


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None, help="Folder with train.csv and test.csv")
    parser.add_argument("--penalizer", type=float, default=0.1, help="Cox penalizer used in every variant")
    parser.add_argument("--n-domains", type=int, default=4, help="Number of pseudo study types")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="outputs/domain_shift_cv.csv", help="Where to save the result table")
    parser.add_argument("--max-steps", type=int, default=None, help="Cap Newton-Raphson steps (useful for slow-converging fits)")
    parser.add_argument(
        "--domains",
        default=None,
        help="Comma-separated pseudo-domain ids to run (default: all). Finished rows in --out are reused.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root = find_data_root(args.data_root)
    train = load_main(root, "train")
    full = build_feature_frame(train, load_tables(root, "train"))
    feats = feature_columns(full)
    X = full[feats]
    time = train["PROGRESSDAY"].to_numpy(dtype=float)
    event = train["PROGRESS"].to_numpy(dtype=int)
    print(f"Data root: {root}")
    print(f"Train rows: {len(train)}  Features: {len(feats)}  Events: {int(event.sum())}")

    out = Path(args.out)
    diag_path = out.with_name(out.stem + "_diagnostics.csv")
    existing = pd.read_csv(out) if out.exists() else None
    existing_diag = pd.read_csv(diag_path) if diag_path.exists() else None
    domains = [int(x) for x in args.domains.split(",") if x.strip()] if args.domains else None

    fit_options = {"max_steps": args.max_steps} if args.max_steps else None
    results, summary, info = domain_shift_cv(
        X,
        time,
        event,
        penalizer=args.penalizer,
        n_domains=args.n_domains,
        seed=args.seed,
        domains=domains,
        existing=existing,
        existing_diagnostics=existing_diag,
        fit_options=fit_options,
    )
    print("\nDiagnostics per pseudo-domain:")
    print(info["diagnostics"].to_string(index=False))
    print("\nDomain-shift CV summary (Harrell C-index on the held-out pseudo-domain):")
    print(summary.round(4).to_string())

    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    info["diagnostics"].to_csv(diag_path, index=False)
    summary.to_csv(out.with_name(out.stem + "_summary.csv"))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
