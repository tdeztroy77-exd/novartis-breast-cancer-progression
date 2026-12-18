"""Build the self-contained Kaggle notebook from the src/ modules.

Run from the repo root:  python tools/build_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUT = ROOT / "notebooks" / "novartis_baseline.ipynb"


def module_source(name: str) -> str:
    text = (SRC / name).read_text(encoding="utf-8")
    kept = []
    for line in text.splitlines():
        if line.startswith("from __future__"):
            continue
        if line.startswith("from ."):
            continue
        kept.append(line)
    return "\n".join(kept).strip() + "\n"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip().splitlines(keepends=True),
    }


CELLS = [
    md(
        """# Novartis - Breast Cancer Progression Prediction: Cox PH baseline

Predicts the risk that advanced breast cancer gets worse (progression) from the
first 99 days of treatment. Metric: Domain-Stratified Harrell C-index.

This notebook is generated from the repo modules `src/*.py` by `tools/build_notebook.py`.
It runs on Kaggle with internet off and reads all files from
`/kaggle/input/novartis-breastcancer`. It writes `/kaggle/working/submission.csv`."""
    ),
    md("## 1. Config"),
    code(
        """from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

DATA_ROOT = Path("/kaggle/input/novartis-breastcancer")
OUT_PATH = Path("/kaggle/working/submission.csv")
SEED = 42
N_FOLDS = 5
PENALIZERS = [0.01, 0.1, 1.0]"""
    ),
    md("## 2. Helpers: data loading, features, metric, model"),
    md("### Data loading"),
    code(module_source("data.py")),
    md("### Feature engineering (main table + 8 extra tables)"),
    code(module_source("features.py")),
    md("### Metric: Harrell C-index and domain-stratified C-index"),
    code(module_source("evaluate.py")),
    md("### Preprocessor and Cox PH model"),
    code(module_source("model.py")),
    md("### Domain-shift tools (domain weights, stable features, medication segments)"),
    code(module_source("domain.py")),
    md("## 3. Load data and build features"),
    code(
        """train = load_main(DATA_ROOT, "train")
test = load_main(DATA_ROOT, "test")
assert train[ID_COL].is_unique and test[ID_COL].is_unique
print(f"Train rows: {len(train)}  Test rows: {len(test)}")

train_full = build_feature_frame(train, load_tables(DATA_ROOT, "train"))
test_full = build_feature_frame(test, load_tables(DATA_ROOT, "test"))
test_full = test_full.reindex(columns=train_full.columns)

feats = feature_columns(train_full)
X = train_full[feats]
X_test = test_full[feats]
time = train["PROGRESSDAY"].to_numpy(dtype=float)
event = train["PROGRESS"].to_numpy(dtype=int)
print(f"Feature columns: {len(feats)}  Event rate: {event.mean():.3f}")"""
    ),
    md("## 4. Cross-validate and pick the Cox penalizer"),
    code(
        """oof_scores = {}
for pen in PENALIZERS:
    print(f"Penalizer = {pen:g}")
    oof, fold_scores = cross_validate(X, time, event, penalizer=pen, n_splits=N_FOLDS, seed=SEED)
    oof_scores[pen] = harrell_c(time, event, oof)
    print(
        f"  OOF C-index = {oof_scores[pen]:.4f}  "
        f"(mean fold {np.mean(fold_scores):.4f} +/- {np.std(fold_scores):.4f})"
    )

best_pen = max(oof_scores, key=oof_scores.get)
print(f"\nBest penalizer: {best_pen:g}  OOF C-index: {oof_scores[best_pen]:.4f}")"""
    ),
    md("## 5. Domain adaptation toward trial patients, then write submission.csv"),
    code(
        """# Use test features only (no test labels) to adapt the registry-trained model
# toward trial patients (STUDYTYPE = 1). Falls back to the plain baseline when
# the test has too few trial rows.
X_target = X_test.loc[test["STUDYTYPE"] == 1] if "STUDYTYPE" in test.columns else X_test

# Domain weights are OFF by default: they lowered the C-index in the pseudo-domain CV.
# Optional: weights, winfo = domain_weights(X, X_target, seed=SEED)
weights, winfo = None, {"status": "disabled (default)"}
mask, sinfo = feature_stability(X, X_target)
cols = [c for c in feats if c in mask.index and bool(mask[c])] or list(feats)
print("Domain weights:", winfo.get("status"))
print(f"Stable features: {len(cols)}/{len(feats)} ({sinfo.get('status')})")

seg_labels, seginfo = medication_segments(
    test.loc[test["STUDYTYPE"] == 1].reset_index(drop=True), seed=SEED
) if "STUDYTYPE" in test.columns else (np.array([]), {"status": "no STUDYTYPE"})
print("Medication segments:", seginfo.get("status"), seginfo.get("sizes"))
if len(seg_labels):
    print(segment_summary(test.loc[test["STUDYTYPE"] == 1].reset_index(drop=True), seg_labels).to_string(index=False))

pre, model = fit_cox(X[cols], time, event, penalizer=best_pen, weights=weights)
test_risk = predict_risk(pre, model, X_test[cols])
assert np.all(np.isfinite(test_risk))

submission = pd.DataFrame({ID_COL: test[ID_COL].to_numpy(), "prediction": test_risk})
submission.to_csv(OUT_PATH, index=False)
print(
    f"Wrote {OUT_PATH}: {len(submission)} rows, "
    f"{len(pre.features_) + len(pre.indicator_cols_)} model columns"
)
submission.head()"""
    ),
    md(
        """## 6. Next steps

- The model learns only from `STUDYTYPE = 2` (real-world). Section 5 keeps only
  features that are stable between registry and trial patients for `STUDYTYPE = 1`
  (trial) patients, plus medication-profile segments. Domain-classifier weights
  are off by default because they lowered the C-index in the pseudo-domain CV.
- Add stronger survival models (Random Survival Forest, gradient boosting with Cox loss)
  and trajectory features from the extra tables.
- Read test files dynamically. Never hard-code row counts or `USUBJID` values."""
    ),
]

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(NOTEBOOK, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} with {len(CELLS)} cells")


if __name__ == "__main__":
    main()
