"""Preprocessing and Cox proportional hazards baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.model_selection import StratifiedKFold

from .evaluate import harrell_c


class Preprocessor:
    """Median fill, missing-value indicators, standard scaling, constant drop."""

    def __init__(self, missing_indicator_min_frac: float = 0.05, drop_constant: bool = True):
        self.missing_indicator_min_frac = missing_indicator_min_frac
        self.drop_constant = drop_constant

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        X = X.apply(pd.to_numeric, errors="coerce")
        self.raw_columns_ = list(X.columns)
        self.missing_frac_ = X.isna().mean()
        self.medians_ = X.median().fillna(0.0)
        filled = X.fillna(self.medians_)

        if self.drop_constant:
            self.features_ = [c for c in self.raw_columns_ if filled[c].nunique(dropna=False) > 1]
        else:
            self.features_ = list(self.raw_columns_)
        filled = filled[self.features_]

        self.indicator_cols_ = [
            c
            for c in self.features_
            if self.missing_indicator_min_frac < self.missing_frac_[c] < 0.95
        ]
        self.mean_ = filled.mean()
        std = filled.std().replace(0.0, 1.0).fillna(1.0)
        self.std_ = std
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reindex(columns=self.raw_columns_).apply(pd.to_numeric, errors="coerce")
        X = X[self.features_]

        if self.indicator_cols_:
            indicators = X[self.indicator_cols_].isna().astype(float)
            indicators.columns = [f"{c}__missing" for c in self.indicator_cols_]
        else:
            indicators = pd.DataFrame(index=X.index)

        filled = X.fillna(self.medians_[self.features_])
        scaled = (filled - self.mean_) / self.std_
        return pd.concat([scaled, indicators], axis=1)


def fit_cox(
    X_train: pd.DataFrame,
    time,
    event,
    penalizer: float = 0.1,
    l1_ratio: float = 0.0,
    weights=None,
    fit_options=None,
):
    """Fit the preprocessor and a penalized Cox model on the training rows.

    weights: optional non-negative row weights (for example domain-shift
    importance weights). They are scaled to mean 1 so the penalizer keeps its
    scale.
    """
    pre = Preprocessor().fit(X_train)
    Z = pre.transform(X_train)
    frame = Z.copy()
    frame["_time"] = np.asarray(time, dtype=float)
    frame["_event"] = np.asarray(event, dtype=int)
    model = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        if len(w) != len(frame):
            raise ValueError("weights length must match X_train rows")
        if not np.all(np.isfinite(w)) or w.min() < 0 or w.sum() <= 0:
            raise ValueError("weights must be finite, non-negative and not all zero")
        frame["_w"] = w / w.mean()
        model.fit(
            frame, duration_col="_time", event_col="_event", weights_col="_w",
            fit_options=fit_options or {},
        )
    else:
        model.fit(frame, duration_col="_time", event_col="_event", fit_options=fit_options or {})
    return pre, model


def predict_risk(pre: Preprocessor, model: CoxPHFitter, X: pd.DataFrame) -> np.ndarray:
    """Higher value = higher risk = earlier progression."""
    Z = pre.transform(X)
    return model.predict_partial_hazard(Z).to_numpy(dtype=float)


def cross_validate(
    X: pd.DataFrame,
    time,
    event,
    penalizer: float = 0.1,
    n_splits: int = 5,
    seed: int = 42,
):
    """K-fold CV with out-of-fold risk scores. Returns (oof, fold_scores)."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(time), dtype=float)
    fold_scores = []
    for fold, (tr, va) in enumerate(skf.split(X, event), start=1):
        pre, model = fit_cox(X.iloc[tr], time[tr], event[tr], penalizer=penalizer)
        risk = predict_risk(pre, model, X.iloc[va])
        oof[va] = risk
        score = harrell_c(time[va], event[va], risk)
        fold_scores.append(score)
        print(f"  fold {fold}: C-index = {score:.4f}")
    return oof, fold_scores
