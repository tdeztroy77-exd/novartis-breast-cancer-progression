"""Gradient-boosted survival baseline (scikit-learn only).

A stronger non-linear baseline for ranking. It predicts log(PROGRESSDAY) with
sample weights set by the event flag (events weight 1, censored rows weight 0.1),
then returns the negative prediction as risk (shorter predicted time = higher risk).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold

from .evaluate import harrell_c


class BoostedSurvivalModel:
    def __init__(
        self,
        max_iter: int = 300,
        learning_rate: float = 0.05,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 20,
        l2_regularization: float = 1.0,
        random_state: int = 42,
    ):
        self.params = dict(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            random_state=random_state,
        )
        self.model = HistGradientBoostingRegressor(
            loss="squared_error", random_state=random_state,
            max_iter=max_iter, learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
        )
        self.medians_ = None
        self.feature_cols_ = None

    def fit(self, X: pd.DataFrame, time, event) -> "BoostedSurvivalModel":
        Xn = X.apply(pd.to_numeric, errors="coerce")
        self.medians_ = Xn.median().fillna(0.0)
        Xf = Xn.fillna(self.medians_)
        self.feature_cols_ = list(Xf.columns)
        t = np.clip(np.asarray(time, dtype=float), 1.0, None)
        y = np.log(t)
        ev = np.asarray(event, dtype=int)
        w = np.where(ev == 1, 1.0, 0.1)
        self.model.fit(Xf[self.feature_cols_].to_numpy(), y, sample_weight=w)
        return self

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        Xn = X.reindex(columns=self.feature_cols_).apply(pd.to_numeric, errors="coerce")
        Xf = Xn.fillna(self.medians_)
        pred = self.model.predict(Xf[self.feature_cols_].to_numpy())
        return (-pred).astype(float)


def cross_validate_boosted(
    X: pd.DataFrame,
    time,
    event,
    n_splits: int = 5,
    seed: int = 42,
    **model_kwargs,
):
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(time), dtype=float)
    fold_scores = []
    for fold, (tr, va) in enumerate(skf.split(X, event), start=1):
        model = BoostedSurvivalModel(random_state=seed, **model_kwargs)
        model.fit(X.iloc[tr], time[tr], event[tr])
        risk = model.predict_risk(X.iloc[va])
        oof[va] = risk
        score = harrell_c(time[va], event[va], risk)
        fold_scores.append(score)
        print(f"  fold {fold}: C-index = {score:.4f}")
    oof_score = harrell_c(time, event, oof)
    print(f"  OOF C-index = {oof_score:.4f}  (mean fold {np.mean(fold_scores):.4f})")
    return oof, fold_scores, oof_score