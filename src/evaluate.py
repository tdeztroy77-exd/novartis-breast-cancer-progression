"""Competition metric: Domain-Stratified Harrell's Concordance Index (C-index)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index


def harrell_c(time, event, risk) -> float:
    """Harrell C-index. Higher risk must mean shorter time to progression."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    risk = np.asarray(risk, dtype=float)
    return float(concordance_index(time, -risk, event))


def domain_stratified_c_index(
    frame: pd.DataFrame,
    risk,
    time_col: str = "PROGRESSDAY",
    event_col: str = "PROGRESS",
    study_col: str = "STUDYTYPE",
) -> float:
    """Competition score: mean of the C-index inside each study type.

    Train has only STUDYTYPE = 2, so on train this is the plain C-index.
    On test with both study types it equals 0.5 * C(type 1) + 0.5 * C(type 2).
    """
    frame = frame.reset_index(drop=True)
    risk = np.asarray(risk, dtype=float)
    if study_col not in frame.columns or frame[study_col].nunique(dropna=True) < 2:
        return harrell_c(frame[time_col], frame[event_col], risk)

    scores = []
    for _, part in frame.groupby(study_col):
        if part[event_col].sum() == 0:
            continue
        scores.append(harrell_c(part[time_col], part[event_col], risk[part.index.to_numpy()]))
    return float(np.mean(scores)) if scores else float("nan")
