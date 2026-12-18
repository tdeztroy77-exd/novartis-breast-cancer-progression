"""Domain-shift tools for the two study types (registry vs trial).

Training data has only registry patients (STUDYTYPE = 2). The hidden test also
has trial patients (STUDYTYPE = 1). These helpers use test features (never test
labels) to:

  * reweight training rows toward the trial-like feature distribution with a
    domain classifier (density-ratio importance weights),
  * keep only features whose distribution is stable across the two study types,
  * segment trial patients by their medication profile (CMATC_* columns).

All functions fall back safely when the target group is too small (for example
the 6 placeholder rows in the local test.csv).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

MED_PREFIX = "CMATC_"
MIN_TARGET_ROWS = 20


def _numeric(X: pd.DataFrame) -> pd.DataFrame:
    return X.apply(pd.to_numeric, errors="coerce")


def _shared_learnable(source_X: pd.DataFrame, target_X: pd.DataFrame):
    """Shared columns that are not constant in the source."""
    cols = [c for c in source_X.columns if c in target_X.columns]
    Xs = _numeric(source_X[cols])
    Xt = _numeric(target_X[cols])
    keep = [c for c in cols if Xs[c].nunique(dropna=False) > 1]
    return Xs[keep], Xt[keep]


def _design(Xs: pd.DataFrame, Xt: pd.DataFrame):
    """Median fill + missing indicators where missingness shifts + standard scale."""
    med = Xs.median().fillna(0.0)
    miss_s = Xs.isna().mean()
    miss_t = Xt.isna().mean()
    ind_cols = [
        c
        for c in Xs.columns
        if abs(float(miss_t[c]) - float(miss_s[c])) > 0.1 and max(float(miss_s[c]), float(miss_t[c])) < 0.99
    ]
    parts_s = [Xs.fillna(med)]
    parts_t = [Xt.fillna(med)]
    if ind_cols:
        is_ = Xs[ind_cols].isna().astype(float)
        it_ = Xt[ind_cols].isna().astype(float)
        is_.columns = [f"{c}__missing" for c in ind_cols]
        it_.columns = [f"{c}__missing" for c in ind_cols]
        parts_s.append(is_)
        parts_t.append(it_)
    Zs = pd.concat(parts_s, axis=1)
    Zt = pd.concat(parts_t, axis=1)
    scaler = StandardScaler().fit(pd.concat([Zs, Zt], axis=0))
    return scaler.transform(Zs), scaler.transform(Zt)


def domain_weights(
    source_X: pd.DataFrame,
    target_X: pd.DataFrame,
    *,
    min_target_rows: int = MIN_TARGET_ROWS,
    clip_quantile: float = 0.99,
    max_weight: float = 20.0,
    seed: int = 42,
):
    """Importance weights for source rows so they mimic the target X distribution.

    A logistic classifier separates source from target rows on shared features.
    The density ratio p(x|target)/p(x|source) gives the weights. Weights have
    mean 1. Returns (weights, info). Falls back to uniform weights when the
    target group is too small or has no shared features.
    """
    n_s, n_t = len(source_X), len(target_X)
    info = {
        "n_source": int(n_s),
        "n_target": int(n_t),
        "status": "uniform",
        "domain_auc": None,
        "n_features": 0,
        "weight_min": 1.0,
        "weight_max": 1.0,
        "weight_ess": float(n_s),
    }
    if n_t < min_target_rows:
        info["status"] = f"uniform (target has {n_t} rows; need >= {min_target_rows})"
        return np.ones(n_s), info
    if n_s < 10:
        info["status"] = f"uniform (source has {n_s} rows)"
        return np.ones(n_s), info

    Xs, Xt = _shared_learnable(source_X, target_X)
    if Xs.shape[1] == 0:
        info["status"] = "uniform (no shared non-constant features)"
        return np.ones(n_s), info

    Zs, Zt = _design(Xs, Xt)
    Z = np.vstack([Zs, Zt])
    y = np.r_[np.zeros(n_s, dtype=int), np.ones(n_t, dtype=int)]
    clf = LogisticRegression(max_iter=5000, C=1.0, solver="lbfgs")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    auc = float(cross_val_score(clf, Z, y, cv=cv, scoring="roc_auc").mean())
    clf.fit(Z, y)

    p = np.clip(clf.predict_proba(Zs)[:, 1], 1e-4, 1 - 1e-4)
    w = (p / (1.0 - p)) * (n_s / n_t)
    cap = float(np.quantile(w, clip_quantile))
    w = np.clip(w, 0.0, max(cap, 1.0))
    w = np.clip(w, 0.0, max_weight)
    if w.sum() <= 0 or not np.all(np.isfinite(w)):
        info["status"] = "uniform (weight computation failed)"
        return np.ones(n_s), info
    w = w / w.mean()
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    info.update(
        status="adjusted",
        domain_auc=auc,
        n_features=int(Xs.shape[1]),
        weight_min=float(w.min()),
        weight_max=float(w.max()),
        weight_ess=ess,
    )
    return w, info


def feature_stability(
    source_X: pd.DataFrame,
    target_X: pd.DataFrame,
    *,
    max_smd: float = 0.5,
    max_missing_diff: float = 0.4,
    max_outside_frac: float = 0.25,
    min_target_rows: int = MIN_TARGET_ROWS,
):
    """Mask of features whose distribution is stable across the two study types.

    A feature is stable when:
      * it is not constant in the source (otherwise it cannot be learned),
      * the standardised mean difference |mean_t - mean_s| / pooled_std <= max_smd,
      * the missing-rate difference is <= max_missing_diff,
      * at most max_outside_frac of target values fall outside the source range.

    Returns (mask Series indexed by source_X.columns, info dict).
    """
    n_t = len(target_X)
    mask = pd.Series(True, index=list(source_X.columns), dtype=bool)
    info = {
        "status": "all features",
        "n_target": int(n_t),
        "kept": int(mask.sum()),
        "dropped": 0,
        "unstable": [],
    }
    if n_t < min_target_rows:
        info["status"] = f"all features (target has {n_t} rows; need >= {min_target_rows})"
        return mask, info

    unstable = []
    for col in source_X.columns:
        if col not in target_X.columns:
            mask[col] = False
            unstable.append((col, "missing in target"))
            continue
        xs = pd.to_numeric(source_X[col], errors="coerce")
        xt = pd.to_numeric(target_X[col], errors="coerce")
        vs = xs.dropna()
        vt = xt.dropna()
        if vs.nunique() <= 1:
            mask[col] = False
            unstable.append((col, "constant in source"))
            continue
        if len(vt) == 0:
            mask[col] = False
            unstable.append((col, "no target values"))
            continue
        ms, mt = float(vs.mean()), float(vt.mean())
        var_s, var_t = float(vs.var(ddof=1)) if len(vs) > 1 else 0.0, float(vt.var(ddof=1)) if len(vt) > 1 else 0.0
        pooled = float(np.sqrt((var_s + var_t) / 2.0))
        smd = abs(mt - ms) / pooled if pooled > 1e-12 else (0.0 if abs(mt - ms) <= 1e-12 else float("inf"))
        miss_diff = abs(float(xt.isna().mean()) - float(xs.isna().mean()))
        lo, hi = float(vs.min()), float(vs.max())
        outside = float(((vt < lo) | (vt > hi)).mean())
        reasons = []
        if smd > max_smd:
            reasons.append(f"smd={smd:.2f}")
        if miss_diff > max_missing_diff:
            reasons.append(f"missing_diff={miss_diff:.2f}")
        if outside > max_outside_frac:
            reasons.append(f"outside_range={outside:.2f}")
        if reasons:
            mask[col] = False
            unstable.append((col, ", ".join(reasons)))

    info.update(status="filtered", kept=int(mask.sum()), dropped=int((~mask).sum()), unstable=unstable[:25])
    return mask, info


def medication_profile(main: pd.DataFrame) -> pd.DataFrame:
    """Binary matrix of concomitant medication classes (CMATC_* columns)."""
    cols = [c for c in main.columns if c.startswith(MED_PREFIX)]
    if not cols:
        return pd.DataFrame(index=main.index)
    prof = main[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return (prof != 0).astype(float)


def medication_segments(
    target_main: pd.DataFrame,
    *,
    n_segments: int = 3,
    min_rows: int = 12,
    seed: int = 42,
):
    """Cluster target (trial) patients by their medication profile.

    Returns (labels ndarray, info dict). When there are too few rows or too few
    active medication classes, every row gets segment 0 (one segment).
    """
    n = len(target_main)
    labels = np.zeros(n, dtype=int)
    info = {
        "status": "one segment",
        "n_rows": int(n),
        "n_segments": 1,
        "sizes": {0: int(n)},
        "n_med_classes": 0,
        "n_active_med_classes": 0,
    }
    prof = medication_profile(target_main)
    if prof.shape[1] == 0:
        info["status"] = "one segment (no CMATC_* columns)"
        return labels, info
    active = [c for c in prof.columns if prof[c].nunique() > 1]
    info["n_med_classes"] = int(prof.shape[1])
    info["n_active_med_classes"] = int(len(active))
    if n < min_rows or len(active) == 0:
        info["status"] = f"one segment (need >= {min_rows} rows and >= 2 active medication classes)"
        return labels, info

    k = min(n_segments, max(n // 4, 2))
    if k < 2:
        info["status"] = "one segment (too few rows)"
        return labels, info
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(prof[active].to_numpy())
    labels = km.labels_.astype(int)
    sizes = pd.Series(labels).value_counts().sort_index().to_dict()
    info.update(
        status="segmented",
        n_segments=int(k),
        sizes={int(s): int(c) for s, c in sizes.items()},
    )
    return labels, info


def segment_summary(target_main: pd.DataFrame, labels) -> pd.DataFrame:
    """One row per medication segment: size, mean number of classes, top classes."""
    labels = np.asarray(labels)
    prof = medication_profile(target_main)
    rows = []
    for seg in sorted(set(int(s) for s in labels)):
        idx = labels == seg
        row = {"segment": int(seg), "n": int(idx.sum())}
        if prof.shape[1]:
            sub = prof.loc[target_main.index[idx]]
            row["med_classes_mean"] = round(float(sub.sum(axis=1).mean()), 2)
            top = sub.sum().sort_values(ascending=False).head(5)
            row["top_med_classes"] = ", ".join(f"{c}({int(v)})" for c, v in top.items() if v > 0)
        rows.append(row)
    return pd.DataFrame(rows)


def segment_prior_offsets(
    source_X: pd.DataFrame,
    source_risk,
    target_X: pd.DataFrame,
    labels,
    *,
    stable_cols=None,
    k_neighbors: int = 50,
    shrinkage: float = 0.5,
):
    """Rank-scale risk offset per segment from the closest source patients.

    For each segment, the centroid in shared standardised features is matched
    to its k nearest source rows. The offset is the mean source risk rank of
    those neighbours, centred across segments and scaled by shrinkage. This is
    experimental: use it only after checking it on a real target cohort.
    """
    labels = np.asarray(labels)
    segs = sorted(set(int(s) for s in labels))
    offsets = {s: 0.0 for s in segs}
    if len(segs) < 2 or len(source_X) < 2:
        return offsets
    cols = [c for c in source_X.columns if c in target_X.columns]
    if stable_cols is not None:
        stable = set(stable_cols)
        cols = [c for c in cols if c in stable]
    Xs = _numeric(source_X[cols])
    Xt = _numeric(target_X[cols])
    keep = [c for c in cols if Xs[c].nunique(dropna=False) > 1]
    if not keep:
        return offsets
    Xs, Xt = Xs[keep], Xt[keep]
    med = Xs.median().fillna(0.0)
    mean = Xs.fillna(med).mean()
    std = (Xs.fillna(med).std(ddof=0)).replace(0.0, 1.0).fillna(1.0)
    Zs = ((Xs.fillna(med) - mean) / std).to_numpy(dtype=float)
    Zt = ((Xt.fillna(med) - mean) / std).to_numpy(dtype=float)
    risk = np.asarray(source_risk, dtype=float)
    rank = pd.Series(risk).rank(method="average").to_numpy()
    rank = (rank - 0.5) / max(len(rank) - 1, 1) - 0.5
    k = min(k_neighbors, len(Zs))
    for s in segs:
        idx = labels == s
        if idx.sum() == 0:
            continue
        centroid = Zt[idx].mean(axis=0)
        d = ((Zs - centroid) ** 2).sum(axis=1)
        nn = np.argsort(d)[:k]
        offsets[s] = float(shrinkage * rank[nn].mean())
    counts = np.array([int((labels == s).sum()) for s in segs], dtype=float)
    vals = np.array([offsets[s] for s in segs], dtype=float)
    mean_off = float((counts * vals).sum() / max(counts.sum(), 1.0))
    return {s: float(v - mean_off) for s, v in zip(segs, vals)}


def apply_segment_prior(risk, labels, offsets):
    """Add segment offsets on the rank scale of the target rows."""
    risk = np.asarray(risk, dtype=float)
    labels = np.asarray(labels)
    n = len(risk)
    if n < 2 or len(set(int(s) for s in labels)) < 2:
        return risk
    rank = pd.Series(risk).rank(method="average").to_numpy()
    z = (rank - 0.5) / (n - 1) - 0.5
    for i in range(n):
        z[i] += float(offsets.get(int(labels[i]), 0.0))
    return z
