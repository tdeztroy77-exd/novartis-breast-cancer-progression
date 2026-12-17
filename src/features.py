"""Build one feature row per patient from the main table and the 8 extra tables."""
from __future__ import annotations

import pandas as pd

ID_COL = "USUBJID"

# Columns that are never model features.
NON_FEATURES = {"USUBJID", "PROGRESS", "PROGRESSDAY", "STUDYTYPE"}

# For each longitudinal table: the day column and (column -> summary stats).
TABLE_SPECS = {
    "VS": {
        "day": "VSTESTDAY",
        "values": {
            "HRTRATE": ("last", "mean", "min", "max"),
            "DIABP": ("last", "mean", "min", "max"),
            "SYSBP": ("last", "mean", "min", "max"),
            "WEIGHT": ("last", "mean", "min", "max"),
            "HEIGHT": ("last",),
        },
    },
    "ECOG": {
        "day": "ECOGDAY",
        "values": {"ECOG": ("last", "max", "mean")},
    },
    "ECG": {
        "day": "ECGDAY",
        "values": {
            "QTCFTIME": ("last", "mean", "max"),
            "QTINTERV": ("last",),
            "QTINTERCAT": ("last", "max"),
            "QRSINTERV": ("last",),
            "PRINTERV": ("last",),
            "RRINTERV": ("last",),
            "EGHEARTRAT": ("last", "mean"),
        },
    },
    "QS1": {
        "day": "QSDAY",
        "values": {
            "SCORE1": ("first", "last", "mean"),
            "SCORE2": ("first", "last", "mean"),
            "SCORE3": ("first", "last", "mean"),
        },
    },
    "QS2": {
        "day": "QSDAY",
        "values": {
            "SCORE4": ("first", "last", "mean"),
            "SCORE5": ("first", "last", "mean"),
        },
    },
}

# Count / yes-no columns that mean 0 when a patient has no rows in that table.
ZERO_FILL_SUFFIXES = (
    "_rows",
    "_classes",
    "_adjuvant",
    "_neoadjuvant",
    "_response",
    "_progression_reason",
    "_brain",
    "_residual_disease",
)


def _summarise_long(df: pd.DataFrame | None, day_col: str, value_stats: dict) -> pd.DataFrame:
    """Aggregate a longitudinal table to one row per patient."""
    if df is None or df.empty or ID_COL not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    if day_col in df.columns:
        df["_day"] = pd.to_numeric(df[day_col], errors="coerce")
        df = df.sort_values([ID_COL, "_day"], kind="mergesort")
    else:
        df = df.sort_values([ID_COL], kind="mergesort")

    grouped = df.groupby(ID_COL, sort=False)
    out = pd.DataFrame({"rows": grouped.size()})
    for col, stats in value_stats.items():
        if col not in df.columns:
            continue
        work = df[[ID_COL]].copy()
        work["_v"] = pd.to_numeric(df[col], errors="coerce")
        g = work.groupby(ID_COL, sort=False)["_v"]
        for stat in stats:
            if stat == "last":
                out[f"{col}_last"] = g.last()
            elif stat == "first":
                out[f"{col}_first"] = g.first()
            elif stat == "mean":
                out[f"{col}_mean"] = g.mean()
            elif stat == "min":
                out[f"{col}_min"] = g.min()
            elif stat == "max":
                out[f"{col}_max"] = g.max()
            elif stat == "count":
                out[f"{col}_count"] = g.count()
    out.index.name = ID_COL
    return out.reset_index()


def _summarise_prior_med(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty or ID_COL not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    for col in ("PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    g = df.groupby(ID_COL, sort=False)
    out = pd.DataFrame({"prior_med_rows": g.size()})
    if "PTMEDNAM" in df.columns:
        out["prior_med_classes"] = g["PTMEDNAM"].nunique()
    if "PTMEDSTARTDAY" in df.columns:
        out["prior_med_start_min"] = g["PTMEDSTARTDAY"].min()
    if "PTMEDENDDAY" in df.columns:
        out["prior_med_end_max"] = g["PTMEDENDDAY"].max()
    if "PTMEDSET" in df.columns:
        out["prior_med_adjuvant"] = (df["PTMEDSET"] == 1).groupby(df[ID_COL]).any().astype(int)
        out["prior_med_neoadjuvant"] = (df["PTMEDSET"] == 2).groupby(df[ID_COL]).any().astype(int)
    if "PTMEDBRESP" in df.columns:
        out["prior_med_response"] = df["PTMEDBRESP"].isin([1, 2]).groupby(df[ID_COL]).any().astype(int)
    if "PTMEDREAS" in df.columns:
        out["prior_med_progression_reason"] = (df["PTMEDREAS"] == 1).groupby(df[ID_COL]).any().astype(int)
    out.index.name = ID_COL
    return out.reset_index()


def _summarise_prior_rad(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty or ID_COL not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    for col in ("RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    g = df.groupby(ID_COL, sort=False)
    out = pd.DataFrame({"prior_rad_rows": g.size()})
    if "RADIOSTARTDAY" in df.columns:
        out["prior_rad_start_min"] = g["RADIOSTARTDAY"].min()
    if "RADIOENDDAY" in df.columns:
        out["prior_rad_end_max"] = g["RADIOENDDAY"].max()
    if "RADIOSET" in df.columns:
        out["prior_rad_adjuvant"] = (df["RADIOSET"] == 1).groupby(df[ID_COL]).any().astype(int)
    if "RADIOLOC" in df.columns:
        out["prior_rad_brain"] = (df["RADIOLOC"] == 3).groupby(df[ID_COL]).any().astype(int)
    out.index.name = ID_COL
    return out.reset_index()


def _summarise_prior_sur(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty or ID_COL not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    for col in ("SURGERYDAY", "SURGERYRESIDIS"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    g = df.groupby(ID_COL, sort=False)
    out = pd.DataFrame({"prior_sur_rows": g.size()})
    if "SURGERYDAY" in df.columns:
        out["prior_sur_day_min"] = g["SURGERYDAY"].min()
        out["prior_sur_day_max"] = g["SURGERYDAY"].max()
    if "SURGERYRESIDIS" in df.columns:
        out["prior_sur_residual_disease"] = (df["SURGERYRESIDIS"] == 1).groupby(df[ID_COL]).any().astype(int)
    out.index.name = ID_COL
    return out.reset_index()


PRIOR_SUMMARISERS = (
    ("PriorMED", _summarise_prior_med),
    ("PriorRAD", _summarise_prior_rad),
    ("PriorSUR", _summarise_prior_sur),
)


def build_feature_frame(main: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join all extra-table features onto the main table. Row order follows main."""
    frames = [main.copy()]
    for name, spec in TABLE_SPECS.items():
        agg = _summarise_long(tables.get(name), spec["day"], spec["values"])
        if not agg.empty:
            agg = agg.rename(columns={c: f"{name}_{c}" for c in agg.columns if c != ID_COL})
            frames.append(agg)
    for name, fn in PRIOR_SUMMARISERS:
        agg = fn(tables.get(name))
        if not agg.empty:
            agg = agg.rename(columns={c: f"{name}_{c}" for c in agg.columns if c != ID_COL})
            frames.append(agg)

    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on=ID_COL, how="left")

    zero_cols = [c for c in merged.columns if c.endswith(ZERO_FILL_SUFFIXES)]
    if zero_cols:
        merged[zero_cols] = merged[zero_cols].fillna(0.0)
    return merged


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Columns that go into the model."""
    return [c for c in frame.columns if c not in NON_FEATURES]
