"""Load the Novartis Breast Cancer Progression Prediction data files."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

EXTRA_TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]
ID_COL = "USUBJID"


def find_data_root(root: str | Path | None = None) -> Path:
    """Find the folder that holds train.csv and test.csv."""
    candidates = []
    if root is not None:
        candidates.append(Path(root))
    candidates += [Path("data"), Path("/kaggle/input/novartis-breastcancer")]
    for cand in candidates:
        if (cand / "train.csv").is_file() and (cand / "test.csv").is_file():
            return cand.resolve()
    if root is not None and Path(root).exists():
        for path in Path(root).rglob("train.csv"):
            if (path.parent / "test.csv").is_file():
                return path.parent.resolve()
    raise FileNotFoundError(
        "Could not find train.csv and test.csv. Pass --data-root <folder> "
        "or download the competition data into ./data."
    )


def load_main(data_root: str | Path, split: str) -> pd.DataFrame:
    """Load train.csv or test.csv."""
    return pd.read_csv(Path(data_root) / f"{split}.csv")


def load_tables(data_root: str | Path, split: str) -> dict[str, pd.DataFrame]:
    """Load the 8 extra tables for a split. Missing tables come back empty."""
    tables: dict[str, pd.DataFrame] = {}
    folder = Path(data_root) / split
    for name in EXTRA_TABLES:
        path = folder / f"{name}.csv"
        if path.is_file():
            tables[name] = pd.read_csv(path)
        else:
            tables[name] = pd.DataFrame(columns=[ID_COL])
    return tables
