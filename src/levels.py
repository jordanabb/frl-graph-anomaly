"""Level registry: turns config/levels.yaml into unit identifiers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config


def registry() -> dict[str, list[str]]:
    return {k: list(v) for k, v in load_config("levels")["levels"].items()}


def core_levels() -> list[str]:
    return list(load_config("levels")["core"])


def unit_ids(df: pd.DataFrame, columns: list[str], by_year: bool = True) -> np.ndarray:
    """Integer unit id per row. Rows with a null key column get -1 (no unit)."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"level columns not in panel: {missing}")
    keys = [*columns, "year"] if by_year else list(columns)
    ids = df.groupby(keys, dropna=True, sort=True).ngroup()
    return ids.where(df[columns].notna().all(axis=1), -1).fillna(-1).to_numpy(int)
