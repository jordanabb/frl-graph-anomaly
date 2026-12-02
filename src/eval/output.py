"""The output table of Section 1. Columns not yet produced by a phase are NaN."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.levels import registry, unit_ids
from src.models.base import ScoreResult

ID_COLS = ["psid", "ncessch", "leaid", "fips", "state", "year", "scorable", "frl", "enrollment", "frl_rate"]
TYPE_COLS = ["type_posterior_unknown"]
EXPECTED_COLS = ["frl_expected", "frl_lo", "frl_hi"]


def probability_columns() -> list[str]:
    return ["p_error", *[f"p_error_{lvl}" for lvl in registry()]]


def build_output(panel: pd.DataFrame, results: dict[str, ScoreResult]) -> pd.DataFrame:
    out = panel[ID_COLS].copy()
    for col in [*probability_columns(), *TYPE_COLS, *EXPECTED_COLS]:
        out[col] = np.nan
    evidence = pd.Series("", index=panel.index, dtype="string")
    for name, res in results.items():
        out[f"score_{name}"] = res.score
        labeled = res.evidence.fillna("").ne("")
        evidence = evidence.where(~labeled, f"{name}:" + res.evidence.fillna(""))
    out["evidence"] = evidence
    return out


def unit_table(panel: pd.DataFrame, out: pd.DataFrame, level: str, score: str) -> pd.DataFrame:
    """One row per unit-year: how many records are scored and flagged, and the top score."""
    cols = registry()[level]
    ids = unit_ids(panel, cols)
    frame = panel[[*cols, "year"]].assign(_u=ids, _s=out[score].to_numpy())
    frame = frame[frame._u >= 0]
    grouped = frame.groupby("_u")
    table = grouped[[*cols, "year"]].first()
    table["n_scored"] = grouped._s.count()
    table["n_flagged"] = grouped._s.apply(lambda s: int((s > 0).sum()))
    table[f"max_{score}"] = grouped._s.max()
    table["p_error"] = np.nan
    return table.reset_index(drop=True)
