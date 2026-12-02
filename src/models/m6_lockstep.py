"""M6: lockstep detector, adapted from CopyCatch and FRAUDAR.

In each unit-year, schools are linked when their FRL rates are nearly identical.
The number of links is compared with what the frame's other rates would produce
by chance, given the unit's rates and school sizes. Links beyond that suggest
copying, at any registered level.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config
from src.levels import registry, unit_ids
from src.models.base import Scorer, ScoreResult
from src.models.two_groups import posterior_error


def _unit_excess(rates: np.ndarray, tolerance: float, reference: np.ndarray) -> tuple[float, np.ndarray]:
    """Standardized excess of observed links, and each school's own link count."""
    ordered = np.sort(rates)
    above = np.searchsorted(ordered, rates + tolerance, side="right")
    below = np.searchsorted(ordered, rates - tolerance, side="left")
    links = above - below - 1
    observed = links.sum() / 2

    in_reference = len(reference) - len(rates)
    if in_reference <= 0:
        return np.nan, links
    high = np.searchsorted(reference, rates + tolerance, side="right") - above
    low = np.searchsorted(reference, rates - tolerance, side="left") - below
    chance = np.clip((high - low) / in_reference, 0, 1)
    expected = (len(rates) - 1) * chance.sum() / 2
    return float((observed - expected) / np.sqrt(expected + 1)), links


def lockstep_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-record lockstep evidence for every level, and a combined score."""
    cfg = load_config("models")["m6"]
    rate = panel.frl_rate.where(panel.scorable).to_numpy(float)
    enrollment = panel.enrollment.to_numpy(float)
    present = np.isfinite(rate)
    # A reference of everything: each unit removes its own rows inside _unit_excess.
    reference = np.sort(rate[present])
    out = pd.DataFrame(index=panel.index)
    best = np.zeros(len(panel))
    for level, columns in registry().items():
        if level == "school":
            continue
        units = unit_ids(panel, columns)
        scores, rows_of = {}, {}
        linked = np.zeros(len(panel), bool)
        for key, idx in pd.Series(np.arange(len(panel))).groupby(units).groups.items():
            rows = np.asarray(idx)
            rows = rows[present[rows]]
            if key < 0 or len(rows) < cfg["min_rows"]:
                continue
            tolerance = max(cfg["tolerance_floor"], 1 / np.median(enrollment[rows]))
            scores[key], links = _unit_excess(rate[rows], tolerance, reference)
            linked[rows] = links > 0
            rows_of[key] = rows
        posterior = np.zeros(len(panel))
        if scores:
            keys = list(scores)
            values = posterior_error([scores[k] for k in keys], side="right")
            for key, value, raw in zip(keys, values, (scores[k] for k in keys)):
                posterior[rows_of[key]] = value
                if np.isfinite(raw):
                    best[rows_of[key]] = np.maximum(best[rows_of[key]], np.where(linked[rows_of[key]], raw, 0.0))
        out[f"m6_{level}"] = posterior
    out["m6_score"] = best
    return out


class M6Lockstep(Scorer):
    name = "m6"

    def __init__(self):
        self.details: pd.DataFrame | None = None

    def score(self, panel: pd.DataFrame) -> ScoreResult:
        self.details = lockstep_table(panel)
        return ScoreResult(self.details.m6_score.where(panel.scorable), pd.Series("", index=panel.index, dtype="string"))
