"""M2: per-school series methods. No information from other units (Section 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import ruptures
from scipy import stats

from src.config import load_config
from src.models.base import Scorer, ScoreResult


def _critical(n: int, i: int, alpha: float) -> float:
    p = 1 - alpha / (2 * (n - i + 1))
    t = stats.t.ppf(p, n - i - 1)
    return (n - i) * t / np.sqrt((n - i - 1 + t**2) * (n - i + 1))


def esd_scores(x: np.ndarray, max_frac: float, alpha: float) -> np.ndarray:
    """Generalized ESD: R_i / lambda_i at the step a point is removed.

    Points never removed get their deviation at the last step over that step's
    critical value, so every point has a continuous score. Above 1 means flagged.
    """
    n = len(x)
    score = np.zeros(n)
    steps = max(1, min(int(max_frac * n), n - 3))
    alive = np.ones(n, bool)
    for i in range(1, steps + 1):
        values = x[alive]
        sd = values.std(ddof=1)
        if sd == 0:
            return score
        deviation = np.where(alive, np.abs(x - values.mean()) / sd, -np.inf)
        j = int(np.argmax(deviation))
        score[j] = deviation[j] / _critical(n, i, alpha)
        alive[j] = False
    values = x[alive]
    sd = values.std(ddof=1)
    if sd > 0:
        score[alive] = np.abs(x[alive] - values.mean()) / sd / _critical(n, min(steps + 1, n - 3), alpha)
    return score


def pelt_scores(x: np.ndarray, min_size: int, penalty: float, noise_floor: float) -> np.ndarray:
    """Distance of each point's segment from the series' longest segment, in noise units.

    A persistent break leaves two regimes and either could be the wrong one. Taking
    the longest as correct is a default that fails for early breaks (Section 9).
    """
    n = len(x)
    noise = max(noise_floor, stats.median_abs_deviation(np.diff(x)) / (0.6745 * np.sqrt(2)))
    ends = ruptures.Pelt(model="l2", min_size=min_size, jump=1).fit(x).predict(pen=penalty * noise**2 * np.log(n))
    bounds = np.array([0, *ends])
    segment = np.searchsorted(bounds, np.arange(n), side="right") - 1
    lengths = np.diff(bounds)
    means = np.array([x[segment == k].mean() for k in range(len(lengths))])
    longest = int(np.argmax(lengths))
    return np.abs(means[segment] - means[longest]) / noise


def series_scores(panel: pd.DataFrame) -> pd.DataFrame:
    """ESD and PELT scores for reported values in series long enough to test."""
    cfg = load_config("models")["m2"]
    out = pd.DataFrame(np.nan, index=panel.index, columns=["esd", "pelt"])
    reported = panel[panel.scorable].sort_values(["psid", "year"])
    for _, group in reported.groupby("psid", sort=False):
        if len(group) < cfg["min_years"]:
            continue
        x = group.frl_rate.to_numpy(float)
        out.loc[group.index, "esd"] = esd_scores(x, cfg["esd_max_frac"], cfg["esd_alpha"])
        out.loc[group.index, "pelt"] = pelt_scores(x, cfg["pelt_min_size"], cfg["pelt_penalty"], cfg["noise_floor"])
    return out


class M2Series(Scorer):
    """ESD for one-off points and PELT for breaks, combined on the percentile scale."""
    name = "m2"
    component: str | None = None

    def score(self, panel: pd.DataFrame) -> ScoreResult:
        parts = series_scores(panel)
        if self.component:
            score = parts[self.component]
        else:
            score = parts.rank(pct=True).max(axis=1)
        return ScoreResult(score, pd.Series("", index=panel.index, dtype="string"))


class M2ESD(M2Series):
    name = "m2_esd"
    component = "esd"


class M2PELT(M2Series):
    name = "m2_pelt"
    component = "pelt"
