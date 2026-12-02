"""Common score interface: every method produces one score per school-year."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


@dataclass
class ScoreResult:
    """`score` is NaN where the method does not score a record; `evidence` is text."""
    score: pd.Series
    evidence: pd.Series


class Scorer(ABC):
    name: str

    def fit(self, panel: pd.DataFrame, labels: pd.DataFrame | None = None, val=None) -> "Scorer":
        """`val` is an optional (panel, labels) pair for early stopping."""
        return self

    @abstractmethod
    def score(self, panel: pd.DataFrame) -> ScoreResult:
        """Score each row of `panel`, returning series on the same index."""
