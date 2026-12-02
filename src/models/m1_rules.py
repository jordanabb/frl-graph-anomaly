"""M1: deterministic consistency rules."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.rules import compute_rules
from src.models.base import Scorer, ScoreResult


class M1Rules(Scorer):
    name = "m1"

    def score(self, panel: pd.DataFrame) -> ScoreResult:
        cfg = load_config("rules")
        weights = {**cfg["hard"], **cfg["soft"]}
        rules = compute_rules(panel)[list(weights)]
        fired = rules.to_numpy(bool)
        score = pd.Series((fired * np.array(list(weights.values()))).max(axis=1), index=panel.index, dtype=float)
        names = np.array(list(weights))
        evidence = pd.Series(["|".join(names[row]) for row in fired], index=panel.index, dtype="string")
        return ScoreResult(score.where(panel.scorable), evidence.where(panel.scorable, ""))
