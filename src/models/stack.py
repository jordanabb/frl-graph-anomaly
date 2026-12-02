"""Score combinations for detection (Section 5, Ensemble).

`rank_mean` and `rank_max` need no fitting. `StackLogit` is a logistic regression
over method logits, fitted on separately injected validation data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from src.eval.metrics import eval_mask


def _logits(scores: dict[str, pd.Series], names: list[str]) -> np.ndarray:
    columns = [logit(np.clip(scores[n].to_numpy(float), 1e-6, 1 - 1e-6)) for n in names]
    return np.nan_to_num(np.column_stack(columns), nan=-14.0)


def rank_mean(scores: dict[str, pd.Series], names: list[str]) -> pd.Series:
    return pd.concat([scores[n].rank(pct=True) for n in names], axis=1).mean(axis=1)


def rank_max(scores: dict[str, pd.Series], names: list[str]) -> pd.Series:
    """A record flagged strongly by any method stays near the top."""
    return pd.concat([scores[n].rank(pct=True) for n in names], axis=1).max(axis=1)


class StackLogit:
    def __init__(self, names: list[str]):
        self.names = names
        self.model = LogisticRegression(C=1.0, max_iter=1000)

    def fit(self, scores: dict[str, pd.Series], labels: pd.DataFrame) -> "StackLogit":
        keep = eval_mask(labels)
        self.model.fit(_logits(scores, self.names)[keep], labels.is_error.to_numpy()[keep])
        return self

    def score(self, scores: dict[str, pd.Series], index) -> pd.Series:
        return pd.Series(self.model.predict_proba(_logits(scores, self.names))[:, 1], index=index)
