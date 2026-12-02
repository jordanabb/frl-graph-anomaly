"""M3: XGBoost on relational features, trained on injected labels."""
from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.config import load_config
from src.eval.metrics import eval_mask
from src.features.relational import relational_features
from src.models.base import Scorer, ScoreResult
from src.models.m4_conditional import residual_features


def training_rows(panel: pd.DataFrame, labels: pd.DataFrame, seed: int, cutoffs: int,
                  extra: pd.DataFrame | None = None, featurize=relational_features,
                  target: np.ndarray | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Features and labels, plus rows rebuilt with later or earlier years hidden.

    Hiding is done by rebuilding features on a truncated frame and keeping only the
    edge year, which is the situation the model faces for the most recent year.
    `extra` columns apply to the full-frame rows and are missing on the rebuilt ones.
    `target` replaces the binary label, for multi-class models.
    """
    keep = eval_mask(labels)
    answer = labels.is_error.to_numpy() if target is None else np.asarray(target)
    base = featurize(panel)
    tables = [(base if extra is None else base.join(extra))[keep]]
    answers = [answer[keep]]
    years = np.sort(panel.year.unique())
    rng = np.random.default_rng(seed)
    choices = years[1:-1]
    for cut in rng.choice(choices, min(cutoffs, len(choices)), replace=False) if len(choices) else []:
        for visible, label in ((panel.year <= cut, "past"), (panel.year >= cut, "future")):
            features = featurize(panel[visible])
            edge = (panel.year[visible] == cut).to_numpy() & keep[visible.to_numpy()]
            tables.append(features[edge])
            answers.append(answer[visible.to_numpy()][edge])
    return pd.concat(tables, ignore_index=True), np.concatenate(answers)


class M3XGB(Scorer):
    name = "m3"
    featurize = staticmethod(relational_features)

    def __init__(self, seed: int = 0, n_jobs: int = 4, residuals: bool = False):
        self.seed = seed
        self.n_jobs = n_jobs
        self.residuals = residuals
        self.model: XGBClassifier | None = None
        self.columns: list[str] = []

    def _extra(self, panel: pd.DataFrame) -> pd.DataFrame | None:
        return residual_features(panel, self.seed, self.n_jobs) if self.residuals else None

    def _features(self, panel: pd.DataFrame) -> pd.DataFrame:
        base = self.featurize(panel)
        extra = self._extra(panel)
        return base if extra is None else base.join(extra)

    def fit(self, panel, labels=None, val=None) -> "M3XGB":
        cfg = dict(load_config("models")["m3"])
        cutoffs = cfg.pop("one_sided_cutoffs")
        stopping = cfg.pop("early_stopping_rounds")
        X, y = training_rows(panel, labels, self.seed, cutoffs, extra=self._extra(panel), featurize=self.featurize)
        self.columns = list(X.columns)
        if len(set(y)) < 2:
            self.model = None
            return self
        eval_set = None
        if val is not None:
            val_panel, val_labels = val
            mask = eval_mask(val_labels)
            val_y = val_labels.is_error.to_numpy()[mask]
            if len(set(val_y)) == 2:
                eval_set = [(self._features(val_panel)[mask][self.columns], val_y)]
        # Unweighted loss: class weights distort the probabilities (Section 5).
        self.model = XGBClassifier(objective="binary:logistic", tree_method="hist", eval_metric="aucpr",
                                   random_state=self.seed, n_jobs=self.n_jobs,
                                   early_stopping_rounds=stopping if eval_set else None, **cfg)
        self.model.fit(X, y, eval_set=eval_set, verbose=False)
        return self

    def score(self, panel: pd.DataFrame) -> ScoreResult:
        blank = pd.Series("", index=panel.index, dtype="string")
        if self.model is None:
            return ScoreResult(pd.Series(np.nan, index=panel.index), blank)
        probability = self.model.predict_proba(self._features(panel)[self.columns])[:, 1]
        return ScoreResult(pd.Series(probability, index=panel.index).where(panel.scorable), blank)
