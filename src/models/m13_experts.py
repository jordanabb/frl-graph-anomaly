"""M13: type experts (D9). One boosted model with a softmax head over `none` and
every known error type, on relational and type-aimed features.

`score` is 1 - P(none), so one threshold covers every type and the false-flag
budget is not spent once per expert. `posteriors` holds P(type) for each class.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.config import load_config
from src.eval.metrics import eval_mask
from src.features.relational import relational_features
from src.features.type_features import type_features
from src.models.base import Scorer, ScoreResult
from src.models.m3_xgb import M3XGB, training_rows

NONE = "none"


def expert_features(d: pd.DataFrame) -> pd.DataFrame:
    return relational_features(d).join(type_features(d))


def class_target(labels: pd.DataFrame) -> np.ndarray:
    """`none` for negatives and controls, the type name for injected errors."""
    kind = labels.type.fillna("").to_numpy(dtype=object)
    return np.where(labels.is_error.eq(1).to_numpy(), kind, NONE).astype(object)


class M13Experts(Scorer):
    name = "m13"
    featurize = staticmethod(expert_features)

    def __init__(self, seed: int = 0, n_jobs: int = 4):
        self.seed = seed
        self.n_jobs = n_jobs
        self.model: XGBClassifier | None = None
        self.columns: list[str] = []
        self.classes: list[str] = []
        self.posteriors: pd.DataFrame | None = None

    def fit(self, panel, labels=None, val=None) -> "M13Experts":
        cfg = dict(load_config("models")["m13"])
        cutoffs, stopping = cfg.pop("one_sided_cutoffs"), cfg.pop("early_stopping_rounds")
        X, y = training_rows(panel, labels, self.seed, cutoffs, featurize=self.featurize, target=class_target(labels))
        self.columns = list(X.columns)
        self.classes = [NONE, *sorted(set(y) - {NONE})]
        code = {c: i for i, c in enumerate(self.classes)}
        eval_set = None
        if val is not None:
            val_panel, val_labels = val
            mask = eval_mask(val_labels)
            val_y = class_target(val_labels)[mask]
            known = np.isin(val_y, self.classes)
            if known.any():
                features = self.featurize(val_panel)[mask][self.columns][known]
                eval_set = [(features, np.array([code[c] for c in val_y[known]]))]
        self.model = XGBClassifier(objective="multi:softprob", tree_method="hist", eval_metric="mlogloss",
                                   random_state=self.seed, n_jobs=self.n_jobs,
                                   early_stopping_rounds=stopping if eval_set else None, **cfg)
        self.model.fit(X, np.array([code[c] for c in y]), eval_set=eval_set, verbose=False)
        return self

    def score(self, panel: pd.DataFrame) -> ScoreResult:
        probability = self.model.predict_proba(self.featurize(panel)[self.columns])
        self.posteriors = pd.DataFrame(probability, index=panel.index, columns=self.classes)
        score = (1 - self.posteriors[NONE]).where(panel.scorable)
        top = self.posteriors.drop(columns=NONE).idxmax(axis=1)
        return ScoreResult(score, top.astype("string").where(panel.scorable, ""))


class M3TypeFeatures(M3XGB):
    """Binary detection on the same features as M13: P(any error), no type head."""
    name = "m3t"
    featurize = staticmethod(expert_features)
