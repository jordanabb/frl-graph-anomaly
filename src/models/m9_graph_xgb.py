"""M9: boosted trees on multi-hop graph aggregates (Section 5)."""
from __future__ import annotations

from src.features.graph import graph_features
from src.models.m3_xgb import M3XGB


class M9GraphXGB(M3XGB):
    name = "m9"
    featurize = staticmethod(graph_features)
