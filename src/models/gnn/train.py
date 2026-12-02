"""Fitting and scoring for the graph networks under the common score interface."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from src.config import load_config
from src.eval.metrics import eval_mask
from src.models.base import Scorer, ScoreResult
from src.models.gnn.data import FRL_DIMS, hide_across_cutoff, to_hetero
from src.models.gnn.nets import BandPassNet, HGTNet, RelationalNet
from src.models.two_groups import posterior_error


def in_dims(g) -> dict:
    return {t: g[t].x.size(1) for t in g.node_types}


def build_net(kind: str, g, cfg: dict, **options) -> nn.Module:
    shared = dict(hidden=cfg["hidden"], layers=cfg["layers"], dropout=cfg["dropout"])
    if kind == "m10":
        return BandPassNet(g["school"].x.size(1), cfg["hidden"], cfg["dropout"], cfg["wavelet_order"])
    if kind == "m11":
        return HGTNet(in_dims(g), g.metadata(), cfg["hidden"], cfg["layers"], cfg["hgt_heads"], cfg["dropout"])
    if kind == "m12":
        return RelationalNet(in_dims(g), sequence=True, drop=("temporal",), **shared, **options)
    return RelationalNet(in_dims(g), variant={"sage": "sage", "rgcn": "rgcn"}.get(kind, "m7"), **shared, **options)


class GNNScorer(Scorer):
    """Supervised network. Unweighted loss, so calibration can follow Section 6."""

    def __init__(self, kind: str, epochs: int, seed: int = 0, **options):
        self.name, self.kind, self.epochs, self.seed, self.options = kind, kind, epochs, seed, options
        self.cfg = load_config("models")["gnn"]
        self.net: nn.Module | None = None

    def _graph(self, panel: pd.DataFrame, fit: bool = False):
        """The graph for one frame. Subclasses swap the node features here."""
        return to_hetero(panel)

    def fit(self, panel, labels=None, val=None, callback=None) -> "GNNScorer":
        """`callback(step, model, val_auprc, loss)` runs at every evaluation, for learning curves."""
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        g = self._graph(panel, fit=True)
        mask = torch.as_tensor(eval_mask(labels))
        y = torch.as_tensor(labels.is_error.to_numpy(), dtype=torch.float)
        self.net = build_net(self.kind, g, self.cfg, **self.options)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg["learning_rate"], weight_decay=self.cfg["weight_decay"])
        full_edges = {key: g[key].edge_index for key in g.edge_types}
        x = {t: g[t].x for t in g.node_types}
        checker = None
        if val is not None:
            val_g = self._graph(val[0])
            val_mask = eval_mask(val[1])
            val_y = val[1].is_error.to_numpy()[val_mask]
            if len(set(val_y)) == 2:
                checker = (val_g, val_mask, val_y)
        best_state, best_value = None, -1.0
        for epoch in range(self.epochs):
            self.net.train()
            edges = hide_across_cutoff(g, rng) if rng.random() < self.cfg["hide_year_probability"] else full_edges
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(self.net(x, edges, g)[mask], y[mask])
            loss.backward()
            optimizer.step()
            if checker is not None and (epoch + 1) % self.cfg["eval_every"] == 0:
                value = average_precision_score(checker[2], self._predict(checker[0])[checker[1]])
                if callback is not None:
                    callback(epoch + 1, self, value, float(loss))
                if value > best_value:
                    best_value, best_state, self.best_step = value, copy.deepcopy(self.net.state_dict()), epoch + 1
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _predict(self, g) -> np.ndarray:
        self.net.eval()
        edges = {key: g[key].edge_index for key in g.edge_types}
        return torch.sigmoid(self.net({t: g[t].x for t in g.node_types}, edges, g)).numpy()

    def score(self, panel: pd.DataFrame) -> ScoreResult:
        probability = self._predict(self._graph(panel))
        return ScoreResult(pd.Series(probability, index=panel.index).where(panel.scorable), pd.Series("", index=panel.index, dtype="string"))


def _hide_frl(x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    out[hidden, :FRL_DIMS] = 0.0
    return out


class M8MaskedAutoencoder(Scorer):
    """M8: predicts each school's hidden FRL value from the graph, without labels.

    Lockstep edges depend on the FRL value being hidden, so they are left out.
    """
    name = "m8"

    def __init__(self, epochs: int, seed: int = 0):
        self.epochs, self.seed = epochs, seed
        self.cfg = load_config("models")["gnn"]
        self.net: nn.Module | None = None

    def fit(self, panel, labels=None, val=None) -> "M8MaskedAutoencoder":
        torch.manual_seed(self.seed)
        g = to_hetero(panel)
        self.net = build_net("m7", g, self.cfg, drop=("lockstep",), out_dim=2)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg["learning_rate"], weight_decay=self.cfg["weight_decay"])
        scorable, rate = g["school"].scorable, g["school"].rate
        edges = {key: g[key].edge_index for key in g.edge_types}
        rows = torch.arange(g["school"].x.size(0))[scorable]
        for _ in range(self.epochs):
            self.net.train()
            hidden = rows[torch.rand(len(rows)) < self.cfg["m8_hide_share"]]
            x = {t: g[t].x for t in g.node_types}
            x["school"] = _hide_frl(g["school"].x, hidden)
            out = self.net(x, edges, g)[hidden]
            mean, log_variance = out[:, 0], out[:, 1].clamp(-8, 2)
            scaled = ((rate[hidden] - mean) ** 2 / log_variance.exp()).clamp(max=self.cfg["m8_robust_clip"] ** 2)
            loss = 0.5 * (log_variance + scaled).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return self

    @torch.no_grad()
    def predict(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Each record is predicted in the one pass where its own FRL value is hidden."""
        g = to_hetero(panel)
        self.net.eval()
        edges = {key: g[key].edge_index for key in g.edge_types}
        n = g["school"].x.size(0)
        passes = self.cfg["m8_passes"]
        generator = torch.Generator().manual_seed(self.seed)
        assignment = torch.randperm(n, generator=generator) % passes
        mean, log_variance = torch.zeros(n), torch.zeros(n)
        x = {t: g[t].x for t in g.node_types}
        for k in range(passes):
            hidden = assignment == k
            x["school"] = _hide_frl(g["school"].x, hidden)
            out = self.net(x, edges, g)
            mean[hidden], log_variance[hidden] = out[hidden, 0], out[hidden, 1].clamp(-8, 2)
        return pd.DataFrame({"expected": mean.numpy(), "scale": log_variance.mul(0.5).exp().numpy()}, index=panel.index)

    def score(self, panel: pd.DataFrame) -> ScoreResult:
        predicted = self.predict(panel)
        z = (panel.frl_rate.where(panel.scorable) - predicted.expected) / predicted.scale.clip(lower=0.02)
        posterior = pd.Series(posterior_error(z.to_numpy(float), "both", self.seed), index=panel.index)
        magnitude = z.abs()
        score = (posterior + 1e-3 * magnitude / (1 + magnitude)).where(panel.scorable)
        return ScoreResult(score, pd.Series("", index=panel.index, dtype="string"))
