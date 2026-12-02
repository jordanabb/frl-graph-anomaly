"""The heterogeneous graph (Section 3), built from a single role's frame.

School-year rows are nodes. Temporal edges link a school's adjacent reported
years. Peer edges link schools with similar non-FRL traits in other districts, so
a shared error cannot contaminate them. Hubs are unit-years from the level registry.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

from src.config import load_config
from src.features.relational import _column
from src.levels import registry, unit_ids

PEER_TRAITS = ["saipe_pov", "log_enrollment", "share_white", "share_black", "share_hispanic",
               "school_level", "urban_centric_locale", "charter"]


@dataclass
class Graph:
    n: int
    edges: dict[str, tuple[np.ndarray, np.ndarray]]  # relation -> (source, target) positions
    hubs: dict[str, np.ndarray]                      # level -> unit id per node, -1 for none

    def adjacency(self, relation: str) -> sparse.csr_matrix:
        src, dst = self.edges[relation]
        return sparse.csr_matrix((np.ones(len(src)), (dst, src)), shape=(self.n, self.n))


def _peer_table(d: pd.DataFrame) -> pd.DataFrame:
    enrollment = d.enrollment.where(d.enrollment > 0)
    t = pd.DataFrame({
        "saipe_pov": _column(d, "saipe_pov"), "log_enrollment": np.log1p(enrollment),
        "share_white": _column(d, "race_white") / enrollment, "share_black": _column(d, "race_black") / enrollment,
        "share_hispanic": _column(d, "race_hispanic") / enrollment, "school_level": _column(d, "school_level"),
        "urban_centric_locale": _column(d, "urban_centric_locale"), "charter": _column(d, "charter"),
    }, index=d.index)[PEER_TRAITS]
    t = t.fillna(t.median()).fillna(0.0)
    deviation = t.std().replace(0, 1.0)
    return (t - t.mean()) / deviation


def temporal_edges(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Both directions between a school's years that are one year apart."""
    position = pd.Series(np.arange(len(d)), index=d.index)
    o = d.sort_values(["psid", "year"])
    previous_year = o.groupby("psid").year.shift(1)
    previous_row = position[o.index].groupby(o.psid.to_numpy()).shift(1)
    keep = o.year.sub(previous_year).eq(1).to_numpy()
    a, b = previous_row.to_numpy()[keep].astype(int), position[o.index].to_numpy()[keep]
    return np.r_[a, b], np.r_[b, a]


def peer_edges(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each school's nearest schools in other districts, within the same year."""
    cfg = load_config("models")["graph"]
    traits = _peer_table(d).to_numpy(float)
    leaid = d.leaid.to_numpy(dtype=str)
    sources, targets = [], []
    for _, idx in pd.Series(np.arange(len(d))).groupby(d.year.to_numpy()).groups.items():
        rows = np.asarray(idx)
        if len(rows) < 2:
            continue
        k = min(cfg["peer_candidates"], len(rows))
        _, near = NearestNeighbors(n_neighbors=k).fit(traits[rows]).kneighbors(traits[rows])
        candidates = rows[near]
        other = leaid[candidates] != leaid[rows][:, None]
        for row, cand, ok in zip(rows, candidates, other):
            chosen = cand[ok][: cfg["peer_k"]]
            sources.extend(chosen)
            targets.extend([row] * len(chosen))
    return np.asarray(sources, int), np.asarray(targets, int)


def lockstep_edges(d: pd.DataFrame, floor: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Pairs in one district-year with nearly identical FRL rates."""
    floor = load_config("models")["m6"]["tolerance_floor"] if floor is None else floor
    rate = d.frl_rate.where(d.scorable).to_numpy(float)
    enrollment = d.enrollment.to_numpy(float)
    units = unit_ids(d, ["leaid"])
    sources, targets = [], []
    for _, idx in pd.Series(np.arange(len(d))).groupby(units).groups.items():
        rows = np.asarray(idx)
        rows = rows[~np.isnan(rate[rows])]
        if len(rows) < 2:
            continue
        tolerance = max(floor, 1 / np.median(enrollment[rows]))
        rows = rows[np.argsort(rate[rows])]
        values = rate[rows]
        for i in range(len(rows) - 1):
            j = i + 1
            while j < len(rows) and values[j] - values[i] <= tolerance:
                sources += [rows[i], rows[j]]
                targets += [rows[j], rows[i]]
                j += 1
    return np.asarray(sources, int), np.asarray(targets, int)


def build_graph(d: pd.DataFrame) -> Graph:
    frame = d.reset_index(drop=True)
    edges = {"temporal": temporal_edges(frame), "peer": peer_edges(frame), "lockstep": lockstep_edges(frame)}
    hubs = {level: unit_ids(frame, columns) for level, columns in registry().items() if level != "school"}
    return Graph(len(frame), edges, hubs)


def _aggregate(n: int, src: np.ndarray, dst: np.ndarray, values: np.ndarray, name: str) -> pd.DataFrame:
    out = pd.DataFrame({"dst": dst, "v": values[src]}).dropna().groupby("dst").v.agg(["mean", "std", "min", "max", "count"])
    return out.add_prefix(f"{name}_").reindex(range(n))


def _two_hop(graph: Graph, first: str, second: str) -> tuple[np.ndarray, np.ndarray]:
    product = graph.adjacency(first) @ graph.adjacency(second)
    product.setdiag(0)
    product.eliminate_zeros()
    coo = product.tocoo()
    return coo.col, coo.row


def graph_features(d: pd.DataFrame) -> pd.DataFrame:
    """M9: per-relation aggregates of 1-hop and 2-hop neighbors, plus own attributes."""
    frame = d.reset_index(drop=True)
    graph = build_graph(frame)
    n = graph.n
    rate = frame.frl_rate.where(frame.scorable)
    attributes = {"rate": rate.to_numpy(float), "log_enrollment": np.log1p(frame.enrollment.where(frame.enrollment > 0)).to_numpy(float)}
    x = pd.DataFrame({"rate": rate, "log_enrollment": attributes["log_enrollment"], "saipe_pov": _column(frame, "saipe_pov"),
                      "is_zero": frame.frl.eq(0).where(frame.scorable).astype(float), "year": frame.year.astype(float),
                      "cep_known": frame.cep_status.map({"cep": 1.0, "not_cep": 0.0}).astype(float)})
    relations = {"t1": graph.edges["temporal"], "p1": graph.edges["peer"], "t2": _two_hop(graph, "temporal", "temporal"),
                 "pt": _two_hop(graph, "peer", "temporal"), "tp": _two_hop(graph, "temporal", "peer")}
    for name, (src, dst) in relations.items():
        for attribute, values in attributes.items():
            table = _aggregate(n, src, dst, values, f"{name}_{attribute}")
            x = x.join(table)
            if attribute == "rate":
                x[f"{name}_rate_dev"] = rate - table[f"{name}_rate_mean"]
    for level, units in graph.hubs.items():
        unit = pd.Series(units).where(lambda s: s >= 0)
        grouped = rate.groupby(unit)
        total, count = grouped.transform("sum"), grouped.transform("count")
        x[f"{level}_loo_mean"] = (total - rate.fillna(0)) / (count - rate.notna().astype(int)).where(lambda s: s > 0)
        x[f"{level}_loo_dev"] = rate - x[f"{level}_loo_mean"]
        x[f"{level}_sd"] = grouped.transform("std")
        x[f"{level}_min"] = grouped.transform("min")
        x[f"{level}_max"] = grouped.transform("max")
        x[f"{level}_zero_share"] = rate.eq(0).where(rate.notna()).astype(float).groupby(unit).transform("mean")
        x[f"{level}_n"] = np.log1p(count)
    degree = pd.Series(graph.edges["lockstep"][1]).value_counts().reindex(range(n)).fillna(0.0)
    x["lockstep_degree"] = degree
    x["lockstep_share"] = degree / (pd.Series(graph.hubs["district"]).map(pd.Series(graph.hubs["district"]).value_counts()) - 1).where(lambda s: s > 0)
    x.index = d.index
    return x.replace([np.inf, -np.inf], np.nan).astype(np.float32)
