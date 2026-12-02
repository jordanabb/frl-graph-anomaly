"""HeteroData built from one role's frame.

School nodes carry their own attributes. The first FRL_DIMS columns come from the
FRL value and are the ones M8 hides.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from src.features.graph import lockstep_edges, peer_edges, temporal_edges
from src.features.relational import _column
from src.levels import unit_ids

FRL_DIMS = 5
RELATION_GROUPS = {
    ("school", "prev", "school"): "temporal", ("school", "next", "school"): "temporal",
    ("school", "in_district", "district"): "district", ("district", "has_school", "school"): "district",
    ("district", "in_state", "state"): "state", ("state", "has_district", "district"): "state",
    ("school", "peer", "school"): "peer", ("school", "lockstep", "school"): "lockstep",
}


def school_features(d: pd.DataFrame) -> np.ndarray:
    """Fixed scales, so nothing is fitted on one role and applied to another."""
    rate = d.frl_rate.where(d.scorable)
    enrollment = d.enrollment.where(d.enrollment > 0)
    frl = d.frl.where(d.scorable)
    typical = enrollment.groupby(d.psid).transform("median")
    columns = [
        rate.clip(upper=2.0), rate.isna().astype(float), frl.eq(0).astype(float),
        (d.reduced / enrollment).clip(upper=2.0), (d.free / frl.where(frl > 0)).clip(upper=2.0),
        np.log1p(enrollment) / 8.0, np.log(enrollment / typical).clip(-3, 3),
        _column(d, "saipe_pov"), _column(d, "race_white") / enrollment, _column(d, "race_black") / enrollment,
        _column(d, "race_hispanic") / enrollment, _column(d, "charter"), _column(d, "school_level") / 4.0,
        _column(d, "urban_centric_locale") / 43.0, d.cep_status.map({"cep": 1.0, "not_cep": -1.0}).fillna(0.0).astype(float),
        (d.year - 2015.0) / 8.0, d.year.eq(d.year.min()).astype(float), d.year.eq(d.year.max()).astype(float),
    ]
    return np.nan_to_num(np.column_stack([pd.Series(c, index=d.index).to_numpy(float) for c in columns]), nan=0.0, posinf=0.0, neginf=0.0)


def _edge(src, dst) -> torch.Tensor:
    return torch.as_tensor(np.vstack([src, dst]), dtype=torch.long)


def to_hetero(panel: pd.DataFrame) -> HeteroData:
    d = panel.reset_index(drop=True)
    g = HeteroData()
    g["school"].x = torch.as_tensor(school_features(d), dtype=torch.float)
    g["school"].year = torch.as_tensor(d.year.to_numpy(), dtype=torch.long)
    g["school"].scorable = torch.as_tensor(d.scorable.to_numpy(bool))
    g["school"].rate = torch.as_tensor(np.nan_to_num(d.frl_rate.where(d.scorable).to_numpy(float)), dtype=torch.float)
    series = pd.factorize(d.psid)[0]
    g["school"].series = torch.as_tensor(series, dtype=torch.long)
    g["school"].year_pos = torch.as_tensor(d.year.to_numpy() - d.year.min(), dtype=torch.long)

    district = unit_ids(d, ["leaid"])
    state = unit_ids(d, ["fips"])
    d_table = d.assign(_u=district).groupby("_u").agg(pov=("saipe_pov", "mean") if "saipe_pov" in d else ("year", "size"),
                                                      n=("year", "size"), state=("fips", "first"), year=("year", "first"))
    g["district"].x = torch.as_tensor(np.nan_to_num(np.column_stack([d_table.pov.to_numpy(float) if "saipe_pov" in d else np.zeros(len(d_table)), np.log1p(d_table.n) / 6.0])), dtype=torch.float)
    g["state"].x = torch.as_tensor(np.log1p(pd.Series(state).value_counts().sort_index().to_numpy(float))[:, None] / 10.0, dtype=torch.float)

    src, dst = temporal_edges(d)
    forward = d.year.to_numpy()[dst] > d.year.to_numpy()[src]
    g["school", "prev", "school"].edge_index = _edge(src[forward], dst[forward])
    g["school", "next", "school"].edge_index = _edge(src[~forward], dst[~forward])
    schools = np.arange(len(d))
    g["school", "in_district", "district"].edge_index = _edge(schools, district)
    g["district", "has_school", "school"].edge_index = _edge(district, schools)
    d_nodes = np.arange(len(d_table))
    d_state = pd.Series(state).groupby(district).first().to_numpy()
    g["district", "in_state", "state"].edge_index = _edge(d_nodes, d_state)
    g["state", "has_district", "district"].edge_index = _edge(d_state, d_nodes)
    g["school", "peer", "school"].edge_index = _edge(*peer_edges(d))
    g["school", "lockstep", "school"].edge_index = _edge(*lockstep_edges(d))
    return g


SERIES = ("school", "series", "school")


def series_edges(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Every pair of a school's reported years, so one layer sees its whole history."""
    position = pd.Series(np.arange(len(d)), index=d.index)
    sources, targets = [], []
    for _, idx in position.groupby(d.psid.to_numpy()):
        rows = idx.to_numpy()
        if len(rows) < 2:
            continue
        a, b = np.meshgrid(rows, rows)
        keep = a != b
        sources.append(a[keep])
        targets.append(b[keep])
    if not sources:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(sources), np.concatenate(targets)


def add_series_edges(g: HeteroData, panel: pd.DataFrame) -> HeteroData:
    g[SERIES].edge_index = _edge(*series_edges(panel.reset_index(drop=True)))
    return g


def hide_across_cutoff(g: HeteroData, rng: np.random.Generator) -> dict:
    """Edges with every temporal link crossing a random year removed, as if data ended there."""
    edges = {key: g[key].edge_index for key in g.edge_types}
    years = g["school"].year.unique().numpy()
    cut = int(rng.choice(years))
    year = g["school"].year
    for key in (("school", "prev", "school"), ("school", "next", "school"), SERIES):
        if key not in edges:
            continue
        e = edges[key]
        crossing = (year[e[0]] <= cut) != (year[e[1]] <= cut)
        edges[key] = e[:, ~crossing]
    return edges
