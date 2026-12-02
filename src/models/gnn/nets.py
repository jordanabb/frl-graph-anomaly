"""Graph networks. Each maps a HeteroData's features and edges to school-node outputs."""
from __future__ import annotations

from math import comb

import torch
from torch import Tensor, nn
from torch_geometric.nn import HeteroConv, HGTConv, MessagePassing, SAGEConv
from torch_geometric.nn.aggr import MultiAggregation
from torch_geometric.utils import scatter

from src.models.gnn.data import RELATION_GROUPS

HUBS = {"district", "state"}
LEVEL = {"school": 0, "district": 1, "state": 2}


class DiffConv(MessagePassing):
    """Mean of W_r [h_u || h_u - h_v], so a deviation survives message passing (Eq. 1)."""

    def __init__(self, channels: int, use_diff: bool):
        super().__init__(aggr="mean")
        self.use_diff = use_diff
        self.lin = nn.Linear(2 * channels if use_diff else channels, channels, bias=False)

    def forward(self, x, edge_index):
        x = (x, x) if isinstance(x, Tensor) else x
        return self.propagate(edge_index, x=x, size=(x[0].size(0), x[1].size(0)))

    def message(self, x_j, x_i):
        return self.lin(torch.cat([x_j, x_j - x_i], dim=-1) if self.use_diff else x_j)


class HubConv(MessagePassing):
    """Statistics of members into a hub, so absent variation is visible (Eq. 2)."""

    def __init__(self, channels: int, aggrs=("mean", "std", "min", "max")):
        super().__init__(aggr=MultiAggregation(list(aggrs), mode="cat"))
        self.mlp = nn.Sequential(nn.Linear(len(aggrs) * channels, channels), nn.ReLU(), nn.Linear(channels, channels))

    def forward(self, x, edge_index):
        x = (x, x) if isinstance(x, Tensor) else x
        return self.mlp(self.propagate(edge_index, x=x, size=(x[0].size(0), x[1].size(0))))

    def message(self, x_j):
        return x_j


class RelationalNet(nn.Module):
    """M7 and its baselines. `sequence` adds a bidirectional GRU first (M12)."""

    def __init__(self, in_dims: dict, hidden: int, layers: int, dropout: float, variant: str = "m7", use_diff: bool = True,
                 hub_aggrs=("mean", "std", "min", "max"), drop=(), out_dim: int = 1, sequence: bool = False,
                 extra_relations=()):
        super().__init__()
        self.variant, self.dropout = variant, dropout
        self.edge_types = [e for e, group in RELATION_GROUPS.items() if group not in drop] + list(extra_relations)
        self.inp = nn.ModuleDict({t: nn.Linear(d, hidden) for t, d in in_dims.items()})
        self.gru = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True) if sequence else None
        self.convs, self.roots = nn.ModuleList(), nn.ModuleList()
        for _ in range(layers):
            self.convs.append(HeteroConv({e: self._conv(e, hidden, use_diff, hub_aggrs) for e in self.edge_types}, aggr="sum"))
            self.roots.append(nn.ModuleDict({t: nn.Linear(hidden, hidden) for t in in_dims}))
        self.head = nn.Linear(hidden, out_dim)

    def _conv(self, edge, hidden, use_diff, hub_aggrs):
        src, _, dst = edge
        if self.variant == "sage":
            return SAGEConv((hidden, hidden), hidden, aggr="mean")
        if self.variant == "rgcn":
            return DiffConv(hidden, use_diff=False)
        if dst in HUBS and LEVEL[src] < LEVEL[dst]:
            return HubConv(hidden, hub_aggrs)
        return DiffConv(hidden, use_diff=use_diff and dst == "school")

    def _sequence(self, h: Tensor, series: Tensor, position: Tensor) -> Tensor:
        n, t = int(series.max()) + 1, int(position.max()) + 1
        padded = h.new_zeros(n, t, h.size(1))
        padded[series, position] = h
        return self.gru(padded)[0][series, position]

    def forward(self, x: dict, edges: dict, graph) -> Tensor:
        h = {t: torch.relu(lin(x[t])) for t, lin in self.inp.items()}
        if self.gru is not None:
            h["school"] = self._sequence(h["school"], graph["school"].series, graph["school"].year_pos)
        active = {e: edges[e] for e in self.edge_types}
        for conv, roots in zip(self.convs, self.roots):
            messages = conv(h, active)
            updated = {}
            for t in h:
                out = roots[t](h[t]) + messages[t] if t in messages else roots[t](h[t])
                updated[t] = h[t] + nn.functional.dropout(torch.relu(out), self.dropout, self.training)
            h = updated
        out = self.head(h["school"])
        return out.squeeze(-1) if out.size(-1) == 1 else out


def wavelet_coefficients(order: int) -> list[list[float]]:
    """Beta-wavelet filters of Tang et al. as polynomials in the Laplacian, lowest power first."""
    filters = []
    for p in range(order + 1):
        q = order - p
        norm = comb(order, p) * (order + 1)
        coefficients = [0.0] * (order + 1)
        for k in range(q + 1):
            coefficients[p + k] = 0.5 * norm * comb(q, k) * (-1) ** k / 2 ** (p + k)
        filters.append(coefficients)
    return filters


class BandPassNet(nn.Module):
    """M10: per-relation band-pass filters. Anomalies are high-frequency signal."""
    GROUPS = ("temporal", "peer", "lockstep", "district", "state")

    def __init__(self, in_dim: int, hidden: int, dropout: float, order: int):
        super().__init__()
        self.filters = wavelet_coefficients(order)
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(hidden * len(self.filters) * len(self.GROUPS), hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def _laplacian(self, h: Tensor, group: str, edges: dict, graph) -> Tensor:
        if group in ("district", "state"):
            members = edges["school", "in_district", "district"]
            unit = members[1]
            if group == "state":
                to_state = edges["district", "in_state", "state"]
                lookup = torch.zeros(int(to_state[0].max()) + 1, dtype=torch.long)
                lookup[to_state[0]] = to_state[1]
                unit = lookup[unit]
            mean = scatter(h, unit, dim=0, reduce="mean")
            return h - mean[unit]
        if group == "temporal":
            parts = [edges["school", "prev", "school"], edges["school", "next", "school"]]
            edge = torch.cat(parts, dim=1)
        else:
            edge = edges["school", group, "school"]
        if edge.numel() == 0:
            return h * 0
        mean = scatter(h[edge[0]], edge[1], dim=0, dim_size=h.size(0), reduce="mean")
        reached = scatter(torch.ones(edge.size(1)), edge[1], dim=0, dim_size=h.size(0), reduce="sum").gt(0).unsqueeze(1)
        return (h - mean) * reached

    def forward(self, x: dict, edges: dict, graph) -> Tensor:
        h = self.encoder(x["school"])
        outputs = []
        for group in self.GROUPS:
            powers = [h]
            for _ in range(len(self.filters) - 1):
                powers.append(self._laplacian(powers[-1], group, edges, graph))
            for coefficients in self.filters:
                outputs.append(sum(c * p for c, p in zip(coefficients, powers)))
        return self.head(torch.cat(outputs, dim=1)).squeeze(-1)


class HGTNet(nn.Module):
    """M11: attention decides how much to trust each relation and neighbor."""

    def __init__(self, in_dims: dict, metadata, hidden: int, layers: int, heads: int, dropout: float):
        super().__init__()
        self.inp = nn.ModuleDict({t: nn.Linear(d, hidden) for t, d in in_dims.items()})
        self.convs = nn.ModuleList(HGTConv(hidden, hidden, metadata, heads) for _ in range(layers))
        self.dropout = dropout
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: dict, edges: dict, graph) -> Tensor:
        h = {t: torch.relu(lin(x[t])) for t, lin in self.inp.items()}
        for conv in self.convs:
            out = conv(h, edges)
            h = {t: h[t] + nn.functional.dropout(torch.relu(out[t]), self.dropout, self.training) for t in h}
        return self.head(h["school"]).squeeze(-1)
