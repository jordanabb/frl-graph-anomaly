import xgboost  # noqa: F401  load before torch (macOS libomp)
import numpy as np
import pandas as pd
import pytest
import torch

from src.inject import inject
from src.models.gnn.data import FRL_DIMS, RELATION_GROUPS, hide_across_cutoff, school_features, to_hetero
from src.models.gnn.nets import wavelet_coefficients
from src.models.gnn.train import GNNScorer, M8MaskedAutoencoder, build_net


@pytest.fixture
def frame(synthetic):
    return synthetic.assign(saipe_pov=0.2, saipe_source="direct", race_hispanic=10.0, urban_centric_locale=11.0)


def test_graph_has_every_relation_and_matching_sizes(frame):
    g = to_hetero(frame)
    assert set(g.edge_types) == set(RELATION_GROUPS)
    assert g["school"].x.size(0) == len(frame)
    assert not torch.isnan(g["school"].x).any()


def test_frl_columns_come_first(frame):
    """M8 hides exactly these columns."""
    a = school_features(frame)
    b = school_features(frame.assign(frl=0.0, frl_rate=0.0, free=0.0, reduced=0.0))
    assert not np.allclose(a[:, :FRL_DIMS], b[:, :FRL_DIMS])
    assert np.allclose(a[:, FRL_DIMS:], b[:, FRL_DIMS:])


def test_hiding_removes_links_across_the_cutoff(frame):
    g = to_hetero(frame)
    edges = hide_across_cutoff(g, np.random.default_rng(3))
    key = ("school", "next", "school")
    assert edges[key].size(1) < g[key].edge_index.size(1)


@pytest.mark.parametrize("kind", ["m7", "rgcn", "sage", "m10", "m11", "m12"])
def test_every_network_returns_one_score_per_school(frame, kind):
    g = to_hetero(frame)
    net = build_net(kind, g, GNNScorer(kind, 1).cfg)
    out = net({t: g[t].x for t in g.node_types}, {k: g[k].edge_index for k in g.edge_types}, g)
    assert out.shape == (len(frame),)


@pytest.mark.parametrize("drop", ["temporal", "district", "state", "peer", "lockstep"])
def test_ablation_removes_a_relation(frame, drop):
    g = to_hetero(frame)
    net = build_net("m7", g, GNNScorer("m7", 1).cfg, drop=(drop,))
    assert not [e for e in net.edge_types if RELATION_GROUPS[e] == drop]


def test_wavelet_filters_integrate_to_a_partition():
    """Beta wavelets sum to a constant across the spectrum, so no band is lost."""
    filters = wavelet_coefficients(2)
    w = np.linspace(0, 2, 11)
    total = sum(sum(c * w**k for k, c in enumerate(f)) for f in filters)
    assert np.allclose(total, total[0])


def test_training_improves_on_chance(frame):
    train = inject(frame, seed=0, rate_multiplier=10.0, controls=False)
    score = GNNScorer("m7", 40, seed=0).fit(train.frame, train.labels).score(train.frame).score
    y = train.labels.is_error.to_numpy()
    assert score[y == 1].mean() > score[y == 0].mean()


def test_gnn_leaves_unreported_records_blank(frame):
    train = inject(frame, seed=0, rate_multiplier=10.0, controls=False)
    model = GNNScorer("m7", 2, seed=0).fit(train.frame, train.labels)
    test = train.frame.copy()
    test.loc[3, "scorable"] = False
    assert np.isnan(model.score(test).score[3])


def test_m8_prediction_ignores_the_records_own_value(frame):
    """Target masking for M8."""
    model = M8MaskedAutoencoder(epochs=3, seed=0).fit(frame)
    i = frame.index[37]
    before = model.predict(frame).loc[i, "expected"]
    changed = frame.copy()
    changed.loc[i, "frl_rate"] = 0.99
    changed.loc[i, "frl"] = 0.99 * changed.loc[i, "enrollment"]
    assert before == pytest.approx(model.predict(changed).loc[i, "expected"], abs=1e-6)


def test_m8_uses_no_lockstep_edges(frame):
    g = to_hetero(frame)
    net = build_net("m7", g, M8MaskedAutoencoder(1).cfg, drop=("lockstep",), out_dim=2)
    assert ("school", "lockstep", "school") not in net.edge_types


def test_m8_scores_without_labels(frame):
    model = M8MaskedAutoencoder(epochs=5, seed=0).fit(frame)
    assert model.score(frame).score.between(0, 1.01).all()


def test_gnn_benchmark_runs_on_smoke(tmp_path):
    from src.eval.gnn_benchmark import ABLATIONS, KINDS, run_gnn_benchmark

    table = run_gnn_benchmark("smoke", out_dir=tmp_path, report=False)
    assert {*KINDS, "m8", "m7_loto"} <= set(table.columns)
    assert len(ABLATIONS) == 7


def test_partial_rerun_keeps_earlier_results_labeled(tmp_path):
    from src.eval.gnn_benchmark import run_gnn_benchmark

    run_gnn_benchmark("smoke", out_dir=tmp_path, report=False, kinds=["sage"])
    table = run_gnn_benchmark("smoke", out_dir=tmp_path, report=False, kinds=["m7"], epochs=3, tag="_long")
    assert {"m7", "m7_loto", "sage@2", "sage_loto@2"} <= set(table.columns)
    assert (tmp_path / "benchmark_gnn_runs.csv").exists() and (tmp_path / "benchmark_gnn_long_runs.csv").exists()
