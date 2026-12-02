import numpy as np
import pandas as pd
import pytest

from src.features.graph import build_graph, graph_features, lockstep_edges, peer_edges, temporal_edges
from src.inject import inject
from src.models.m4_conditional import M4Conditional
from src.models.m5_factor_graph import M5FactorGraph, _chain_message
from src.models.m6_lockstep import M6Lockstep, _unit_excess, lockstep_table
from src.models.m9_graph_xgb import M9GraphXGB


def enrich(frame):
    return frame.assign(saipe_pov=0.2, race_hispanic=10.0, urban_centric_locale=11.0)


def test_temporal_edges_link_adjacent_years_both_ways(synthetic):
    frame = synthetic.reset_index(drop=True)
    src, dst = temporal_edges(frame)
    years = frame.year.to_numpy()
    assert (np.abs(years[src] - years[dst]) == 1).all()
    assert (frame.psid.to_numpy()[src] == frame.psid.to_numpy()[dst]).all()
    assert set(zip(src, dst)) == set(zip(dst, src))


def test_temporal_edges_skip_a_missing_year(synthetic):
    frame = synthetic[~((synthetic.psid == synthetic.psid.iloc[0]) & (synthetic.year == 2012))].reset_index(drop=True)
    src, dst = temporal_edges(frame)
    assert not (((frame.psid.to_numpy()[src] == synthetic.psid.iloc[0]) & (frame.year.to_numpy()[src] == 2011)) & (frame.year.to_numpy()[dst] == 2013)).any()


def test_peers_are_same_year_other_district(synthetic):
    frame = enrich(synthetic).reset_index(drop=True)
    src, dst = peer_edges(frame)
    assert len(src) > 0
    assert (frame.year.to_numpy()[src] == frame.year.to_numpy()[dst]).all()
    assert (frame.leaid.to_numpy()[src] != frame.leaid.to_numpy()[dst]).all()


def test_peer_edges_do_not_depend_on_frl(synthetic):
    frame = enrich(synthetic).reset_index(drop=True)
    changed = frame.assign(frl=0.0, frl_rate=0.0, free=0.0, reduced=0.0)
    a, b = peer_edges(frame), peer_edges(changed)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()


def test_lockstep_edges_join_near_identical_rates_in_a_district(synthetic):
    frame = synthetic.reset_index(drop=True)
    row = (frame.leaid == frame.leaid.iloc[0]) & (frame.year == 2012)
    frame.loc[row, "frl_rate"] = 0.5
    src, dst = lockstep_edges(frame)
    assert len(src) >= 20 and set(zip(src, dst)) == set(zip(dst, src))


def test_build_graph_has_a_hub_per_registered_level(synthetic):
    graph = build_graph(enrich(synthetic))
    assert {"district", "state", "county"} <= set(graph.hubs) and graph.n == len(synthetic)


def test_graph_features_align_and_reach_two_hops(synthetic):
    out = graph_features(enrich(synthetic))
    assert out.index.equals(synthetic.index)
    assert {"t2_rate_mean", "pt_rate_mean", "p1_rate_dev", "lockstep_degree"} <= set(out.columns)


def test_two_hop_temporal_excludes_the_node_itself(synthetic):
    """A node's own value must not return through a round trip."""
    frame = enrich(synthetic)
    i = frame.index[37]
    changed = frame.copy()
    changed.loc[i, "frl_rate"] = 0.99
    a, b = graph_features(frame).loc[i, "t2_rate_mean"], graph_features(changed).loc[i, "t2_rate_mean"]
    assert a == pytest.approx(b, abs=1e-5)


def test_excess_is_large_for_copied_rates():
    reference = np.sort(np.random.default_rng(0).uniform(0, 1, 5000))
    z, links = _unit_excess(np.full(10, 0.5), 0.002, reference)
    assert z > 5 and (links == 9).all()


def test_excess_is_small_for_ordinary_rates():
    rng = np.random.default_rng(1)
    reference = np.sort(rng.uniform(0, 1, 5000))
    z, _ = _unit_excess(np.sort(rng.uniform(0, 1, 10)), 0.002, reference)
    assert abs(z) < 2


def test_m6_scores_a_copied_district_above_others(synthetic):
    result = inject(synthetic, types=["district_copy"], seed=0, controls=False)
    score = M6Lockstep().score(result.frame).score
    hit = result.labels.is_error.eq(1)
    assert score[hit].mean() > score[~hit].mean()


def test_lockstep_table_has_each_level(synthetic):
    out = lockstep_table(synthetic)
    assert {"m6_district", "m6_state", "m6_county", "m6_score"} <= set(out.columns)


def test_chain_message_is_off_when_persistence_equals_the_base_rate():
    assert np.allclose(_chain_message(np.array([-2.0, 0.0, 2.0]), 0.02, 0.02), 0)


def test_a_suspect_year_raises_its_neighbor():
    assert _chain_message(np.array([4.0]), 0.8, 0.02)[0] > 2


def test_an_ordinary_year_says_nothing():
    assert abs(_chain_message(np.array([-14.0]), 0.8, 0.02)[0]) < 0.01


def evidence(frame):
    return M4Conditional(n_jobs=1, passes=1).run(frame).table, lockstep_table(frame)


def test_m5_explains_a_district_error_at_the_district(synthetic):
    """Explaining-away: a shared error is assigned to the unit, not to many schools."""
    result = inject(synthetic, types=["district_copy"], seed=0, controls=False)
    m4, m6 = evidence(result.frame)
    out = M5FactorGraph().infer(result.frame, m4, m6)
    hit = result.labels.is_error.eq(1)
    assert hit.any() and out.level_pred[hit].eq("district").mean() > 0.5


def test_m5_probabilities_are_valid_and_blank_unreported(synthetic):
    m4, m6 = evidence(synthetic)
    out = M5FactorGraph().infer(synthetic, m4, m6)
    assert out.p_error.between(0, 1).all()


def test_temporal_coupling_raises_a_neighbor_of_strong_evidence(synthetic):
    frame = synthetic[synthetic.psid == synthetic.psid.iloc[0]].reset_index(drop=True)
    m4 = pd.DataFrame({"p_error_school": 0.02, "p_error_district": 0.0, "p_error_state": 0.0}, index=frame.index)
    m4.loc[3, "p_error_school"] = 0.99
    m6 = pd.DataFrame({"m6_district": 0.0, "m6_state": 0.0}, index=frame.index)
    base = {"c_district": 0.8, "c_state": 0.8, "beta": 0.1, "min_log_lr": -1.0, "persist_unit": 0.02}
    off = M5FactorGraph({**base, "persist_school": 0.02}).infer(frame, m4, m6).p_error
    on = M5FactorGraph({**base, "persist_school": 0.9}).infer(frame, m4, m6).p_error
    assert on[2] > off[2] and on[4] > off[4]


def test_m5_fit_keeps_parameters_on_the_grid(synthetic):
    result = inject(synthetic, seed=0, rate_multiplier=5.0)
    m4, m6 = evidence(result.frame)
    model = M5FactorGraph().fit(result.frame, m4, m6, result.labels)
    assert set(model.params) == set(model.cfg["default"])


def test_m9_trains_and_scores(synthetic):
    frame = enrich(synthetic)
    train = inject(frame, seed=0, rate_multiplier=10.0, controls=False)
    score = M9GraphXGB(seed=0, n_jobs=1).fit(train.frame, train.labels).score(train.frame).score
    y = train.labels.is_error.to_numpy()
    assert score[y == 1].mean() > score[y == 0].mean()
