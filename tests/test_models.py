import numpy as np
import pandas as pd

from src.features.relational import MASKED_COLUMNS, relational_features
from src.inject import inject
from src.models.m2_series import M2ESD, M2PELT, M2Series, esd_scores, pelt_scores
from src.models.m3_xgb import M3XGB, training_rows


def test_esd_flags_a_single_spike():
    x = np.array([.5, .51, .49, .5, .95, .5, .52, .48, .5, .51])
    score = esd_scores(x, 0.3, 0.05)
    assert score.argmax() == 4 and score[4] > 1 and (np.delete(score, 4) < 1).all()


def test_esd_handles_constant_series():
    assert (esd_scores(np.full(8, 0.5), 0.3, 0.05) == 0).all()


def test_pelt_scores_the_minority_regime():
    x = np.array([.5, .51, .49, .5, .52, .5, .49, .51, .8, .81, .79, .8])
    score = pelt_scores(x, 2, 3.0, 0.01)
    assert (score[:8] == 0).all() and (score[8:] > 5).all()


def test_short_series_and_unreported_values_get_no_m2_score(synthetic):
    frame = synthetic.copy()
    short = frame.psid == frame.psid.iloc[0]
    frame = frame[~(short & (frame.year > 2013))].reset_index(drop=True)
    frame.loc[frame.psid == frame.psid.iloc[100], "scorable"] = frame.psid == frame.psid.iloc[100]
    score = M2Series().score(frame).score
    assert score[frame.psid == frame.psid.iloc[0]].isna().all()
    unreported = frame.index[10]
    frame2 = frame.copy()
    frame2.loc[unreported, "scorable"] = False
    assert np.isnan(M2ESD().score(frame2).score[unreported])


def test_m2_uses_no_other_units(synthetic):
    """M2 is the reference for no cross-unit information."""
    target = synthetic[synthetic.psid == synthetic.psid.iloc[0]]
    alone = M2ESD().score(target).score
    other = synthetic.copy()
    other.loc[other.psid != synthetic.psid.iloc[0], "frl_rate"] = 0.99
    together = M2ESD().score(other).score.loc[target.index]
    assert np.allclose(alone.to_numpy(float), together.to_numpy(float))


def test_m2_pelt_finds_an_injected_break(synthetic):
    frame = synthetic.copy()
    psid = frame.psid.iloc[0]
    frame.loc[(frame.psid == psid) & (frame.year >= 2015), "frl_rate"] += 0.25
    score = M2PELT().score(frame).score[frame.psid == psid]
    late = frame.year[score.index] >= 2015
    assert score[late].min() > score[~late].max()


def test_relational_features_mask_the_target(synthetic):
    i = synthetic.index[37]
    before = relational_features(synthetic).loc[[i], MASKED_COLUMNS]
    changed = synthetic.copy()
    changed.loc[i, "frl_rate"] = 0.99
    changed.loc[i, "frl"] = 0.99 * changed.loc[i, "enrollment"]
    after = relational_features(changed).loc[[i], MASKED_COLUMNS]
    np.testing.assert_allclose(before.to_numpy(float), after.to_numpy(float), rtol=1e-4, atol=1e-4, err_msg="target leaked")


def test_features_mask_the_target_on_real_data(small_bundle):
    panel = small_bundle.schools
    i = panel.index[panel.scorable][1000]
    before = relational_features(panel).loc[[i], MASKED_COLUMNS]
    changed = panel.copy()
    changed.loc[i, "frl_rate"] = 0.99
    changed.loc[i, "frl"] = 0.99 * changed.loc[i, "enrollment"]
    after = relational_features(changed).loc[[i], MASKED_COLUMNS]
    np.testing.assert_allclose(before.to_numpy(float), after.to_numpy(float), rtol=1e-4, atol=1e-4)


def test_own_trend_is_a_leave_one_out_line():
    years = np.arange(2010, 2016)
    frame = pd.DataFrame({"psid": "a", "year": years, "frl_rate": 0.1 + 0.02 * (years - 2010), "scorable": True})
    from src.features.relational import _own_history
    frame.loc[2, "frl_rate"] = 0.9
    out = _own_history(frame)
    assert np.isclose(out.own_trend[2], 0.14)


def test_features_exclude_label_and_screen_columns(synthetic):
    columns = set(relational_features(synthetic).columns)
    assert not columns & {"clean_base", "cep_possible", "is_error", "fold"}


def test_training_rows_add_one_sided_records(synthetic):
    result = inject(synthetic, seed=0, rate_multiplier=5.0)
    plain, _ = training_rows(result.frame, result.labels, 0, 0)
    extended, y = training_rows(result.frame, result.labels, 0, 2)
    assert len(extended) > len(plain) and len(extended) == len(y)
    edge = extended.iloc[len(plain):]
    assert edge.own_next.isna().any() and edge.own_prev.isna().any()


def test_m3_learns_and_leaves_unscorable_blank(synthetic):
    train = inject(synthetic, seed=0, rate_multiplier=10.0, controls=False)
    model = M3XGB(seed=0, n_jobs=1).fit(train.frame, train.labels)
    test = inject(synthetic, seed=1, rate_multiplier=10.0, controls=False)
    frame = test.frame.copy()
    frame.loc[frame.index[3], "scorable"] = False
    score = model.score(frame).score
    assert np.isnan(score.iloc[3])
    y = test.labels.is_error.to_numpy()
    use = ~np.isnan(score.to_numpy(float))
    assert score[use][y[use] == 1].mean() > score[use][y[use] == 0].mean()
