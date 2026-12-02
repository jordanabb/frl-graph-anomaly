import numpy as np

from src.features.type_features import type_features
from src.inject import inject, known_types
from src.models.m13_experts import NONE, M13Experts, class_target


def test_type_features_do_not_move_other_schools(synthetic):
    """Changing one school's value leaves school-level features of other districts unchanged."""
    before = type_features(synthetic)
    changed = synthetic.copy()
    i = changed.index[0]
    changed.loc[i, "frl"] = 0.0
    changed.loc[i, "frl_rate"] = 0.0
    after = type_features(changed)
    other = changed.leaid != changed.leaid[i]
    columns = ["frl_same_as_prev", "reduced_share", "swap_gain", "on_any_grid"]
    assert np.allclose(before.loc[other, columns].fillna(-9), after.loc[other, columns].fillna(-9))


def test_carry_forward_and_reduced_features_fire(synthetic):
    result = inject(synthetic, types=["carry_forward", "reduced_dropped"], seed=3, rate_multiplier=10, controls=False)
    f, kind = type_features(result.frame), result.labels.type.fillna("").to_numpy()
    assert f.frl_same_as_prev[kind == "carry_forward"].mean() > 0.5 > f.frl_same_as_prev[kind == ""].mean()
    assert f.reduced_zero_unusual[kind == "reduced_dropped"].mean() == 1.0


def test_m13_names_types_and_scores_one_minus_none(synthetic):
    types = ["one_year_shock", "scale_error", "reduced_dropped"]
    train = inject(synthetic, types=types, seed=1, rate_multiplier=40)
    model = M13Experts(seed=0).fit(train.frame, train.labels)
    assert model.classes[0] == NONE and set(model.classes[1:]) <= set(known_types())
    test = inject(synthetic, types=types, seed=2, rate_multiplier=40)
    result = model.score(test.frame)
    assert np.allclose(result.score.dropna(), 1 - model.posteriors[NONE][result.score.notna()])
    target = class_target(test.labels)
    scale = target == "scale_error"
    assert result.score[scale].mean() > result.score[target == NONE].mean()


def test_binary_type_feature_model_and_stacks(synthetic):
    import pandas as pd
    from src.models.m13_experts import M3TypeFeatures
    from src.models.stack import StackLogit, rank_max, rank_mean

    types = ["one_year_shock", "scale_error", "carry_forward"]
    train = inject(synthetic, types=types, seed=1, rate_multiplier=40)
    test = inject(synthetic, types=types, seed=2, rate_multiplier=40)
    model = M3TypeFeatures(seed=0).fit(train.frame, train.labels)
    scores = {"a": model.score(test.frame).score, "b": model.score(test.frame).score.rank(pct=True) * 0.5}
    assert rank_max(scores, ["a", "b"]).between(0, 1).all() and rank_mean(scores, ["a", "b"]).notna().any()
    stacked = StackLogit(["a", "b"]).fit(scores, test.labels).score(scores, test.frame.index)
    error = test.labels.is_error.eq(1).to_numpy()
    assert stacked[error].mean() > stacked[~error].mean()
