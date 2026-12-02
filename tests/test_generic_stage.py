from src.eval.generic_stage import evaluate, generic_scores, summarize, type_groups
from src.inject import design_types, inject, locked_types
from src.models.m1_rules import M1Rules
from src.models.m2_series import M2Series
from src.models.m6_lockstep import M6Lockstep


def test_type_groups_cover_every_type_once():
    groups = type_groups()
    assert sorted(groups["unit"] + groups["school"]) == sorted(set(design_types()) | set(locked_types()))


def test_generic_stage_evaluates_locked_types_without_labels(synthetic):
    types = type_groups()["school"]
    result = inject(synthetic, types=types, seed=1, rate_multiplier=5, allow_locked=True)
    scores = generic_scores(result.frame, methods=(M1Rules, M2Series, M6Lockstep))
    assert set(scores) == {"m1", "m2", "m6", "rank_mean"}
    table = evaluate(scores, result.labels)
    assert {"auprc", "recall_fpr@1%", "recall@5%", "event_hit", "event_flag_share"} <= set(table.columns)
    assert set(table.type) >= {t for t in types if t in locked_types()} - {"carry_forward"}
    summary = summarize(table.assign(group="school", draw=0))
    found = set(summary.index.get_level_values("type"))
    assert {"macro_locked", "macro_locked_school", "macro_design"} <= found
    assert summary.loc[("macro_locked", "rank_mean"), "auprc"] <= 1.0
