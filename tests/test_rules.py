import pandas as pd

from src.data.rules import compute_rules
from src.models.m1_rules import M1Rules
from tests.conftest import make_panel


def test_rate_above_one_fires():
    r = compute_rules(make_panel(frl=[120.0, 50.0], enrollment=[100.0, 100.0], free=[100.0, 40.0], reduced=[20.0, 10.0]))
    assert r.rate_gt_1.tolist() == [True, False]


def test_parts_mismatch_allows_rounding():
    r = compute_rules(make_panel(free=[40.0, 30.0], reduced=[11.0, 10.0]))
    assert r.parts_mismatch.tolist() == [False, True]


def test_negative_other_code_fires_but_missing_codes_do_not():
    r = compute_rules(make_panel(frl_status=["negative_other", "missing"]))
    assert r.negative_count.tolist() == [True, False]


def test_state_all_zero_and_mass():
    n = 20
    p = make_panel(psid=[f"s{i}" for i in range(n)], leaid=[f"L{i}" for i in range(n)], frl=[0.0] * n,
                   free=[0.0] * n, reduced=[0.0] * n, fips=[10] * n, state=["DE"] * n, year=[2010] * n,
                   enrollment=[100.0] * n, frl_status=["reported"] * n, free_status=["reported"] * n,
                   reduced_status=["reported"] * n, scorable=[True] * n)
    r = compute_rules(p)
    assert r.state_all_zero.all() and r.state_zero_mass.all()


def test_district_identical_needs_three_schools():
    three = make_panel(psid=["a", "b", "c"], leaid=["L"] * 3, fips=[10] * 3, state=["DE"] * 3, year=[2010] * 3,
                       enrollment=[100.0, 200.0, 300.0], frl=[50.0, 100.0, 150.0], free=[50.0, 100.0, 150.0],
                       reduced=[0.0] * 3, frl_status=["reported"] * 3, free_status=["reported"] * 3,
                       reduced_status=["reported"] * 3, scorable=[True] * 3)
    assert compute_rules(three).district_identical.all()
    assert not compute_rules(three.iloc[:2]).district_identical.any()


def test_m1_scores_highest_rule_and_skips_unscorable():
    # Six other schools keep the state-year's zero share below the mass threshold.
    n = 9
    p = make_panel(frl=[120.0, 0.0, 50.0] + [50.0] * 6, enrollment=[100.0] * n, free=[120.0, 0.0, 40.0] + [40.0] * 6,
                   reduced=[0.0, 0.0, 10.0] + [10.0] * 6, psid=[f"s{i}" for i in range(n)],
                   leaid=[f"L{i}" for i in range(n)], fips=[10] * n, state=["DE"] * n, year=[2010] * n,
                   frl_status=["reported"] * n, free_status=["reported"] * n, reduced_status=["reported"] * n,
                   scorable=[True, True, False] + [True] * 6)
    res = M1Rules().score(p)
    assert res.score.iloc[0] == 1.0 and res.score.iloc[1] == 0.5
    assert pd.isna(res.score.iloc[2])
    assert "rate_gt_1" in res.evidence.iloc[0]
