import numpy as np
import pandas as pd

from src.data.frac import attach_frac
from src.data.structural import add_structural


def school_frame(n, **overrides):
    base = {"psid": [f"p{i}" for i in range(n)], "ncessch": [f"n{i}" for i in range(n)], "fips": [10] * n,
            "year": [2018] * n, "enrollment": [100.0] * n, "frl_rate": [0.5] * n, "lunch_program": [1.0] * n,
            "frac_trusted": [False] * n, "frac_listed": [False] * n, "frac_cep": [np.nan] * n}
    base.update(overrides)
    return pd.DataFrame(base)


def frac_row(ncessch="n0", tier="name+lea", cep=1.0, enrollment=100.0, needs_review=False, isp=0.5):
    return {"ncessch": ncessch, "year": 2018, "frac_enrollment": enrollment, "frac_isp": isp, "frac_cep": cep,
            "frac_tier": tier, "frac_p_match": 0.99, "needs_review": needs_review,
            "same_name_conflict": False, "lea_likely_nonpublic": False}


def attached(**kwargs):
    d = pd.DataFrame({"ncessch": ["n0"], "year": [2018], "enrollment": [100.0]})
    return attach_frac(d, pd.DataFrame([frac_row(**kwargs)])).iloc[0]


def test_trusted_match():
    assert attached().frac_trusted


def test_needs_review_is_untrusted():
    assert not attached(needs_review=True).frac_trusted


def test_inferred_tier_is_untrusted():
    assert not attached(tier="panel_fill").frac_trusted


def test_enrollment_mismatch_is_untrusted():
    assert not attached(enrollment=350.0).frac_trusted


def test_invalid_isp_is_dropped():
    assert pd.isna(attached(isp=3.4).frac_isp)


def test_unlisted_school_is_not_trusted():
    d = pd.DataFrame({"ncessch": ["other"], "year": [2018], "enrollment": [100.0]})
    row = attach_frac(d, pd.DataFrame([frac_row()])).iloc[0]
    assert not row.frac_listed and not row.frac_trusted and pd.isna(row.frac_cep)


def status(**overrides):
    return add_structural(school_frame(1, **overrides)).iloc[0]


def test_trusted_frac_yes_fills_unknown_ccd():
    r = status(lunch_program=[np.nan], frac_trusted=[True], frac_listed=[True], frac_cep=[1.0], year=[2015])
    assert r.cep_status == "cep" and r.cep_source == "frac"


def test_blank_frac_answer_is_not_a_no():
    r = status(lunch_program=[np.nan], frac_trusted=[True], frac_listed=[True], frac_cep=[np.nan], year=[2015])
    assert r.cep_status == "unknown" and r.cep_source == "none"


def test_explicit_frac_no_fills_unknown_ccd():
    r = status(lunch_program=[np.nan], frac_trusted=[True], frac_listed=[True], frac_cep=[0.0])
    assert r.cep_status == "not_cep"


def test_untrusted_frac_yes_only_keeps_record_out_of_base():
    r = status(lunch_program=[np.nan], frac_listed=[True], frac_cep=[1.0])
    assert r.cep_status == "unknown" and r.cep_possible


def test_ccd_yes_stands_against_frac_no():
    r = status(lunch_program=[2.0], frac_trusted=[True], frac_listed=[True], frac_cep=[0.0])
    assert r.cep_status == "cep" and r.cep_source == "conflict"


def test_frac_yes_against_ccd_no_stays_open():
    r = status(lunch_program=[1.0], frac_trusted=[True], frac_listed=[True], frac_cep=[1.0])
    assert r.cep_status == "unknown" and r.cep_source == "conflict" and r.cep_possible


def test_ccd_no_is_disregarded_when_ccd_collapses_that_state_year():
    n = 40
    d = add_structural(school_frame(n, frac_trusted=[True] * n, frac_listed=[True] * n, frac_cep=[1.0] * n))
    assert d.ccd_lunch_unreliable.all() and d.cep_status.eq("cep").all() and d.cep_source.eq("frac").all()
