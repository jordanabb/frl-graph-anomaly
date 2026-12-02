import pytest

from src.data.panel import build_panel


@pytest.fixture(scope="session")
def small_bundle():
    """A real panel from the two smallest study states with different gaps."""
    return build_panel(["DE", "WV"])


def make_panel(**overrides):
    """A minimal two-school panel for rule tests."""
    import pandas as pd

    n = max((len(v) for v in overrides.values() if isinstance(v, list)), default=2)
    base = {
        "psid": [f"s{i}" for i in range(n)], "leaid": ["L1"] * n, "fips": [10] * n,
        "state": ["DE"] * n, "year": [2010] * n, "enrollment": [100.0] * n, "frl": [50.0] * n,
        "free": [40.0] * n, "reduced": [10.0] * n, "frl_status": ["reported"] * n,
        "free_status": ["reported"] * n, "reduced_status": ["reported"] * n, "scorable": [True] * n,
    }
    base.update(overrides)
    frame = pd.DataFrame(base)
    frame["frl_rate"] = frame.frl / frame.enrollment
    return frame


@pytest.fixture
def synthetic():
    """Three states, six districts each, five schools, eight clean years."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    rows = []
    for s, fips in enumerate((10, 54, 35)):
        for lea in range(6):
            leaid = f"{fips:02d}{lea:05d}"
            level = rng.uniform(0.3, 0.75)
            for sch in range(5):
                psid = f"{leaid}{sch:05d}"
                base = np.clip(level + rng.normal(0, 0.08), 0.2, 0.8)
                for year in range(2010, 2018):
                    enrollment = float(rng.integers(200, 800))
                    frl = float(round(enrollment * np.clip(base + rng.normal(0, 0.015), 0.05, 0.85)))
                    reduced = float(round(frl * 0.2))
                    rows.append({
                        "psid": psid, "ncessch": psid, "leaid": leaid, "home_leaid": leaid, "fips": fips,
                        "year": year, "state": {10: "DE", 54: "WV", 35: "NM"}[fips], "enrollment": enrollment,
                        "frl": frl, "free": frl - reduced, "reduced": reduced, "frl_rate": frl / enrollment,
                        "frl_status": "reported", "free_status": "reported", "reduced_status": "reported",
                        "scorable": True, "clean_base": True, "cep_possible": False, "cep_status": "not_cep",
                        "lunch_program": 1.0, "school_level": 1.0, "charter": float(sch == 0), "county_code": float(fips * 1000 + lea % 2),
                        "race_white": 100.0, "race_black": 50.0,
                    })
    return pd.DataFrame(rows)
