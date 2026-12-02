import json

import pandas as pd

from src.eval.output import ID_COLS, probability_columns
from src.pipeline import run


def test_smoke_runs_end_to_end(tmp_path):
    manifest = run("smoke", out_dir=tmp_path)
    assert manifest["districts"] == 40 and manifest["last_data_year"] == 2023
    out = pd.read_parquet(tmp_path / "school_year_scores.parquet")
    assert {*ID_COLS, *probability_columns(), "score_m1", "evidence"} <= set(out.columns)
    assert out.score_m1.notna().eq(out.scorable).all()
    assert out.p_error.isna().all(), "p_error stays empty until calibration exists"
    assert not out.duplicated(["psid", "year"]).any()
    assert json.loads((tmp_path / "manifest.json").read_text())["calibrated"] is False
    for level in ("district", "state", "county", "state_charter_sector"):
        table = pd.read_parquet(tmp_path / f"{level}_year_scores.parquet")
        assert len(table) and "n_flagged" in table


def test_benchmark_compares_methods_on_smoke(tmp_path):
    from src.eval.benchmark import run_benchmark

    table = run_benchmark("smoke", out_dir=tmp_path, report=False)
    assert {"m1", "m2", "m2_esd", "m2_pelt", "m3", "m3_loto"} <= set(table.columns)
    assert "macro_design" in table.index and "macro_design_no_cep" in table.index
    assert (tmp_path / "benchmark.csv").exists()
