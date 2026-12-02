import numpy as np
import pandas as pd

from src.eval import metrics as M


def labels_frame(n=200, n_pos=20, type_="level_break"):
    y = np.array([1] * n_pos + [0] * (n - n_pos))
    return pd.DataFrame({
        "is_error": y, "in_clean_base": True, "scorable": True, "ignore": False,
        "type": pd.Series([type_] * n_pos + [""] * (n - n_pos), dtype="string"),
        "level": pd.Series(["school"] * n_pos + [""] * (n - n_pos), dtype="string"),
        "magnitude": [0.3] * n_pos + [np.nan] * (n - n_pos), "run_pos": [0] * n_pos + [-1] * (n - n_pos),
        "year": [2012] * n,
    })


def test_perfect_score_gets_full_auprc_and_macro():
    labels = labels_frame().assign(control=False)
    table = M.evaluate_types(labels.is_error.to_numpy(float), labels, frac=0.1)
    assert table.loc["level_break", "auprc"] == 1.0
    assert table.loc["macro_design", "auprc"] == 1.0


def test_macro_without_cep_drops_only_cep():
    a, b = labels_frame(n=100, n_pos=10), labels_frame(n=100, n_pos=10, type_="cep_ceiling")
    labels = pd.concat([a, b], ignore_index=True).assign(control=False)
    score = np.where(labels.type == "cep_ceiling", 1.0, 0.0)
    table = M.evaluate_types(score, labels)
    assert table.loc["macro_design", "n_pos"] == 20 and table.loc["macro_design_no_cep", "n_pos"] == 10


def test_unclean_uninjected_records_are_not_negatives():
    labels = labels_frame()
    labels.loc[50, "in_clean_base"] = False
    assert not M.eval_mask(labels)[50]


def test_ignored_records_leave_metrics():
    labels = labels_frame()
    labels.loc[0, "ignore"] = True
    assert not M.eval_mask(labels)[0]


def test_recall_by_magnitude_bins_positives():
    labels = labels_frame().assign(control=False)
    table = M.recall_by_magnitude(labels.is_error.to_numpy(float), labels)
    assert table.loc[table.magnitude == "[0.2, 0.4)", "n_pos"].iloc[0] == 20


def test_edge_year_groups_are_separate():
    labels = labels_frame().assign(control=False)
    labels.loc[:9, "year"] = 2008
    table = M.edge_year_report(labels.is_error.to_numpy(float), labels, 2008, 2023).set_index("years")
    assert table.loc["first", "n_pos"] == 10 and table.loc["interior", "n_pos"] == 10


def test_cep_threshold_separation():
    labels = pd.DataFrame({"type": pd.Series(["cep_ceiling"] * 3 + ["cep_under_10"] * 3, dtype="string"),
                           "scorable": True, "ignore": False})
    assert M.cep_threshold_separation([1, 1, 1, 0, 0, 0], labels) == 1.0


def test_calibration_of_perfect_probabilities():
    assert M.calibration([0.0, 1.0], [0, 1])["brier"] == 0


def test_level_attribution():
    labels = pd.DataFrame({"is_error": [1, 1, 0], "level": pd.Series(["school", "state", ""], dtype="string")})
    assert M.level_attribution(["school", "district", "x"], labels) == 0.5


def real_labels(n=200):
    return pd.DataFrame({"is_error": 0, "in_clean_base": True, "scorable": True, "ignore": False, "control": False,
                         "type": pd.Series([""] * n, dtype="string")})


def test_negative_threshold_ignores_injected_errors():
    labels = labels_frame(n=200, n_pos=100).assign(control=False)
    score = np.r_[np.full(100, 9.0), np.linspace(0, 1, 100)]
    assert M.negative_threshold(score, labels, 0.01) < 1.0


def test_false_flags_cover_records_outside_the_clean_base():
    labels = real_labels(4)
    labels.loc[3, "in_clean_base"] = False
    frame = pd.DataFrame({"ev_open": [True, False, False, True]})
    table = M.false_flag_rate([0.0, 0.0, 0.0, 5.0], frame, labels, ["ev_open"]).set_index("group")
    assert table.loc["reported, outside clean base", "flag_rate"] == 1.0
    assert table.loc["clean records", "flag_rate"] == 0.0
    assert table.loc["ev_open", "flag_rate"] == 0.5


def test_control_flag_rate_by_type():
    labels = real_labels(4)
    labels["control"] = [True, True, False, False]
    labels["type"] = pd.Series(["ctrl_race", "ctrl_race", "", ""], dtype="string")
    table = M.control_flag_rate([9.0, 0.0, 0.0, 0.0], labels).set_index("control")
    assert table.loc["ctrl_race", "flag_rate"] == 0.5


def test_recall_at_false_flag_rate_is_independent_of_injected_share():
    a = labels_frame(n=300, n_pos=20).assign(control=False)
    b = labels_frame(n=300, n_pos=200).assign(control=False)
    sa = np.r_[np.full(20, 5.0), np.linspace(0, 1, 280)]
    sb = np.r_[np.full(200, 5.0), np.linspace(0, 1, 100)]
    col = "recall_fpr@1%"
    assert M.evaluate_types(sa, a).loc["level_break", col] == M.evaluate_types(sb, b).loc["level_break", col] == 1.0


def test_cluster_bootstrap_interval_contains_mean():
    low, high = M.cluster_bootstrap_ci([0, 0, 1, 1], ["a", "a", "b", "b"], n_boot=200)
    assert low <= 0.5 <= high
