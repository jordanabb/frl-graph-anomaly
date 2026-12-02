"""Metrics harness (Section 7). Scores and labels are row-aligned arrays or series."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from src.inject import design_types

UNSCORED = -1e12  # ranks records a method cannot score below all others


def eval_mask(labels: pd.DataFrame) -> np.ndarray:
    """Records with trustworthy labels: injected errors and the clean negatives."""
    keep = labels.is_error.eq(1) | labels.in_clean_base
    return (keep & labels.scorable & ~labels["ignore"]).to_numpy(bool)


def recall_at_top(score: np.ndarray, positive: np.ndarray, frac: float = 0.01) -> float:
    if not positive.any():
        return np.nan
    k = max(1, int(np.ceil(frac * len(score))))
    top = np.zeros(len(score), bool)
    top[np.argsort(-score, kind="stable")[:k]] = True
    return float(top[positive].mean())


def negative_threshold(score, labels: pd.DataFrame, fpr: float = 0.01) -> float:
    """Score above which `fpr` of clean, uncorrupted records fall.

    Unlike a top-k cut, this does not depend on how many errors were injected.
    """
    clean = eval_mask(labels) & labels.is_error.eq(0).to_numpy() & ~labels.control.to_numpy(bool)
    values = np.nan_to_num(np.asarray(score, float)[clean], nan=UNSCORED)
    return float(np.quantile(values, 1 - fpr)) if len(values) else np.inf


def _recall_above(score, positive: np.ndarray, threshold: float) -> float:
    return float((np.nan_to_num(score, nan=UNSCORED)[positive] > threshold).mean()) if positive.any() else np.nan


def evaluate_types(score, labels: pd.DataFrame, frac: float = 0.01) -> pd.DataFrame:
    """Per-type AUPRC and recall, each type against the negatives only, plus macro rows.

    The macro is reported with and without CEP (D1), so easy CEP cases cannot lift it.
    """
    m = eval_mask(labels)
    raw = np.asarray(score, float)
    s = np.nan_to_num(raw[m], nan=UNSCORED)
    y = labels.is_error.to_numpy()[m]
    types = labels.type.fillna("").to_numpy(dtype=object)[m]
    threshold = negative_threshold(score, labels, frac)
    top, fpr = f"recall@{frac:.0%}", f"recall_fpr@{frac:.0%}"
    rows = []
    for t in sorted(set(types[y == 1])):
        pos = (types == t) & (y == 1)
        use = pos | (y == 0)
        rows.append({"type": t, "n_pos": int(pos.sum()),
                     "auprc": average_precision_score(pos[use], s[use]),
                     top: recall_at_top(s[use], pos[use], frac),
                     fpr: _recall_above(s, pos, threshold)})
    out = pd.DataFrame(rows, columns=["type", "n_pos", "auprc", top, fpr]).set_index("type")
    design = out[out.index.isin(design_types())]
    summary = {"macro_design": design, "macro_design_no_cep": design.drop(index="cep_ceiling", errors="ignore")}
    for name, part in summary.items():
        out.loc[name] = [int(part.n_pos.sum()), *part.iloc[:, 1:].mean()]
    return out


def _slices(score, labels: pd.DataFrame, fpr: float, column: str, groups: dict[str, np.ndarray]) -> pd.DataFrame:
    threshold = negative_threshold(score, labels, fpr)
    m = eval_mask(labels)
    positive = labels.is_error.eq(1).to_numpy() & m
    return pd.DataFrame([{column: k, "n_pos": int((positive & g).sum()),
                          "recall": _recall_above(np.asarray(score, float), positive & g, threshold)}
                         for k, g in groups.items()], columns=[column, "n_pos", "recall"])


def recall_by_magnitude(score, labels: pd.DataFrame, fpr: float = 0.01, edges=(0.0, 0.1, 0.2, 0.4, 1.01)) -> pd.DataFrame:
    size = labels.magnitude.abs().to_numpy()
    groups = {f"[{lo}, {hi})": (size >= lo) & (size < hi) for lo, hi in zip(edges[:-1], edges[1:])}
    return _slices(score, labels, fpr, "magnitude", groups)


def recall_by_position(score, labels: pd.DataFrame, fpr: float = 0.01) -> pd.DataFrame:
    """Recall by position within a run, for errors that span years."""
    position = labels.run_pos.to_numpy()
    return _slices(score, labels, fpr, "position", {int(p): position == p for p in sorted(set(position[position >= 0]))})


def edge_year_report(score, labels: pd.DataFrame, first_year: int, last_year: int, fpr: float = 0.01) -> pd.DataFrame:
    """Recall for edge years and interior years, reported separately (Section 3)."""
    year = labels.year.to_numpy()
    groups = {"first": year == first_year, "last": year == last_year,
              "interior": (year != first_year) & (year != last_year)}
    return _slices(score, labels, fpr, "years", groups)


def calibration(prob, y, bins: int = 15) -> dict:
    prob, y = np.asarray(prob, float), np.asarray(y, int)
    cut = np.clip(np.digitize(prob, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    ece = sum((cut == b).mean() * abs(prob[cut == b].mean() - y[cut == b].mean()) for b in range(bins) if (cut == b).any())
    return {"ece": float(ece), "brier": float(brier_score_loss(y, prob))}


def cep_threshold_separation(score, labels: pd.DataFrame) -> float:
    """AUPRC for inflation of at least 10 points against smaller inflation (D1)."""
    types = labels.type.fillna("").to_numpy(dtype=object)
    use = np.isin(types, ["cep_ceiling", "cep_under_10"]) & labels.scorable.to_numpy(bool) & ~labels["ignore"].to_numpy(bool)
    y = types[use] == "cep_ceiling"
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    return float(average_precision_score(y, np.nan_to_num(np.asarray(score, float)[use], nan=UNSCORED)))


def level_attribution(predicted, labels: pd.DataFrame) -> float:
    """Share of injected errors assigned to their originating level."""
    use = labels.is_error.eq(1).to_numpy()
    if not use.any():
        return np.nan
    return float((np.asarray(predicted, dtype=object)[use] == labels.level.to_numpy(dtype=object)[use]).mean())


def false_flag_rate(score, frame: pd.DataFrame, labels: pd.DataFrame, flag_cols: list[str], fpr: float = 0.01) -> pd.DataFrame:
    """Flag rate on uncorrupted records, at the threshold set on clean records.

    Clean records are smooth by construction, so real changes appear only among the
    other reported records. Those are included here even though they are unlabeled.
    """
    threshold = negative_threshold(score, labels, fpr)
    flagged = np.nan_to_num(np.asarray(score, float), nan=UNSCORED) > threshold
    real = labels.scorable.to_numpy(bool) & labels.type.fillna("").eq("").to_numpy()
    clean = real & labels.in_clean_base.to_numpy(bool)
    groups = {"clean records": clean, "all reported records": real, "reported, outside clean base": real & ~clean}
    groups.update({col: real & frame[col].to_numpy(bool) for col in flag_cols})
    return pd.DataFrame([{"group": k, "n": int(g.sum()), "flag_rate": float(flagged[g].mean()) if g.any() else np.nan}
                         for k, g in groups.items()])


def control_flag_rate(score, labels: pd.DataFrame, fpr: float = 0.01) -> pd.DataFrame:
    """FRL specificity: flag rate on negative controls, comparable across methods.

    Near `fpr` is ideal. A rank or raw score change is not comparable, because
    methods whose scores bunch near zero reorder at random under tiny changes.
    """
    threshold = negative_threshold(score, labels, fpr)
    flagged = np.nan_to_num(np.asarray(score, float), nan=UNSCORED) > threshold
    types = labels.type.fillna("").to_numpy(dtype=object)
    control = labels.control.to_numpy(bool)
    return pd.DataFrame([{"control": t, "n": int((control & (types == t)).sum()), "flag_rate": float(flagged[control & (types == t)].mean())}
                         for t in sorted(set(types[control]))], columns=["control", "n", "flag_rate"])


def cluster_bootstrap_ci(values: pd.Series, clusters, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple:
    """Interval for a mean resampling whole clusters (state-years, Section 7)."""
    frame = pd.DataFrame({"v": np.asarray(values, float), "c": np.asarray(clusters)})
    groups = frame.groupby("c").v.agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(seed)
    means = [groups[d, 0].sum() / groups[d, 1].sum() for d in rng.integers(0, len(groups), (n_boot, len(groups)))]
    return tuple(np.quantile(means, [alpha / 2, 1 - alpha / 2]))
