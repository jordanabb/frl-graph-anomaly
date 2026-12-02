"""M5: hierarchical factor graph over schools, districts, and states (Section 5).

Each record is wrong through its own error, its district-year's, or its state-year's
(noisy-OR). Evidence comes from M4 and M6. Inference is loopy belief propagation in
log-odds, with damping. Temporal factors link adjacent years in both directions, so
the years of a persistent error reinforce each other. A district error explains its
schools' residuals, so the error is assigned to the district and not to many schools.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.config import load_config
from src.eval.metrics import evaluate_types
from src.inject import design_types
from src.levels import unit_ids

MAX_LOGIT = 15.0


def _chain_message(cavity: np.ndarray, persistence: float, base_rate: float) -> np.ndarray:
    """Log-odds a neighboring year sends through a persistence factor.

    An error continues with probability `persistence`; otherwise a year is wrong
    only at the base rate. A year that looks fine says nothing, so the message is
    zero, and a suspect year raises its neighbors. An agreement factor would instead
    let ordinary years pull every record back toward the prior. Only a year more
    likely wrong than right passes suspicion on, which stops mild doubt from
    cascading along a school's or state's whole series.
    """
    q = np.maximum(2 * expit(cavity) - 1, 0.0)
    wrong = q * persistence + (1 - q) * base_rate
    right = q * (1 - persistence) + (1 - q) * (1 - base_rate)
    return np.log(np.maximum(wrong, 1e-12) / np.maximum(right, 1e-12)) - logit(base_rate)


def _neighbors(keys: pd.Series, years: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position of the same entity's adjacent year, -1 when absent."""
    lookup = {(k, y): i for i, (k, y) in enumerate(zip(keys.to_numpy(), years))}
    earlier = np.fromiter((lookup.get((k, y - 1), -1) for k, y in zip(keys.to_numpy(), years)), int, len(keys))
    later = np.fromiter((lookup.get((k, y + 1), -1) for k, y in zip(keys.to_numpy(), years)), int, len(keys))
    return earlier, later


def _pass_along(total, forward, backward, earlier, later, persistence, base_rate, damping):
    """One sweep of chain messages. Messages exclude what the recipient sent."""
    new_forward, new_backward = forward * damping, backward * damping
    has_later = later >= 0
    new_forward[later[has_later]] += (1 - damping) * _chain_message(total[has_later] - backward[has_later], persistence, base_rate)
    has_earlier = earlier >= 0
    new_backward[earlier[has_earlier]] += (1 - damping) * _chain_message(total[has_earlier] - forward[has_earlier], persistence, base_rate)
    return new_forward, new_backward


class M5FactorGraph:
    name = "m5"

    def __init__(self, params: dict | None = None):
        self.cfg = load_config("models")["m5"]
        self.params = dict(self.cfg["default"] if params is None else params)

    def _structure(self, panel: pd.DataFrame) -> dict:
        districts = unit_ids(panel, ["leaid"])
        states = unit_ids(panel, ["fips"])
        d_table = panel.assign(_u=districts).groupby("_u").agg(key=("leaid", "first"), year=("year", "first"))
        s_table = panel.assign(_u=states).groupby("_u").agg(key=("fips", "first"), year=("year", "first"))
        return {
            "school": _neighbors(panel.psid, panel.year.to_numpy()),
            "district": _neighbors(d_table.key, d_table.year.to_numpy()),
            "state": _neighbors(s_table.key, s_table.year.to_numpy()),
            "districts": districts, "states": states, "n_district": len(d_table), "n_state": len(s_table),
        }

    def _unit_evidence(self, m4: pd.DataFrame, m6: pd.DataFrame, units: np.ndarray, count: int, level: str) -> np.ndarray:
        low, high = self.cfg["evidence_clip"]
        evidence = np.maximum(m4[f"p_error_{level}"].to_numpy(float), m6[f"m6_{level}"].to_numpy(float))
        per_unit = pd.Series(evidence).groupby(units).max().reindex(range(count)).fillna(0.0).to_numpy()
        return logit(np.clip(per_unit, low, high))

    def infer(self, panel: pd.DataFrame, m4: pd.DataFrame, m6: pd.DataFrame, structure: dict | None = None) -> pd.DataFrame:
        s = structure or self._structure(panel)
        p = self.params
        low, high = self.cfg["evidence_clip"]
        prior = self.cfg["school_prior"]
        damping = self.cfg["damping"]
        log_lr = np.maximum(logit(np.clip(m4.p_error_school.to_numpy(float), low, high)) - logit(prior), p["min_log_lr"])
        log_lr = np.where(panel.scorable, log_lr, 0.0)
        districts, states = s["districts"], s["states"]
        unary_d = self._unit_evidence(m4, m6, districts, s["n_district"], "district")
        unary_s = self._unit_evidence(m4, m6, states, s["n_state"], "state")
        q_d, q_s = expit(unary_d), expit(unary_s)
        # A unit's base rate is estimated from its level's own evidence, since
        # state-years are suspect far more often than a single school-year is.
        base_d, base_s = max(prior, float(q_d.mean())), max(prior, float(q_s.mean()))
        n = len(panel)
        fwd, bck = np.zeros(n), np.zeros(n)
        scored = panel.scorable.to_numpy(float)
        # Schools in a unit are correlated, so evidence grows with the root of their number.
        root_d = np.sqrt(np.maximum(np.bincount(districts, scored, s["n_district"]), 1.0))
        root_s = np.sqrt(np.maximum(np.bincount(states, scored, s["n_state"]), 1.0))
        fwd_d, bck_d = np.zeros(s["n_district"]), np.zeros(s["n_district"])
        fwd_s, bck_s = np.zeros(s["n_state"]), np.zeros(s["n_state"])
        for _ in range(self.cfg["iterations"]):
            none_wrong = (1 - prior) * (1 - p["c_district"] * q_d[districts]) * (1 - p["c_state"] * q_s[states])
            belief = logit(np.clip(1 - none_wrong, 1e-6, 1 - 1e-6)) + log_lr + fwd + bck
            fwd, bck = _pass_along(belief, fwd, bck, *s["school"], p["persist_school"], prior, damping)
            # Parents hear each record's own evidence only. Passing temporal messages up
            # as well forms a loop that saturates every unit in a long chain.
            ratio = np.exp(np.clip(log_lr, -MAX_LOGIT, MAX_LOGIT))

            def to_parent(q_other, c_self, c_other):
                """Log-odds each record sends about its parent being wrong."""
                base = (1 - prior) * (1 - c_other * q_other)
                absent, present = base, base * (1 - c_self)
                return np.log((present + (1 - present) * ratio) / (absent + (1 - absent) * ratio))

            add_d = np.bincount(districts, to_parent(q_s[states], p["c_district"], p["c_state"]) * scored, s["n_district"]) / root_d
            add_s = np.bincount(states, to_parent(q_d[districts], p["c_state"], p["c_district"]) * scored, s["n_state"]) / root_s
            total_d = np.clip(unary_d + p["beta"] * add_d + fwd_d + bck_d, -MAX_LOGIT, MAX_LOGIT)
            total_s = np.clip(unary_s + p["beta"] * add_s + fwd_s + bck_s, -MAX_LOGIT, MAX_LOGIT)
            fwd_d, bck_d = _pass_along(total_d, fwd_d, bck_d, *s["district"], p["persist_unit"], base_d, damping)
            fwd_s, bck_s = _pass_along(total_s, fwd_s, bck_s, *s["state"], p["persist_unit"], base_s, damping)
            q_d, q_s = damping * q_d + (1 - damping) * expit(total_d), damping * q_s + (1 - damping) * expit(total_s)

        none_wrong = (1 - prior) * (1 - p["c_district"] * q_d[districts]) * (1 - p["c_state"] * q_s[states])
        belief = logit(np.clip(1 - none_wrong, 1e-6, 1 - 1e-6)) + log_lr + fwd + bck
        # Explaining away: once a parent accounts for the evidence, the record's own
        # error falls back toward its prior.
        evidence = np.exp(np.clip(log_lr + fwd + bck, -MAX_LOGIT, MAX_LOGIT))
        parents_clear = (1 - p["c_district"] * q_d[districts]) * (1 - p["c_state"] * q_s[states])
        own = prior * evidence / (prior * evidence + (1 - prior) * (parents_clear + (1 - parents_clear) * evidence))
        origin = pd.DataFrame({"school": own, "district": p["c_district"] * q_d[districts],
                               "state": p["c_state"] * q_s[states]}, index=panel.index)
        return pd.DataFrame({"p_error": expit(belief), "p_district": q_d[districts], "p_state": q_s[states],
                             "level_pred": origin.idxmax(axis=1)}, index=panel.index)

    def fit(self, panel, m4, m6, labels, exclude: str | None = None) -> "M5FactorGraph":
        """Coordinate search on validation data, maximizing mean AUPRC across types."""
        structure = self._structure(panel)
        wanted = [t for t in design_types() if t != exclude]
        use = labels if exclude is None else labels.assign(
            is_error=labels.is_error.where(labels.type != exclude, 0), scorable=labels.scorable & (labels.type != exclude))

        def objective(params: dict) -> float:
            self.params = params
            score = self.infer(panel, m4, m6, structure).p_error.where(panel.scorable)
            table = evaluate_types(score, use)
            present = table.loc[table.index.isin(wanted), "auprc"]
            return float(present.mean()) if len(present) else 0.0

        best = dict(self.cfg["default"])
        best_value = objective(best)
        for _ in range(self.cfg["sweeps"]):
            for name, values in self.cfg["grid"].items():
                for value in values:
                    trial = {**best, name: value}
                    result = objective(trial)
                    if result > best_value:
                        best, best_value = trial, result
        self.params = best
        return self
