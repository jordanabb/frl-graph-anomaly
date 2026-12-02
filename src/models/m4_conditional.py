"""M4: conditional FRL model with leave-unit-out residuals and two-groups posteriors.

Each mask is cross-fitted. A fold's training features are rebuilt without that
fold's rows, so a record's own value cannot reach its prediction in the first pass.
Later passes shrink suspect years toward their expected value in the context of
other records. A year's suspicion can depend on its neighbors, so from the second
pass on the expected value is only approximately free of the record's own value.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.config import load_config
from src.features.conditional import conditional_features
from src.features.masked import MASKS
from src.levels import core_levels, registry, unit_ids
from src.models.base import Scorer, ScoreResult
from src.models.two_groups import conformal_pvalues, posterior_error

CLIP_Z = 6.0
TAIL_Z = 3.0


@dataclass
class M4Details:
    table: pd.DataFrame  # one row per panel row, same index


def _fold_keys(d: pd.DataFrame, mask: str) -> np.ndarray:
    """The unit a fold must hold out whole, so a shared error cannot train its own fit."""
    if mask == "state":
        return (d.fips.astype(str) + "-" + d.year.astype(str)).to_numpy(dtype=str)
    return d.home_leaid.to_numpy(dtype=str)


def _assign_folds(keys: np.ndarray, k: int, seed: int) -> np.ndarray:
    unique = np.sort(np.unique(keys))
    order = np.random.default_rng(seed).permutation(unique)
    lookup = {key: i % k for i, key in enumerate(order)}
    return np.fromiter((lookup[key] for key in keys), int, len(keys))


def _unit_statistics(rate: pd.Series, z: pd.Series, expected: pd.Series, unit: pd.Series) -> pd.DataFrame:
    """Shift, spread, ties, and tails per unit (Principle 3), on the unit's rows."""
    clipped = z.clip(-CLIP_Z, CLIP_Z)
    grouped = clipped.groupby(unit)
    n = grouped.transform("count")
    rounded = rate.round(3)
    ties = rate.groupby([unit, rounded]).transform("count") - 1
    spread = (rate.groupby(unit).transform("std") + 0.01) / (expected.groupby(unit).transform("std") + 0.01)
    out = pd.DataFrame({
        "shift": grouped.transform("mean") * np.sqrt(n),
        "spread": np.log(spread).where(n >= 3),
        "ties": (ties / (n - 1).where(n > 1)).groupby(unit).transform("mean").where(n >= 3),
        "tails": z.abs().gt(TAIL_Z).where(z.notna()).astype(float).groupby(unit).transform("mean").where(n >= 3),
    })
    return out


def _deviates(z: pd.Series) -> pd.Series:
    """Near 0 at the expected value, near 1 beyond two scale units."""
    return 1 - np.exp(-(z.fillna(0.0) ** 2) / 2)


UNIT_SIDES = {"shift": "both", "spread": "both", "ties": "right", "tails": "right"}


def residual_features(panel: pd.DataFrame, seed: int = 0, n_jobs: int = 4) -> pd.DataFrame:
    """One-pass M4 output as columns for M3 (Section 5)."""
    t = M4Conditional(seed=seed, n_jobs=n_jobs, light=True).run(panel).table
    columns = [*(f"z_{m}" for m in MASKS), "p_error", *(f"p_error_{level}" for level in core_levels())]
    out = t[columns].add_prefix("m4_")
    for mask in MASKS:
        out[f"m4_abs_z_{mask}"] = t[f"z_{mask}"].abs()
    return out.astype(np.float32)


class M4Conditional(Scorer):
    name = "m4"

    def __init__(self, seed: int = 0, n_jobs: int = 4, passes: int | None = None, light: bool = False):
        self.cfg = dict(load_config("models")["m4"])
        if light:
            self.cfg.update(self.cfg["light"])
            passes = 1
        self.seed = seed
        self.n_jobs = n_jobs
        self.passes = passes or self.cfg["passes"]
        self.details: M4Details | None = None

    # Cross-fitting --------------------------------------------------------
    def _model(self) -> XGBRegressor:
        c = self.cfg
        return XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(c["quantiles"]), tree_method="hist",
                            n_estimators=c["n_estimators"], max_depth=c["max_depth"], learning_rate=c["learning_rate"],
                            subsample=c["subsample"], colsample_bytree=c["colsample_bytree"],
                            random_state=self.seed, n_jobs=self.n_jobs)

    def _crossfit(self, frame: pd.DataFrame, target: pd.Series, weight: np.ndarray, mask: str) -> np.ndarray:
        folds = _assign_folds(_fold_keys(frame, mask), self.cfg["folds"], self.seed)
        features = conditional_features(frame, mask)
        predictions = np.full((len(frame), len(self.cfg["quantiles"])), np.nan)
        scorable = frame.scorable.to_numpy(bool)
        for k in range(self.cfg["folds"]):
            hold = folds == k
            if not hold.any() or hold.all():
                continue
            train = conditional_features(frame[~hold], mask)
            rows = scorable[~hold]
            model = self._model().fit(train[rows], target.to_numpy(float)[~hold][rows], sample_weight=weight[~hold][rows])
            predictions[hold] = model.predict(features[hold])
        return np.sort(predictions, axis=1)

    def _residuals(self, panel: pd.DataFrame, q: np.ndarray) -> pd.DataFrame:
        """Standardized residual, read leniently when enrollment jumped.

        A jump is either a wrong enrollment or real growth. The FRL value only counts
        as off if it is off against both the reported and the typical enrollment.
        """
        expected = pd.Series(np.clip(q[:, 2], 0, 1), index=panel.index)
        scale = np.maximum.reduce([(q[:, 3] - q[:, 1]) / 1.349, (q[:, 4] - q[:, 0]) / 3.29,
                                   np.full(len(q), self.cfg["scale_floor"])])
        typical = panel.enrollment.where(panel.enrollment > 0).groupby(panel.psid).transform("median")
        ratio = panel.enrollment / typical
        jumped = (ratio > self.cfg["enrollment_jump"]) | (ratio < 1 / self.cfg["enrollment_jump"])
        reported = panel.frl_rate.where(panel.scorable)
        on_typical = (panel.frl / typical).where(panel.scorable)
        use_typical = jumped & ((on_typical - expected).abs() < (reported - expected).abs())
        rate = reported.where(~use_typical, on_typical)
        return pd.DataFrame({"expected": expected, "z": (rate - expected) / scale, "rate_used": rate,
                             "lo": np.clip(q[:, 0], 0, 1), "hi": np.clip(q[:, 4], 0, 1)}, index=panel.index)

    # Posteriors -----------------------------------------------------------
    def _level_posterior(self, panel, residuals, level: str) -> pd.Series:
        """Largest posterior over the four unit statistics, using a mask that hides the unit."""
        mask = level if level in core_levels() else "state"
        r = residuals[mask]
        columns = registry()[level]
        unit = pd.Series(unit_ids(panel, columns), index=panel.index).where(lambda s: s >= 0)
        stats_ = _unit_statistics(r.rate_used, r.z, r.expected, unit)
        per_unit = stats_.assign(_u=unit).dropna(subset="_u").groupby("_u").first()
        floor = self.cfg["two_groups"]["share_floor"]
        posteriors = pd.DataFrame({name: posterior_error(per_unit[name].to_numpy(), UNIT_SIDES[name], self.seed,
                                                         min_scale=floor if name in ("ties", "tails") else 0.0)
                                   for name in UNIT_SIDES}, index=per_unit.index)
        return unit.map(posteriors.max(axis=1)).fillna(0.0)

    def run(self, panel: pd.DataFrame) -> M4Details:
        rate = panel.frl_rate.where(panel.scorable)
        probability = pd.Series(0.0, index=panel.index)
        frame = panel
        for number in range(self.passes):
            weight = (1 - probability).clip(lower=0.01).to_numpy(float)
            residuals = {m: self._residuals(panel, self._crossfit(frame, panel.frl_rate, weight, m)) for m in MASKS}
            table = pd.DataFrame(index=panel.index)
            for mask in MASKS:
                table[f"z_{mask}"] = residuals[mask].z
                table[f"expected_{mask}"] = residuals[mask].expected
            school = pd.Series(posterior_error(residuals["school"].z.to_numpy(float), "both", self.seed), index=panel.index)
            table["p_error_school"] = school.where(panel.scorable, 0.0)
            for level in registry():
                if level != "school":
                    table[f"p_error_{level}"] = self._level_posterior(panel, residuals, level).where(panel.scorable, 0.0)
            # A unit's error reaches a record only if that record deviates under the
            # mask hiding the unit. Added groupings share the state-mask residuals, so
            # counting them here would repeat evidence; they are reported separately.
            shares = {"school": table.p_error_school,
                      "district": table.p_error_district * _deviates(table.z_district),
                      "state": table.p_error_state * _deviates(table.z_state)}
            origin = pd.DataFrame(shares)
            probability = 1 - (1 - origin).prod(axis=1)
            expected = residuals["school"].expected
            # Soft downweighting: suspect years count less in other records' context.
            shrunk = (1 - probability) * rate + probability * expected
            frame = panel.assign(frl_rate=shrunk.where(panel.scorable, panel.frl_rate))
        table["p_error"] = probability
        table["level_pred"] = origin.idxmax(axis=1)
        table["frl_expected"] = residuals["school"].expected
        table["frl_lo"] = residuals["school"].lo
        table["frl_hi"] = residuals["school"].hi
        table["conformal_p"] = conformal_pvalues(table.z_school.to_numpy(float), panel.home_leaid.to_numpy(dtype=str), self.seed)
        return M4Details(table)

    def score(self, panel: pd.DataFrame) -> ScoreResult:
        self.details = self.run(panel)
        score = self.details.table.p_error.where(panel.scorable)
        return ScoreResult(score, pd.Series("", index=panel.index, dtype="string"))
