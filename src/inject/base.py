"""Injection engine: writes corruption into a frame and records exact labels."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import load_config

# Computed from true FRL values, so they would reveal injected records to a model.
LEAKY_COLUMNS = ["clean_base", "cep_possible"]
ID_COLUMNS = ["psid", "ncessch", "leaid", "fips", "year"]


@dataclass
class InjectionResult:
    frame: pd.DataFrame
    labels: pd.DataFrame


class Engine:
    def __init__(self, frame: pd.DataFrame, seed, rate_multiplier: float = 1.0):
        self.cfg = load_config("injection")
        self.d = frame.reset_index(drop=True).copy()
        self.rng = np.random.default_rng(seed)
        self.mult = rate_multiplier
        n = len(self.d)
        self.clean = self.d.clean_base.to_numpy(bool)
        self.scorable = self.d.scorable.to_numpy(bool)
        self.year = self.d.year.to_numpy()
        self.touched = np.zeros(n, bool)
        for col in ("frl", "free", "reduced", "enrollment"):
            setattr(self, col, self.d[col].to_numpy(float).copy())
        self.original_frl = self.frl.copy()
        self.original_enrollment = self.enrollment.copy()
        self.is_error = np.zeros(n, int)
        self.ignore = np.zeros(n, bool)
        self.control = np.zeros(n, bool)
        self.type = np.full(n, "", object)
        self.level = np.full(n, "", object)
        self.unit = np.full(n, "", object)
        self.event = np.full(n, -1, int)
        self.run_pos = np.full(n, -1, int)
        self.magnitude = np.full(n, np.nan)
        self._events = 0

    # Selection -----------------------------------------------------------
    def rate(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.frl / self.enrollment

    def params(self, name: str) -> dict:
        return self.cfg["params"][name]

    def available(self) -> np.ndarray:
        return self.clean & ~self.touched

    def units(self, columns: list[str], min_rows: int) -> list[tuple]:
        """Untouched units with enough scorable rows, mostly in the clean base."""
        floor = self.cfg["min_unit_clean_share"]
        positions = np.flatnonzero(self.scorable)
        out = []
        for key, idx in self.d.iloc[positions].groupby(columns, dropna=True, sort=True).indices.items():
            rows = positions[idx]
            if len(rows) >= min_rows and not self.touched[rows].any() and self.clean[rows].mean() >= floor:
                out.append((key, rows))
        return out

    def pick(self, items: list, rate: float) -> list:
        """Rate-based draw that yields at least one event when anything is eligible."""
        if not items:
            return []
        k = min(len(items), max(1, int(round(rate * self.mult * len(items)))))
        return [items[i] for i in sorted(self.rng.choice(len(items), k, replace=False))]

    def sample_free(self, rate: float) -> np.ndarray:
        free = np.flatnonzero(self.available())
        if len(free) == 0:
            return free
        k = min(len(free), max(1, int(round(rate * self.mult * self.clean.sum()))))
        return np.sort(self.rng.choice(free, k, replace=False))

    def school_runs(self, rate: float, min_years: int) -> list[tuple]:
        """(psid, free rows in year order) for a random set of schools."""
        free = np.flatnonzero(self.available())
        groups = self.d.iloc[free].groupby("psid", sort=True).indices
        items = [(k, free[v][np.argsort(self.year[free[v]])]) for k, v in groups.items() if len(v) >= min_years]
        return self.pick(items, rate)

    def factor(self, low_high, n: int) -> np.ndarray:
        size = np.exp(self.rng.uniform(np.log(low_high[0]), np.log(low_high[1]), n))
        return np.where(self.rng.random(n) < 0.5, size, 1 / size)

    def new_event(self) -> int:
        self._events += 1
        return self._events

    # Writing -------------------------------------------------------------
    def write(self, idx, new, type_: str, level: str, unit: str, event: int | None = None, clip=True,
              min_change=None, is_error=True, control=False, scale_parts=True) -> None:
        """Replace FRL counts at `idx` and label them."""
        idx = np.asarray(idx, int)
        if len(idx) == 0:
            return
        event = self.new_event() if event is None else event
        new = np.round(np.asarray(new, float))
        if clip:
            new = np.clip(new, 0, self.enrollment[idx])
        old = self.frl[idx]
        if scale_parts:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(old > 0, new / old, 0.0)
            self.free[idx] = np.round(self.free[idx] * ratio)
            self.reduced[idx] = np.round(self.reduced[idx] * ratio)
        self.frl[idx] = new
        change = (new - old) / self.enrollment[idx]
        limit = self.cfg["min_label_change"] if min_change is None else min_change
        moved = change != 0
        big = np.abs(change) >= limit
        self.touched[idx] = True
        self.magnitude[idx] = change
        self.event[idx[moved]] = event
        self.type[idx[moved]] = type_
        self.level[idx[moved]] = level
        self.unit[idx[moved]] = unit
        self.control[idx[moved]] = control
        if is_error:
            self.is_error[idx[big]] = 1
            self.ignore[idx[moved & ~big]] = True

    def write_positions(self, idx) -> None:
        """Number the rows of a run from zero, in the order given."""
        self.run_pos[np.asarray(idx, int)] = np.arange(len(idx))

    def mark_control(self, idx, type_: str) -> None:
        """Label a corruption of a field other than FRL: not an FRL error."""
        idx = np.asarray(idx, int)
        self.touched[idx] = True
        self.type[idx] = type_
        self.level[idx] = "school"
        self.control[idx] = True
        self.event[idx] = [self.new_event() for _ in idx]

    def finish(self) -> InjectionResult:
        d = self.d
        for col in ("frl", "free", "reduced", "enrollment"):
            d[col] = getattr(self, col)
        d["frl_rate"] = (d.frl / d.enrollment).where(d.enrollment.gt(0))
        labels = d[ID_COLUMNS].copy()
        labels["scorable"] = self.scorable
        labels["in_clean_base"] = self.clean
        labels["is_error"] = self.is_error
        labels["type"] = pd.Series(self.type, dtype="string")
        labels["level"] = pd.Series(self.level, dtype="string")
        labels["unit_id"] = pd.Series(self.unit, dtype="string")
        labels["event_id"] = self.event
        labels["run_pos"] = self.run_pos
        labels["control"] = self.control
        labels["ignore"] = self.ignore
        labels["original_frl"] = self.original_frl
        labels["injected_frl"] = self.frl
        labels["magnitude"] = self.magnitude
        return InjectionResult(d.drop(columns=LEAKY_COLUMNS), labels)
