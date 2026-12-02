"""Synthetic FRL errors. `inject` is the only entry point."""
from __future__ import annotations

import pandas as pd

from src.config import load_config
from src.inject import design, locked
from src.inject.base import Engine, InjectionResult


class LockedTypeError(RuntimeError):
    """A locked novel type was requested before final evaluation."""


def design_types() -> list[str]:
    return list(load_config("injection")["design"])


def locked_types() -> list[str]:
    return list(load_config("injection")["locked_novel"])


def control_types() -> list[str]:
    return list(load_config("injection")["negative_controls"])


def known_types() -> list[str]:
    """Every named type, design and formerly locked (D9)."""
    return [*design_types(), *locked_types()]


def unlocked() -> bool:
    return bool(load_config("injection").get("unlocked", False))


def state_level_types() -> set[str]:
    """Types whose shared unit is a state-year, evaluated by leaving a state out."""
    return {"state_zero", "scrambled_state_year", "coarsening", "sector_state_year"}


def inject(frame: pd.DataFrame, types: list[str] | None = None, seed=0, rate_multiplier: float | dict = 1.0,
           controls: bool = True, allow_locked: bool | None = None) -> InjectionResult:
    """Corrupt a copy of `frame`. Injected error types run before the controls.

    `rate_multiplier` is one number, or a dict with a `default` and per-type values,
    so unit-wide types can run at a lower rate than school-level ones. Locked types
    are refused unless `allow_locked` is true or the config says `unlocked` (D9).
    """
    chosen = design_types() if types is None else list(types)
    barred = set(chosen) & set(locked_types())
    allowed = unlocked() if allow_locked is None else allow_locked
    if barred and not allowed:
        raise LockedTypeError(f"locked until final evaluation: {sorted(barred)}")
    multipliers = rate_multiplier if isinstance(rate_multiplier, dict) else {"default": rate_multiplier}
    engine = Engine(frame, seed, multipliers["default"])
    modules = (design, locked)
    plan = [*chosen, *(control_types() if controls else [])]
    for name in plan:
        engine.mult = multipliers.get(name, multipliers["default"])
        func = next(getattr(m, name) for m in modules if hasattr(m, name))
        func(engine, engine.params(name))
    return engine.finish()
