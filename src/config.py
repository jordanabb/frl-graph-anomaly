"""Paths and YAML configuration."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"


@lru_cache
def load_config(name: str) -> dict:
    with open(CONFIG / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def study_states() -> dict[str, int]:
    return dict(load_config("study")["states"])


def study_years() -> list[int]:
    s = load_config("study")
    return list(range(s["first_year"], s["last_year"] + 1))


def fips_to_state() -> dict[int, str]:
    return {v: k for k, v in study_states().items()}


def resolve_states(states) -> list[str]:
    """Normalize 'all', or a list of postal codes, to validated postal codes."""
    known = study_states()
    if states is None or states == "all":
        return list(known)
    unknown = set(states) - set(known)
    if unknown:
        raise ValueError(f"not study states: {sorted(unknown)}")
    return list(states)
