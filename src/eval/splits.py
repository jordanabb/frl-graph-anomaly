"""Rotations that hold out whole districts or whole states (Section 7).

Every school belongs to one home district, so a school's full series always falls
on one side of a split. Injection runs separately in each role.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

N_PARTS = 5
ROLES = ("train", "val", "test")


@dataclass
class Rotation:
    scheme: str
    name: str
    roles: pd.Series  # home_leaid -> role


def _district_parts(panel: pd.DataFrame, seed: int) -> pd.Series:
    """Assign districts to parts, stratified by state."""
    homes = panel[["home_leaid", "fips"]].drop_duplicates("home_leaid").sort_values("home_leaid")
    parts = {}
    for fips, group in homes.groupby("fips", sort=True):
        order = np.random.default_rng([seed, int(fips)]).permutation(group.home_leaid.to_numpy(dtype=str))
        parts.update({leaid: i % N_PARTS for i, leaid in enumerate(order)})
    return pd.Series(parts, name="part")


def district_rotations(panel: pd.DataFrame, n_folds: int, seed: int) -> list[Rotation]:
    """Each rotation tests one part, validates on the next, and trains on the rest."""
    parts = _district_parts(panel, seed)
    out = []
    for k in range(min(n_folds, N_PARTS)):
        roles = pd.Series("train", index=parts.index, name="role", dtype="string")
        roles[parts == k] = "test"
        roles[parts == (k + 1) % N_PARTS] = "val"
        out.append(Rotation("district", f"district_{k}", roles))
    return out


def state_rotations(panel: pd.DataFrame, seed: int, n_folds: int | None = None) -> list[Rotation]:
    """Leave one state out; a fifth of the other states' districts validate."""
    homes = panel[["home_leaid", "fips"]].drop_duplicates("home_leaid").set_index("home_leaid").fips
    states = sorted(homes.unique())[: n_folds or None]
    out = []
    for fips in states:
        roles = pd.Series("train", index=homes.index, name="role", dtype="string")
        roles[homes == fips] = "test"
        rest = np.sort(homes.index[homes != fips].to_numpy(dtype=str))
        chosen = np.random.default_rng([seed, int(fips)]).permutation(rest)[: max(1, len(rest) // N_PARTS)]
        roles[chosen] = "val"
        out.append(Rotation("state", f"state_{int(fips)}", roles))
    return out


def role_frames(panel: pd.DataFrame, rotation: Rotation) -> dict[str, pd.DataFrame]:
    """Separate frames, so aggregates built on one role cannot see another."""
    role = panel.home_leaid.map(rotation.roles)
    return {r: panel[role == r].reset_index(drop=True) for r in ROLES}
