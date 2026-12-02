"""Two-groups model (Efron 2004): P(error | statistic) without labels.

Most statistics come from a null population and a few from errors, so
f(z) = pi0 f0(z) + (1 - pi0) f1(z), and P(error | z) = 1 - pi0 f0(z) / f(z).
The null is estimated from the center of the data, because residuals are not
exactly standard normal and real changes widen them.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.isotonic import IsotonicRegression

from src.config import load_config


def empirical_null(x: np.ndarray) -> tuple[float, float]:
    """Center and scale from the bulk of the data.

    The wider of the quartile and 10-90 scales is used, because residuals have
    heavier shoulders than a normal and a too-narrow null calls ordinary values errors.
    """
    q10, q25, q50, q75, q90 = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])
    return float(q50), float(max((q75 - q25) / 1.349, (q90 - q10) / 2.563))


def _density(x: np.ndarray, grid: np.ndarray, spread: float, rng, max_points: int) -> np.ndarray:
    sample = x if len(x) <= max_points else rng.choice(x, max_points, replace=False)
    bandwidth = max(0.9 * spread * len(sample) ** -0.2, 1e-6)
    deviation = sample.std(ddof=1)
    if deviation == 0:
        return np.ones_like(grid)
    return stats.gaussian_kde(sample, bw_method=bandwidth / deviation)(grid)


def _tail_area_posterior(x: np.ndarray, center: float, scale: float, side: str) -> np.ndarray:
    """1 - tail-area false discovery rate, for too few units to estimate a density."""
    distance = (x - center) / scale if side == "right" else np.abs(x - center) / scale
    order = np.sort(distance)
    share = (len(x) - np.searchsorted(order, distance, side="left")) / len(x)
    null_tail = stats.norm.sf(distance) * (1 if side == "right" else 2)
    return np.where(distance > 0, 1 - np.minimum(1.0, null_tail / share), 0.0)


def posterior_error(statistic, side: str = "both", seed: int = 0, min_scale: float = 0.0) -> np.ndarray:
    """P(error | statistic). Missing statistics get 0. `side` restricts which tail counts.

    The null is scaled to match the observed density at the center (central
    matching), so a value at the center has a posterior of exactly zero.
    """
    cfg = load_config("models")["m4"]["two_groups"]
    values = np.asarray(statistic, float)
    out = np.zeros(len(values))
    present = np.isfinite(values)
    if present.sum() < 5:
        return out
    x = values[present]
    center, scale = empirical_null(x)
    scale = max(scale, min_scale)
    if scale <= 0:
        return out
    if len(x) < cfg["min_local_units"]:
        out[present] = _tail_area_posterior(x, center, scale, side)
        return out
    x = np.clip(x, center - cfg["clip_sigmas"] * scale, center + cfg["clip_sigmas"] * scale)
    grid = np.linspace(min(x.min(), center), max(x.max(), center), cfg["grid"])
    density = _density(x, grid, scale, np.random.default_rng(seed), cfg["max_points"])
    null = stats.norm.pdf(grid, center, scale)
    middle = min(int(np.searchsorted(grid, center)), len(grid) - 1)
    central = np.abs(grid - center) <= 0.5 * scale
    matched = density[central].sum() / null[central].sum() if central.any() else density[middle] / null[middle]

    fdr = np.minimum(1.0, matched * null / np.maximum(density, 1e-300))
    # Evidence for an error can only grow moving away from the center. Isotonic
    # regression enforces that without locking in random dips, as a running minimum does.
    weight = density + 1e-12
    falling = IsotonicRegression(increasing=False, y_min=0, y_max=1)
    fdr[middle:] = falling.fit_transform(grid[middle:], fdr[middle:], sample_weight=weight[middle:])
    rising = IsotonicRegression(increasing=True, y_min=0, y_max=1)
    fdr[:middle + 1] = rising.fit_transform(grid[:middle + 1], fdr[:middle + 1], sample_weight=weight[:middle + 1])
    posterior = 1 - fdr
    posterior[central] = 0.0  # the bulk of the data carries no evidence of error
    if side == "right":
        posterior[:middle] = 0.0
    out[present] = np.interp(x, grid, posterior)
    return out


def conformal_pvalues(statistic, groups, seed: int = 0) -> np.ndarray:
    """Split-conformal p-values: each half of the groups is calibrated on the other."""
    values = np.abs(np.asarray(statistic, float))
    keys = np.asarray(groups)
    unique = np.unique(keys)
    half = set(np.random.default_rng(seed).permutation(unique)[: len(unique) // 2])
    side = np.fromiter((k in half for k in keys), bool, len(keys))
    out = np.full(len(values), np.nan)
    present = np.isfinite(values)
    for target, reference in ((side, ~side), (~side, side)):
        calibration = np.sort(values[reference & present])
        if len(calibration) == 0:
            continue
        rows = np.flatnonzero(target & present)
        above = len(calibration) - np.searchsorted(calibration, values[rows], side="left")
        out[rows] = (1 + above) / (1 + len(calibration))
    return out
