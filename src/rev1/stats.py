"""Intervals for correlated frames, effective sample size and the reference of the residual model."""
import importlib.util

import numpy as np

from src.rev1.core import *  # noqa: F403

BY_POSE = ("E1", "E1_far")


def _stretches(df):
    spec = importlib.util.spec_from_file_location("sigma02", ROOT / "scripts/02_measure_sigma.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.still_stretches(df)


def clusters(name, b):
    """Cluster label per frame: the still poses and the movements between them in E1 and Far,
    blocks of 1 s elsewhere."""
    if name not in BY_POSE:
        return np.floor(b["time_s"] - b["time_s"][0]).astype(int)
    df = raw_frames(name)
    edges = []
    for a, z in _stretches(df):
        edges += [df.frame.iloc[a], df.frame.iloc[z] + 1]
    return np.searchsorted(np.array(edges), b["frame"], side="right")


def interval(values, label, statistic=np.median, runs=1000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [values[label == k] for k in np.unique(label)]
    draws = [statistic(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(runs)]
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def correlation_time(x, frame, max_lag=3000):
    """Integrated autocorrelation time in frames, summed up to the first negative lag."""
    grid = np.full(frame.max() - frame.min() + 1, np.nan)
    grid[frame - frame.min()] = x - x.mean()
    var, total, first = np.nanmean(grid ** 2), 1.0, None
    for lag in range(1, min(max_lag, len(grid) // 2)):
        p = grid[lag:] * grid[:-lag]
        if np.isfinite(p).sum() < 30:
            break
        rho = np.nanmean(p) / var
        if first is None and rho < 1 / np.e:
            first = lag
        if rho <= 0:
            break
        total += 2 * rho
    return float(total), first


def residual_reference(b, sigma_marker, sigma_board, draws=200, seed=0):
    """Monte Carlo NEES of the residual model when its assumptions hold, Sigma_e included.

    Error ~ N(0, sm^2 Um + sb^2 Ur); the estimated marker variance is sm^2 chi2_2 / 2,
    independent of the error.
    """
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(model_cov(b, sigma_marker, sigma_board) / 1.0)
    out = []
    for _ in range(draws):
        e = np.einsum("nij,nj->ni", L, rng.standard_normal((len(L), 6)))
        out.append(nees_batch(e, model_cov(b, sigma_marker * np.sqrt(rng.chisquare(2, len(L)) / 2), sigma_board)))
    return np.concatenate(out)
