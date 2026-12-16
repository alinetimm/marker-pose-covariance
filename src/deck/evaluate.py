"""Phase D: the recordings as arrays, the errors against the reference and the fits on D0 and D1."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.covariance import CHI2_6_HIGH, CHI2_6_LOW
from src.deck.target import ROOT
from src.geometry import pose_error

PROC, RESULTS = ROOT / "data/proc/deck5", ROOT / "results/deck5"
FIT_SCENES, TEST_SCENES = ("D0", "D1"), ("D2", "D3", "D4", "D5", "D6")
USABLE_DEG, USABLE_MM = 15.0, 20.0        # decision D2 of Aline
BLOCK_S = 2.0                             # of the bootstrap
MARKERS = range(5)


def takes(*scenes):
    """Names of the recordings in use."""
    out = []
    for path in sorted(PROC.glob("D[0-9]_take*.parquet")):
        if (not scenes or path.stem[:2] in scenes) and pd.read_parquet(path, columns=["use"]).use.any():
            out.append(path.stem)
    return out


def load_take(take):
    """Frames of a recording in order: (stamp, use, {id: corners}, reference or None).

    The reference is (R, t, covariance), with the noise of its own residual. Its corners are
    not those of the deck, but both share the camera and the calibration of the sheet.
    """
    d, out = pd.read_parquet(PROC / f"{take}.parquet"), []
    for row in d.to_dict("records"):
        seen = {i: np.asarray(row[f"m{i}_corners"], float).reshape(4, 2) for i in MARKERS if row[f"m{i}_refined"]}
        ref = None
        if row["ref_ok"]:
            n = len(row["ref_ids"])
            ref = (cv2.Rodrigues(np.asarray(row["ref_rvec"], float))[0], np.asarray(row["ref_t"], float),
                   row["ref_rms_px"] ** 2 * n / (2 * n - 6) * np.asarray(row["ref_unit_cov"], float).reshape(6, 6))
        out.append((row["time_s"], bool(row["use"]), seen, ref))
    return out


def nees_logdet(e, cov):
    """e^T cov^-1 e and log det cov, on a scaled system. Arrays (n, 6) and (n, 6, 6)."""
    scale = 1.0 / np.sqrt(np.einsum("nii->ni", cov))
    z, M = e * scale, cov * scale[:, :, None] * scale[:, None, :]
    return (np.einsum("ni,ni->n", z, np.linalg.solve(M, z[..., None])[..., 0]),
            np.linalg.slogdet(M)[1] - 2 * np.log(scale).sum(1))


def fit_speed_noise(e, unit, ref_cov, speed, start=(0.4, 0.1)):
    """Maximum likelihood (s0, c) of e ~ N(0, (s0^2 + c^2 v^2) unit + ref_cov)."""
    def cost(p):
        s2 = np.exp(2 * p[0]) + np.exp(2 * p[1]) * speed ** 2
        return float(np.sum(np.add(*nees_logdet(e, s2[:, None, None] * unit + ref_cov))))
    best = minimize(cost, np.log(start), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3})
    return [float(x) for x in np.exp(best.x)]


def fit_scale(e, unit, ref_cov, sigma):
    """Maximum likelihood k of e ~ N(0, k^2 sigma^2 unit + ref_cov), sigma given per frame."""
    def cost(p):
        s2 = np.exp(2 * p[0]) * sigma ** 2
        return float(np.sum(np.add(*nees_logdet(e, s2[:, None, None] * unit + ref_cov))))
    return float(np.exp(minimize(cost, [0.3], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3}).x[0]))


def magnitudes(e):
    e = np.atleast_2d(e)
    return np.degrees(np.linalg.norm(e[:, :3], axis=1)), np.linalg.norm(e[:, 3:], axis=1)


def usable(e):
    deg, mm = magnitudes(e)
    return (deg < USABLE_DEG) & (mm < USABLE_MM)


def inside_95(nees):
    return float(((nees >= CHI2_6_LOW) & (nees <= CHI2_6_HIGH)).mean())


def block_interval(values, label, statistic=np.median, runs=1000, seed=0):
    """95% interval of a statistic, resampling blocks of frames."""
    rng, values = np.random.default_rng(seed), np.asarray(values)
    groups = [g.to_numpy() for _, g in pd.Series(values).groupby(np.asarray(label))]
    draws = [statistic(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(runs)]
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def deck_error(pose, ref):
    return pose_error(pose[0], pose[1], ref[0], ref[1])


__all__ = [k for k in dir() if not k.startswith("_") and k != "Path"]
