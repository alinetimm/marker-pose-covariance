"""Noise models of the ablation. Every parameter is fitted on E1 alone."""
import numpy as np
from scipy.optimize import minimize

from src.covariance import fit_speed_sigma, sigma_at_speed
from src.rev1.core import *  # noqa: F403
from src.rev1.correlated import correlated_unit, marker_jacobians
from src.rev1.shutter import corner_velocity, to_row

BINS = list(zip(SPEED_BINS[:-1], SPEED_BINS[1:]))


def speed_cov(b, p, ratio):
    s = sigma_at_speed(b["speed"], *p)
    return model_cov(b, s, ratio * s)


def fit_median_bins(nees_at, speed, start):
    """(s0, c) that bring the median NEES of every speed bin to the chi-square median."""
    masks = [m for m in ((speed >= a) & (speed < z) for a, z in BINS) if m.sum() >= 30]

    def cost(p):
        v = nees_at(np.exp(p))
        return sum(np.log(np.median(v[m]) / CHI2_6_MEDIAN) ** 2 for m in masks)
    return np.exp(minimize(cost, np.log(start), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6}).x)


def fit_likelihood(b, ratio, start):
    unit = nees_batch(b["e"], model_cov(b, 1.0, ratio))

    def cost(p):
        s2 = np.exp(2 * p[0]) + np.exp(2 * p[1]) * b["speed"] ** 2
        return np.sum(unit / s2 + 6 * np.log(s2))
    return np.exp(minimize(cost, np.log(start), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6}).x)


def velocities(name, b):
    """Per-corner velocity of marker and board by central differences, as in the paper (px/s),
    and the causal mean marker velocity in px per 1/30 s."""
    d = raw_frames(name)
    out = []
    for ok, prefix, n in (("marker_ok", "mc", 4), ("board_ok", "bc", 40)):
        q = d[d[ok]]
        v = corner_velocity(corners(q, prefix, n), q.time_s.to_numpy(), q.frame.to_numpy())
        out.append(v[np.searchsorted(q.frame.to_numpy(), b["frame"])])
    q = d[d.marker_ok]
    p, t, f = corners(q, "mc", 4).mean(1), q.time_s.to_numpy(), q.frame.to_numpy()
    back = np.zeros_like(p)
    ok = np.diff(f) == 1
    back[1:][ok] = np.diff(p, axis=0)[ok] / np.diff(t)[ok, None] / 30
    return out[0], out[1], back[np.searchsorted(f, b["frame"])]


def without_bench_delay(name, b, tau_s, setup, pool, variant):
    """Frames with the rolling shutter of the bench corrected, with the row time of E1.

    rows      each marker corner moves by v tau (y - yb): the correction of the paper. It
              removes the delay to the board and also the shear inside the marker.
    delay     all marker corners move by the same row gap, v tau (ym - yb): the shear
              inside the marker stays, as a UAV without a board would have it.
    delay+ref as "delay", and the board is also corrected to its own mean row, so the
              reference carries no shear.
    """
    vm, vb, _ = velocities(name, b)
    row_b, row_m = b["bc"][:, :, 1].mean(1), b["mc"][:, :, 1].mean(1)
    board = b["bc"]
    if variant == "rows":
        marker = to_row(b["mc"], vm, tau_s, row_b)
    else:
        marker = b["mc"] - np.nan_to_num(vm.mean(1, keepdims=True)) * ((row_m - row_b) * tau_s)[:, None, None]
        if variant == "delay+ref":
            board = to_row(b["bc"], vb, tau_s, row_b)
    return {**b, **solve_frames(marker, board, setup, pool)}


def directional_unit(b, J, direction):
    """Pose covariance for 1 px of corner noise along the image direction only."""
    scale = 1 / np.linalg.norm(J, axis=1)
    Js = J * scale[:, None, :]
    P = np.linalg.solve(np.einsum("nki,nkj->nij", Js, Js), np.swapaxes(Js, 1, 2)) * scale[:, :, None]
    D = np.einsum("ni,nj->nij", direction, direction)
    C = np.zeros((len(D), 8, 8))
    for k in range(4):
        C[:, 2 * k:2 * k + 2, 2 * k:2 * k + 2] = D
    return P @ C @ np.swapaxes(P, 1, 2)


# Analytic variance models on the 6 error components, after Adamek et al. (Sensors 2023).
#   Their robot is planar: eq. (6) gives the variance of one yaw angle,
#     p1 Sn^-p2 g(phi) + |p4 / (90 - |phi|)| + p5, and eq. (8) that of x and z,
#     p1 Sn^-p2 / (90 - |phi|) + p3,
#   with Sn the image area of the marker seen frontally at its distance and phi the angle
#   between the marker normal and the viewing ray. Here eq. (6) covers the two rotations
#   about the marker plane, and eq. (8) the rotation about its normal and the translation
#   along and across the viewing ray. g is the Gaussian the text describes, exp(-(phi/p3)^2);
#   the printed equation has exp(-phi/p3). Parameters: Gaussian likelihood of the errors
#   against the board on E1, so they absorb bias as well as noise.
def ray_frame(b):
    """Rotations to the error axes: marker axes for rotation, viewing ray for translation."""
    ray = b["t"] / np.linalg.norm(b["t"], axis=1, keepdims=True)
    side = np.cross(np.tile([0.0, 1.0, 0.0], (len(ray), 1)), ray)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    Q = np.stack([side, np.cross(ray, side), ray], axis=2)
    phi = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ni,ni->n", b["R"][:, :, 2], ray)), 0, 1)))
    return b["R"], Q, phi


def local_errors(b):
    R, Q, phi = ray_frame(b)
    return np.einsum("nji,nj->ni", R, b["e"][:, :3]), np.einsum("nji,nj->ni", Q, b["e"][:, 3:]), phi


def _area(b, setup):
    side = np.linalg.norm(setup[1].points - np.roll(setup[1].points, 1, 0), axis=1).mean()
    return (setup[2].K[0, 0] * side / np.linalg.norm(b["t"], axis=1)) ** 2 / 1e4


def _var6(p, S, phi):
    return p[0] * S ** -p[1] * np.exp(-(phi / p[2]) ** 2) + p[3] / (90 - np.minimum(phi, 89)) + p[4]


def _var8(p, S, phi):
    return p[0] * S ** -p[1] / (90 - np.minimum(phi, 89)) + p[2]


def _vard(p, S, phi):
    return p[0] * S ** -p[1] + p[2]          # S ~ distance^-2


GROUPS = ((0, slice(0, 2), "six"), (0, slice(2, 3), "eight"), (1, slice(0, 2), "eight"), (1, slice(2, 3), "eight"))


def fit_analytic(b, setup, kind):
    """kind "adamek" uses eqs. (6) and (8); kind "distance" uses the distance alone."""
    e, S = local_errors(b), _area(b, setup)
    params = []
    for block, part, form in GROUPS:
        x2 = (e[block][:, part] ** 2)
        f = _vard if kind == "distance" else (_var6 if form == "six" else _var8)
        m = x2.mean()
        start = {"_var6": [m, 1.0, 20.0, m, m], "_var8": [45 * m, 1.0, m / 2], "_vard": [m, 1.0, m / 2]}[f.__name__]

        def cost(q, f=f, x2=x2):
            v = f(np.exp(q), S, e[2])[:, None]
            return np.mean(x2 / v + np.log(v))
        best = min((minimize(cost, np.log(np.array(start) * k), method="Nelder-Mead", options={"maxiter": 20000, "maxfev": 20000,
                    "xatol": 1e-5, "fatol": 1e-9}) for k in (0.3, 1.0, 3.0)), key=lambda r: r.fun)
        params.append((f.__name__, np.exp(best.x).tolist()))
    return params


def analytic_nees(b, setup, params):
    er, et, phi = local_errors(b)
    S, total = _area(b, setup), 0
    for (block, part, _), (name, p) in zip(GROUPS, params):
        total = total + ((er, et)[block][:, part] ** 2 / globals()[name](p, S, phi)[:, None]).sum(1)
    return total


__all__ = [k for k in dir() if not k.startswith("_")]
