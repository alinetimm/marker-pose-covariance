"""Corner covariance when each corner is the intersection of two fitted edge lines."""
import numpy as np

from src.rev1.core import *  # noqa: F403

POINTS = np.linspace(0.12, 0.88, 40)


def corner_covariance(q, n_points=40):
    """8x8 covariance of the 4 corners (n, 4, 2) for 1 px of noise per edge point.

    Edge k joins corners k and k+1. Its line offset at position s along the edge is
    c + (s - 0.5) d, with independent c and d; a corner moves by N^-1 times the offsets of
    its two edges. The two corners of an edge therefore share its noise.
    """
    n = len(q)
    var_c, var_d = 1 / n_points, 1 / (n_points * np.var(POINTS))
    edge = np.roll(q, -1, axis=1) - q
    edge /= np.linalg.norm(edge, axis=2, keepdims=True)
    normal = np.stack([-edge[..., 1], edge[..., 0]], axis=2)
    L = np.zeros((n, 8, 8))            # corner coordinates from (c_k, d_k) of the 4 edges
    for k in range(4):
        before = (k - 1) % 4           # corner k ends edge k-1 and starts edge k
        inv = np.linalg.inv(np.stack([normal[:, before], normal[:, k]], axis=1))
        for column, (line, s) in enumerate(((before, 0.5), (k, -0.5))):
            L[:, 2 * k:2 * k + 2, 2 * line] += inv[:, :, column]
            L[:, 2 * k:2 * k + 2, 2 * line + 1] += inv[:, :, column] * s
    return np.einsum("nij,j,nkj->nik", L, np.tile([var_c, var_d], 4), L)


def marker_jacobians(b, model, camera):
    from src.covariance import jacobian
    return np.array([jacobian(model.points, R, t, camera) for R, t in zip(b["R"], b["t"])])


def correlated_unit(b, J):
    """Covariance of the least-squares pose for corners with corner_covariance."""
    C = corner_covariance(b["mc"])
    scale = 1 / np.linalg.norm(J, axis=1)
    Js = J * scale[:, None, :]
    P = np.linalg.solve(np.einsum("nki,nkj->nij", Js, Js), np.swapaxes(Js, 1, 2)) * scale[:, :, None]
    return P @ C @ np.swapaxes(P, 1, 2)
