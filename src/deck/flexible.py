"""Deck pose with a sheet that may be curved. Study of option C, not used by the tracker.

The height of the sheet is c1 (x^2 - mean) + c2 (x y) + c3 (y^2 - mean), with each c in mm at
the edge of the printed area. The terms have no mean and no slope over the sheet, so the pose stays
that of the rigid deck closest to it. The prior c ~ N(0, curve_sd^2) keeps the problem solvable
with few markers or from the front, and its uncertainty goes into the pose covariance.

The gates compare each marker with what the others predict for its corners, curvature included.
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from src.deck.estimator import CONSENSUS, Config, DeckEstimator, mirrored, project_jacobian
from src.geometry import exp_so3, pose_error

HALF_X, HALF_Y = 180.0, 135.0             # the printed area, the one DeckRenderer.rigid_pose averages over
MEAN_U2 = float(np.mean(np.linspace(-1, 1, 37) ** 2))
MEAN_V2 = float(np.mean(np.linspace(-1, 1, 28) ** 2))


@dataclass
class FlexibleConfig(Config):
    curve_sd: float = 10.0              # mm at the edge of the sheet


def curve_basis(points):
    u, v = points[:, 0] / HALF_X, points[:, 1] / HALF_Y
    return np.column_stack([u ** 2 - MEAN_U2, u * v, v ** 2 - MEAN_V2])


class FlexibleEstimator(DeckEstimator):
    def __init__(self, target, camera, config=None):
        super().__init__(target, camera, config or FlexibleConfig())

    def system(self, points, R, t, c, uv=None):
        """Projections of the curved sheet and their Jacobian in [dtheta, dt, c]."""
        B = curve_basis(points)
        lifted = points + np.column_stack([np.zeros((len(points), 2)), B @ c])
        proj, J = project_jacobian(lifted, R, t, self.camera)
        by_height = J[:, 3:] @ R[:, 2]
        return proj, np.hstack([J, by_height[:, None] * np.repeat(B, 2, axis=0)])

    def fit(self, points, uv, R, t, c, steps=25):
        """Levenberg-Marquardt on pose and curvature. Returns R, t, c, cost / sigma^2, RSS."""
        s, sd, uv = self.sigma, self.config.curve_sd, uv.ravel()
        prior = np.r_[np.zeros(6), np.ones(3) / sd ** 2]

        def at(R, t, c):
            proj, J = self.system(points, R, t, c)
            r = proj - uv
            return r, J, float(r @ r) / s ** 2 + float(c @ c) / sd ** 2
        r, J, cost = at(R, t, c)
        damping = 1e-3
        for _ in range(steps):
            H = J.T @ J / s ** 2 + np.diag(prior)
            g = J.T @ r / s ** 2 + np.r_[np.zeros(6), c / sd ** 2]
            scale = 1 / np.sqrt(np.diag(H))
            step = -scale * np.linalg.solve(H * np.outer(scale, scale) + damping * np.eye(9), g * scale)
            new = exp_so3(step[:3]) @ R, t + step[3:6], c + step[6:]
            r2, J2, cost2 = at(*new)
            if cost2 <= cost:
                done = cost - cost2 < 1e-7 * (1 + cost)
                (R, t, c), r, J, cost, damping = new, r2, J2, cost2, damping * 0.1
                if done:
                    break
            else:
                damping *= 10
                if damping > 1e8:
                    break
        return R, t, c, cost, float(r @ r)

    def covariance(self, points, R, t, c, sigma):
        J = self.system(points, R, t, c)[1]
        H = J.T @ J / sigma ** 2 + np.diag(np.r_[np.zeros(6), np.ones(3) / self.config.curve_sd ** 2])
        scale = 1 / np.sqrt(np.diag(H))
        return np.linalg.inv(H * np.outer(scale, scale)) * np.outer(scale, scale)

    def best(self, states, ids, starts):
        points, uv = np.vstack([self.points[i] for i in ids]), np.vstack([states[i].corners for i in ids])
        fits = sorted((self.fit(points, uv, R, t, c) for R, t, c in starts), key=lambda f: f[3])
        return fits, points

    def surprise(self, states, i, rest, start):
        """chi2(8) of the corners of marker i against the sheet fitted to the others."""
        (f, *_), points = self.best(states, rest, [start])
        proj, J = self.system(self.points[i], *f[:3])
        r = states[i].corners.ravel() - proj
        S = J @ self.covariance(points, *f[:3], self.sigma) @ J.T + self.sigma ** 2 * np.eye(8)
        return float(r @ np.linalg.solve(S, r))

    def estimate(self, detections, speed=0.0, prediction=None):
        rigid = super().estimate(detections, speed, prediction)
        if rigid is None or len(rigid.markers) < 2:
            return rigid
        states, flat = rigid.markers, np.zeros(3)
        limit, gate = chi2.ppf(self.config.residual_p, 2), chi2.ppf(self.config.consensus_p, 8)
        ids = [i for i, s in states.items() if s.residual_stat <= limit]
        if len(ids) < 2:
            return rigid
        for i in ids:
            states[i].accepted, states[i].reason = True, ""
        R_all, t_all = self.joint(states, ids, self.best_start(states, ids))[0][:2]
        starts = [(R_all, t_all, flat), (mirrored(R_all, t_all), t_all, flat), (rigid.R, rigid.t, flat)]
        while True:
            fits, points = self.best(states, ids, starts)
            R, t, c, cost, rss = fits[0]
            if len(ids) <= 2:
                break
            for i in ids:
                states[i].consensus_stat = self.surprise(states, i, [j for j in ids if j != i], (R, t, c))
            worst = max(ids, key=lambda i: states[i].consensus_stat)
            if states[worst].consensus_stat <= gate:
                break
            states[worst].accepted, states[worst].reason = False, CONSENSUS
            ids.remove(worst)
            starts = [(R, t, c), (mirrored(R, t), t, flat), (rigid.R, rigid.t, flat)]
        ok = True
        if len(ids) == 2:
            ok = self.surprise(states, ids[0], ids[1:], (R, t, c)) <= gate
        other = [f for f in fits if np.linalg.norm(pose_error(f[0], f[1], R, t)[:3]) > np.radians(1)]
        gap = other[0][3] - cost if other else np.inf
        pose = self.with_covariance(R, t, rss, np.eye(6), 8 * len(ids) - 6, ids if ok else ids[:1], states,
                                    gap < self.config.mirror_limit and prediction is None, gap)
        pose.cov = self.covariance(points, R, t, c, pose.sigma_px)[:6, :6]
        pose.curvature_mm = c
        return pose
