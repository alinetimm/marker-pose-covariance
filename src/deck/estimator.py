"""Pose of the deck from 5 markers that check each other (steps 1 to 5 of DECK5_PLANO.md).

1. Each marker gives its two IPPE solutions, refined by Levenberg-Marquardt.
2. The solution of each marker is the one that agrees with the others: among the 2^n
   combinations, the one of least dispersion, in Mahalanobis units.
3. Two gates per marker. The residual of its own 4 corners against chi2(2), and its pose
   against the pose of all other accepted markers against chi2(6). The worst marker
   leaves first, and the others are tested again without it.
4. Joint PnP on the corners of the accepted markers, by Levenberg-Marquardt.
5. Covariance of that pose, with the noise estimated from the joint residual (online),
   with the inflated noise of the fit (fixed), or with both (combined).

With one marker there is nothing to compare with. The pose is still computed, but
`verified` is False, and an ambiguous marker is only accepted if a predicted pose can
choose between its two solutions. With two markers that disagree, the consensus cannot
say which one is wrong, and the predicted pose or the smaller residual decides. From far
and from the front the whole deck has a mirrored pose too: when both fit the corners about
equally well, the prediction chooses, and without one the pose is marked `ambiguous`.
"""
from dataclasses import dataclass, field
from itertools import combinations, product

import cv2
import numpy as np
from scipy.stats import chi2

from src.covariance import sigma_at_speed
from src.geometry import pose_error
from src.pose import Camera

RESIDUAL, CONSENSUS, AMBIGUITY = "residuo", "consenso", "ambiguidade"
ONLINE, FIXED, COMBINED = "online", "fixed", "combined"
LM_STEPS = 15
PAIR_CAP = float(chi2.ppf(0.9999, 6))      # a wrong marker counts this much per pair and no more


@dataclass
class Config:
    """Gate limits and noise. Provisional until the fit on D0 and D1 (decisions D7 and D8)."""
    base_px: float = 0.362            # speed model of the single marker, maximum likelihood fit on E1
    gain: float = 0.116               # sigma^2 = base^2 + (gain v)^2, v in px/frame
    residual_p: float = 0.99
    consensus_p: float = 0.999
    ambiguity_ratio: float = 3.0      # one marker: second over first reprojection error of the IPPE
    mirror_limit: float = 9.0         # deck: (RSS of the mirrored pose - RSS) / sigma^2 below this is ambiguous
    covariance: str = COMBINED
    prior_dof: float = 8.0            # weight of the fixed noise in the combined covariance
    gates: bool = True
    consensus: bool = True
    # Noise behind the covariance of the pose. The errors of the sheet do not average out over the
    # markers, so the joint pose needs more than the noise of one marker. None: the same noise.
    pose_base_px: float | None = None
    pose_gain: float | None = None
    online_scale: float = 1.0         # factor on the noise read from the joint residual

    def sigma(self, speed):
        return float(sigma_at_speed(speed, self.base_px, self.gain))

    def pose_sigma(self, speed):
        if self.pose_base_px is None:
            return self.sigma(speed)
        return float(sigma_at_speed(speed, self.pose_base_px, self.pose_gain))


@dataclass
class MarkerState:
    """One detected marker: its solutions, the chosen one and what the gates said."""
    id: int
    corners: np.ndarray
    solutions: list                   # [(R, t, rss)] of the marker in the camera frame
    ratio: float                      # reprojection error of the second solution over the first
    chosen: int = 0
    accepted: bool = True
    reason: str = ""
    residual_stat: float = 0.0        # RSS / sigma^2, chi2(2)
    consensus_stat: float = float("nan")   # chi2(6)
    deck: list = field(default_factory=list)   # [(R, t, Sigma)] of the deck implied by each solution


@dataclass
class DeckPose:
    R: np.ndarray
    t: np.ndarray
    cov: np.ndarray                   # the variant chosen in Config.covariance
    unit_cov: np.ndarray              # for 1 px of noise
    sigma_px: float                   # noise behind cov
    sigma_online_px: float            # sqrt(RSS / (2N - 6))
    sigma_fixed_px: float
    dof: int                          # 2N - 6
    accepted: list
    verified: bool                    # at least two markers agree
    markers: dict                     # id -> MarkerState, accepted or not
    ambiguous: bool = False           # two poses fit the image about equally well and nothing chose between them
    mirror_gap: float = float("inf")  # (RSS of the mirrored pose - RSS) / sigma^2


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def project_jacobian(points, R, t, camera):
    """Projections (2N,) and their analytic Jacobian in [dtheta, dt], left perturbation.

    Same quantity as src.covariance.jacobian, which uses finite differences and costs 12
    projections. cv2 gives d/dt, and X = R P + t turns with dtheta as -[R P]x.
    """
    uv, J = cv2.projectPoints(points, cv2.Rodrigues(R)[0], t, camera.K, camera.dist)
    Jt = J[:, 3:6].reshape(-1, 2, 3)
    p = points @ R.T
    turn = np.zeros((len(p), 3, 3))
    turn[:, 0, 1], turn[:, 0, 2], turn[:, 1, 2] = p[:, 2], -p[:, 1], p[:, 0]
    turn[:, 1, 0], turn[:, 2, 0], turn[:, 2, 1] = -p[:, 2], p[:, 1], -p[:, 0]
    return uv.ravel(), np.concatenate([Jt @ turn, Jt], 2).reshape(-1, 6)


def refine(points, uv, R, t, camera, steps=LM_STEPS):
    """Levenberg-Marquardt on the pose. Returns R, t, RSS and the covariance for 1 px of noise."""
    uv = uv.ravel()
    proj, J = project_jacobian(points, R, t, camera)
    r = proj - uv
    rss, damping = float(r @ r), 1e-4
    for _ in range(steps):
        scale = 1.0 / np.linalg.norm(J, axis=0)
        A = J * scale
        H, g = A.T @ A, A.T @ r
        step = -scale * np.linalg.solve(H + damping * np.eye(6), g)
        R_new, t_new = cv2.Rodrigues(step[:3])[0] @ R, t + step[3:]
        proj, J_new = project_jacobian(points, R_new, t_new, camera)
        r_new = proj - uv
        value = float(r_new @ r_new)
        if value <= rss:
            done = rss - value <= 1e-9 * (1e-6 + rss)
            R, t, r, J, rss, damping = R_new, t_new, r_new, J_new, value, damping * 0.1
            if done:
                break
        else:
            damping *= 10
            if damping > 1e6:
                break
    scale = 1.0 / np.linalg.norm(J, axis=0)
    A = J * scale
    return R, t, rss, np.linalg.inv(A.T @ A) * np.outer(scale, scale)


def mirrored(R, t):
    """Rotation whose normal is the reflection of R's about the line of sight.

    A planar target seen from far projects almost the same from both, so the least-squares
    pose has a second minimum near it. The whole deck has it too, not only one marker.
    """
    d, n = t / np.linalg.norm(t), R[:, 2]
    axis = np.cross(n, d)
    s = np.linalg.norm(axis)
    if s < 1e-6:
        return R
    return cv2.Rodrigues(axis / s * 2 * np.arctan2(s, n @ d))[0] @ R


def mahalanobis2(e, S):
    scale = 1.0 / np.sqrt(np.diag(S))
    z = e * scale
    return float(z @ np.linalg.solve(S * np.outer(scale, scale), z))


def solve_marker(corners, model, camera):
    """Both IPPE solutions after Levenberg-Marquardt, best first: [(R, t, rss, unit_cov)].

    The second one is dropped if the refinement takes it to the first or behind the camera.
    """
    n, rvecs, tvecs, _ = cv2.solvePnPGeneric(model.points, corners.reshape(-1, 1, 2), camera.K, camera.dist,
                                             flags=cv2.SOLVEPNP_IPPE)
    out = []
    for rvec, tvec in zip(rvecs[:n], tvecs[:n]):
        if not np.isfinite(tvec).all() or tvec[2, 0] <= 0:
            continue
        try:
            s = refine(model.points, corners, cv2.Rodrigues(rvec)[0], tvec.ravel(), camera)
        except np.linalg.LinAlgError:              # degenerate corners: no pose from this solution
            continue
        if s[1][2] > 0 and np.isfinite(s[2]):
            out.append(s)
    out.sort(key=lambda s: s[2])
    if len(out) == 2 and np.linalg.norm(pose_error(*out[0][:2], *out[1][:2])[:3]) < 1e-3:
        out.pop()
    return out


def deck_from_marker(R, t, unit_cov, model):
    """Deck pose and covariance implied by a marker pose, given where the marker sits on the deck."""
    R_deck = R @ model.R_target.T
    arm = R_deck @ model.t_target
    A = np.eye(6)
    A[3:, :3] = skew(arm)             # t_deck = t - R_deck c, which turns with dtheta as +[R_deck c]x
    return R_deck, t - arm, A @ unit_cov @ A.T


def pose_distance(a, b):
    """Squared Mahalanobis distance between two poses with independent errors."""
    return mahalanobis2(pose_error(a[0], a[1], b[0], b[1]), a[2] + b[2])


class DeckEstimator:
    def __init__(self, target, camera, config=None):
        self.target, self.config = target, config or Config()
        self.camera = Camera(np.asarray(camera.K, float), np.asarray(camera.dist, float))
        self.points = {i: np.ascontiguousarray(c, float) for i, c in target.markers.items()}

    def marker_states(self, detections, sigma):
        """Step 1. detections: {id: (4, 2) corners}."""
        states = {}
        for i, corners in detections.items():
            solutions = solve_marker(np.asarray(corners, float), self.target.models[i], self.camera)
            if not solutions:
                continue
            s = MarkerState(i, np.asarray(corners, float), [x[:3] for x in solutions], np.inf)
            if len(solutions) == 2:
                s.ratio = float(np.sqrt(solutions[1][2] / max(solutions[0][2], 1e-12)))
            s.residual_stat = solutions[0][2] / sigma ** 2
            s.deck = [deck_from_marker(R, t, sigma ** 2 * C, self.target.models[i]) for R, t, _, C in solutions]
            states[i] = s
        return states

    def choose_solutions(self, states, prediction=None):
        """Step 2. The combination of solutions with the least dispersion between markers."""
        ids = list(states)
        if len(ids) == 1:
            s = states[ids[0]]
            if prediction is not None and len(s.deck) == 2:
                s.chosen = int(np.argmin([np.linalg.norm(pose_error(*d[:2], *prediction[:2])[:3]) for d in s.deck]))
            return
        offsets = np.cumsum([0] + [len(states[i].deck) for i in ids])
        table = np.zeros((offsets[-1], offsets[-1]))
        for a, b in combinations(range(len(ids)), 2):
            for p, q in product(range(len(states[ids[a]].deck)), range(len(states[ids[b]].deck))):
                table[offsets[a] + p, offsets[b] + q] = min(
                    pose_distance(states[ids[a]].deck[p], states[ids[b]].deck[q]), PAIR_CAP)
        # The residual of each solution breaks ties between combinations that agree equally well.
        own = np.concatenate([[min(sol[2], 1e6) for sol in states[i].solutions] for i in ids]) / self.sigma ** 2
        combos = np.array(list(product(*[range(len(states[i].deck)) for i in ids]))) + offsets[:-1]
        cost = own[combos].sum(1)
        for a, b in combinations(range(len(ids)), 2):
            cost += table[combos[:, a], combos[:, b]]
        best = combos[int(np.argmin(cost))] - offsets[:-1]
        for i, c in zip(ids, best):
            states[i].chosen = int(c)

    def joint(self, states, ids, start):
        """Step 4. The two minima [(R, t, rss, unit_cov)] of the joint PnP on some markers, best first."""
        points, uv = np.vstack([self.points[i] for i in ids]), np.vstack([states[i].corners for i in ids])
        a = refine(points, uv, start[0], start[1], self.camera)
        R_mirror = mirrored(a[0], a[1])
        try:
            b = refine(points, uv, R_mirror, a[1], self.camera)
        except np.linalg.LinAlgError:                # the mirrored pose degenerates, so it is no rival
            return [a]
        same = np.trace(b[0].T @ a[0]) >= np.trace(b[0].T @ R_mirror)      # it came back to the first minimum
        return [a] if same or b[1][2] <= 0 else sorted((a, b), key=lambda s: s[2])

    def best_start(self, states, ids):
        """The chosen solution of the marker that best reprojects the corners of all of them."""
        points = np.vstack([self.points[i] for i in ids])
        uv = np.vstack([states[i].corners for i in ids])
        best = None
        for i in ids:
            R, t, _ = states[i].deck[states[i].chosen]
            e = np.linalg.norm(cv2.projectPoints(points, cv2.Rodrigues(R)[0], t, self.camera.K,
                                                 self.camera.dist)[0].reshape(-1, 2) - uv, axis=1)
            e = float(np.median(e.reshape(-1, 4).mean(1)))        # one wrong marker does not choose the start
            if best is None or e < best[0]:
                best = e, (R, t)
        return best[1]

    def apply_gates(self, states, prediction=None):
        """Step 3. Marks the rejected markers and returns the accepted ids."""
        c = self.config
        residual_limit, consensus_limit = chi2.ppf(c.residual_p, 2), chi2.ppf(c.consensus_p, 6)
        for s in states.values():
            s.residual_stat = s.solutions[s.chosen][2] / self.sigma ** 2
            if s.residual_stat > residual_limit:
                s.accepted, s.reason = False, RESIDUAL
        ids = [i for i, s in states.items() if s.accepted]
        while len(ids) >= 2:
            for i in ids:
                rest = [j for j in ids if j != i]
                if len(rest) == 1:
                    other = states[rest[0]].deck[states[rest[0]].chosen]
                else:
                    R, t, _, C = self.joint(states, rest, self.best_start(states, rest))[0]
                    other = R, t, self.sigma ** 2 * C
                states[i].consensus_stat = pose_distance(states[i].deck[states[i].chosen], other)
            worst = max(ids, key=lambda i: states[i].consensus_stat)
            if states[worst].consensus_stat <= consensus_limit:
                return ids
            if len(ids) == 2:
                worst = self.odd_one_of_two(states, ids, prediction)
            states[worst].accepted, states[worst].reason = False, CONSENSUS
            ids.remove(worst)
        return ids

    @staticmethod
    def odd_one_of_two(states, ids, prediction):
        """Two markers disagree: the one further from the prediction leaves, or the one of larger residual."""
        if prediction is not None:
            return max(ids, key=lambda i: pose_distance(states[i].deck[states[i].chosen], prediction))
        return max(ids, key=lambda i: states[i].residual_stat)

    def estimate(self, detections, speed=0.0, prediction=None):
        """Steps 1 to 5 for one frame.

        detections: {id: corners (4, 2)}; speed: px/frame of the corners; prediction: optional
        (R, t, Sigma) of the deck from past frames, used only where the markers cannot decide.
        Returns a DeckPose, or None if no marker can be solved.
        """
        try:
            return self.solve(detections, speed, prediction)
        except np.linalg.LinAlgError:                # no information in the corners: a frame without a pose
            return None

    def solve(self, detections, speed, prediction):
        c = self.config
        self.sigma, self.pose_sigma = c.sigma(speed), c.pose_sigma(speed)
        states = self.marker_states(detections, self.sigma)
        if not states:
            return None
        if c.consensus:
            self.choose_solutions(states, prediction)
        ids = self.apply_gates(states, prediction) if c.gates else list(states)
        if not ids:                                  # every marker failed: keep the pose of the least bad
            ids = [min(states, key=lambda i: states[i].residual_stat)]
        lone = len(ids) == 1
        if lone:                                     # the two minima are the IPPE solutions, weighed in step 2
            s = states[ids[0]]
            order = [s.chosen] + [k for k in range(len(s.deck)) if k != s.chosen]
            minima = [refine(self.points[ids[0]], s.corners, *s.deck[k][:2], self.camera) for k in order]
            unclear = c.gates and s.ratio < c.ambiguity_ratio
        else:
            minima = self.joint(states, ids, self.best_start(states, ids))
            unclear = len(minima) > 1 and (minima[1][2] - minima[0][2]) / self.sigma ** 2 < c.mirror_limit
            if unclear and prediction is not None:
                minima.sort(key=lambda m: np.linalg.norm(pose_error(*m[:2], *prediction[:2])[:3]))
        ambiguous = unclear and prediction is None
        if lone and ambiguous and states[ids[0]].accepted:
            states[ids[0]].accepted, states[ids[0]].reason = False, AMBIGUITY
        R, t, rss, unit = minima[0]
        gap = (minima[1][2] - rss) / self.sigma ** 2 if len(minima) > 1 else np.inf
        accepted = [i for i in ids if states[i].accepted]
        return self.with_covariance(R, t, rss, unit, 8 * len(ids) - 6, accepted, states, ambiguous, gap)

    def with_covariance(self, R, t, rss, unit, dof, accepted, states, ambiguous, mirror_gap):
        """Step 5."""
        c, fixed = self.config, self.pose_sigma
        rss = rss * c.online_scale ** 2
        online = float(np.sqrt(rss / dof))
        sigma = {ONLINE: online, FIXED: fixed,
                 COMBINED: float(np.sqrt((c.prior_dof * fixed ** 2 + rss) / (c.prior_dof + dof)))}[c.covariance]
        return DeckPose(R, t, sigma ** 2 * unit, unit, sigma, online, fixed, dof, accepted, len(accepted) >= 2,
                        states, ambiguous, mirror_gap)


def centre_only(detections, centre_id=4):
    """Baseline A: the detections a single-marker estimator would have."""
    return {i: c for i, c in detections.items() if i == centre_id}
