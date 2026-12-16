"""Constant-velocity EKF on the deck pose (step 6 of DECK5_PLANO.md).

State: R, t, angular velocity w (rad/s) and velocity v (mm/s), in the camera frame. The
error is [dtheta, dt, dw, dv], with dtheta on the left of R as everywhere in this project.
The deck turns about its own origin, so rotation and translation have separate motion models.

Without a measurement the covariance grows, as in Section III-E, by a term proportional to
the number of frames without detection (`loss_growth`), plus the motion model. The density
of that model is measured on the deck itself: how much its velocity changed over 0.3 s
during the last 2 s. A density tuned to follow the deck frame by frame is too small here,
because the acceleration of a rocking deck keeps its sign for much longer than a frame.
"""
import json
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2

from src.deck.estimator import mahalanobis2
from src.deck.target import ROOT
from src.geometry import exp_so3, pose_error

FPS = 30.0


def single_marker_growth(path=ROOT / "results/occlusion.json"):
    """Variance per frame without detection measured in Section III-E, ordered [rot, trans]."""
    q = json.loads(path.read_text(encoding="utf-8"))["methods"]["ring"]["q_sd_per_sqrt_frame"]
    return np.r_[np.radians(q["rot_deg"]), q["trans_mm"]] ** 2


@dataclass
class FilterConfig:
    """Provisional until the fit on D0 and D1."""
    rot_density: float = 0.1          # white angular acceleration, rad^2/s^3
    trans_density: float = 2e3        # white acceleration, mm^2/s^3
    max_scale: float = 300.0          # the density adapts up to this factor when the deck moves faster
    surprise: float = 12.0            # chi2(6) value above which the density grows (6% of good frames)
    adapt_gain: float = 1.0           # density *= (nis / surprise) ** gain, at most 10 per frame
    calm_s: float = 3.0               # and it decays back with this time constant
    gate_p: float = 0.9999            # measurement against prediction, chi2(6)
    max_rejections: int = 3           # then the measurement is believed and the filter restarts
    max_coast_s: float = 1.5          # longer without a measurement: lost
    w_sd: float = 1.5                 # rad/s, at the start
    v_sd: float = 400.0               # mm/s, at the start
    lag_s: float = 0.3                # velocity changes are measured over this time
    memory_s: float = 2.0             # in this last stretch of the sequence
    loss_margin: float = 1.0          # on the measured density
    loss_floor: tuple = (0.01, 2e2)   # smallest densities during a loss, rotation and translation
    loss_growth: np.ndarray = field(default_factory=single_marker_growth)


class PoseFilter:
    def __init__(self, config=None):
        self.config = config or FilterConfig()
        self.reset()

    def reset(self):
        self.R, self.loss_density, self.velocities = None, None, deque()
        self.scale, self.rejections, self.coast_s, self.clock = 1.0, 0, 0.0, 0.0

    @property
    def started(self):
        return self.R is not None

    @property
    def lost(self):
        return not self.started or self.coast_s > self.config.max_coast_s + 1e-6

    @property
    def pose(self):
        """(R, t, 6 x 6 covariance)."""
        return self.R, self.t, self.P[:6, :6]

    def start(self, R, t, cov):
        self.reset()
        self.R, self.t = np.array(R, float), np.array(t, float).ravel()
        self.w, self.v = np.zeros(3), np.zeros(3)
        self.P = np.zeros((12, 12))
        self.P[:6, :6] = cov
        self.P[6:, 6:] = np.diag([self.config.w_sd ** 2] * 3 + [self.config.v_sd ** 2] * 3)

    def predict(self, dt):
        """Advance to the next frame. The loss term enters from the first frame without a measurement."""
        c = self.config
        turn = exp_so3(self.w * dt)
        self.R, self.t = turn @ self.R, self.t + self.v * dt
        F = np.eye(12)
        F[:3, :3] = turn
        F[:6, 6:] = dt * np.eye(6)
        q = self.loss_density
        if q is None:
            q = self.scale * np.array([c.rot_density] * 3 + [c.trans_density] * 3)
        Q = np.zeros((12, 12))
        i = np.arange(6)
        Q[i, i], Q[i + 6, i + 6] = q * dt ** 3 / 3, q * dt
        Q[i, i + 6] = Q[i + 6, i] = q * dt ** 2 / 2
        self.P = F @ self.P @ F.T + Q
        self.scale = max(self.scale * np.exp(-dt / c.calm_s), 1.0)
        self.coast_s += dt
        self.clock += dt

    def measured_density(self):
        """Variance of the velocity change over lag_s, per second, in the last memory_s."""
        c = self.config
        usual = np.array([c.rot_density] * 3 + [c.trans_density] * 3) * self.scale
        times = np.array([s for s, _ in self.velocities])
        if len(times) < 5 or times[-1] - times[0] < 2 * c.lag_s:
            return usual                       # too young to know how the deck moves
        values = np.array([x for _, x in self.velocities])
        later = np.searchsorted(times, times + c.lag_s)
        first = np.flatnonzero(later < len(times))
        q = c.loss_margin * ((values[later[first]] - values[first]) ** 2).mean(0) / c.lag_s
        for part, floor in ((slice(0, 3), c.loss_floor[0]), (slice(3, 6), c.loss_floor[1])):
            q[part] = np.maximum(q[part], max(q[part].mean(), floor))
        return q

    def coast(self, dt):
        """Covariance of one more frame without a measurement, on top of predict."""
        if self.loss_density is None:
            self.loss_density = self.measured_density()
        self.P[np.arange(6), np.arange(6)] += self.config.loss_growth * dt * FPS

    def update(self, R, t, cov):
        """Use a measured pose. Returns True if it was accepted."""
        c = self.config
        e = pose_error(R, t, self.R, self.t)
        S = self.P[:6, :6] + cov
        nis = mahalanobis2(e, S)
        if nis > c.surprise:
            self.scale = min(self.scale * min((nis / c.surprise) ** c.adapt_gain, 10.0), c.max_scale)
        if nis > chi2.ppf(c.gate_p, 6):
            self.rejections += 1
            if self.rejections < c.max_rejections:
                return False
            self.start(R, t, cov)
            return True
        scale = 1.0 / np.sqrt(np.diag(S))
        gain = np.linalg.solve(S * np.outer(scale, scale), (self.P[:, :6] * scale).T).T * scale
        d = gain @ e
        A = np.eye(12)
        A[:, :6] -= gain
        self.P = A @ self.P @ A.T + gain @ cov @ gain.T
        self.R, self.t = exp_so3(d[:3]) @ self.R, self.t + d[3:6]
        self.w, self.v = self.w + d[6:9], self.v + d[9:]
        self.rejections, self.coast_s, self.loss_density = 0, 0.0, None
        self.velocities.append((self.clock, np.r_[self.w, self.v]))
        while self.clock - self.velocities[0][0] > c.memory_s:
            self.velocities.popleft()
        return True
