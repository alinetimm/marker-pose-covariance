"""Landing on a moving deck, simulated with the detection and the corner noise of the recordings.

World: x and y horizontal, z down, mm and s. The camera looks down, fixed to the vehicle, so it
tilts with the acceleration. The deck heaves, rolls, pitches and moves forward. In each processed
frame the corners of the target are projected, lost or disturbed, and given to the estimator of the
paper. The vehicle only knows those poses and its own attitude and acceleration. The images are
processed on the boat, so the pose comes late and some frames never arrive.

Everything in Scenario and Vehicle marked PROVISIONAL has no measurement of the Hydrone or of the
Whiteboat behind it.
"""
from collections import deque
from dataclasses import dataclass, replace
from types import SimpleNamespace

import cv2
import numpy as np

from src.deck.estimator import DeckEstimator
from src.deck.target import DeckTarget
from src.geometry import exp_so3
from src.pose import marker_model

G = 9810.0
IMAGE = (1280, 960)                     # of the bench camera


@dataclass
class Vehicle:
    """PROVISIONAL: a multirotor that follows a velocity command."""
    camera_height: float = 250.0        # of the camera over the deck, landed
    start_height: float = 5000.0
    v_max: float = 1500.0
    a_max: float = 2500.0
    lag_s: float = 0.35                 # of the velocity response
    gain: float = 2.2                   # horizontal position loop, 1/s
    gust: float = 300.0                 # sd of the acceleration from wind, mm/s^2
    gust_s: float = 1.0
    attitude_deg: float = 1.0           # sd of the constant error of the attitude, per axis
    descent: float = 600.0              # above 1.5 m; half of it below
    touch: float = 350.0
    delay_s: float = 0.0                # from the image to the command that uses it, whole frames
    compensate: bool = True             # carries the late pose to the present with the stamps and the own acceleration
    stamp_error_s: float = 0.0          # part of the delay that the stamps miss, whole frames


@dataclass
class Scenario:
    """PROVISIONAL sea: amplitudes of the deck, with the main period."""
    name: str = "moderate"
    tilt_deg: float = 8.0
    heave: float = 150.0
    period_s: float = 3.5
    speed: float = 500.0
    cover_rate: float = 0.0             # events per second that hide a disc of the target (water, shade, glare)
    cover_s: float = 1.0
    cover_radius: float = 60.0
    outage_rate: float = 0.0            # events per second in which no frame arrives (radio, spray, glare)
    outage_s: float = 0.5               # mean duration of each one, exponential
    blind_height: float = 0.0           # of the camera over the deck, below which no marker is seen


SEAS = {"calm": Scenario("calm", 3.0, 50.0, 4.0, 0.0), "moderate": Scenario(),
        "rough": Scenario("rough", 15.0, 300.0, 3.0, 500.0)}


@dataclass
class Rule:
    """When to descend, wait, climb and commit. PROVISIONAL limits."""
    active: bool = True                 # False: go down at the same speeds whatever is seen
    use_angle: bool = True              # the last step waits for a level deck
    wait_s: float = 0.4                 # without a pose: stop the descent
    climb_s: float = 2.0                # without a pose: climb
    cone: tuple = (80.0, 0.12)          # horizontal error allowed to descend: a + b * height
    decide_height: float = 700.0        # last height at which it waits, raised if the target does not fit
    level_deg: float = 5.0              # predicted tilt of the deck at the touch
    max_s: float = 90.0


@dataclass
class Limits:
    """PROVISIONAL good landing."""
    offset: float = 150.0
    tilt_deg: float = 8.0
    slip: float = 400.0                 # horizontal speed against the deck, mm/s


def square(side, centre=(0.0, 0.0)):
    h = side / 2
    return np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]], float) + [*centre, 0.0]


def make_target(markers):
    return DeckTarget(markers, {i: marker_model(c) for i, c in markers.items()}, None, None, None, "", {}, False)


def designs(target):
    """Targets compared. `target` is the sheet of the bench, 420 x 297 mm."""
    sheet = target.markers
    double = {i: 2 * c for i, c in sheet.items()}
    return {"small": make_target({4: sheet[4]}), "large": make_target({4: square(260.0)}), "deck": make_target(sheet),
            "large x2": make_target({4: square(520.0)}), "deck x2": make_target(double),
            "nested": make_target({**sheet, **{5 + i: double[i] for i in range(4)}})}


def fit_height(target, camera, room=1.25, image=IMAGE):
    """Height over which at least one marker, with its border, fits in the image of a centred camera.

    room: margin for the offset and for the tilt of the vehicle.
    """
    reach = [np.abs(c[:, :2]).max(0) + np.linalg.norm(c[1] - c[0]) / 8 for c in target.markers.values()]
    return room * min(float((2 * r * camera.K[0, 0] / np.array(image)).max()) for r in reach)


class Waves:
    """Sum of three sines around the main period, so the deck does not repeat itself."""

    def __init__(self, rng, amplitude, period):
        self.f = 2 * np.pi / (period * np.array([0.8, 1.0, 1.3]))
        self.a = amplitude * np.array([0.3, 0.5, 0.2]) * rng.choice([-1, 1], 3)
        self.p = rng.uniform(0, 2 * np.pi, 3)

    def __call__(self, t):
        return float(np.sum(self.a * np.sin(self.f * t + self.p)))


class Deck:
    def __init__(self, rng, s):
        self.roll, self.pitch = (Waves(rng, np.radians(s.tilt_deg), s.period_s * k) for k in (1.0, 1.2))
        self.heave, self.v = Waves(rng, s.heave, s.period_s), s.speed

    def R(self, t):
        return exp_so3([self.roll(t), 0, 0]) @ exp_so3([0, self.pitch(t), 0])

    def position(self, t):
        return np.array([self.v * t, 0.0, self.heave(t)])


def tilt(R):
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


class Eye:
    """What the camera gives: corners in px, with misses, noise and things that cover the target."""

    def __init__(self, rng, target, camera, scenario, vision, image=IMAGE):
        self.rng, self.target, self.camera, self.s, self.v, self.image = rng, target, camera, scenario, vision, image
        self.slow, self.before, self.cover, self.speed = {}, {}, None, 0.0
        self.extent = np.abs(np.vstack(list(target.markers.values()))[:, :2]).max(0)

    def __call__(self, R, p, t, dt):
        """Corners of the detected markers; R, p: deck in the camera frame."""
        if self.cover is not None and t > self.cover[0]:
            self.cover = None
        if self.cover is None and self.rng.random() < self.s.cover_rate * dt:
            self.cover = t + self.s.cover_s, self.rng.uniform(-self.extent, self.extent)
        seen, moves = {}, []
        for i, c in self.target.markers.items():
            if (c @ R[2] + p[2]).min() < 30:
                continue
            uv = cv2.projectPoints(c, cv2.Rodrigues(R)[0], p, self.camera.K, self.camera.dist)[0].reshape(-1, 2)
            if i in self.before:
                moves.append(np.linalg.norm(uv - self.before[i], axis=1).mean() / (dt * 30))
            self.before[i] = uv
            side = np.linalg.norm(uv - np.roll(uv, -1, 0), axis=1).min()
            margin = side / 8                                        # white border the detector needs
            if uv.min() < margin or (uv > np.array(self.image) - margin).any():
                continue
            if self.cover is not None:
                low, high = c[:, :2].min(0), c[:, :2].max(0)
                if np.linalg.norm(np.clip(self.cover[1], low, high) - self.cover[1]) < self.s.cover_radius:
                    continue
            if self.rng.random() > 1 / (1 + (self.v["half_px"] / side) ** self.v["slope"]):
                continue
            seen[i] = uv
        self.speed = float(np.mean(moves)) if moves else 0.0
        sd = np.hypot(self.v["base_px"], self.v["gain"] * self.speed)
        keep = np.exp(-dt / self.v["memory_s"])                      # half of the variance changes slowly
        out = {}
        for i, uv in seen.items():
            old = self.slow.get(i, self.rng.normal(size=(4, 2)))
            self.slow[i] = keep * old + np.sqrt(1 - keep ** 2) * self.rng.normal(size=(4, 2))
            out[i] = uv + sd * (self.slow[i] + self.rng.normal(size=(4, 2))) / np.sqrt(2)
        return out


class Relative:
    """Kalman filter of the deck position and velocity against the vehicle, in level axes."""

    def __init__(self, accel=700.0):
        self.x, self.P, self.accel, self.refused, self.age = None, None, accel, 0, np.inf

    def predict(self, dt, own_accel):
        self.age += dt
        if self.x is None:
            return
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        B = np.vstack([dt ** 2 / 2 * np.eye(3), dt * np.eye(3)])
        self.x = F @ self.x - B @ own_accel
        self.P = F @ self.P @ F.T + self.accel ** 2 * B @ B.T

    def update(self, z, S):
        if self.x is None:
            self.x, self.P = np.r_[z, 0, 0, 0], np.diag(np.r_[np.diag(S), [1000.0 ** 2] * 3])
            self.age = 0.0
            return
        e, C = z - self.x[:3], self.P[:3, :3] + S
        if e @ np.linalg.solve(C, e) > 21.1 and self.refused < 5:     # chi2(3), 99.99%
            self.refused += 1
            return
        if self.refused >= 5:
            self.x, self.refused = None, 0
            return self.update(z, S)
        K = np.linalg.solve(C, self.P[:3]).T
        self.x, self.P, self.refused, self.age = self.x + K @ e, self.P - K @ self.P[:3], 0, 0.0


PERIODS = np.arange(1.5, 7.0, 0.5)
PAIRS = [2 * np.pi / np.array([p, q]) for p in PERIODS for q in PERIODS if q > p + 0.4]


def predicted_tilt(history, ahead):
    """Tilt of the deck in `ahead` s, deg: two sines per axis fitted to the last 4 s, or None.

    history: [(t, nx, ny)] with the horizontal part of the deck normal.
    """
    h = np.array(history)
    if len(h) < 20 or h[-1, 0] - h[0, 0] < 2.0:
        return None
    t, y = h[:, 0] - h[-1, 0], h[:, 1:]
    best = np.full(2, np.inf)
    out = np.zeros(2)
    for w in PAIRS:
        A = np.hstack([np.sin(np.outer(t, w)), np.cos(np.outer(t, w))])
        q = np.linalg.solve(A.T @ A + 1.7e-4 * len(t) * np.eye(4), A.T @ y)
        cost = ((A @ q - y) ** 2).sum(0)
        value = np.r_[np.sin(w * ahead), np.cos(w * ahead)] @ q
        out, best = np.where(cost < best, value, out), np.minimum(cost, best)
    return float(np.degrees(np.arcsin(min(1.0, np.linalg.norm(out)))))


def land(seed, target, camera, config, scenario, vision, vehicle=None, rule=None, limits=None, fps=15, trace=None,
         perfect=False, image=IMAGE):
    """One landing. Returns a dict with the outcome and the state at the touch.

    perfect: the vehicle is given the true pose in every frame, which leaves only the error of the control.
    """
    v, rule, limits = vehicle or Vehicle(), rule or Rule(), limits or Limits()
    rng = np.random.default_rng(seed)
    deck, eye = Deck(rng, scenario), Eye(rng, target, camera, scenario, vision, image)
    if rule.active:
        rule = replace(rule, decide_height=max(rule.decide_height, fit_height(target, camera, image=image)))
    est, track = DeckEstimator(target, camera, config), Relative()
    dt, steps = 1 / fps, 4
    fine = dt / steps
    pos = np.r_[rng.normal(0, 400, 2), -v.start_height]
    vel, accel, gust = np.array([deck.v, 0.0, 0.0]), np.zeros(3), np.zeros(3)
    wrong = exp_so3(np.r_[np.radians(rng.normal(0, v.attitude_deg, 2)), 0])
    history, t, committed, climbs, climbing, touch_at = [], 0.0, False, 0, False, 0.0
    decay = np.exp(-fine / v.gust_s)
    link, outage_end = np.random.default_rng([seed, 1]), 0.0          # its own draws: the sea is the same with and without outages
    late, sent, now = round(v.delay_s / dt), deque(), None
    while t < rule.max_s:
        # ---- what is seen
        a = accel / G
        Rv = exp_so3([a[1], -a[0], 0])                                # camera to world: leans into the acceleration
        Rc, pc = Rv.T @ deck.R(t), Rv.T @ (deck.position(t) - pos)
        pose = None
        seen = eye(Rc, pc, t, dt)
        blind = pc @ Rc[:, 2] < scenario.blind_height
        if blind:
            seen = {}
        if perfect and not blind:
            pose = SimpleNamespace(R=Rc, t=pc, cov=np.eye(6) * 1e-4, accepted=[0, 1], ambiguous=False)
        elif seen:
            pose = est.estimate(seen, eye.speed)
        if t >= outage_end and link.random() < scenario.outage_rate * dt:
            outage_end = t + link.exponential(scenario.outage_s)
        sent.append((t, None if t < outage_end else pose, Rv, accel.copy()))
        if len(sent) > late:                                          # the frame that arrives now
            taken, pose, Rv_then, accel_then = sent.popleft()
            track.predict(dt, accel_then)
        else:
            pose = None
        if pose is not None and pose.t[2] > 0:
            level = wrong @ Rv_then
            S = level @ pose.cov[3:, 3:] @ level.T + np.eye(3) * (np.radians(v.attitude_deg) * pose.t[2]) ** 2
            track.update(level @ pose.t, S)
            sure = pose.accepted and not pose.ambiguous if config.gates else True
            if sure and np.degrees(np.sqrt(np.trace(pose.cov[:3, :3]))) < 5:
                history.append((taken, *(level @ pose.R)[:2, 2]))
                history = [h for h in history if h[0] > taken - 4]
        # ---- what is decided
        want = np.zeros(3)
        now = track.x
        if now is not None and v.compensate:
            for *_, own in list(sent)[round(v.stamp_error_s / dt):]:
                now = np.r_[now[:3] + now[3:] * dt - own * dt ** 2 / 2, now[3:] - own * dt]
        if now is not None:
            rel, rel_v = now[:3], now[3:]
            # the velocity of the deck in the world: what is known of the vehicle plus the relative one
            height, off = rel[2], np.linalg.norm(rel[:2])
            want[:2] = vel[:2] + rel_v[:2] + v.gain * rel[:2]
            down = v.descent if height > 1500 else v.descent / 2
            if not rule.active:
                want[2] = down if height > 450 else v.touch
            else:
                ok = track.age < rule.wait_s and off < rule.cone[0] + rule.cone[1] * height
                if track.age > rule.climb_s and not committed:
                    climbs += not climbing
                    climbing = True
                    want[:2] = np.clip(want[:2], -v.v_max, v.v_max) if track.age < 4 else vel[:2] * 0.95
                    want[2] = -400.0 if height < v.start_height else 0.0
                elif committed:
                    # against the deck, which heaves, and on time for the instant of the forecast
                    left = max(touch_at - t, 0.2) if rule.use_angle else (height - v.camera_height) / v.touch
                    pace = np.clip((height - v.camera_height) / left, v.touch / 2, 2 * v.touch)
                    want[2] = vel[2] + rel_v[2] + pace
                    if off > limits.offset and height > v.camera_height + 250 and track.age < rule.wait_s:
                        committed = False
                else:
                    climbing = False
                    if ok and height > rule.decide_height:
                        want[2] = min(down, 1.5 * (height - rule.decide_height) + 100)
                    elif ok:
                        ahead = max(height - v.camera_height, 0) / v.touch + v.lag_s
                        fresh = history and history[-1][0] > t - 0.5 - v.delay_s
                        angle = predicted_tilt(history, t + ahead - history[-1][0]) if rule.use_angle and fresh else None
                        committed = angle is not None and angle < rule.level_deg if rule.use_angle else True
                        touch_at = t + ahead
                        want[2] = rel_v[2] + vel[2] + 2.0 * (height - rule.decide_height + 50)
                    else:
                        want[2] = 0.0 if height > rule.decide_height else -100.0
        want[:2] *= min(1.0, v.v_max / max(np.linalg.norm(want[:2]), 1e-9))
        # ---- what happens until the next frame
        for _ in range(steps):
            gust = decay * gust + np.sqrt(1 - decay ** 2) * rng.normal(0, v.gust, 3) * [1, 1, 0.5]
            push = (want - vel) / v.lag_s
            accel = push * min(1.0, v.a_max / max(np.linalg.norm(push), 1e-9)) + gust
            vel, pos, t = vel + accel * fine, pos + vel * fine, t + fine
            Rd, d = deck.R(t), pos - deck.position(t)
            gap = -(Rd[:, 2] @ d)                                     # height over the plane of the deck
            if trace is not None and not trace.get("stop"):
                trace.setdefault("t", []).append(t), trace.setdefault("height", []).append(gap)
                trace.setdefault("offset", []).append(np.linalg.norm((Rd.T @ d)[:2])), trace.setdefault("tilt", []).append(tilt(Rd))
                trace.setdefault("seen", []).append(len(seen)), trace.setdefault("committed", []).append(committed)
            if gap <= v.camera_height:
                offset = float(np.linalg.norm((Rd.T @ d)[:2]))
                slip = float(np.linalg.norm((vel - [deck.v, 0, 0])[:2]))
                angle = tilt(Rd)
                good = offset < limits.offset and angle < limits.tilt_deg and slip < limits.slip
                return {"outcome": "good" if good else "bad", "time": t, "offset": offset, "tilt": angle, "slip": slip,
                        "blind_s": float(min(track.age, 99.0)), "climbs": climbs}
        if gap > 1.5 * v.start_height + 2000:
            break
    return {"outcome": "none", "time": t, "offset": np.nan, "tilt": np.nan, "slip": np.nan, "blind_s": np.nan, "climbs": climbs}


__all__ = ["Vehicle", "Scenario", "SEAS", "Rule", "Limits", "designs", "land", "predicted_tilt", "fit_height", "Relative", "Eye", "Deck",
           "make_target", "square", "tilt", "replace"]
