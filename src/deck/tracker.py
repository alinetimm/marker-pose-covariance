"""Frame by frame: detect, estimate, filter, and say in which state the deck is."""
from dataclasses import dataclass, field

import numpy as np

from src.deck.detect import MarkerDetector
from src.deck.estimator import DeckEstimator, DeckPose
from src.deck.filter import FPS, PoseFilter

DETECTED, PARTIAL, TRACKED, LOST = "DETECTADO", "PARCIAL", "RASTREADO", "PERDIDO"


@dataclass
class Frame:
    """Everything known about one frame. R, t, cov are the filtered pose, or None when lost."""
    state: str
    stamp: float
    R: np.ndarray | None = None
    t: np.ndarray | None = None
    cov: np.ndarray | None = None
    measured: DeckPose | None = None      # steps 1 to 5 alone
    used: bool = False                    # the filter accepted the measurement
    speed_px: float = 0.0
    coast_s: float = 0.0
    detections: dict = field(default_factory=dict)

    @property
    def n_accepted(self):
        return 0 if self.measured is None else len(self.measured.accepted)


class DeckTracker:
    def __init__(self, target, camera, config=None, filter_config=None, select=None):
        """select: optional function over {id: corners}, such as estimator.centre_only for the baseline."""
        self.n = len(target.markers) if select is None else 1
        self.detect, self.estimator = MarkerDetector(target), DeckEstimator(target, camera, config)
        self.filter, self.select = PoseFilter(filter_config), select
        self.previous, self.previous_stamp = {}, None

    def corner_speed(self, corners, dt):
        """Mean motion of the corners seen in both frames, in px per nominal frame."""
        common = [i for i in corners if i in self.previous]
        if not common or not dt:
            return None
        return float(np.mean([np.linalg.norm(corners[i] - self.previous[i], axis=1).mean() for i in common])) / (dt * FPS)

    def step(self, gray, stamp):
        return self.step_corners({i: c for i, (c, _) in self.detect(gray).items()}, stamp)

    def step_corners(self, corners, stamp):
        if self.select is not None:
            corners = self.select(corners)
        dt = None if self.previous_stamp is None else max(stamp - self.previous_stamp, 1e-4)
        f, prediction = self.filter, None
        if f.started and dt:
            f.predict(dt)
            if f.lost:
                f.reset()
            else:
                prediction = f.pose
        speed = self.corner_speed(corners, dt)
        self.last_speed = speed if speed is not None else getattr(self, "last_speed", 0.0) if corners else 0.0
        measured = self.estimator.estimate(corners, self.last_speed, prediction) if corners else None
        self.previous, self.previous_stamp = corners, stamp
        used = False
        if measured is not None and measured.accepted and not measured.ambiguous:
            if f.started:
                used = f.update(measured.R, measured.t, measured.cov)
            else:
                f.start(measured.R, measured.t, measured.cov)
                used = True
        if f.started and not used and dt:
            f.coast(dt)
        frame = Frame(LOST, stamp, measured=measured, used=used, speed_px=self.last_speed, detections=corners)
        if not f.started:
            return frame
        frame.R, frame.t, frame.cov = (np.array(x) for x in f.pose)
        frame.coast_s = f.coast_s
        frame.state = TRACKED if not used else DETECTED if len(measured.accepted) == self.n else PARTIAL
        return frame
