"""What the live deck demo shows and records, without camera, window or threads."""
from dataclasses import dataclass

import cv2
import numpy as np

from src.covariance import nees
from src.deck.estimator import FIXED, Config, DeckEstimator, centre_only
from src.deck.reference import ReferenceEstimator
from src.deck.tracker import DETECTED, LOST, PARTIAL, TRACKED, DeckTracker
from src.geometry import pose_error
from src.live import tip_ellipse
from src.pose import tilt_deg

GREEN, RED, YELLOW, WHITE, GRAY = (0, 200, 0), (0, 0, 255), (0, 255, 255), (255, 255, 255), (170, 170, 170)
STATE_COLOR = {DETECTED: GREEN, PARTIAL: YELLOW, TRACKED: YELLOW, LOST: RED}
AXIS_MM, TIP_MM, N_SIGMA = 80.0, 100.0, 3.0
NOT_SEEN = "nao visto"


@dataclass
class Shown:
    """One pose as it goes to the screen and to the CSV."""
    state: str
    R: np.ndarray | None = None
    t: np.ndarray | None = None
    cov: np.ndarray | None = None
    sigma_online_px: float = float("nan")


@dataclass
class Check:
    """Comparison with the reference of one frame. None where there was nothing to compare."""
    frame: int
    source: str
    deck: tuple | None            # (rotation error in deg, translation error in mm, NEES)
    centre: tuple | None


class LivePipeline:
    """Deck estimator with filter, and the single centre marker of the paper's baseline, on the
    same detections. The baseline has no gates, no consensus and no filter: the solution of
    smaller reprojection error, frame by frame."""

    def __init__(self, target, camera, config=None, filter_config=None):
        self.target, self.camera = target, camera
        self.tracker = DeckTracker(target, camera, config, filter_config)
        base = config or Config()
        self.baseline = DeckEstimator(target, camera, Config(base_px=base.base_px, gain=base.gain, covariance=FIXED,
                                                             gates=False, consensus=False))

    def step(self, gray, stamp):
        """(tracker Frame, Shown of the deck, Shown of the centre marker)."""
        f = self.tracker.step(gray, stamp)
        deck = Shown(f.state, f.R, f.t, f.cov, f.measured.sigma_online_px if f.measured else float("nan"))
        only = centre_only(f.detections)
        c = self.baseline.estimate(only, f.speed_px) if only else None
        centre = Shown(LOST) if c is None else Shown(DETECTED, c.R, c.t, c.cov, c.sigma_online_px)
        return f, deck, centre


def compare(shown, reference):
    if shown.R is None:
        return None
    e = pose_error(shown.R, shown.t, reference.R, reference.t)
    return (float(np.degrees(np.linalg.norm(e[:3]))), float(np.linalg.norm(e[3:])), nees(e, shown.cov + reference.cov))


class Checker:
    """Reference check of chosen frames. The estimates never use it."""

    def __init__(self, target, camera):
        self.reference = ReferenceEstimator(target, camera)

    def __call__(self, frame, gray, deck, centre):
        reference = self.reference.step(gray, frame)
        if reference is None:
            return None
        return Check(frame, reference.source, compare(deck, reference), compare(centre, reference))


def marker_label(f, i):
    if f.measured is None or i not in f.measured.markers:
        return NOT_SEEN
    s = f.measured.markers[i]
    return "aceito" if s.accepted else s.reason


def polygon(view, corners, color, width):
    cv2.polylines(view, [np.rint(np.clip(corners, -1e4, 1e4)).astype(np.int32)], True, color, width, cv2.LINE_AA)


def text(view, words, at, color, size=0.7):
    at = tuple(int(v) for v in at)
    cv2.putText(view, words, at, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(view, words, at, cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)


def draw_markers(view, f, target, camera):
    """Accepted in green, rejected in red with the reason, unseen in thin gray where the pose puts them."""
    for i, nominal in target.markers.items():
        label = marker_label(f, i)
        if label != NOT_SEEN:
            corners, color = f.measured.markers[i].corners, GREEN if label == "aceito" else RED
            polygon(view, corners, color, 3)
            text(view, f"{i}" if label == "aceito" else f"{i} {label}", corners.min(0) - [0, 8], color)
        elif f.R is not None:
            corners = cv2.projectPoints(nominal, cv2.Rodrigues(f.R)[0], f.t, camera.K, camera.dist)[0].reshape(-1, 2)
            polygon(view, corners, GRAY, 1)


def draw_pose(view, shown, camera, gain):
    """Axes of the deck and the 3-sigma ellipse of the tip of its normal."""
    if shown.R is None:
        return
    rvec = cv2.Rodrigues(shown.R)[0]
    cv2.drawFrameAxes(view, camera.K, camera.dist, rvec, shown.t.reshape(3, 1), AXIS_MM, 3)
    centre, axes, angle = tip_ellipse(shown.R, shown.t, shown.cov, camera, TIP_MM, N_SIGMA, gain)
    base = cv2.projectPoints(np.zeros((1, 3)), rvec, shown.t, camera.K, camera.dist)[0].ravel()
    if not (np.isfinite(centre).all() and np.isfinite(axes).all()):
        return
    limit = max(view.shape)
    centre, base = (np.rint(np.clip(p, -limit * 4, limit * 4)).astype(int) for p in (centre, base))
    cv2.line(view, tuple(map(int, base)), tuple(map(int, centre)), WHITE, 1, cv2.LINE_AA)
    cv2.ellipse(view, tuple(map(int, centre)), tuple(int(min(a, limit)) + 1 for a in axes), angle, 0, 360,
                STATE_COLOR[shown.state], 2, cv2.LINE_AA)


def banner(view, lines):
    bar = view[:12 + 30 * len(lines)]
    bar[:] = (bar * 0.35).astype(np.uint8)
    for k, (words, color) in enumerate(lines):
        cv2.putText(view, words, (10, 28 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def check_line(result):
    if result is None:
        return "Erro e NEES: sem referencia", GRAY
    rot, trans, value = result
    return f"Erro contra a referencia: {rot:.2f} graus, {trans:.1f} mm   NEES {value:.1f}", WHITE


def pose_line(shown):
    if shown.R is None:
        return "Sem pose", GRAY
    sd = np.sqrt(np.diag(shown.cov))
    return (f"Inclinacao {tilt_deg(shown.R):.0f} graus   Distancia {np.linalg.norm(shown.t) / 1000:.2f} m   "
            f"Sigma rot {np.degrees(np.linalg.norm(sd[:3])):.2f} graus   Sigma pos {np.linalg.norm(sd[3:]):.1f} mm", WHITE)


def state_words(f, n_markers=5):
    if f.state == PARTIAL:
        return f"{PARTIAL} ({f.n_accepted} de {n_markers})"
    if f.state == TRACKED:
        return f"{TRACKED} (so o filtro, ha {f.coast_s:.1f} s)"
    return f.state


def deck_view(image, f, deck, target, camera, check, gain, process_ms, rate, recording):
    view = image.copy()
    draw_markers(view, f, target, camera)
    draw_pose(view, deck, camera, gain)
    online = "--" if np.isnan(deck.sigma_online_px) else f"{deck.sigma_online_px:.2f} px"
    banner(view, [(f"DEQUE, 5 marcadores: {state_words(f)}", STATE_COLOR[f.state]), pose_line(deck),
                  check_line(check.deck if check else None),
                  (f"Aceitos {f.n_accepted} de {len(target.markers)}   Sigma online {online}   {process_ms:.0f} ms por quadro   "
                   f"{rate:.0f} Hz   Elipse {N_SIGMA:.0f} sigma x{gain:g}" + ("   GRAVANDO" if recording else ""),
                   RED if recording else WHITE)])
    return view


def centre_view(image, f, centre, camera, check, gain, centre_id=4):
    view = image.copy()
    if centre_id in f.detections:
        polygon(view, f.detections[centre_id], GREEN, 3)
    draw_pose(view, centre, camera, gain)
    banner(view, [(f"SO O CENTRO, 1 marcador: {centre.state}", STATE_COLOR[centre.state]), pose_line(centre),
                  check_line(check.centre if check else None),
                  ("Linha de base do artigo: menor erro de reprojecao, sem filtro", WHITE)])
    return view


def side_by_side(left, right, height=720):
    width = left.shape[1] * height // left.shape[0]
    return np.hstack([cv2.resize(v, (width, height), interpolation=cv2.INTER_AREA) for v in (left, right)])


def _pose_columns(name, shown):
    out = {f"{name}_state": shown.state}
    keys = ("rx", "ry", "rz", "tx_mm", "ty_mm", "tz_mm")
    has = shown.R is not None
    values = np.r_[cv2.Rodrigues(shown.R)[0].ravel(), shown.t] if has else [np.nan] * 6
    out.update({f"{name}_{k}": v for k, v in zip(keys, values)})
    sd = np.sqrt(np.diag(shown.cov)) if has else np.full(6, np.nan)
    out[f"{name}_tilt_deg"] = tilt_deg(shown.R) if has else np.nan
    out[f"{name}_distance_m"] = np.linalg.norm(shown.t) / 1000 if has else np.nan
    out[f"{name}_sigma_rot_deg"] = np.degrees(np.linalg.norm(sd[:3]))
    out[f"{name}_sigma_pos_mm"] = np.linalg.norm(sd[3:])
    out[f"{name}_sigma_online_px"] = shown.sigma_online_px
    return out


def csv_row(frame, raw_frame, mp4_frame, time_s, f, deck, centre, target, check, process_ms, rate):
    """Everything on the screen, so any number in the video can be checked. The errors are those of
    the newest check, which may belong to an earlier frame: check_raw_frame says which."""
    row = {"frame": frame, "raw_frame": raw_frame, "mp4_frame": mp4_frame, "time_s": time_s}
    row.update(_pose_columns("deck", deck))
    row.update(accepted=f.n_accepted, detected=len(f.detections), coast_s=f.coast_s, speed_px=f.speed_px,
               verified=bool(f.measured and f.measured.verified), process_ms=process_ms, rate_hz=rate)
    row.update({f"marker_{i}": marker_label(f, i) for i in target.markers})
    row.update(_pose_columns("centre", centre))
    row.update(check_raw_frame=check.frame if check else "", reference=check.source if check else "")
    for name in ("deck", "centre"):
        values = getattr(check, name) if check else None
        for k, key in enumerate(("error_rot_deg", "error_trans_mm", "nees")):
            row[f"{name}_{key}"] = values[k] if values else np.nan
    return {k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()}
