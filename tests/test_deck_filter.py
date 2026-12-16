"""The filter on a synthetic rocking sequence with occlusions, and the states of the tracker."""
import cv2
import numpy as np
import pytest

from src.covariance import nees
from src.deck.estimator import Config, centre_only
from src.deck.filter import FPS, FilterConfig, PoseFilter
from src.deck.synthetic import DeckRenderer, marker_rect, view
from src.deck.target import load_target
from src.deck.tracker import DETECTED, LOST, PARTIAL, TRACKED, DeckTracker
from src.geometry import exp_so3, pose_error
from src.pose import Camera

CAMERA = Camera(np.array([[1420.7, 0, 631.4], [0, 1420.3, 468.8], [0, 0, 1]]), np.array([0.074, 0.074, 0, 0, 0]))
TARGET = load_target()
SIGMA = 0.25


def rocking(amplitude_deg, period_s, seconds, distance=1200):
    """(stamp, R, t) of roll and pitch at slightly different periods, with some heave."""
    R0, t0 = view(distance, 20)
    for k in range(int(seconds * FPS)):
        s, a = k / FPS, np.radians(amplitude_deg)
        w = 2 * np.pi / period_s
        R = exp_so3([a * np.sin(w * s), 0.6 * a * np.sin(0.83 * w * s + 1), 0.0]) @ R0
        yield s, R, t0 + np.array([15 * np.sin(w * s), 10 * np.cos(0.9 * w * s), 20 * np.sin(0.7 * w * s)])


def corners_of(R, t, rng, ids=range(5)):
    return {i: cv2.projectPoints(TARGET.markers[i], cv2.Rodrigues(R)[0], t, CAMERA.K, CAMERA.dist)[0].reshape(-1, 2)
            + rng.normal(0, SIGMA, (4, 2)) for i in ids}


def run(amplitude, period, seconds, hidden=lambda s: False, seed=0):
    rng = np.random.default_rng(seed)
    tracker = DeckTracker(TARGET, CAMERA, Config(base_px=SIGMA, gain=0.0))
    out = []
    for s, R, t in rocking(amplitude, period, seconds):
        f = tracker.step_corners({} if hidden(s) else corners_of(R, t, rng), s)
        e = None if f.R is None else pose_error(f.R, f.t, R, t)
        m = None if f.measured is None else pose_error(f.measured.R, f.measured.t, R, t)
        out.append((s, f, e, m))
    return out


@pytest.mark.parametrize("amplitude,period", [(0, 5), (10, 5), (20, 1.5)])
def test_filter_follows_slow_and_fast_rocking(amplitude, period):
    rows = [r for r in run(amplitude, period, 12) if r[0] > 1]
    filtered = np.array([np.degrees(np.linalg.norm(e[:3])) for _, _, e, _ in rows])
    measured = np.array([np.degrees(np.linalg.norm(m[:3])) for _, _, _, m in rows])
    values = np.array([nees(e, f.cov) for _, f, e, _ in rows])
    print(f"+-{amplitude} deg, {period} s: median rotation error measured {np.median(measured):.3f}, filtered "
          f"{np.median(filtered):.3f} deg; NEES median {np.median(values):.1f}, below 14.45 in {np.mean(values < 14.45):.0%}")
    assert all(f.used for _, f, _, _ in rows)
    assert np.median(filtered) <= 1.05 * np.median(measured)
    assert np.mean(values < 14.45) > 0.9


def occlusion_table(amplitude, period, seeds=12):
    """NEES and errors by time without detection, over occlusions of 0.9 s at many phases."""
    rows = []
    for seed in range(seeds):
        start = 4 + seed * period / seeds
        for s, f, e, _ in run(amplitude, period, start + 1.2, lambda s: start <= s < start + 0.9, seed):
            if start <= s < start + 0.9 and e is not None:
                rows.append((s - start, nees(e, f.cov), np.degrees(np.linalg.norm(e[:3])),
                             np.degrees(np.sqrt(np.trace(f.cov[:3, :3]))), f.state == TRACKED))
    return np.array(rows)


@pytest.mark.parametrize("amplitude,period", [(10, 5), (20, 1.5)])
def test_covariance_grows_and_covers_the_error_during_total_loss(amplitude, period):
    rows = occlusion_table(amplitude, period)
    assert rows[:, 4].all()
    print(f"+-{amplitude} deg, {period} s")
    previous = 0.0
    for a, b in ((0, 0.2), (0.2, 0.5), (0.5, 0.9)):
        q = rows[(rows[:, 0] >= a) & (rows[:, 0] < b)]
        print(f"  {a} to {b} s: error {np.median(q[:, 2]):.2f} deg (p95 {np.percentile(q[:, 2], 95):.1f}), "
              f"sigma {np.median(q[:, 3]):.2f} deg, NEES below 14.45 in {np.mean(q[:, 1] < 14.45):.0%}")
        assert np.median(q[:, 3]) > previous
        assert np.mean(q[:, 1] < 14.45) > 0.85
        previous = np.median(q[:, 3])


def test_states_through_partial_total_and_long_occlusions():
    rng, tracker = np.random.default_rng(1), DeckTracker(TARGET, CAMERA, Config(base_px=SIGMA, gain=0.0))
    ids = {0: range(5), 1: (0, 1, 2, 4), 2: (), 3: range(5), 4: (), 5: (), 6: range(5)}
    seen = {}
    for s, R, t in rocking(10, 5, 7):
        f = tracker.step_corners(corners_of(R, t, rng, ids[int(s)]), s)
        seen.setdefault(int(s), []).append(f.state)
    for k in (0, 3, 6):                # the gates drop a good marker in 5% of the frames
        assert seen[k].count(DETECTED) >= 20 and set(seen[k]) <= {DETECTED, PARTIAL}
    assert set(seen[1]) <= {PARTIAL}
    assert set(seen[2]) == {TRACKED}
    assert set(seen[4]) == {TRACKED} and seen[5][-1] == LOST
    assert tracker.filter.started


def test_filter_refuses_one_wild_pose_and_believes_three():
    f, (R, t) = PoseFilter(FilterConfig()), view(1000, 20)
    cov = np.diag([1e-6] * 3 + [0.1] * 3)
    f.start(R, t, cov)
    for _ in range(10):
        f.predict(1 / 30)
        assert f.update(R, t, cov)
    answers = []
    for _ in range(3):
        f.predict(1 / 30)
        answers.append(f.update(R, t + [300, 0, 0], cov))
    assert answers == [False, False, True] and np.allclose(f.t, t + [300, 0, 0])


def test_tracker_on_rendered_images_with_one_marker_covered():
    renderer, tracker = DeckRenderer(CAMERA.K, CAMERA.dist), DeckTracker(TARGET, CAMERA)
    centre = DeckTracker(TARGET, CAMERA, select=centre_only)
    for k, (s, R, t) in enumerate(rocking(10, 5, 0.8)):
        covers = [(*marker_rect(TARGET, 4), 60)] if k >= 12 else []
        gray = renderer.render(R, t, covers=covers, rng=np.random.default_rng(k))
        f, c = tracker.step(gray, s), centre.step(gray, s)
        assert np.degrees(np.linalg.norm(pose_error(f.R, f.t, R, t)[:3])) < 0.6
        if k in (3, 23):
            assert (f.state, f.n_accepted) == ((DETECTED, 5) if k == 3 else (PARTIAL, 4))
            assert c.state == (DETECTED if k == 3 else TRACKED)
