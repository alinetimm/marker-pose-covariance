"""Rolling-shutter and tail checks on data of known line time and known NEES."""
import cv2
import numpy as np
import pytest

from alvo.referencia import carregar_geometria
from src.checks import (centroid_velocity, estimate_line_time, fit_line, fit_velocity_terms,
                        frames_to_nearest_loss, partial_poses, tail)
from src.pose import Camera

K = np.array([[1420.0, 0, 640], [0, 1420.0, 480], [0, 0, 1]])
CAMERA = Camera(K, np.zeros(5))
BOARD = np.asarray(carregar_geometria()["objp_tabuleiro"], float)


def rolling_shutter_corners(R, t, velocity_mm_s, tau_s):
    """Project the board while it translates; each corner is seen when its row is read."""
    rvec = cv2.Rodrigues(R)[0]
    corners = cv2.projectPoints(BOARD, rvec, t, K, None)[0].reshape(-1, 2)
    for _ in range(5):  # the read time depends on the row, which depends on the read time
        moved = [cv2.projectPoints(p[None], rvec, t + velocity_mm_s * row * tau_s, K, None)[0].ravel()
                 for p, row in zip(BOARD, corners[:, 1])]
        corners = np.array(moved)
    return corners


def full_pose(corners):
    """Pose from all corners, as the pipeline computes it, distortion included."""
    ok, rvec, tvec = cv2.solvePnP(BOARD, corners, K, None)
    return cv2.Rodrigues(rvec)[0], tvec.ravel()


def image_velocity(R, t, velocity_mm_s):
    centre = BOARD.mean(axis=0, keepdims=True)
    rvec = cv2.Rodrigues(R)[0]
    a = cv2.projectPoints(centre, rvec, t, K, None)[0].ravel()
    b = cv2.projectPoints(centre, rvec, t + velocity_mm_s * 1e-3, K, None)[0].ravel()
    return (b - a) / 1e-3


def moving_frames(tau_us, noise_px=0.0):
    """Frames of a board moving in several directions, seen through a rolling shutter."""
    rng = np.random.default_rng(3)
    R = cv2.Rodrigues(np.radians([10.0, -5.0, 2.0]))[0]
    t = np.array([-70.0, -40.0, 600.0])
    corners, velocities, guesses = [], [], []
    for velocity in ([400.0, 0, 0], [0, 400.0, 0], [-300.0, 250.0, 0], [250.0, 250.0, 0], [0, -350.0, 0]):
        velocity = np.array(velocity)
        c = rolling_shutter_corners(R, t, velocity, tau_us * 1e-6) + rng.normal(0, noise_px, (len(BOARD), 2))
        corners.append(c)
        velocities.append(image_velocity(R, t, velocity))
        guesses.append(full_pose(c))
    return corners, velocities, guesses


@pytest.mark.parametrize("tau_us", [0.0, 20.0, 30.0, -25.0])
def test_line_time_is_recovered(tau_us):
    corners, velocities, guesses = moving_frames(tau_us, noise_px=0.05)
    result = estimate_line_time(corners, velocities, guesses, BOARD, CAMERA)
    assert result["tau_us"] == pytest.approx(tau_us, abs=2.0 + 0.1 * abs(tau_us))
    assert result["sse"] <= result["sse_at_zero"]


def test_free_partial_poses_see_only_part_of_the_shear():
    """Why the line time is not read from the partial poses: they absorb the shear."""
    corners, velocities, guesses = moving_frames(30.0)
    shift = partial_poses(corners[0], BOARD, *guesses[0], CAMERA)
    implied_us = shift["shift"][0] / (velocities[0][0] * shift["d_row"]) * 1e6
    assert implied_us < 0.8 * 30.0
    assert shift["rot_deg"] > 1.0


def test_static_target_gives_no_shift():
    R = np.eye(3)
    t = np.array([-70.0, -40.0, 500.0])
    corners = rolling_shutter_corners(R, t, np.zeros(3), 30e-6)
    shift = partial_poses(corners, BOARD, R, t, CAMERA)
    assert np.abs(shift["shift"]).max() < 1e-3
    assert shift["rot_deg"] < 1e-3


def test_centroid_velocity_skips_gaps():
    points = np.arange(10, dtype=float)[:, None, None] * np.array([[[3.0, -1.0]]])
    frame = np.array([0, 1, 2, 3, 5, 6, 7, 8, 9, 10])
    v = centroid_velocity(points, frame / 30.0, frame)
    assert np.isnan(v[0]).all() and np.isnan(v[-1]).all()
    assert np.isnan(v[3]).all() and np.isnan(v[4]).all()
    assert v[1] == pytest.approx([90.0, -30.0])


def test_fit_line_and_velocity_terms():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    fit = fit_line(x, 2.0 + 3.0 * x)
    assert fit["slope"] == pytest.approx(3.0) and fit["r2"] == pytest.approx(1.0)
    v = rng.normal(size=(500, 2))
    errors = np.column_stack([1.0 + 0.5 * v[:, 0], -0.2 * v[:, 1]])
    B, a, r2, n = fit_velocity_terms(errors, v)
    assert B == pytest.approx(np.array([[0.5, 0.0], [0.0, -0.2]]), abs=1e-9)
    assert a == pytest.approx([1.0, 0.0], abs=1e-9) and n == 500


def test_tail_of_a_chi_square_sample():
    values = np.random.default_rng(1).chisquare(6, 200_000)
    result = tail(values)
    assert result["above_high"] == pytest.approx(0.025, abs=0.002)
    assert result["below_low"] == pytest.approx(0.025, abs=0.002)
    assert 0.05 < result["top_share"] < 0.25


def test_frames_to_nearest_loss():
    distance = frames_to_nearest_loss(np.array([0, 4, 10, 20]), np.array([5, 12]))
    assert list(distance) == [5, 1, 2, 8]
