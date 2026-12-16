"""Pose and curvature together: right on a curved sheet, and still a check on wrong markers."""
import cv2
import numpy as np
import pytest

from src.deck.estimator import DeckEstimator
from src.deck.flexible import FlexibleEstimator
from src.deck.synthetic import DeckRenderer, view
from src.deck.target import load_target
from src.geometry import pose_error
from src.pose import Camera

CAMERA = Camera(np.array([[1425, 0, 632], [0, 1425, 470], [0, 0, 1.0]]), np.zeros(5))
TARGET = load_target()


def corners_of(renderer, R, t, rng, ids=range(5)):
    return {i: renderer.project(renderer.true_points(TARGET.markers[i]), R, t) + rng.normal(0, 0.25, (4, 2)) for i in ids}


def rot(pose, R, t):
    return np.degrees(np.linalg.norm(pose_error(pose.R, pose.t, R, t)[:3]))


@pytest.mark.parametrize("bend", [-10.0, 10.0])
def test_curved_sheet(bend):
    renderer, rigid, flexible, rng = DeckRenderer(CAMERA.K, bend_mm=bend), [], [], np.random.default_rng(0)
    for azimuth in range(0, 360, 30):
        R, t = view(1000, 25, azimuth)
        corners, truth = corners_of(renderer, R, t, rng), renderer.rigid_pose(R, t)
        rigid.append(rot(DeckEstimator(TARGET, CAMERA).estimate(corners), *truth))
        pose = FlexibleEstimator(TARGET, CAMERA).estimate(corners)
        flexible.append(rot(pose, *truth))
        assert pose.verified and sorted(pose.accepted) == list(range(5))
    assert np.median(rigid) > 1.0 and np.median(flexible) < 0.25


def test_analytic_jacobian_of_the_curved_sheet():
    est, (R, t), c = FlexibleEstimator(TARGET, CAMERA), view(1000, 30), np.array([5.0, -3.0, 2.0])
    points = TARGET.markers[1]
    J = est.system(points, R, t, c)[1]
    for k in range(9):
        d = np.zeros(9)
        d[k] = 1e-5
        step = lambda s: est.system(points, cv2.Rodrigues(s * d[:3])[0] @ R, t + s * d[3:6], c + s * d[6:])[0]
        assert np.allclose(J[:, k], (step(1) - step(-1)) / 2e-5, rtol=1e-3, atol=1e-3)


def test_a_wrong_marker_still_leaves():
    rng, R, t = np.random.default_rng(1), *view(1000, 25)
    for wrong in range(5):
        corners = corners_of(DeckRenderer(CAMERA.K), R, t, rng)
        corners[wrong] = corners[wrong] + [5.0, 0.0]
        pose = FlexibleEstimator(TARGET, CAMERA).estimate(corners)
        assert wrong not in pose.accepted and len(pose.accepted) >= 3 and rot(pose, R, t) < 1.0
