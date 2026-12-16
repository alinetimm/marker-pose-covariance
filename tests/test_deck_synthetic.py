"""The synthetic renderer and the deck detector, before anything is estimated with them."""
import time

import cv2
import numpy as np
import pytest

from alvo.referencia import _refinar_pelas_bordas
from src.deck.detect import MarkerDetector, refine_edges
from src.deck.synthetic import DeckRenderer, checker, page, view
from src.deck.target import load_target

K, SIZE = checker.camera()
DIST = np.array([0.074, 0.074, 0, 0, 0])


@pytest.fixture(scope="module")
def target():
    return load_target()


def test_flat_render_agrees_with_the_design_checker():
    image, geo = page()
    R, t = view(1200, 30)
    checker.RNG = np.random.default_rng(1)
    theirs = checker.renderizar(image, geo, K, SIZE, R, t, 0).astype(float)
    ours = DeckRenderer(K).render(R, t, rng=np.random.default_rng(1)).astype(float)
    assert np.abs(theirs - ours).mean() < 2.0


def test_batched_edge_refinement_matches_the_original(target):
    R, t = view(1500, 40)
    gray = DeckRenderer(K, DIST).render(R, t)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(gray)
    raw = {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())}
    for i in range(5):
        original = _refinar_pelas_bordas(gray, raw[i]).reshape(4, 2)
        assert np.abs(refine_edges(gray, raw[i]) - original).max() < 0.02


@pytest.mark.parametrize("distance,tilt", [(600, 20), (1200, 45), (2000, 30)])
def test_detected_corners_are_where_the_bent_and_shifted_target_puts_them(target, distance, tilt):
    renderer = DeckRenderer(K, DIST, bend_mm=3.0, seam_shift_mm=(0.5, 0.0))
    R, t = view(distance, tilt)
    found = MarkerDetector(target)(renderer.render(R, t))
    assert sorted(found) == [0, 1, 2, 3, 4]
    for i, (corners, measured) in found.items():
        assert measured
        truth = renderer.project(renderer.true_points(target.markers[i], sticker=i == 4), R, t)
        assert np.abs(corners - truth).max() < 0.35


def test_detection_is_fast_enough(target):
    detector = MarkerDetector(target)
    gray = DeckRenderer(K, DIST).render(*view(1000, 20))
    detector(gray)
    start = time.perf_counter()
    for _ in range(20):
        detector(gray)
    assert (time.perf_counter() - start) / 20 < 0.025


@pytest.mark.parametrize("distance,tilt", [(800, 10), (1200, 45)])
def test_corners_follow_the_ripple_of_the_sheet(target, distance, tilt):
    renderer = DeckRenderer(K, DIST, ripple=(4.0, 400.0, 30.0, 0.7))
    R, t = view(distance, tilt)
    found = MarkerDetector(target)(renderer.render(R, t))
    assert sorted(found) == [0, 1, 2, 3, 4]
    flat, waved = [], []
    for i, (corners, _) in found.items():
        waved.append(np.abs(corners - renderer.project(renderer.true_points(target.markers[i]), R, t)).max())
        flat.append(np.abs(corners - renderer.project(target.markers[i], R, t)).max())
    assert np.median(waved) < 0.6 and max(flat) > 2 * max(waved)


def test_rigid_pose_is_the_pose_itself_on_a_flat_sheet_and_moves_by_the_mean_height_of_a_bent_one():
    R, t = view(1000, 20)
    Q, u = DeckRenderer(K).rigid_pose(R, t)
    assert np.allclose(Q, R) and np.allclose(u, t)
    Q, u = DeckRenderer(K, bend_mm=10.0).rigid_pose(R, t)
    assert np.allclose(Q, R, atol=1e-9) and 6 < np.linalg.norm(u - t) < 9


def test_shadow_and_light_darken_only_what_they_should():
    R, t = view(900, 0)
    plain, dark = DeckRenderer(K).render(R, t, noise=0), DeckRenderer(K).render(R, t, noise=0, light=0.5)
    shaded = DeckRenderer(K).render(R, t, noise=0, shadow=(0.0, 0.0, 0.3)).astype(int)
    assert dark.mean() == pytest.approx(plain.mean() / 2, abs=1)
    assert np.array_equal(shaded[:, :600], plain[:, :600]) and (shaded[:, 700:] <= plain[:, 700:]).all()
