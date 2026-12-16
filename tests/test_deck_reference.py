"""Reference pose from the ChArUco corners, decoded or seeded from past frames."""
from itertools import product

import cv2
import numpy as np
import pytest

from src.deck.reference import DECODED, ReferenceEstimator
from src.deck.reference_rate import reference_rate
from src.deck.synthetic import DeckRenderer, marker_rect, view
from src.deck.target import load_target
from src.geometry import pose_error
from src.pose import Camera

CAMERA = Camera(np.array([[1420.7, 0, 631.4], [0, 1420.3, 468.8], [0, 0, 1]]), np.array([0.074, 0.074, 0, 0, 0]))
TARGET = load_target()


@pytest.fixture(scope="module")
def renderer():
    return DeckRenderer(CAMERA.K, CAMERA.dist)


def errors(ref, R, t):
    e = pose_error(ref.R, ref.t, R, t)
    return np.degrees(np.linalg.norm(e[:3])), np.linalg.norm(e[3:])


def test_decoded_reference_is_accurate(renderer):
    for distance, tilt in ((700, 20), (1200, 45), (1700, 10)):
        R, t = view(distance, tilt)
        ref = ReferenceEstimator(TARGET, CAMERA).step(renderer.render(R, t))
        rot, trans = errors(ref, R, t)
        assert ref.source == DECODED and len(ref.ids) >= 20
        assert rot < 0.5 and trans < 3


def test_reference_survives_a_partial_cover(renderer):
    R, t = view(900, 30)
    gray = renderer.render(R, t, covers=[(*marker_rect(TARGET, 0), 60), (*marker_rect(TARGET, 4), 60)])
    assert errors(ReferenceEstimator(TARGET, CAMERA).step(gray), R, t)[0] < 0.3


def test_no_seed_without_a_past_pose_and_none_from_an_empty_image(renderer):
    est = ReferenceEstimator(TARGET, CAMERA)
    R, t = view(1000, 20)
    assert est.step(renderer.render(R, t, blur_px=12)) is None
    assert est.step(renderer.render(R, t)).source == DECODED
    assert est.step(np.full((960, 1280), 128, np.uint8)) is None
    noise = np.random.default_rng(0).integers(0, 255, (960, 1280), dtype=np.uint8)
    assert est.step(noise) is None


def test_seed_does_not_lock_on_the_neighbouring_square(renderer):
    """A jump of one or two squares between frames: the seed must fail, or land on the right corners."""
    wrong = 0
    for shift, (distance, tilt) in product(((30, 0), (0, 30), (30, 30), (60, 0), (45, 15), (15, 0)),
                                           ((1000, 10), (1500, 20), (2000, 30))):
        est = ReferenceEstimator(TARGET, CAMERA)
        R, t = view(distance, tilt)
        est.step(renderer.render(R, t))
        t2 = t + np.array([*shift, 0.0])
        est.decode = lambda gray: (np.empty(0, int), np.empty((0, 2)))      # forces the seed
        ref = est.step(renderer.render(R, t2))
        wrong += ref is not None and errors(ref, R, t2)[1] > 5
    assert wrong == 0


def test_seed_raises_the_reference_rate_under_blur():
    table = reference_rate(CAMERA)
    print(table)
    for blur in (2, 4):
        c = table[blur]
        assert c["with_seed"] >= c["decoded_only"]
    assert table[4]["decoded_only"] < 0.8 * table[4]["frames"]
    assert table[4]["with_seed"] > 0.95 * table[4]["frames"]
    assert table[4]["seeded_rot_deg_median_p95"][1] < 1.5
