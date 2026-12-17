"""Simulated landing: geometry of the targets, camera, filter, forecast of the tilt and outcome."""
import cv2
import numpy as np
import pytest

from src.deck.estimator import DeckEstimator
from src.deck.landing import (SEAS, Deck, Eye, Relative, Rule, Scenario, Vehicle, designs, fit_height, land, predicted_tilt)
from src.deck.target import CAMERA, MEASURED, load_target
from src.deck.variants import configs
from src.geometry import pose_error
from src.pose import Camera, load_camera

VISION = {"half_px": 11.1, "slope": 7.8, "base_px": 0.29, "gain": 0.06, "memory_s": 1.0}
SHARP = {**VISION, "base_px": 1e-6, "gain": 0.0}


@pytest.fixture(scope="module")
def bench():
    return designs(load_target(MEASURED)), load_camera(CAMERA), configs()


def test_nested_markers_do_not_overlap(bench):
    boxes = [(c[:, :2].min(0), c[:, :2].max(0)) for c in bench[0]["nested"].markers.values()]
    for i, (low, high) in enumerate(boxes):
        for low2, high2 in boxes[i + 1:]:
            assert (low > high2).any() or (high < low2).any()


def test_a_larger_marker_needs_more_height(bench):
    h = {n: fit_height(t, bench[1], room=1.0) for n, t in bench[0].items()}
    f = bench[1].K[0, 0]
    assert h["large"] == pytest.approx(260 * 1.25 * f / 960, rel=1e-3)
    assert h["nested"] == h["deck"] < h["large"] < h["large x2"]


@pytest.mark.parametrize("name", ["small", "large", "deck", "nested"])
def test_the_estimator_recovers_the_pose_from_the_simulated_corners(bench, name):
    target, camera, config = bench[0][name], bench[1], bench[2]
    R, p = cv2.Rodrigues(np.array([0.2, 0.1, 0.5]))[0], np.array([20.0, -30.0, 1800.0])
    seen = Eye(np.random.default_rng(0), target, camera, Scenario(), SHARP)(R, p, 0.0, 1 / 15)
    pose = DeckEstimator(target, camera, config["C" if len(target.markers) > 1 else "A"]).estimate(seen)
    assert set(seen) == set(target.markers)
    assert np.abs(pose_error(pose.R, pose.t, R, p)).max() < 0.05


def test_markers_outside_the_image_or_covered_are_not_seen(bench):
    eye = Eye(np.random.default_rng(0), bench[0]["deck"], bench[1], Scenario(), SHARP)
    assert set(eye(np.eye(3), np.array([0.0, 0, 200]), 0.0, 1 / 15)) == {4}
    eye.cover = 10.0, np.array([0.0, 0.0])
    assert 4 not in eye(np.eye(3), np.array([0.0, 0, 1000]), 1.0, 1 / 15)


def test_relative_filter_follows_a_constant_velocity():
    f, rng = Relative(), np.random.default_rng(0)
    for k in range(60):
        f.predict(1 / 15, np.zeros(3))
        f.update(np.array([300, -100, 50.0]) * k / 15 + rng.normal(0, 2, 3), 4 * np.eye(3))
    assert (np.abs(f.x[3:] - [300, -100, 50]) < 4 * np.sqrt(np.diag(f.P)[3:])).all() and f.age == 0


def test_forecast_of_the_tilt():
    rng = np.random.default_rng(1)
    said, true = [], []
    for _ in range(60):
        deck = Deck(rng, SEAS["rough"])
        history = [(t, *deck.R(t)[:2, 2]) for t in np.arange(0, 4, 1 / 15)]
        said.append(predicted_tilt(history, 1.0))
        true.append(np.degrees(np.linalg.norm(deck.R(history[-1][0] + 1.0)[:2, 2])))
    assert np.corrcoef(said, true)[0, 1] > 0.7
    assert predicted_tilt(history[:10], 1.0) is None


def test_landing_with_the_true_pose_and_without_wind(bench):
    still = Scenario("still", 0.0, 0.0, 4.0, 0.0)
    r = land(0, bench[0]["deck"], bench[1], bench[2]["C"], still, VISION, Vehicle(gust=0.0), perfect=True)
    assert r["outcome"] == "good" and r["offset"] < 10


def test_without_a_target_the_rule_does_not_land(bench):
    blind = {**VISION, "half_px": 1e6}
    assert land(0, bench[0]["deck"], bench[1], bench[2]["C"], SEAS["calm"], blind, rule=Rule(max_s=20))["outcome"] == "none"


def test_the_same_seed_gives_the_same_landing(bench):
    a, b = (land(3, bench[0]["small"], bench[1], bench[2]["A"], SEAS["calm"], VISION) for _ in range(2))
    assert a == b


def test_a_singular_system_gives_no_pose_instead_of_stopping_the_program(bench, monkeypatch):
    import src.deck.estimator as module
    target, camera = bench[0]["deck"], bench[1]
    seen = Eye(np.random.default_rng(0), target, camera, Scenario(), SHARP)(np.eye(3), np.array([0.0, 0, 1000]), 0.0, 1 / 15)
    real, calls = module.refine, []

    def fails_on(limit):
        def fake(points, *rest, **more):
            calls.append(len(points))
            if len(points) >= limit:
                raise np.linalg.LinAlgError
            return real(points, *rest, **more)
        return fake
    for limit in (4, 20):                           # in the markers, and only in the joint pose
        monkeypatch.setattr(module, "refine", fails_on(limit))
        assert DeckEstimator(target, camera, bench[2]["C"]).estimate(seen) is None
    assert 20 in calls


def test_a_compensated_delay_costs_little_and_an_uncompensated_one_does_not(bench):
    still = Scenario("still", 0.0, 0.0, 4.0, 0.0)
    offset = {c: np.median([land(s, bench[0]["deck"], bench[1], bench[2]["C"], still, VISION, perfect=True,
                                 vehicle=Vehicle(delay_s=0.4, compensate=c))["offset"] for s in range(12)]) for c in (True, False)}
    assert offset[True] < 120 < offset[False] or np.isnan(offset[False])


def test_with_the_link_down_the_rule_does_not_land(bench):
    cut = Scenario("cut", 3.0, 0.0, 4.0, 0.0, outage_rate=1e6, outage_s=1e6)
    r = land(0, bench[0]["deck"], bench[1], bench[2]["C"], cut, VISION, rule=Rule(max_s=20), perfect=True)
    assert r["outcome"] == "none"


def test_a_wider_lens_fits_the_target_from_closer(bench):
    wide = Camera(np.array([[805.0, 0, 959.5], [0, 805.0, 539.5], [0, 0, 1]]), np.zeros(5))
    target = bench[0]["large"]
    assert fit_height(target, wide, image=(1920, 1080)) < fit_height(target, bench[1])


def test_stamps_that_miss_the_whole_delay_equal_no_compensation(bench):
    runs = [land(1, bench[0]["deck"], bench[1], bench[2]["C"], SEAS["calm"], VISION, perfect=True, vehicle=v) for v in
            (Vehicle(delay_s=0.2, stamp_error_s=0.2), Vehicle(delay_s=0.2, compensate=False))]
    assert runs[0] == runs[1]


def test_blind_below_a_height(bench):
    sea = Scenario("calm", 0.0, 0.0, 4.0, 0.0, blind_height=500.0)
    r = land(0, bench[0]["deck"], bench[1], bench[2]["C"], sea, VISION, Vehicle(gust=0.0), perfect=True)
    assert r["outcome"] == "good" and r["blind_s"] > 0.4
