"""Steps 1 to 5 of the deck estimator against known poses."""
import time

import cv2
import numpy as np
import pytest

from src.covariance import jacobian, nees
from src.deck.detect import MarkerDetector
from src.deck.estimator import (AMBIGUITY, CONSENSUS, FIXED, ONLINE, COMBINED, RESIDUAL, Config, DeckEstimator,
                                centre_only, project_jacobian)
from src.deck.synthetic import DeckRenderer, marker_rect, view
from src.deck.target import load_target
from src.geometry import pose_error
from src.pose import Camera, marker_poses

CAMERA = Camera(np.array([[1420.7, 0, 631.4], [0, 1420.3, 468.8], [0, 0, 1]]), np.array([0.074, 0.074, 0, 0, 0]))
TARGET = load_target()
SIGMA = 0.3


def project(points, R, t):
    return cv2.projectPoints(points, cv2.Rodrigues(R)[0], t, CAMERA.K, CAMERA.dist)[0].reshape(-1, 2)


def noisy(R, t, rng, sigma=SIGMA, ids=range(5)):
    return {i: project(TARGET.markers[i], R, t) + rng.normal(0, sigma, (4, 2)) for i in ids}


def random_view(rng, distance=(600, 2000), tilt=(0, 60)):
    return view(rng.uniform(*distance), rng.uniform(*tilt), rng.uniform(0, 360), rng.uniform(-60, 60, 2))


def estimator(**kw):
    return DeckEstimator(TARGET, CAMERA, Config(**{"base_px": SIGMA, "gain": 0.0, **kw}))


def rot(pose, R, t):
    return np.degrees(np.linalg.norm(pose_error(pose.R, pose.t, R, t)[:3]))


def trans(pose, t):
    return np.linalg.norm(pose.t - t)


def test_analytic_jacobian_matches_finite_differences():
    R, t = view(1100, 40)
    points = TARGET.corners(range(5))
    assert np.allclose(project_jacobian(points, R, t, CAMERA)[1], jacobian(points, R, t, CAMERA), rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("covariance", [FIXED, ONLINE, COMBINED])
def test_anees_of_the_joint_pose_is_close_to_six(covariance):
    """With noise of known sigma. The online variance has 34 degrees of freedom, so the mean of
    the NEES is 6 * 34 / 32 = 6.375 and not 6: the ratio follows an F distribution."""
    rng, est, values = np.random.default_rng(0), estimator(gates=False, covariance=covariance), []
    for _ in range(1500):
        R, t = random_view(rng)
        p = est.estimate(noisy(R, t, rng))
        values.append(nees(pose_error(p.R, p.t, R, t), p.cov))
    expected = 6 * 34 / 32 if covariance == ONLINE else 6.0
    print(covariance, "ANEES", np.mean(values), "sd of the mean", np.std(values) / np.sqrt(len(values)))
    assert np.mean(values) == pytest.approx(expected, abs=0.4)


def test_gates_keep_the_nees_and_reject_few_good_markers():
    rng, est, values, rejected, total = np.random.default_rng(1), estimator(), [], 0, 0
    for _ in range(800):
        R, t = random_view(rng)
        p = est.estimate(noisy(R, t, rng))
        values.append(nees(pose_error(p.R, p.t, R, t), p.cov))
        rejected, total = rejected + 5 - len(p.accepted), total + 5
    print("ANEES", np.mean(values), "rejected", rejected / total)
    assert np.mean(values) == pytest.approx(6, abs=0.6)
    assert rejected / total < 0.03


def test_consensus_picks_the_right_solution_where_the_centre_flips():
    """Frontal views at 2.5 m: the solution of smaller residual of the centre marker is often the wrong one.

    In a few frames the noise leaves the deck with one minimum, on the wrong side. No choice between
    solutions helps there, so the test bounds their rate. The filter sees them as jumps."""
    rng, est = np.random.default_rng(2), estimator()
    flips = fixed = total = unclear = 0
    off = off_helped = 0
    for _ in range(300):
        R, t = view(2500, rng.uniform(6, 10), rng.uniform(0, 360))
        corners = noisy(R, t, rng)
        p = est.estimate(corners)
        s = p.markers[4]
        errors = [np.linalg.norm(pose_error(*d[:2], R, t)[:3]) for d in s.deck]
        unclear += p.ambiguous
        off += not p.ambiguous and rot(p, R, t) > 5
        helped = est.estimate(corners, prediction=(R, t, np.eye(6) * 1e-4))
        off_helped += rot(helped, R, t) > 5
        if len(errors) == 2 and np.argmin(errors) == 1:
            flips += 1
            fixed += s.chosen == 1
        total += 1
    print(f"centre flips in {flips}/{total}, consensus right in {fixed}/{flips}, deck declared ambiguous in {unclear}, "
          f"off by over 5 deg without saying so in {off}, and in {off_helped} with a prediction")
    assert flips > 30 and fixed / flips > 0.8
    assert max(off, off_helped) / total < 0.02 and unclear / total < 0.1


def test_first_order_covariance_limits():
    """The joint covariance holds at 2 m for any tilt and fails from 2.5 m up in frontal views."""
    est, inside = DeckEstimator(TARGET, CAMERA, Config(base_px=0.2, gain=0, covariance=FIXED)), {}
    for distance, tilt in ((1500, 0), (2000, 3), (2500, 10), (3000, 0)):
        rng, values = np.random.default_rng(1), []
        for _ in range(300):
            R, t = view(distance, tilt, rng.uniform(0, 360))
            p = est.estimate(noisy(R, t, rng, 0.2))
            values.append(nees(pose_error(p.R, p.t, R, t), p.cov))
        inside[distance, tilt] = np.mean(np.array(values) < 14.45)
    print("share below the 97.5% quantile:", inside)
    assert min(inside[k] for k in inside if k != (3000, 0)) > 0.93
    assert inside[3000, 0] < 0.9


def test_consensus_on_a_rendered_frontal_view_where_the_centre_flips():
    renderer, detect, est = DeckRenderer(CAMERA.K, CAMERA.dist), MarkerDetector(TARGET), estimator()
    flipped = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        R, t = view(2500, 8, rng.uniform(0, 360))
        found = {i: c for i, (c, _) in detect(renderer.render(R, t, noise=4, rng=rng)).items()}
        centre = marker_poses(found[4].reshape(-1, 1, 2), TARGET.models[4], CAMERA)
        errors = [np.linalg.norm(pose_error(q.R, q.t, R, t)[:3]) for q in centre]
        if len(errors) < 2 or errors[0] < errors[1]:
            continue
        flipped += 1
        p = est.estimate(found)
        assert len(p.markers) == 5 and rot(p, R, t) < 1.5
        assert np.degrees(errors[0]) > rot(p, R, t)
    print("rendered views where the centre flips:", flipped)
    assert flipped >= 3


def test_marker_shifted_by_two_pixels_is_rejected():
    rng, est, loose = np.random.default_rng(3), estimator(), estimator(gates=False)
    caught, gated, clean, ungated = 0, [], [], []
    for k in range(300):
        R, t = random_view(rng, (700, 1600))
        corners, bad, angle = noisy(R, t, rng), k % 5, rng.uniform(0, 2 * np.pi)
        clean.append(trans(est.estimate(corners), t))
        corners[bad] = corners[bad] + 2.0 * np.array([np.cos(angle), np.sin(angle)])
        p = est.estimate(corners)
        caught += not p.markers[bad].accepted
        gated.append(trans(p, t))
        ungated.append(trans(loose.estimate(corners), t))
    print(f"caught {caught}/300; median error clean {np.median(clean):.2f}, gated {np.median(gated):.2f}, "
          f"no gates {np.median(ungated):.2f} mm")
    assert caught >= 285
    assert np.median(gated) < 1.3 * np.median(clean) < np.median(ungated)


def test_half_covered_marker_does_not_hurt_the_deck():
    """Half covered, a marker usually stops decoding. If it is detected, the gates must reject it."""
    renderer, detect, est = DeckRenderer(CAMERA.K, CAMERA.dist), MarkerDetector(TARGET), estimator()
    seen = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        R, t = random_view(rng, (700, 1600), (10, 50))
        bad, share = seed % 5, rng.choice([0.14, 0.18, 0.5])
        gray = renderer.render(R, t, covers=[(*marker_rect(TARGET, bad, share=share), rng.choice([20, 60, 120, 230]))], rng=rng)
        p = est.estimate({i: c for i, (c, _) in detect(gray).items()})
        error = rot(p, R, t)
        if bad in p.markers:
            seen += 1
            truth = project(TARGET.markers[bad], R, t)
            off = np.abs(p.markers[bad].corners - truth).max()
            assert off < 1.0 or not p.markers[bad].accepted, (seed, off)
        assert error < 0.5 and trans(p, t) < 4
    print("covered marker still detected in", seen, "of 40")


@pytest.mark.parametrize("ids", [(4,), (0, 4), (1, 2, 4), (0, 1, 2, 3)])
def test_pose_and_covariance_with_fewer_markers(ids):
    rng, values = np.random.default_rng(4), []
    est = estimator(covariance=FIXED)
    for _ in range(300):
        R, t = random_view(rng, (600, 1200), (25, 55))
        p = est.estimate(noisy(R, t, rng, ids=ids))
        assert np.isfinite(p.cov).all() and np.linalg.eigvalsh(p.cov).min() > 0
        assert p.verified == (len(p.accepted) >= 2)
        values.append(nees(pose_error(p.R, p.t, R, t), p.cov))
    print(ids, "median NEES", np.median(values), "ANEES", np.mean(values))
    assert 4.0 < np.median(values) < 7.0


def test_a_lone_ambiguous_marker_is_reported_and_a_prediction_settles_it():
    rng, est = np.random.default_rng(5), estimator()
    reported = settled = wrong = 0
    for _ in range(200):
        R, t = view(2500, 8, rng.uniform(0, 360))
        corners = noisy(R, t, rng, ids=(4,))
        p = est.estimate(corners)
        if p.markers[4].ratio < 3:
            assert p.ambiguous and not p.accepted
            assert p.markers[4].reason in (AMBIGUITY, RESIDUAL)
            reported += 1
        q = est.estimate(corners, prediction=(R, t, np.eye(6) * 1e-4))
        errors = [np.linalg.norm(pose_error(*d[:2], R, t)[:3]) for d in q.markers[4].deck]
        settled += q.markers[4].chosen == np.argmin(errors)
        wrong += rot(p, R, t) > 5
    print("ambiguous", reported, "right with the prediction", settled, "of 200; without it, off by over 5 deg:", wrong)
    assert reported > 100 and settled == 200


def test_two_markers_that_disagree_use_the_prediction():
    rng, est = np.random.default_rng(6), estimator()
    for bad in (0, 1):
        R, t = view(900, 35)
        corners = noisy(R, t, rng, ids=(0, 1))
        corners[bad] = corners[bad] + np.array([6.0, 0])
        p = est.estimate(corners, prediction=(R, t, np.diag([1e-4] * 3 + [4.0] * 3)))
        assert p.accepted == [1 - bad] and p.markers[bad].reason == CONSENSUS and not p.verified


def test_distorted_marker_fails_its_own_residual():
    R, t = view(900, 30)
    corners = noisy(R, t, np.random.default_rng(7))
    corners[2][1] += [3.0, 0]
    p = estimator().estimate(corners)
    assert p.markers[2].reason == RESIDUAL and p.accepted == [0, 1, 3, 4]


def test_estimate_is_fast_enough():
    rng, est = np.random.default_rng(8), estimator()
    R, t = view(1200, 30)
    frames = [noisy(R, t, rng) for _ in range(50)]
    start = time.perf_counter()
    for f in frames:
        est.estimate(f)
    per_frame = 1000 * (time.perf_counter() - start) / len(frames)
    print(f"{per_frame:.1f} ms per frame")
    assert per_frame < 15


def test_baseline_keeps_only_the_centre():
    assert list(centre_only({0: 1, 4: 2})) == [4]
