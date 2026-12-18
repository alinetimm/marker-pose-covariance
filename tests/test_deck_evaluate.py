"""The fits recover known noise, and the noise of the pose is apart from that of the gates."""
import numpy as np
import pytest

from src.deck import variants
from src.deck.estimator import FIXED, ONLINE, Config, DeckEstimator
from src.deck.evaluate import block_interval, fit_scale, fit_speed_noise, nees_logdet, usable
from src.deck.synthetic import DeckRenderer, view
from src.deck.target import load_target
from src.pose import Camera


def samples(n=4000):
    rng = np.random.default_rng(0)
    A = rng.normal(size=(n, 6, 6)) * np.array([1e-3] * 3 + [1.0] * 3)[:, None]
    unit, ref, speed = A @ A.transpose(0, 2, 1) + np.diag([1e-7] * 3 + [1e-1] * 3), np.diag([1e-8] * 3 + [1e-2] * 3), rng.uniform(0, 15, n)
    sigma = np.sqrt(0.4 ** 2 + (0.1 * speed) ** 2)
    L = np.linalg.cholesky(sigma[:, None, None] ** 2 * unit + ref)
    return np.einsum("nij,nj->ni", L, rng.normal(size=(n, 6))), unit, np.broadcast_to(ref, unit.shape), speed, sigma


def test_fits_recover_the_noise():
    e, unit, ref, speed, sigma = samples()
    assert fit_speed_noise(e, unit, ref, speed) == pytest.approx([0.4, 0.1], rel=0.05)
    assert fit_scale(e, unit, ref, sigma / 2) == pytest.approx(2.0, rel=0.03)
    nees = nees_logdet(e, sigma[:, None, None] ** 2 * unit + ref)[0]
    assert nees.mean() == pytest.approx(6, rel=0.05)
    low, high = block_interval(nees, np.arange(len(nees)) // 60)
    assert low - 0.2 < 5.35 < high + 0.2 and high - low < 0.6


def test_usable_needs_both_limits():
    e = np.array([[np.radians(14), 0, 0, 19, 0, 0], [np.radians(16), 0, 0, 0, 0, 0], [0, 0, 0, 21, 0, 0]])
    assert usable(e).tolist() == [True, False, False]


def test_pose_noise_is_apart_from_the_gates():
    camera, target = Camera(np.array([[1425, 0, 632], [0, 1425, 470], [0, 0, 1.0]]), np.zeros(5)), load_target()
    renderer, (R, t), rng = DeckRenderer(camera.K), view(1000, 20), np.random.default_rng(0)
    seen = {i: renderer.project(target.markers[i], R, t) + rng.normal(0, 0.25, (4, 2)) for i in range(5)}

    def pose(**kw):
        return DeckEstimator(target, camera, Config(base_px=0.25, gain=0.0, **kw)).estimate(seen)
    same, wide = pose(covariance=FIXED), pose(covariance=FIXED, pose_base_px=0.5, pose_gain=0.0)
    assert np.allclose(wide.cov, 4 * same.cov) and np.allclose(wide.t, same.t) and wide.accepted == same.accepted
    assert all(wide.markers[i].consensus_stat == same.markers[i].consensus_stat for i in range(5))
    assert np.allclose(pose(covariance=ONLINE, online_scale=2.0).cov, 4 * pose(covariance=ONLINE).cov)


def test_the_limits_follow_the_rule():
    g = variants.pd.read_csv(variants.RESULTS / "gate_grid.csv")
    limits, at5, at0 = variants.gate_limits(), g[g.shift_px == 5], g[g.shift_px == 0]
    key = ["residual_p", "consensus_p"]
    chosen = at5[np.isclose(at5.residual_p, limits["residual_p"], atol=1e-12, rtol=0) & np.isclose(at5.consensus_p, limits["consensus_p"], atol=1e-13, rtol=0)]
    assert len(chosen) == 1 and chosen.shifted_rejected.iloc[0] >= 0.98
    allowed = at0.merge(at5[at5.shifted_rejected >= 0.98][key])
    mine = at0.merge(chosen[key]).good_rejected.iloc[0]
    assert mine == allowed.good_rejected.min()
