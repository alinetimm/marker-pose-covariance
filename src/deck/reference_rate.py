"""Share of synthetic frames with a reference, by motion blur, with and without the seed."""
import numpy as np

from src.deck.reference import SEEDED, ReferenceEstimator
from src.deck.synthetic import DeckRenderer, rocking
from src.deck.target import load_target
from src.geometry import pose_error


def pose_gap(pose, R, t):
    """Rotation error (deg) and translation error (mm)."""
    e = pose_error(pose.R, pose.t, R, t)
    return np.degrees(np.linalg.norm(e[:3])), np.linalg.norm(e[3:])


def reference_rate(camera, target=None, frames=20):
    """Reference rate by blur, with and without the seed, over rocking sequences."""
    target, renderer, out = target or load_target(), DeckRenderer(camera.K, camera.dist), {}
    for blur in (0, 2, 4, 6):
        counts = {"decoded_only": 0, "with_seed": 0, "seeded": 0, "frames": 0}
        worst = []
        for distance in (800, 1200, 1700, 2200):
            for azimuth in (0, 60):
                plain, seeded = (ReferenceEstimator(target, camera, seeded=s)
                                 for s in (False, True))
                for k, (R, t) in enumerate(rocking(camera.K, distance, azimuth, frames, 4 + blur)):
                    b = 0 if k < 2 else blur           # a sequence starts from a sharp frame
                    gray = renderer.render(R, t, blur_px=b, blur_angle_deg=azimuth, rng=np.random.default_rng(k))
                    a, s = plain.step(gray), seeded.step(gray)
                    if k < 2:
                        continue
                    counts["frames"] += 1
                    counts["decoded_only"] += a is not None
                    counts["with_seed"] += s is not None
                    if s is not None:
                        counts["seeded"] += s.source == SEEDED
                        worst.append((*pose_gap(s, R, t), s.source == SEEDED))
        worst = np.array(worst)
        counts["rot_deg_median_p95"] = np.percentile(worst[:, 0], [50, 95]).round(3).tolist()
        is_seed = worst[:, 2] == 1
        if is_seed.any():
            counts["seeded_rot_deg_median_p95"] = np.percentile(worst[is_seed, 0], [50, 95]).round(3).tolist()
            counts["seeded_trans_mm_median_p95"] = np.percentile(worst[is_seed, 1], [50, 95]).round(2).tolist()
        out[blur] = counts
    return out
