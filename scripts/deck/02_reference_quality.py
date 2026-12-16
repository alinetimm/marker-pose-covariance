"""Is the ChArUco reference better than the pose it has to judge? Synthetic images, known pose.

For each distance and tilt: true rotation error of the deck and of the reference, and the ratio
of their standard deviations for the same corner noise, which depends on geometry only.
Output: results/deck5/synthetic_reference_quality.json. Run: python scripts/deck/02_reference_quality.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.deck.detect import MarkerDetector  # noqa: E402
from src.deck.estimator import DeckEstimator, centre_only  # noqa: E402
from src.deck.reference import ReferenceEstimator  # noqa: E402
from src.deck.reference_rate import pose_gap  # noqa: E402
from src.deck.synthetic import DeckRenderer, view  # noqa: E402
from src.deck.target import load_target  # noqa: E402
from src.pose import load_camera  # noqa: E402

VIEWS = 42


def one(job):
    cv2.setNumThreads(1)
    distance, tilt, seed = job
    target, camera = load_target(), load_camera(ROOT / "calib/camera.yaml")
    renderer, rng = DeckRenderer(camera.K, camera.dist), np.random.default_rng(seed)
    R, t = view(distance, tilt, rng.uniform(0, 360), rng.uniform(-40, 40, 2))
    gray = renderer.render(R, t, rng=rng)
    corners = {i: c for i, (c, _) in MarkerDetector(target)(gray).items()}
    deck, centre = (DeckEstimator(target, camera).estimate(c) if c else None for c in (corners, centre_only(corners)))
    reference = ReferenceEstimator(target, camera).step(gray)
    error = lambda p: np.nan if p is None else pose_gap(p, R, t)[0]
    ratio = np.nan
    if reference is not None and deck is not None:
        ratio = np.sqrt(np.trace(reference.unit_cov[:3, :3]) / np.trace(deck.unit_cov[:3, :3]))
    return error(centre), error(deck), error(reference), ratio


def main():
    rows = []
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        for distance in (1000, 1500, 2300, 3000):
            for tilt in (3, 10, 30):
                x = np.array(list(pool.map(one, [(distance, tilt, s) for s in range(VIEWS)])))
                seen = np.isfinite(x[:, 2])
                middle = lambda v: float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else None
                rows.append({"distance_mm": distance, "tilt_deg": tilt, "views": VIEWS, "with_reference": int(seen.sum()),
                             "centre_rot_deg": middle(x[:, 0]), "deck_rot_deg": middle(x[:, 1]),
                             "reference_rot_deg": middle(x[:, 2]), "sd_ratio_reference_over_deck": middle(x[:, 3])})
                print(rows[-1])
    out = ROOT / "results/deck5/synthetic_reference_quality.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"scope": "synthetic images, medians over views, no seed", "rows": rows}, indent=1),
                   encoding="utf-8")


if __name__ == "__main__":
    main()
