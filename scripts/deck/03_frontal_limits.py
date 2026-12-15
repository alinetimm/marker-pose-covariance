"""Where the first-order covariance of the joint pose stops holding: frontal views from far.

Corners with Gaussian noise of known sigma, so nothing but the linearisation is tested.
Output: results/deck5/synthetic_frontal_limits.json. Run: python scripts/deck/03_frontal_limits.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.covariance import CHI2_6_HIGH, nees  # noqa: E402
from src.deck.estimator import FIXED, Config, DeckEstimator  # noqa: E402
from src.deck.synthetic import view  # noqa: E402
from src.deck.target import load_target  # noqa: E402
from src.geometry import pose_error  # noqa: E402
from src.pose import load_camera  # noqa: E402

SIGMA_PX, DRAWS = 0.2, 400
target, camera = load_target(), load_camera(ROOT / "calib/camera.yaml")
estimator = DeckEstimator(target, camera, Config(base_px=SIGMA_PX, gain=0.0, covariance=FIXED))
rows = []
for distance in (1000, 1500, 2000, 2500, 3000):
    for tilt in (0, 3, 6, 10, 20):
        rng, values, errors, ambiguous = np.random.default_rng(1), [], [], 0
        for _ in range(DRAWS):
            R, t = view(distance, tilt, rng.uniform(0, 360))
            p = estimator.estimate({i: cv2.projectPoints(c, cv2.Rodrigues(R)[0], t, camera.K, camera.dist)[0].reshape(-1, 2)
                                    + rng.normal(0, SIGMA_PX, (4, 2)) for i, c in target.markers.items()})
            e = pose_error(p.R, p.t, R, t)
            values.append(nees(e, p.cov))
            errors.append(np.degrees(np.linalg.norm(e[:3])))
            ambiguous += p.ambiguous
        rows.append({"distance_mm": distance, "tilt_deg": tilt, "nees_median": float(np.median(values)),
                     "anees": float(np.mean(values)), "below_high": float(np.mean(np.array(values) < CHI2_6_HIGH)),
                     "rot_deg_median": float(np.median(errors)), "rot_deg_p95": float(np.percentile(errors, 95)),
                     "ambiguous": ambiguous / DRAWS})
        print(rows[-1])
(ROOT / "results/deck5/synthetic_frontal_limits.json").write_text(
    json.dumps({"sigma_px": SIGMA_PX, "draws": DRAWS, "rows": rows}, indent=1), encoding="utf-8")
