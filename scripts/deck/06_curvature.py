"""Option C: does estimating the curvature with the pose fix the deck on a curved sheet, and at what cost?

Corners are projected from the true sheet and get Gaussian noise of NOISE_PX, close to the
residual of the real calibration. No image is rendered. The bent sheets are arcs in a random
direction, a shape that the quadratic model of FlexibleEstimator only approximates.
Output: results/deck5/synthetic_curvature.json. Run: python scripts/deck/06_curvature.py
"""
import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/deck"))
from src.deck.estimator import DeckEstimator, centre_only  # noqa: E402
from src.deck.flexible import FlexibleConfig, FlexibleEstimator  # noqa: E402
from src.deck.synthetic import DeckRenderer, view  # noqa: E402
from src.deck.target import load_target  # noqa: E402
from src.pose import load_camera  # noqa: E402
adverse = importlib.import_module("04_adverse")

VIEWS, NOISE_PX, ARC_MM = 400, 0.25, 1200.0
DISTANCES = (1000, 2000)
CASES = [("arc", v, 5, 0) for v in (0, 2, 5, 10, 20, 30)] + [("wind", v, 5, 0) for v in (1, 2, 4, 8)] \
    + [("arc", v, n, 0) for n in (4, 3, 2) for v in (0, 10)] + [("arc", v, 5, px) for px in (2, 5) for v in (0, 10)]
METHODS = ("centre", "rigid", "flexible_10", "flexible_30")


def one(job):
    (kind, level, n, shift), distance, seed = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng([seed, distance])
    target, camera = load_target(), load_camera(ROOT / "calib/camera.yaml")
    azimuth, offset, turn, tilt = rng.uniform(0, 360), rng.uniform(-40, 40, 2), rng.uniform(0, 2 * np.pi), rng.uniform(5, 40)
    R, t = view(distance, tilt, azimuth, offset)
    R = R @ cv2.Rodrigues(np.array([0.0, 0.0, turn]))[0]
    direction, phase, length, sign = rng.uniform(0, 180), rng.uniform(0, 2 * np.pi), rng.uniform(250, 500), rng.choice((-1, 1))
    if kind == "arc":                    # sag `level` at 210 mm from the axis of the arc
        wave = (sign * level / (1 - np.cos(2 * np.pi * 210 / ARC_MM)), ARC_MM, direction, np.pi / 2)
    else:
        wave = (level, length, direction, phase)
    sheet = DeckRenderer.__new__(DeckRenderer)          # geometry only, without the ray table of the renderer
    sheet.K, sheet.dist, sheet.bend, sheet.seam = camera.K, camera.dist, 0.0, np.zeros(2)
    sheet.ripple = wave if level else None
    noise = rng.normal(0, NOISE_PX, (5, 4, 2))
    ids, bad = rng.permutation(5), rng.uniform(0, 2 * np.pi)
    corners = {int(i): sheet.project(sheet.true_points(target.markers[i]), R, t) + noise[i] for i in sorted(ids[:n])}
    wrong = int(ids[0])
    if shift:                            # one marker measured in the wrong place, as glare or a loose corner does
        corners[wrong] = corners[wrong] + shift * np.array([np.cos(bad), np.sin(bad)])
    R, t = sheet.rigid_pose(R, t)
    out = []
    for name in METHODS:
        chosen = centre_only(corners) if name == "centre" else corners
        est = DeckEstimator(target, camera) if name in ("centre", "rigid") else \
            FlexibleEstimator(target, camera, FlexibleConfig(curve_sd=float(name.split("_")[1])))
        pose = est.estimate(chosen) if chosen else None
        ok = pose is not None and not pose.ambiguous and (len(pose.accepted) == 1 if name == "centre" else pose.verified)
        caught = pose is not None and wrong in pose.markers and wrong not in pose.accepted
        out.append(adverse.judge(pose, ok, R, t) + ([0, 0] if pose is None else [len(pose.accepted), len(chosen) - len(pose.accepted)])
                   + [float(caught)])
    return out


def main():
    jobs = [(c, d, s) for c in CASES for d in DISTANCES for s in range(VIEWS)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 4)) as pool:
        x = np.array(list(pool.map(one, jobs, chunksize=50))).reshape(-1, VIEWS, len(METHODS), 7)
    rows = []
    for (case, d), block in zip([(c, d) for c in CASES for d in DISTANCES], x):
        row = dict(zip(("sheet", "level_mm", "markers", "shift_px"), case), distance_mm=d, views=VIEWS)
        for i, name in enumerate(METHODS):
            row[name] = {**adverse.summary(block[:, i, :6]), "wrong_marker_caught": int(block[:, i, 6].sum()) if case[3] else None}
        rows.append(row)
        print(*case, d, "|", " | ".join(f"{m} off {row[m]['offered']} rot {row[m]['rot_deg_median']:.2f}/{row[m]['rot_deg_p95']:.2f} "
              f"mm {row[m]['trans_mm_p95']:.1f} hon {row[m]['honest']:.3f} flag {row[m]['flagged']} caught {row[m]['wrong_marker_caught']}"
              if row[m]["offered"] else f"{m} off 0" for m in METHODS), flush=True)
    (ROOT / "results/deck5/synthetic_curvature.json").write_text(json.dumps(
        {"scope": "projected corners with Gaussian noise, independent frames", "noise_px": NOISE_PX, "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
