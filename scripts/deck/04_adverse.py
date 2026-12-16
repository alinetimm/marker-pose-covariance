"""How the deck pose degrades in adverse conditions, and whether it says so. Synthetic images.

One condition changes at a time, from ideal to extreme, and a last sweep changes all of them.
Each frame is independent: no filter and no prediction. For each level and distance:
  offered   the estimator gives a verified and unambiguous pose (one marker: accepted)
  right     offered, with an error within the limits of decision D2 (15 deg and 20 mm)
  wrong     offered, with a larger error: the failure nobody is told about
  honest    share of the offered poses whose error is inside the 99% region of their covariance
  flagged   offered, but the gates refused ALARM_REJECTED or more of the detected markers
  silent    offered, outside the 99% region and not flagged: wrong about itself without a sign of it
The true pose of a deformed sheet is the rigid deck closest to it (DeckRenderer.rigid_pose).

Output: results/deck5/synthetic_adverse.json. Run: python scripts/deck/04_adverse.py
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.deck.detect import MarkerDetector  # noqa: E402
from src.deck.estimator import DeckEstimator, centre_only  # noqa: E402
from src.deck.reference import ReferenceEstimator  # noqa: E402
from src.deck.synthetic import DeckRenderer, view  # noqa: E402
from src.deck.target import LAYOUT, load_target  # noqa: E402
from src.geometry import pose_error  # noqa: E402
from src.pose import load_camera  # noqa: E402

DISTANCES = (1000, 2000)
MAX_ROT_DEG, MAX_TRANS_MM = 15.0, 20.0
ALARM_REJECTED = 2                     # candidate alarm, to be decided (D8)
NEES_99 = float(chi2.ppf(0.99, 6))
EXPOSURE_SHARE = 0.45                  # 15 ms of the 33 ms between frames: speed = blur / share
LEVELS = {
    "bend": (0, 2, 5, 10, 20, 30),                     # sag at the middle, mm
    "wind": (0, 1, 2, 4, 8, 12),                       # amplitude of a wave of 250 to 500 mm, mm
    "glare": (0, 15, 30, 50, 80, 120),                 # radius of one saturated spot on the sheet, mm
    "shadow": (0, 50, 70, 85, 95, 98),                 # light lost in the shaded half plane, %
    "dark": (0, 50, 70, 85, 92, 96),                   # light lost everywhere, %
    "blur": (0, 2, 4, 6, 10, 15),                      # motion blur, px
    "tilt": (0, 10, 30, 50, 65, 75),                   # deg
    "all": (0, 1, 2, 3, 4, 5),                         # level of the row below
}
ALL = [  # bend mm, wind mm, glare mm, shadow %, dark %, blur px, largest tilt deg
    (0, 0, 0, 0, 0, 0, 30), (2, 0.5, 15, 30, 20, 1, 35), (4, 1, 25, 50, 35, 2, 40),
    (7, 2, 35, 65, 50, 3, 45), (12, 4, 50, 75, 60, 5, 50), (20, 6, 70, 85, 70, 8, 60)]


def scene(name, level, rng):
    """Renderer and render arguments, with everything but the condition ideal."""
    c = dict(bend=0, wind=0, glare=0, shadow=0, dark=0, blur=0, tilt=rng.uniform(5, 40))
    if name == "all":
        c = dict(zip(("bend", "wind", "glare", "shadow", "dark", "blur"), ALL[level]), tilt=rng.uniform(0, ALL[level][6]))
    else:
        c[name] = level
    build = {"bend_mm": c["bend"] * rng.choice((-1, 1)),
             "ripple": (c["wind"], rng.uniform(250, 500), rng.uniform(0, 180), rng.uniform(0, 2 * np.pi))}
    spot = rng.uniform((-170, -120), (170, 120))
    draw = {"glares": [(*spot, c["glare"], 1.0)] if c["glare"] else [],
            "shadow": (rng.uniform(0, 360), rng.uniform(-80, 80), 1 - c["shadow"] / 100) if c["shadow"] else None,
            "light": 1 - c["dark"] / 100, "blur_px": c["blur"], "blur_angle_deg": rng.uniform(0, 180)}
    return c, build, draw


def judge(pose, offered, R, t):
    """[offered, rotation error deg, translation error mm, NEES]."""
    if pose is None:
        return [0, np.nan, np.nan, np.nan]
    e = pose_error(pose.R, pose.t, R, t)
    s = 1 / np.sqrt(np.diag(pose.cov))
    nees = (e * s) @ np.linalg.solve(pose.cov * np.outer(s, s), e * s)
    return [float(offered), np.degrees(np.linalg.norm(e[:3])), np.linalg.norm(e[3:]), nees]


def one(job):
    cv2.setNumThreads(1)
    name, level, distance, seed = job
    rng = np.random.default_rng([seed, distance])              # the same views at every level
    target, camera = load_target(), load_camera(ROOT / "calib/camera.yaml")
    azimuth, offset, turn = rng.uniform(0, 360), rng.uniform(-40, 40, 2), rng.uniform(0, 2 * np.pi)
    c, build, draw = scene(name, level, rng)
    R, t = view(distance, c["tilt"], azimuth, offset)
    R = R @ cv2.Rodrigues(np.array([0.0, 0.0, turn]))[0]
    renderer = DeckRenderer(camera.K, camera.dist, **build)
    gray = renderer.render(R, t, rng=rng, **draw)
    R, t = renderer.rigid_pose(R, t)
    corners = {i: c for i, (c, _) in MarkerDetector(target)(gray).items()}
    speed, out = c["blur"] / EXPOSURE_SHARE, []
    for chosen, alone in ((centre_only(corners), True), (corners, False)):
        pose = DeckEstimator(target, camera).estimate(chosen, speed) if chosen else None
        ok = pose is not None and not pose.ambiguous and (len(pose.accepted) == 1 if alone else pose.verified)
        out.append(judge(pose, ok, R, t))
        out[-1] += [0, 0] if pose is None else [len(pose.accepted), len(chosen) - len(pose.accepted)]
    reference = ReferenceEstimator(target, camera).step(gray)
    out.append(judge(reference, True, R, t) + [0 if reference is None else len(reference.ids), 0])
    return out


def summary(x):
    """x: (views, 6) with offered, rotation, translation, NEES, markers or corners used, markers refused."""
    offered = x[:, 0] > 0
    near = (x[:, 1] <= MAX_ROT_DEG) & (x[:, 2] <= MAX_TRANS_MM)
    good, flagged = x[offered], offered & (x[:, 5] >= ALARM_REJECTED)
    quiet = x[offered & ~flagged]
    q = lambda v, p: round(float(np.percentile(v, p)), 4) if len(v) else None
    return {"offered": int(offered.sum()), "right": int((offered & near).sum()), "wrong": int((offered & ~near).sum()),
            "rot_deg_median": q(good[:, 1], 50), "rot_deg_p95": q(good[:, 1], 95),
            "trans_mm_median": q(good[:, 2], 50), "trans_mm_p95": q(good[:, 2], 95),
            "honest": round(float((good[:, 3] <= NEES_99).mean()), 4) if len(good) else None,
            "flagged": int(flagged.sum()), "silent": int((quiet[:, 3] > NEES_99).sum()),
            "quiet_rot_deg_p95": q(quiet[:, 1], 95), "quiet_trans_mm_p95": q(quiet[:, 2], 95),
            "mean_accepted": round(float(x[:, 4].mean()), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--views", type=int, default=200)
    ap.add_argument("--out", type=Path, default=ROOT / "results/deck5/synthetic_adverse.json")
    a = ap.parse_args()
    cells = [(n, v, d) for n, values in LEVELS.items() for v in values for d in DISTANCES]
    jobs = [(*c, s) for c in cells for s in range(a.views)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        x = np.array(list(pool.map(one, jobs, chunksize=20))).reshape(len(cells), a.views, 3, 6)
    rows = []
    for (name, level, distance), block in zip(cells, x):
        row = {"condition": name, "level": level, "distance_mm": distance, "views": a.views}
        row.update({k: summary(block[:, i]) for i, k in enumerate(("centre", "deck", "reference"))})
        rows.append(row)
        c, d, r = row["centre"], row["deck"], row["reference"]
        print(f"{name:6s} {level:>3} {distance} | centre off {c['offered']:3d} wrong {c['wrong']:3d} | deck off {d['offered']:3d} "
              f"wrong {d['wrong']:3d} rot {d['rot_deg_median']}/{d['rot_deg_p95']} mm {d['trans_mm_median']}/{d['trans_mm_p95']} "
              f"honest {d['honest']} flag {d['flagged']} silent {d['silent']} n {d['mean_accepted']} | ref {r['offered']:3d} rot {r['rot_deg_median']} honest {r['honest']}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({
        "scope": "synthetic images, independent frames, nominal target", "layout": LAYOUT,
        "limits": {"rot_deg": MAX_ROT_DEG, "trans_mm": MAX_TRANS_MM, "nees_99": NEES_99, "alarm_rejected": ALARM_REJECTED},
        "all_levels": {"columns": ["bend_mm", "wind_mm", "glare_mm", "shadow_pct", "dark_pct", "blur_px", "max_tilt_deg"],
                       "rows": ALL}, "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
