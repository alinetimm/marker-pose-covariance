"""Synthetic video with the scenes of video/ROTEIRO_DECK5.md, to run live_deck.py without the target.

Output: data/proc/deck5/synthetic_demo.mjpg and, beside it, a .csv with the true pose and the
scene of each frame. Run: python scripts/deck/render_demo.py
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.deck.synthetic import DeckRenderer, marker_rect, view  # noqa: E402
from src.deck.target import load_target  # noqa: E402
from src.geometry import exp_so3, log_so3  # noqa: E402
from src.pose import load_camera  # noqa: E402

FPS = 30
EXPOSURE_S = 0.004
ALL = (-230, -170, 230, 170, 90)
BLEND_S = 1.5
# name, seconds, (distance mm, tilt deg, azimuth deg), (roll and pitch amplitude deg, period s)
SCENES = [
    ("1_still", 6, (1200, 25, 30), (0, 5)),
    ("2_slow", 12, (1200, 20, 30), (10, 5)),
    ("3_fast", 10, (1200, 20, 30), (20, 1.5)),
    ("4_frontal", 12, (2300, 4, 60), (3, 5)),
    ("5a_one_covered", 6, (1100, 25, 30), (8, 5)),
    ("5b_two_covered", 6, (1100, 25, 30), (8, 5)),
    ("6_glare", 8, (1100, 25, 30), (6, 5)),
    ("7_all_covered", 1, (1100, 25, 30), (6, 5)),
    ("8_back", 7, (1100, 25, 30), (6, 5)),
]


def scene_pose(scene, s):
    """Pose of a scene at time s of the whole video."""
    _, _, where, (amplitude, period) = scene
    R, t = view(*where)
    a, w = np.radians(amplitude), 2 * np.pi / period
    return (exp_so3([a * np.sin(w * s), 0.6 * a * np.sin(0.83 * w * s + 1), 0.0]) @ R,
            t + min(amplitude, 10) * np.array([np.sin(w * s), 0.7 * np.cos(0.9 * w * s), np.sin(0.7 * w * s)]))


def pose_at(s):
    """Pose at time s, with a smooth passage from one scene to the next. Also the scene index."""
    start = 0.0
    for k, scene in enumerate(SCENES):
        if s < start + scene[1] or k == len(SCENES) - 1:
            break
        start += scene[1]
    R, t = scene_pose(SCENES[k], s)
    if k and s - start < BLEND_S:
        u = (s - start) / BLEND_S
        u = u * u * (3 - 2 * u)
        R0, t0 = scene_pose(SCENES[k - 1], s)
        R, t = exp_so3(u * log_so3(R @ R0.T)) @ R0, t0 + u * (t - t0)
    return R, t, k


def render(job):
    k, camera = job
    cv2.setNumThreads(1)
    global RENDERER
    if "RENDERER" not in globals():
        RENDERER = DeckRenderer(camera.K, camera.dist), load_target()
    renderer, target = RENDERER
    s = k / FPS
    R, t, scene = pose_at(s)
    name, covers, glares = SCENES[scene][0], [], []
    into = s - sum(x[1] for x in SCENES[:scene])
    if name.startswith("5"):
        covers = [(*marker_rect(target, i, 10), 95) for i in ((1,) if name[1] == "a" else (1, 3))]
    if name == "6_glare":
        glares = [(135 + 25 * np.cos(into), 90 + 20 * np.sin(1.3 * into), 16, 0.35 * min(into, 1))]
    if name == "7_all_covered":
        covers = [ALL]
    later = [renderer.project(target.corners(target.markers), *pose_at(s + d)[:2]) for d in (-0.5 / FPS, 0.5 / FPS)]
    motion = (later[1] - later[0]).mean(0) if name != "3_fast" else max(later[1] - later[0], key=np.linalg.norm) * 0.7
    blur = np.linalg.norm(motion) * FPS * EXPOSURE_S
    gray = renderer.render(R, t, blur_px=blur if blur > 0.3 else 0, blur_angle_deg=np.degrees(np.arctan2(motion[1], motion[0])),
                           rng=np.random.default_rng(k), covers=covers, glares=glares)
    jpeg = cv2.imencode(".jpg", cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    return jpeg, (k, f"{s:.4f}", name, *np.round(np.r_[cv2.Rodrigues(R)[0].ravel(), t], 6))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data/proc/deck5/synthetic_demo.mjpg")
    ap.add_argument("--every", type=int, default=1, help="render one frame out of N (quick look)")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    camera = load_camera(ROOT / "calib/camera.yaml")
    frames = range(0, int(sum(x[1] for x in SCENES) * FPS), a.every)
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool, open(a.out, "wb") as video, \
            open(a.out.with_suffix(".csv"), "w", encoding="utf-8", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(["frame", "time_s", "scene", "rx", "ry", "rz", "tx_mm", "ty_mm", "tz_mm"])
        for jpeg, row in pool.map(render, ((k, camera) for k in frames), chunksize=8):
            video.write(jpeg)
            writer.writerow(row)
    print(f"{a.out}: {len(frames)} quadros")


if __name__ == "__main__":
    main()
