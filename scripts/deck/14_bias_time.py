"""Phase D: edge bias of the markers by recording, one marker at a time, and processing time.

edge bias  how much larger (+) or smaller (-) each marker looks than the reference predicts, in
           px per edge. Dark and overexposed images move the edges; markers spread over the sheet
           set the scale by their spacing, which does not change with it.
single     the deck pose from each marker alone, on D2 to D6, at the centre of that marker
time       ms per frame, one thread, on frames of D2
Writes results/deck5/bias_time.json
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.deck.detect import MarkerDetector  # noqa: E402
from src.deck.estimator import centre_only, solve_marker  # noqa: E402
from src.deck.evaluate import *  # noqa: E402,F403
from src.deck.target import CAMERA, MEASURED, ROOT as REPO, load_target  # noqa: E402
from src.deck.variants import estimator, tracker  # noqa: E402
from src.pose import load_camera  # noqa: E402


def side(c):
    return np.linalg.norm(c - np.roll(c, -1, 0), axis=1).mean()


def one(take):
    cv2.setNumThreads(1)
    target, camera, rows = load_target(MEASURED), load_camera(CAMERA), []
    for _, use, seen, ref in load_take(take):
        if not use or ref is None:
            continue
        for i in MARKERS:
            row = dict(take=take, id=i, seen=i in seen)
            if i in seen:
                expected = cv2.projectPoints(target.markers[i], cv2.Rodrigues(ref[0])[0], ref[1], camera.K, camera.dist)[0].reshape(-1, 2)
                row["edge_px"] = (side(seen[i]) - side(expected)) / 2
                m, s = target.models[i], solve_marker(seen[i], target.models[i], camera)
                if s:
                    e = pose_error(s[0][0], s[0][1], ref[0] @ m.R_target, ref[0] @ m.t_target + ref[1])
                    deg, mm = magnitudes(e)
                    row.update(deg=deg[0], mm=mm[0], usable=bool(usable(e)[0]))
            rows.append(row)
    return rows


def timing():
    cv2.setNumThreads(1)
    target, camera = load_target(MEASURED), load_camera(CAMERA)
    video, frames = cv2.VideoCapture(str(REPO / "data/raw/D2_take01.mjpg")), []
    for k in range(700):
        image = video.read()[1]
        if k >= 300:
            frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    detector, out, seen = MarkerDetector(target), {}, []
    detector(frames[0])
    spent = []
    for g in frames:
        a = time.perf_counter()
        found = detector(g)
        spent.append(time.perf_counter() - a)
        seen.append({i: c for i, (c, _) in found.items()})
    out["detection"] = spent
    for name in ("A", "B", "C", "D", "F"):
        est, spent = estimator(name, target, camera), []
        for s in seen:
            a = time.perf_counter()
            est.estimate(centre_only(s) if name == "A" else s, 3.0)
            spent.append(time.perf_counter() - a)
        out[name] = spent
    track, spent = tracker("Ec", target, camera), []
    for k, s in enumerate(seen):
        a = time.perf_counter()
        track.step_corners(s, k / 30)
        spent.append(time.perf_counter() - a)
    out["Ec"] = spent
    cpu = next(x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name"))
    return {"cpu": cpu, "frames": len(frames), **{k: {"median_ms": 1e3 * np.median(v), "p95_ms": 1e3 * np.percentile(v, 95)} for k, v in out.items()}}


def main():
    out = {"time": timing()}
    with ProcessPoolExecutor(8) as pool:
        d = pd.DataFrame(sum(pool.map(one, takes()), []))
    bias = d.groupby(["take", "id"]).edge_px.median().unstack()
    out["edge_px"] = bias.reset_index().to_dict("records")
    test = d[d["take"].str[:2].isin(TEST_SCENES)]
    t = test.groupby("id").agg(frames=("seen", "size"), seen=("seen", "mean"), deg=("deg", "median"), deg_p95=("deg", lambda x: x.quantile(.95)),
                               mm=("mm", "median"), mm_p95=("mm", lambda x: x.quantile(.95)), usable=("usable", lambda x: (x == True).mean()))  # noqa: E712
    out["single"] = t.reset_index().to_dict("records")
    (RESULTS / "bias_time.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(bias.round(2).to_string(), "\n", t.round(3).to_string(), "\n", json.dumps(out["time"], indent=1))


if __name__ == "__main__":
    main()
