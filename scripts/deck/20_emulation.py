"""Distance, close range and a large single marker, emulated with the frames of the recordings.

far     the image is reduced k times, so the markers have the size in px of k times the distance.
        Detection and corners are measured again. Optimistic in three ways: the reduction averages
        the sensor noise, the perspective stays that of the short distance, and there is no haze.
near    only the markers that fit in a window around the deck centre are kept, as if the camera
        were so close that the sheet leaves the image. The corners are those of the full frame.
C position  the deck with ambiguous angles kept, judged by its position only.
sheet   the outermost corner of each of the four corner markers, solved as the four corners of a
        single marker of 400 x 277 mm. It needs all four, as a single marker does. Real corner noise,
        but the edges of a real marker of that size are longer, and it is detected from farther.

Writes data/proc/deck5/emulation_{far,near}.parquet and results/deck5/emulation.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.deck.detect import MarkerDetector  # noqa: E402
from src.deck.estimator import centre_only, deck_from_marker, solve_marker  # noqa: E402
from src.deck.evaluate import *  # noqa: E402,F403
from src.deck.target import CAMERA, MEASURED, load_target  # noqa: E402
from src.deck.variants import estimator  # noqa: E402
from src.pose import Camera, load_camera, marker_model  # noqa: E402

REDUCTIONS = (1, 1.5, 2, 3, 4, 5, 6, 8)
WINDOWS_MM = (600, 450, 350, 250, 200, 150, 100, 75)      # shorter side of the part of the deck in view
EVERY = 5
SIDE_BINS = [0, 8, 10, 12, 15, 20, 25, 30, 40, 60, 100, 400]
OK_DEG, OK_SHARE = 15.0, 0.02                # usable at any scale: 15 degrees and 2% of the distance (20 mm at 1 m)


def reduced(camera, k):
    """Camera of the image reduced k times; cv2 puts the centre of the first pixel at 0."""
    K = camera.K.copy()
    K[:2] /= k
    K[:2, 2] = (camera.K[:2, 2] + 0.5) / k - 0.5
    return Camera(K, camera.dist)


def reduce_image(gray, k):
    if k == 1:
        return gray
    h, w = (int(n / k) for n in gray.shape)
    return cv2.resize(gray[:round(h * k), :round(w * k)], (w, h), interpolation=cv2.INTER_AREA)


def outer_corners(target):
    """Index of the corner of each corner marker farthest from the deck centre, in order around the sheet."""
    pick = [(i, int(np.linalg.norm(target.markers[i][:, :2], axis=1).argmax())) for i in range(4)]
    return sorted(pick, key=lambda p: np.arctan2(target.markers[p[0]][p[1], 1], target.markers[p[0]][p[1], 0]))


def poses(seen, speed, est, target, camera, outer):
    """{variant: (R, t)} of one frame; the variants without a pose are left out."""
    out = {}
    for name in "AC":
        used = centre_only(seen) if name == "A" else seen
        p = est[name].estimate(used, speed) if used else None
        if p is not None and (name == "A" or (p.accepted and not p.ambiguous)):
            out[name] = p.R, p.t
        if name == "C" and p is not None:
            out["C position"] = p.R, p.t                 # also when the angle is ambiguous
    if all(i in seen for i in range(4)):
        model = marker_model([target.markers[i][c] for i, c in outer])
        s = solve_marker(np.array([seen[i][c] for i, c in outer]), model, camera)
        if s:
            out["sheet"] = deck_from_marker(*s[0][:2], s[0][3], model)[:2]
    return out


def add(rows, base, found, ref):
    for name in ("A", "C", "C position", "sheet"):
        row = {**base, "variant": name, "pose": name in found}
        if name in found:
            deg, mm = magnitudes(deck_error(found[name], ref))
            row.update(deg=deg[0], mm=mm[0])
        rows.append(row)


def run(take):
    cv2.setNumThreads(1)
    target, camera = load_target(MEASURED), load_camera(CAMERA)
    detector, outer = MarkerDetector(target), outer_corners(target)
    cams = {k: reduced(camera, k) for k in REDUCTIONS}
    est = {k: {v: estimator(v, target, cams[k]) for v in "AC"} for k in REDUCTIONS}
    d = pd.read_parquet(PROC / f"{take}.parquet", columns=["speed", "distance_mm"])
    video, far, near, marks = cv2.VideoCapture(str(ROOT / f"data/raw/{take}.mjpg")), [], [], []
    for n, (_, use, seen, ref) in enumerate(load_take(take)):
        video.grab()
        if n % EVERY or not use or ref is None or len(seen) < 5:
            continue
        gray, speed, dist = cv2.cvtColor(video.retrieve()[1], cv2.COLOR_BGR2GRAY), d.speed[n], d.distance_mm[n]
        side = {i: np.linalg.norm(c - np.roll(c, -1, 0), axis=1).mean() for i, c in seen.items()}
        base = {"take": take, "frame": n, "distance": dist, "speed": speed}
        for k in REDUCTIONS:
            found = detector(reduce_image(gray, k))
            small = {i: c for i, (c, fine) in found.items() if fine}
            for i in side:
                row = {"take": take, "k": k, "side": side[i] / k, "seen": i in small}
                if i in small:
                    p = cv2.projectPoints(target.markers[i], cv2.Rodrigues(ref[0])[0], ref[1], cams[k].K, camera.dist)[0]
                    row["corner_px"] = float(np.sqrt(((small[i] - p.reshape(-1, 2)) ** 2).mean()))
                marks.append(row)
            add(far, {**base, "k": k, "side": np.mean([side[i] for i in range(4)]) / k},
                poses(small, speed / k, est[k], target, cams[k], outer), ref)
        centre = cv2.projectPoints(np.zeros((1, 3)), cv2.Rodrigues(ref[0])[0], ref[1], camera.K, camera.dist)[0].ravel()
        for mm in WINDOWS_MM:
            half = np.array([4 / 3, 1]) * mm / 2 * camera.K[0, 0] / dist
            inside = {i: c for i, c in seen.items() if (np.abs(c - centre) < half).all()}
            add(near, {**base, "window": mm, "markers": len(inside)}, poses(inside, speed, est[1], target, camera, outer), ref)
    return pd.DataFrame(far), pd.DataFrame(near), pd.DataFrame(marks)


def detection_curve(side, seen):
    """Maximum likelihood logistic in log(side): side with 50% of detection, and slope."""
    x = np.log(side)

    def cost(p):
        z = np.exp(p[1]) * (x - p[0])
        return float(np.sum(np.logaddexp(0, np.where(seen, -z, z))))
    best = minimize(cost, [np.log(11), 2.0], method="Nelder-Mead").x
    return {"half_px": float(np.exp(best[0])), "slope": float(np.exp(best[1]))}


def table(d, by):
    ok = d.pose & (d.deg.lt(OK_DEG) | (d.variant == "C position")) & (d.mm < OK_SHARE * d.distance)
    g = d.assign(ok=ok, share=d.mm / d.distance).groupby(["variant", by], observed=True)
    return g.agg(frames=("pose", "size"), takes=("take", "nunique"), pose=("pose", "mean"), usable=("ok", "mean"),
                 deg=("deg", "median"), deg_p95=("deg", lambda x: x.quantile(.95)),
                 share=("share", "median"), share_p95=("share", lambda x: x.quantile(.95))).reset_index()


def main():
    with ProcessPoolExecutor(8) as pool:
        far, near, marks = (pd.concat(x, ignore_index=True) for x in zip(*pool.map(run, takes())))
    far.to_parquet(PROC / "emulation_far.parquet"), near.to_parquet(PROC / "emulation_near.parquet")
    far["band"] = pd.cut(far.side, SIDE_BINS)
    marks["band"] = pd.cut(marks.side, SIDE_BINS)
    corner = marks.groupby("band", observed=True).agg(markers=("seen", "size"), seen=("seen", "mean"), corner_px=("corner_px", "median"))
    f, n = table(far, "band"), table(near, "window")
    print(f.round(4).to_string(), "\n", n.round(4).to_string(), "\n", corner.round(3).to_string())
    out = {"every": EVERY, "ok": [OK_DEG, OK_SHARE], "detection": detection_curve(marks.side.to_numpy(), marks.seen.to_numpy()),
           "far": f.astype({"band": str}).to_dict("records"), "near": n.to_dict("records"),
           "corners": corner.reset_index().astype({"band": str}).to_dict("records")}
    print(out["detection"])
    (RESULTS / "emulation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
