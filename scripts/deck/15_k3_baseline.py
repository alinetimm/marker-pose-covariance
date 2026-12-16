"""Does the third radial term change the one-marker study? The deck calibration needed k3; calib/camera.yaml has only k1, k2.

Refits the camera, the sheet and the marker placement on the E0 photos with k3 and evaluates every recording again.
The noise between frames is kept (results/sigma.json): a difference between frames cancels the lens.
Writes results/deck5/k3_baseline.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import calib.calibrate as calibration  # noqa: E402
from src.deck.evaluate import fit_speed_noise, nees_logdet  # noqa: E402
from src.pose import marker_model  # noqa: E402
from src.rev1.core import *  # noqa: E402,F403
from src.rev1.photos import fit_camera, load_photos  # noqa: E402


def evaluate(setup, pool):
    g, out = published_sigmas(), {}
    solved = {n: solve_frames(b["mc"], b["bc"], setup, pool) | {"speed": b["speed"]} for n, b in BASE.items()}
    one, fit = solved["E1"], g["mjpg"]
    ratio = fit["sigma_board_px"] / fit["sigma_marker_px"]
    fixed = nees_batch(one["e"], model_cov(one, fit["sigma_marker_px"], fit["sigma_board_px"]))
    ok = np.isfinite(one["speed"])
    unit = one["Um"] + ratio ** 2 * one["Ur"]
    s0, c = fit_speed_noise(one["e"][ok], unit[ok], np.zeros_like(unit[ok]), one["speed"][ok])
    out["model"] = {"factor": float(np.sqrt(np.median(fixed) / CHI2_6_MEDIAN)), "base_px": s0, "gain": c}
    for n, b in solved.items():
        q, v = g[VIDEOS[n]], sigma_at_speed(b["speed"], s0, c)
        out[NAMES[n]] = {"rot_deg": float(np.median(rot_deg(b["e"]))), "trans_mm": float(np.median(trans_mm(b["e"]))),
                         "fixed": summary(nees_batch(b["e"], model_cov(b, q["sigma_marker_px"], q["sigma_board_px"]))),
                         "speed": summary(nees_batch(b["e"], model_cov(b, v, ratio * v)))}
    return out


def main():
    global BASE
    BASE = {n: load_base(n) for n in VIDEOS}
    photos, result = load_photos(), {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for name, flags in (("k1 k2", calibration.RADIAL_K1K2), ("k1 k2 k3", cv2.CALIB_ZERO_TANGENT_DIST)):
            calibration.RADIAL_K1K2 = flags
            f = fit_camera(photos)
            held = [calibration.reprojection_rms(*_held(train, test)) for train, test in _folds(photos)]
            result[name] = {"rms_px": f["rms"], "held_out_px": held, "dist": f["camera"].dist.tolist(), "K": f["camera"].K.tolist(),
                            **evaluate((f["shape"], marker_model(f["marker"]), f["camera"]), pool)}
            print(name, json.dumps(result[name], indent=1, default=float))
    write_json(ROOT / "results/deck5/k3_baseline.json", result)


def _folds(photos):
    from src.rev1.photos import folds
    return folds(photos)


def _held(train, test):
    f, test = fit_camera(train), [dict(p) for p in test]
    calibration.solve_board_poses(test, f["shape"], f["camera"].K, f["camera"].dist)
    return test, f["shape"], f["camera"].K, f["camera"].dist


if __name__ == "__main__":
    main()
