"""What the landing asks of the deck motion, the link and the camera, one factor at a time, simulated.

The camera is on the vehicle and the images are processed on the boat. Needs results/deck5/emulation.json.

tilt      amplitude of roll and pitch from 0 to 15 degrees, with the trust rule and without it
delay     from the image to the command, with and without compensation by the stamps
outage    frames lost in runs, 0.2 runs per second, by mean duration; with the rule and without it
camera    the bench camera and an ideal lens of 100 degrees in 1080p and 4K, by target and height
gain      the delay without compensation again, with a slower position loop
stamp     a delay of 0.4 s when the stamps miss part of it
blind     no marker seen below a height, as in the recorded descents
together  delay of 0.2 s and runs of 0.5 s in the three seas
Writes results/deck5/requirements.csv and data/proc/deck5/requirements_runs.parquet
"""
import importlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/deck")]
from src.deck.evaluate import PROC, RESULTS  # noqa: E402
from src.deck.landing import *  # noqa: E402,F403
from src.deck.landing import IMAGE  # noqa: E402
from src.deck.target import CAMERA, MEASURED, load_target  # noqa: E402
from src.deck.variants import configs  # noqa: E402
from src.pose import Camera, load_camera  # noqa: E402

landing = importlib.import_module("21_landing")
RUNS, LENS_DEG, OUTAGE_RATE = 200, 100.0, 0.2
TILTS, DELAYS = (0, 3, 6, 9, 12, 15), (0.0, 2 / 15, 4 / 15, 6 / 15, 8 / 15, 12 / 15)
OUTAGES = (0.25, 0.5, 1.0, 2.0, 4.0)
BASE = dict(target="deck", sea="moderate", amplitude=None, height=5000, rule="full", delay=0.0, compensate=True, outage=0.0, camera="C270", gain=2.2, stamp=0.0, blind=0)


def lens(name):
    """(camera, image size). The wide ones are pinholes without distortion: PROVISIONAL, no such camera was calibrated."""
    if name == "C270":
        return load_camera(CAMERA), IMAGE
    size = {"wide 1080p": (1920, 1080), "wide 4K": (3840, 2160)}[name]
    f = size[0] / 2 / np.tan(np.radians(LENS_DEG / 2))
    return Camera(np.array([[f, 0, (size[0] - 1) / 2], [0, f, (size[1] - 1) / 2], [0, 0, 1]]), np.zeros(5)), size


def cases():
    out = [dict(test="tilt", target=n, amplitude=a, rule=r) for a in TILTS for n, r in (("deck", "full"), ("deck", "none"), ("perfect", "full"))]
    out += [dict(test="delay", delay=d, compensate=c) for d in DELAYS for c in (True, False)]
    out += [dict(test="outage", target=n, outage=s, rule=r) for s in OUTAGES for n in ("deck", "small") for r in ("full", "none")]
    out += [dict(test="camera", camera=c, target=n, height=h) for c in ("C270", "wide 1080p", "wide 4K")
            for n in ("small", "large", "deck", "deck x2", "nested") for h in (5000, 10000)]
    out += [dict(test="together", target=n, sea=s, rule=r, delay=0.2, outage=0.5) for s in SEAS for n in ("deck", "small", "perfect")
            for r in ("full", "none")]
    out += [dict(test="gain", gain=g, delay=d, compensate=False) for g in (0.6, 1.2) for d in DELAYS[:4]]
    out += [dict(test="stamp", delay=0.4, stamp=e) for e in (1 / 15, 2 / 15, 3 / 15, 4 / 15)]
    out += [dict(test="blind", blind=b, sea=s) for b in (300, 400, 500, 600) for s in ("moderate", "rough")]
    only = set(sys.argv[1:])                      # names of tests to run again; the others are kept
    return [{**BASE, **c} for c in out if not only or c["test"] in only]


def one(job):
    cv2.setNumThreads(1)
    c, seed = job
    camera, image = lens(c["camera"])
    target = designs(load_target(MEASURED))["deck" if c["target"] == "perfect" else c["target"]]
    sea = replace(SEAS[c["sea"]], outage_rate=OUTAGE_RATE if c["outage"] else 0.0, outage_s=c["outage"] or 1.0,
                  blind_height=float(c["blind"]))
    if c["amplitude"] is not None:
        sea = replace(sea, tilt_deg=float(c["amplitude"]))
    vehicle = replace(Vehicle(), start_height=float(c["height"]), delay_s=c["delay"], compensate=c["compensate"],
                      gain=c["gain"], stamp_error_s=c["stamp"])
    r = land(seed, target, camera, configs()["C" if len(target.markers) > 1 else "A"], sea, landing.vision(), vehicle,
             landing.RULES[c["rule"]], perfect=c["target"] == "perfect", image=image)
    return {**c, "seed": seed, **r}


def main():
    rows, parts = [], []
    table, runs = RESULTS / "requirements.csv", PROC / "requirements_runs.parquet"
    if sys.argv[1:]:
        old, old_runs = pd.read_csv(table), pd.read_parquet(runs)
        for k in ("gain", "stamp", "blind"):      # columns added after the first run
            old[k], old_runs[k] = (x[k].fillna(BASE[k]) if k in x else BASE[k] for x in (old, old_runs))
        rows, parts = old[~old.test.isin(sys.argv[1:])].to_dict("records"), [old_runs[~old_runs.test.isin(sys.argv[1:])]]
    with ProcessPoolExecutor(16) as pool:
        waiting = [(c, pool.map(one, [(c, s) for s in range(RUNS)], chunksize=10)) for c in cases()]
        for c, results in waiting:
            g = pd.DataFrame(results)
            parts.append(g)
            good = int((g.outcome == "good").sum())
            low, high = landing.wilson(good, len(g))
            rows.append({**c, "runs": len(g), "good": good / len(g), "good_low": low, "good_high": high,
                         "bad": (g.outcome == "bad").mean(), "none": (g.outcome == "none").mean(), "offset": g.offset.median(),
                         "offset_p95": g.offset.quantile(.95), "tilt_touch": g.tilt.median(), "time": g.time.median(), "climbs": g.climbs.mean()})
            print({k: v for k, v in rows[-1].items() if k not in BASE or v != BASE[k]}, flush=True)
            pd.concat(parts).to_parquet(runs)
            pd.DataFrame(rows).to_csv(table, index=False, float_format="%.4g")


if __name__ == "__main__":
    main()
