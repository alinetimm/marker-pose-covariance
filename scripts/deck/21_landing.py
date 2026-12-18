"""Simulated landings: which target, from which height and with which rule. Needs results/deck5/emulation.json.

targets   six targets and a perfect pose, in three seas, with and without things that cover the target
height    the same targets from 3 to 12 m, moderate sea
rule      the deck and the nested target with the rule, without the wait for a level deck, and without any rule
Writes results/deck5/landing.csv and data/proc/deck5/landing_runs.parquet
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")          # one process per core already
import cv2  # noqa: E402
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.deck.evaluate import PROC, RESULTS  # noqa: E402
from src.deck.landing import *  # noqa: E402,F403
from src.deck.target import CAMERA, MEASURED, load_target  # noqa: E402
from src.deck.variants import configs, fitted  # noqa: E402
from src.pose import load_camera  # noqa: E402

RUNS, COVER_RATE = 200, 0.2                   # PROVISIONAL: something covers part of the target every 5 s, for 1 s
NAMES = ("small", "large", "large x2", "deck", "deck x2", "nested")
HEIGHTS = (3000, 5000, 8000, 10000, 12000)
RULES = {"full": Rule(), "no angle": Rule(use_angle=False), "none": Rule(active=False)}


def vision():
    """Detection from the reduced images; corner noise fitted on D0 and D1, kept at every distance."""
    return {**json.loads((RESULTS / "emulation.json").read_text(encoding="utf-8"))["detection"], **{k: fitted()["marker"][k] for k in ("base_px", "gain")},
            "memory_s": 1.0}


def one(job):
    cv2.setNumThreads(1)
    test, name, sea, cover, height, rule, seed = job
    camera, target = load_camera(CAMERA), designs(load_target(MEASURED))["deck" if name == "perfect" else name]
    config = configs()["C" if len(target.markers) > 1 else "A"]
    r = land(seed, target, camera, config, replace(SEAS[sea], cover_rate=COVER_RATE * cover), vision(),
             replace(Vehicle(), start_height=float(height)), RULES[rule], perfect=name == "perfect")
    return {"test": test, "target": name, "sea": sea, "cover": cover, "height": height, "rule": rule, "seed": seed, **r}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def main():
    jobs = [("targets", n, s, c, 5000, "full") for n in (*NAMES, "perfect") for s in SEAS for c in (False, True) if not (c and n == "perfect")]
    jobs += [("height", n, "moderate", False, h, "full") for n in NAMES for h in HEIGHTS]
    jobs += [("rule", n, s, True, 5000, r) for n in ("deck", "nested") for s in SEAS for r in RULES]
    parts = []
    with ProcessPoolExecutor(16) as pool:
        waiting = [(j, pool.map(one, [(*j, seed) for seed in range(RUNS)], chunksize=10)) for j in jobs]
        for j, results in waiting:                # saved case by case
            parts.append(pd.DataFrame(results))
            pd.concat(parts).to_parquet(PROC / "landing_runs.parquet")
            print(*j, parts[-1].outcome.value_counts().to_dict(), flush=True)
    d = pd.concat(parts, ignore_index=True)
    d.to_parquet(PROC / "landing_runs.parquet")
    rows = []
    for key, g in d.groupby(["test", "target", "sea", "cover", "height", "rule"], sort=False):
        good = int((g.outcome == "good").sum())
        low, high = wilson(good, len(g))
        rows.append(dict(zip(["test", "target", "sea", "cover", "height", "rule"], key)) | {
            "runs": len(g), "good": good / len(g), "good_low": low, "good_high": high, "bad": (g.outcome == "bad").mean(),
            "none": (g.outcome == "none").mean(), "offset": g.offset.median(), "offset_p95": g.offset.quantile(.95),
            "tilt": g.tilt.median(), "tilt_p95": g.tilt.quantile(.95), "blind_s": g.blind_s.median(), "time": g.time.median(), "climbs": g.climbs.mean()})
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "landing.csv", index=False, float_format="%.4g")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
