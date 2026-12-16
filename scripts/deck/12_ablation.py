"""Phase D: every estimator on every frame of the recordings, against the reference.

Writes data/proc/deck5/evaluation.parquet (one row per frame with a reference and estimator)
and results/deck5/ablation.csv. D0 and D1 are shown apart: the parameters come from them.

A pose is offered when it has an accepted marker and is not ambiguous; the filter also
offers its prediction for up to 1.5 s. Usable: offered, with less than 15 degrees and 20 mm of error.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.covariance import nees  # noqa: E402
from src.deck.estimator import centre_only  # noqa: E402
from src.deck.evaluate import *  # noqa: E402,F403
from src.deck.target import CAMERA, MEASURED, load_target  # noqa: E402
from src.deck.variants import BASE, NAMES, estimator, tracker  # noqa: E402
from src.pose import load_camera  # noqa: E402

OUT = PROC / "evaluation.parquet"


def run(job):
    take, name = job
    cv2.setNumThreads(1)
    target, camera = load_target(MEASURED), load_camera(CAMERA)
    track = tracker(name, target, camera) if name in BASE else None
    est = None if track else estimator(name, target, camera)
    rows, previous, before, speed = [], {}, None, 0.0
    for k, (stamp, use, seen, ref) in enumerate(load_take(take)):
        common = [i for i in seen if i in previous]
        if common:
            speed = float(np.mean([np.linalg.norm(seen[i] - previous[i], axis=1).mean() for i in common])) / ((stamp - before) * 30)
        elif not seen:
            speed = 0.0
        previous, before = seen, stamp
        accepted, reliable = 0, False
        if track:
            f = track.step_corners(dict(seen), stamp)
            pose = None if f.R is None else (f.R, f.t, f.cov)
            reliable, accepted = pose is not None, f.n_accepted
        else:
            used = centre_only(seen) if name in ("A", "Ag") else seen
            p = est.estimate(used, speed) if used else None
            pose = None if p is None else (p.R, p.t, p.cov)
            if p is not None:
                accepted, reliable = len(p.accepted), bool(p.accepted) and not p.ambiguous
                if name in ("A", "B"):
                    reliable = True
        if not use or ref is None:
            continue
        row = {"take": take, "variant": name, "frame": k, "time_s": stamp, "speed": speed, "seen": len(seen),
               "centre_seen": 4 in seen, "offered": reliable, "accepted": accepted}
        if reliable:
            e = deck_error(pose, ref)
            deg, mm = magnitudes(e)
            row.update(deg=deg[0], mm=mm[0], usable=bool(usable(e)[0]), nees=nees(e, pose[2] + ref[2]))
        rows.append(row)
    return pd.DataFrame(rows)


def summary(d):
    offered = d[d.offered]
    block = offered["take"] + "_" + (offered.time_s // BLOCK_S).astype(int).astype(str)
    out = {"frames": len(d), "offered": d.offered.mean(), "usable": float((d.usable == True).mean()),
           "wrong_frames": int((~offered.usable.astype(bool)).sum())}
    if len(offered):
        low, high = block_interval(offered.nees, block)
        out.update(deg=offered.deg.median(), deg_p95=offered.deg.quantile(.95), mm=offered.mm.median(), mm_p95=offered.mm.quantile(.95),
                   nees=offered.nees.median(), nees_low=low, nees_high=high, anees=offered.nees.mean(), inside=inside_95(offered.nees))
    return out


def table(d):
    d = d.assign(scene=d["take"].str[:2])
    parts = {s: d[d.scene == s] for s in sorted(d.scene.unique())}
    parts |= {"D0-D1": d[d.scene.isin(FIT_SCENES)], "D2-D6": d[d.scene.isin(TEST_SCENES)]}
    return pd.DataFrame([{"scene": s, "variant": v, **summary(g[g.variant == v])} for s, g in parts.items() for v in NAMES])


def main():
    jobs = [(t, v) for t in takes() for v in NAMES]
    with ProcessPoolExecutor(12) as pool:
        d = pd.concat(pool.map(run, jobs), ignore_index=True)
    d.to_parquet(OUT)
    t = table(d)
    t.to_csv(RESULTS / "ablation.csv", index=False, float_format="%.5g")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
