"""Phase D, fit: noise models and gate limits, on D0 and D1 only.

1. Marker noise s(v)^2 = s0^2 + (c v)^2, maximum likelihood on the pose of each marker against
   the reference. It feeds the gates. The centre marker has its own fit, for the baseline A.
2. Deck noise, the same model on the joint pose of the accepted markers, and the factor k on
   the noise that the joint residual shows. They feed the covariance of the joint pose.
3. Gate limits: share of good markers rejected on the recordings as they are, and share of
   shifted markers rejected when all the corners of one marker are moved by 3, 5, 10 and 20 px.

Frames where the first solution of a marker is the wrong one of the two leave step 1.
Writes results/deck5/fit.json and gate_grid.csv
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.deck.estimator import Config, DeckEstimator, deck_from_marker, solve_marker  # noqa: E402
from src.deck.evaluate import *  # noqa: E402,F403
from src.deck.target import CAMERA, MEASURED, load_target  # noqa: E402
from src.pose import load_camera  # noqa: E402

SAMPLE, SEED = 15000, 0
RESIDUAL_P, CONSENSUS_P = (0.95, 0.99, 0.9999, 1 - 1e-6, 1 - 1e-9), (0.99, 0.999, 1 - 1e-6, 1 - 1e-9, 1 - 1e-12)
SHIFTS = (0, 3, 5, 10, 20)


def speeds(frames):
    """Causal speed, as the tracker measures it."""
    previous, before, last, out = {}, None, 0.0, []
    for stamp, _, seen, _ in frames:
        common = [i for i in seen if i in previous]
        if common:
            last = float(np.mean([np.linalg.norm(seen[i] - previous[i], axis=1).mean() for i in common])) / ((stamp - before) * 30)
        elif not seen:
            last = 0.0
        out.append(last)
        previous, before = seen, stamp
    return out


def single(take):
    cv2.setNumThreads(1)
    target, camera, frames, rows = load_target(MEASURED), load_camera(CAMERA), load_take(take), []
    for (_, use, seen, ref), v in zip(frames, speeds(frames)):
        if not use or ref is None:
            continue
        for i, c in seen.items():
            deck = [deck_from_marker(R, t, U, target.models[i]) for R, t, _, U in solve_marker(c, target.models[i], camera)]
            if deck:
                errors = [deck_error(d, ref) for d in deck]
                right = int(np.argmin([np.linalg.norm(e[:3]) for e in errors])) == 0
                rows.append((i, v, right, errors[0], deck[0][2], ref[2]))
    return rows


def joint(job):
    take, config = job
    cv2.setNumThreads(1)
    frames, rows = load_take(take), []
    est = DeckEstimator(load_target(MEASURED), load_camera(CAMERA), Config(**config))
    for (_, use, seen, ref), v in zip(frames, speeds(frames)):
        if use and ref is not None and len(seen) >= 2:
            p = est.estimate(seen, v)
            if p is not None and p.verified and not p.ambiguous:
                rows.append((v, p.sigma_online_px, deck_error((p.R, p.t), ref), p.unit_cov, ref[2]))
    return rows


def grid(job):
    take, config = job
    cv2.setNumThreads(1)
    frames, rng, rows = load_take(take), np.random.default_rng(SEED), []
    picked = [(f, v) for f, v in zip(frames, speeds(frames)) if f[1] and f[3] is not None and len(f[2]) >= 3][::10]
    directions = rng.uniform(0, 2 * np.pi, len(picked))
    victims = [int(rng.choice(list(f[2]))) for f, _ in picked]
    target, camera = load_target(MEASURED), load_camera(CAMERA)
    for a, b in product(RESIDUAL_P, CONSENSUS_P):
        est = DeckEstimator(target, camera, Config(**config, residual_p=a, consensus_p=b))
        for shift in SHIFTS:
            good = rejected = caught = offered = wrong = 0
            for (f, v), angle, victim in zip(picked, directions, victims):
                seen = dict(f[2])
                if shift:
                    seen[victim] = seen[victim] + shift * np.array([np.cos(angle), np.sin(angle)])
                p = est.estimate(seen, v)
                for i, s in p.markers.items():
                    if shift and i == victim:
                        caught += not s.accepted
                    else:
                        good += 1
                        rejected += not s.accepted
                if p.accepted and not p.ambiguous:
                    offered += 1
                    wrong += not usable(deck_error((p.R, p.t), f[3]))[0]
            rows.append((a, b, shift, len(picked), good, rejected, caught, offered, wrong))
    return rows


def main():
    names = takes(*FIT_SCENES)
    rng, out = np.random.default_rng(SEED), {"takes": names}

    def stack(rows, *cols):
        pick = rng.permutation(len(rows))[:SAMPLE]
        return [np.stack([np.asarray(rows[k][c], float) for k in pick]) for c in cols]

    with ProcessPoolExecutor(8) as pool:
        rows = sum(pool.map(single, names), [])
        right = [r for r in rows if r[2]]
        out["wrong_first_solution"] = {str(i): 1 - np.mean([r[2] for r in rows if r[0] == i]) for i in MARKERS}
        for key, chosen in (("marker", right), ("centre", [r for r in right if r[0] == 4])):
            v, e, U, C = stack(chosen, 1, 3, 4, 5)
            out[key] = dict(zip(("base_px", "gain"), fit_speed_noise(e, U, C, v)), poses=len(chosen))
        gates = {k: out["marker"][k] for k in ("base_px", "gain")}
        rows = sum(pool.map(joint, [(n, gates) for n in names]), [])
        v, online, e, U, C = stack(rows, 0, 1, 2, 3, 4)
        out["deck"] = dict(zip(("base_px", "gain"), fit_speed_noise(e, U, C, v)), poses=len(rows))
        out["online_scale"] = fit_scale(e, U, C, online)
        parts = list(pool.map(grid, [(n, gates) for n in names]))
    g = pd.DataFrame(sum(parts, []), columns=["residual_p", "consensus_p", "shift_px", "frames", "good", "rejected",
                                              "caught", "offered", "wrong"])
    g = g.groupby(["residual_p", "consensus_p", "shift_px"], as_index=False).sum()
    g["good_rejected"], g["shifted_rejected"] = g.rejected / g.good, np.where(g.shift_px > 0, g.caught / g.frames, np.nan)
    g["offered_share"], g["wrong_share"] = g.offered / g.frames, g.wrong / g.frames
    g.to_csv(RESULTS / "gate_grid.csv", index=False, float_format="%.14g")
    (RESULTS / "fit.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))
    p = g.pivot(index=["residual_p", "consensus_p"], columns="shift_px", values=["good_rejected", "shifted_rejected", "offered_share", "wrong_share"])
    print((100 * p).round(2).to_string())


if __name__ == "__main__":
    main()
