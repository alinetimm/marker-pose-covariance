"""Phase D, the other tests. Parameters from D0 and D1; everything else is measured on test scenes.

gates      rejected markers on D2 to D6, and markers of D2 shifted by 3 to 20 px
subsets    D2 with only k of the 5 markers left to the estimator
losses     D2 with all the detections hidden for 0.25 to 1.5 s, and the real losses of D5
corners    L corners (ArUco) against X corners (ChArUco) in the slow frames of D0
exposure   D2 (15 ms) against D3 (4 ms), by speed
Writes results/deck5/tests.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.covariance import nees  # noqa: E402
from src.deck.evaluate import *  # noqa: E402,F403
from src.deck.target import CAMERA, MEASURED, load_target  # noqa: E402
from src.deck.variants import estimator, tracker  # noqa: E402
from src.pose import load_camera  # noqa: E402

HIDE_S, SPEED_BANDS = (0.25, 0.5, 1.0, 1.5), [0, 1, 3, 5, 10, 20]
EST = {"B": "B", "C": "C"}


def tools():
    cv2.setNumThreads(1)
    return load_target(MEASURED), load_camera(CAMERA)


def speed_of(frames, k):
    """Speed of frame k from its own previous frame."""
    if not k:
        return 0.0
    (t0, _, a, _), (t1, _, b, _) = frames[k - 1][:4], frames[k][:4]
    common = [i for i in b if i in a]
    return float(np.mean([np.linalg.norm(b[i] - a[i], axis=1).mean() for i in common])) / ((t1 - t0) * 30) if common else 0.0


def real_gates(take):
    """Each marker of the test scenes: is it rejected, and how wrong is its own pose?"""
    target, camera = tools()
    est, frames, rows = estimator("C", target, camera), load_take(take), []
    for k, (_, use, seen, ref) in enumerate(frames):
        if not use or ref is None or len(seen) < 2:
            continue
        p = est.estimate(seen, speed_of(frames, k))
        for i, s in p.markers.items():
            expected = cv2.projectPoints(target.markers[i], cv2.Rodrigues(ref[0])[0], ref[1], camera.K, camera.dist)[0].reshape(-1, 2)
            first = s.deck[0]
            rows.append((take, i, s.accepted, s.reason, bool(usable(deck_error(s.deck[s.chosen], ref))[0]),
                         bool(usable(deck_error(first, ref))[0]), float(np.linalg.norm(s.corners - expected, axis=1).max())))
    return rows


def shifted(take):
    """One marker of every third frame moved in a random direction, with and without gates."""
    target, camera = tools()
    ests, frames, rng, rows = {v: estimator(v, target, camera) for v in EST}, load_take(take), np.random.default_rng(1), []
    for k, (_, use, seen, ref) in enumerate(frames):
        if not use or ref is None or len(seen) < 5 or k % 3:
            continue
        victim, angle, v = int(rng.integers(5)), rng.uniform(0, 2 * np.pi), speed_of(frames, k)
        for shift in (0, 3, 5, 10, 20):
            moved = {**seen, victim: seen[victim] + shift * np.array([np.cos(angle), np.sin(angle)])}
            for name, est in ests.items():
                p = est.estimate(moved, v)
                e = deck_error((p.R, p.t), ref)
                deg, mm = magnitudes(e)
                rows.append((name, shift, not p.markers[victim].accepted, deg[0], mm[0], bool(usable(e)[0]), nees(e, p.cov + ref[2])))
    return rows


def subsets(take):
    target, camera = tools()
    ests, frames, rows = {v: estimator(v, target, camera) for v in EST}, load_take(take), []
    for k, (_, use, seen, ref) in enumerate(frames):
        if not use or ref is None or len(seen) < 5 or k % 5:
            continue
        v = speed_of(frames, k)
        for n in range(1, 6):
            for ids in combinations(range(5), n):
                for name, est in ests.items():
                    p = est.estimate({i: seen[i] for i in ids}, v)
                    e = deck_error((p.R, p.t), ref)
                    deg, mm = magnitudes(e)
                    rows.append((name, n, name == "B" or bool(p.accepted) and not p.ambiguous, deg[0], mm[0], bool(usable(e)[0]),
                                 nees(e, p.cov + ref[2])))
    return rows


def hidden(job):
    """Detections hidden from one frame on. The prediction at the end is compared with the reference."""
    take, length, offset = job
    target, camera = tools()
    frames, rows = load_take(take), []
    track, start, until = tracker("Ec", target, camera), None, -1.0
    clock = frames[0][0] + 2.0 + offset
    last = None
    for stamp, use, seen, ref in frames:
        if start is None and stamp >= clock:
            start, until = stamp, stamp + length
        hide = start is not None and stamp < until
        if start is not None and not hide:
            if last is not None and last[1] is not None:
                pose, at = last
                e = deck_error(pose, at)
                deg, mm = magnitudes(e)
                rows.append((length, deg[0], mm[0], bool(usable(e)[0]), nees(e, pose[2] + at[2])))
            elif last is None:
                rows.append((length, np.nan, np.nan, False, np.nan))
            start, last, clock = None, None, stamp + 2.0
        f = track.step_corners({} if hide else dict(seen), stamp)
        if hide:
            last = ((f.R, f.t, f.cov), ref) if f.R is not None else None
    return rows


def real_losses(take):
    """D5: the first frame with a reference after a total loss, against the prediction made before it."""
    target, camera = tools()
    track, rows, gone = tracker("Ec", target, camera), [], None
    for stamp, use, seen, ref in load_take(take):
        f = track.filter
        if not seen:
            gone = stamp if gone is None and f.started else gone
        elif gone is not None and ref is not None:
            if f.started and stamp - gone >= 0.25:
                g = tracker("Ec", target, camera).filter
                g.__dict__.update({a: (b.copy() if isinstance(b, np.ndarray) else b) for a, b in f.__dict__.items()})
                g.predict(max(stamp - track.previous_stamp, 1e-4))
                e = deck_error((g.R, g.t), ref)
                deg, mm = magnitudes(e)
                rows.append((take, float(stamp - gone), deg[0], mm[0], bool(usable(e)[0]), nees(e, g.P[:6, :6] + ref[2])))
            gone = None
        elif gone is not None and len(seen) >= 3:
            gone = None
        track.step_corners(dict(seen), stamp)
        if gone is not None and not track.filter.started:
            rows.append((take, float(stamp - gone), np.nan, np.nan, False, np.nan))
            gone = None
    return rows


def corners(take):
    """Jitter (second difference) and 1 s mean residual of L and X corners in slow frames."""
    target, camera = tools()
    d = pd.read_parquet(PROC / f"{take}.parquet")
    d = d[d.use & d.ref_ok & (d.ref_source == "decoded")]
    index, rows = {int(i): k for k, i in enumerate(target.ref_ids)}, []
    prev2 = prev = None
    for r in d.to_dict("records"):
        ids, x = np.asarray(r["ref_ids"], int), np.asarray(r["ref_corners"], float).reshape(-1, 2)
        R, t = np.asarray(r["ref_rvec"], float), np.asarray(r["ref_t"], float)
        now = {("X", int(i)): c for i, c in zip(ids, x)}
        now |= {("L", 4 * i + k): np.asarray(r[f"m{i}_corners"]).reshape(4, 2)[k] for i in MARKERS if r[f"m{i}_refined"] for k in range(4)}
        # X corners are predicted from a pose fitted without them in two halves; L corners from all of them.
        resid = {}
        for part in (0, 1):
            keep = np.arange(len(ids)) % 2 != part
            if keep.sum() >= 6:
                pts = target.ref_points[[index[int(i)] for i in ids]]
                ok, rv, tv = cv2.solvePnP(pts[keep], x[keep], camera.K, camera.dist, R.reshape(3, 1).copy(), t.reshape(3, 1).copy(), True)
                out = cv2.projectPoints(pts[~keep], rv, tv, camera.K, camera.dist)[0].reshape(-1, 2) - x[~keep]
                resid |= {("X", int(i)): e for i, e in zip(ids[~keep], out)}
                mk = [i for i in MARKERS if r[f"m{i}_refined"]]
                if mk and part == 0:
                    out = cv2.projectPoints(np.vstack([target.markers[i] for i in mk]), rv, tv, camera.K, camera.dist)[0].reshape(-1, 2)
                    resid |= {("L", 4 * i + k): out[4 * a + k] - now[("L", 4 * i + k)] for a, i in enumerate(mk) for k in range(4)}
        frame = r["frame"]
        if prev2 is not None and prev[0] == frame - 1 and prev2[0] == frame - 2 and r["speed"] < 1:
            for key in now.keys() & prev[1].keys() & prev2[1].keys():
                jerk = (now[key] - 2 * prev[1][key] + prev2[1][key]) / np.sqrt(6)
                rows.append((take, key[0], key[1], int(r["time_s"]), r["distance_mm"], r["tilt_deg"], *jerk, *resid.get(key, (np.nan, np.nan))))
        prev2, prev = prev, (frame, now)
    return rows


def describe(d, keys):
    g = d.groupby(keys, observed=True)
    out = g.agg(n=("deg", "size"), deg=("deg", "median"), deg_p95=("deg", lambda x: x.quantile(.95)), mm=("mm", "median"),
                mm_p95=("mm", lambda x: x.quantile(.95)), usable=("usable", "mean"), nees=("nees", "median"))
    return out.join(g.nees.apply(lambda x: inside_95(x[x.notna()])).rename("inside")).reset_index()


def main():
    out, show = {}, lambda t, d: print(f"\n== {t}\n{d.round(3).to_string(index=False)}", flush=True)
    with ProcessPoolExecutor(12) as pool:
        d = pd.DataFrame(sum(pool.map(real_gates, takes(*TEST_SCENES)), []), columns="take id accepted reason ok first_ok error_px".split())
        bad = ~d.ok
        out["real_gates"] = {"markers": len(d), "rejected": int((~d.accepted).sum()), "pose_beyond_limits": int(bad.sum()),
                             "rejected_and_beyond": int((bad & ~d.accepted).sum()), "wrong_first_solution": int((~d.first_ok).sum()),
                             "solved_by_consensus": int((~d.first_ok & d.ok).sum()),
                             "reasons": d[~d.accepted].reason.value_counts().to_dict(),
                             "by_error_px": [{"low": a, "high": b, "markers": int(m.sum()), "rejected": int((m & ~d.accepted).sum())}
                                             for a, b in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 1e9)) for m in [(d.error_px >= a) & (d.error_px < b)]]}
        print(json.dumps(out["real_gates"], indent=1))
        d = pd.DataFrame(sum(pool.map(shifted, takes("D2")), []), columns="variant shift caught deg mm usable nees".split())
        t = describe(d, ["variant", "shift"]).merge(d.groupby(["variant", "shift"]).caught.mean().reset_index())
        out["shifted"] = t.to_dict("records")
        show("shifted", t)
        d = pd.DataFrame(sum(pool.map(subsets, takes("D2")), []), columns="variant markers offered deg mm usable nees".split())
        t = describe(d[d.offered], ["variant", "markers"]).merge(d.groupby(["variant", "markers"]).offered.mean().reset_index())
        out["subsets"] = t.to_dict("records")
        show("subsets", t)
        jobs = [(n, s, o) for n in takes("D1", "D2") for s in HIDE_S for o in np.arange(0, 2, 0.4)]
        parts = list(pool.map(hidden, jobs))
        d = pd.DataFrame([(j[0][:2], *r) for j, p in zip(jobs, parts) for r in p], columns="scene length deg mm usable nees".split())
        t = describe(d, ["scene", "length"])
        out["hidden"] = t.to_dict("records")
        show("hidden", t)
        d = pd.DataFrame(sum(pool.map(real_losses, takes("D4", "D5")), []), columns="take length deg mm usable nees".split())
        d["band"] = pd.cut(d.length, [0.25, 0.5, 1.0, 1.5, 10]).astype(str)
        t = describe(d, ["band"])
        out["real_losses"] = t.to_dict("records")
        show("real losses", t)
        d = pd.DataFrame(sum(pool.map(corners, takes("D0")), []), columns="take kind id second dist tilt jx jy rx ry".split())
        d["near"] = pd.cut(d.dist, [400, 1050, 1550, 2200], labels=["near", "middle", "far"])
        d["slant"] = pd.cut(d.tilt, [0, 15, 30, 50, 75], labels=["0", "20", "40", "60"])
        rows = []
        for (a, b, kind), g in d.groupby(["near", "slant", "kind"], observed=True):
            still = g.groupby(["take", "second", "id"]).filter(lambda x: len(x) >= 15)
            bias = still.groupby(["take", "second", "id"])[["rx", "ry"]].mean().dropna()
            rows.append({"distance": a, "tilt": b, "kind": kind, "samples": len(g), "jitter_px": 1.4826 * np.median(np.abs(g[["jx", "jy"]])),
                         "static_px": float(np.sqrt((bias ** 2).to_numpy().mean())) if len(bias) else np.nan})
        t = pd.DataFrame(rows)
        out["corners"] = t.to_dict("records")
        show("corners", t)
    ev = pd.read_parquet(PROC / "evaluation.parquet")
    ev = ev[ev["take"].isin(takes("D2", "D3")) & ev.variant.isin(["A", "C", "D"]) & ev.offered]
    ev["scene"], ev["band"] = ev["take"].str[:2], pd.cut(ev.speed, SPEED_BANDS, right=False).astype(str)
    ev["usable"] = ev.usable.astype(bool)
    t = describe(ev, ["variant", "scene", "band"])
    out["exposure"] = t.to_dict("records")
    show("exposure", t)
    (RESULTS / "tests.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
