"""Phase C: one table per recording of the deck, with everything measured in each frame.

Writes data/proc/deck5/<take>.parquet (one row per frame) and the quality table of the
recordings, results/deck5/quality.csv. The gates use the provisional limits of Config; the
corners and the two solutions of each marker are stored, so phase D fits its own limits.

The speed is the mean motion of the marker corners against the previous frame, in px per
1/30 s. It uses past frames only. After a gap it keeps the last known value.

Run: .venv/bin/python scripts/deck/10_process.py
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.deck.detect import MarkerDetector  # noqa: E402
from src.deck.estimator import DeckEstimator  # noqa: E402
from src.deck.reference import ReferenceEstimator  # noqa: E402
from src.deck.target import CAMERA, MEASURED, load_target  # noqa: E402
from src.pose import load_camera, tilt_deg  # noqa: E402

RAW, OUT, TABLE = ROOT / "data/raw", ROOT / "data/proc/deck5", ROOT / "results/deck5/quality.csv"
DISCARDED = {"D3_take01": "escura, alvo cortado", "D5_take01": "ensaio"}
SKIP_S = {"D4_take02": (268.0, 276.0)}        # a second printed copy of the target is in the image
BANDS = [0, 1, 3, 5, 10, 20, np.inf]          # px/frame


def rvec(R):
    return cv2.Rodrigues(R)[0].ravel()


def frame_row(gray, target, detector, reference, estimator, previous, speed, dt):
    found = detector(gray)
    corners = {i: c for i, (c, _) in found.items()}
    steps = {i: float(np.linalg.norm(corners[i] - previous[i], axis=1).mean()) / (dt * 30)
             for i in corners if i in previous and dt}
    measured = bool(steps)
    speed = float(np.mean(list(steps.values()))) if steps else speed
    row = {"speed": speed, "speed_measured": measured, "n_seen": len(found), "gray_median": float(np.median(gray)),
           "ref_ok": False, "deck_ok": False}
    ref = reference.step(gray)
    if ref is not None:
        row.update(ref_ok=True, ref_source=ref.source, ref_rvec=rvec(ref.R), ref_t=ref.t, ref_rms_px=ref.rms_px,
                   ref_unit_cov=ref.unit_cov.ravel(), ref_ids=ref.ids, ref_corners=ref.corners.ravel(),
                   tilt_deg=tilt_deg(ref.R), distance_mm=float(np.linalg.norm(ref.t)))
    pose = estimator.estimate({i: c for i, (c, refined) in found.items() if refined}, speed=speed)
    if pose is not None:
        row.update(deck_ok=True, deck_rvec=rvec(pose.R), deck_t=pose.t, deck_unit_cov=pose.unit_cov.ravel(),
                   deck_sigma_px=pose.sigma_px, deck_sigma_online_px=pose.sigma_online_px,
                   deck_sigma_fixed_px=pose.sigma_fixed_px, deck_dof=pose.dof, n_accepted=len(pose.accepted),
                   verified=pose.verified, ambiguous=pose.ambiguous, mirror_gap=pose.mirror_gap)
    for i in target.markers:
        row[f"m{i}_seen"], row[f"m{i}_refined"] = i in found, i in found and found[i][1]
        if i in found:
            c = corners[i]
            row.update({f"m{i}_corners": c.ravel(), f"m{i}_speed": steps.get(i, np.nan),
                        f"m{i}_side_px": float(np.linalg.norm(c - np.roll(c, -1, 0), axis=1).mean())})
        state = None if pose is None else pose.markers.get(i)
        if state is not None:
            row.update({f"m{i}_ratio": state.ratio, f"m{i}_chosen": state.chosen, f"m{i}_accepted": state.accepted,
                        f"m{i}_reason": state.reason, f"m{i}_residual_stat": state.residual_stat,
                        f"m{i}_consensus_stat": state.consensus_stat})
            for k, (R, t, rss) in enumerate(state.solutions):
                row.update({f"m{i}_s{k}_rvec": rvec(R), f"m{i}_s{k}_t": t, f"m{i}_s{k}_rss": rss})
    return row, corners, speed


def process(video):
    cv2.setNumThreads(1)
    video = Path(video)
    target, camera = load_target(MEASURED), load_camera(CAMERA)
    detector, reference, estimator = MarkerDetector(target), ReferenceEstimator(target, camera), DeckEstimator(target, camera)
    stamps = pd.read_csv(video.with_suffix(".csv")).iloc[:, 1].to_numpy()
    capture, rows, previous, speed = cv2.VideoCapture(str(video)), [], {}, 0.0
    for frame, stamp in enumerate(stamps):
        ok, image = capture.read()
        if not ok:
            raise RuntimeError(f"{video.name}: {frame} frames, the .csv has {len(stamps)}")
        dt = stamp - stamps[frame - 1] if frame else None
        row, previous, speed = frame_row(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), target, detector, reference,
                                         estimator, previous, speed, dt)
        a, b = SKIP_S.get(video.stem, (np.inf, np.inf))
        rows.append({"take": video.stem, "scene": video.stem[:2], "frame": frame, "time_s": stamp,
                     "use": video.stem not in DISCARDED and not a <= stamp <= b, **row})
    table = pd.DataFrame(rows)
    table.to_parquet(OUT / f"{video.stem}.parquet")
    return video.stem


def quality(take):
    d = pd.read_parquet(OUT / f"{take}.parquet")
    record = json.loads((RAW / f"{take}.json").read_text(encoding="utf-8"))
    used = d[d.use] if d.use.any() else d
    row = {"take": take, "used": bool(d.use.any()), "frames": len(used), "seconds": len(used) / 30,
           "exposure_ms": record["exposure_ms"], "late_frames": record["late_frames"],
           "reference": used.ref_ok.mean(), "seeded": (used.get("ref_source") == "seeded").mean(),
           **{f"seen_m{i}": used[f"m{i}_seen"].mean() for i in range(5)},
           "above_10px": int((used.speed_measured & (used.speed > 10)).sum()),
           "distance_p5_mm": used.distance_mm.quantile(0.05), "distance_p95_mm": used.distance_mm.quantile(0.95),
           "tilt_p95_deg": used.tilt_deg.quantile(0.95)}
    measured = used[used.speed_measured]
    band = pd.cut(measured.speed, BANDS, right=False)
    for b, g in measured.groupby(band, observed=False):
        name = f"{b.left:g}-{b.right:g}" if np.isfinite(b.right) else f"{b.left:g}+"
        row[f"n_{name}"], row[f"ref_{name}"] = len(g), g.ref_ok.mean() if len(g) else np.nan
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    videos = sorted(RAW.glob("D[0-8]_take*.mjpg"), key=lambda p: -p.stat().st_size)
    with ProcessPoolExecutor(8) as pool:
        for take in pool.map(process, videos):
            print(take, flush=True)
    table = pd.DataFrame([quality(v.stem) for v in sorted(videos)])
    table.to_csv(TABLE, index=False, float_format="%.4f")
    print(table.round(3).T.to_string())


if __name__ == "__main__":
    main()
