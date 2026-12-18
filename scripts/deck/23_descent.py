"""D9: which markers the camera still sees while it comes down on the target by hand.

Writes results/deck5/descent.json and data/proc/deck5/descent/<take>.parquet. The other scripts do not
read D9: it has no reference near the target, so it gives no error, only whether there was a pose.

height  of the camera over the deck, from the pose of the deck; between poses it is interpolated
small   markers of the ChArUco pattern (the reference), counted only. They give no pose here
"""
import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/deck")]
from src.deck.evaluate import PROC, RESULTS  # noqa: E402
from src.deck.target import MEASURED, load_target  # noqa: E402

BANDS = [0, 200, 250, 300, 350, 400, 500, 700, 1000, 1700]
NEAR_MM, GAP_S = 400, 0.3


def heights(d):
    """Height over the plane of the deck, mm."""
    z = np.full(len(d), np.nan)
    for k, (r, t) in enumerate(zip(d.deck_rvec, d.deck_t)):
        if isinstance(t, np.ndarray):
            z[k] = t @ cv2.Rodrigues(r)[0][:, 2]
    return pd.Series(z).interpolate(limit_area="inside").ffill()


def small_markers(video, stop):
    board = load_target(MEASURED).board
    detector = cv2.aruco.ArucoDetector(board.getDictionary(), cv2.aruco.DetectorParameters())
    ids, out, video = set(np.ravel(board.getIds()).tolist()), [], cv2.VideoCapture(str(video))
    for _ in range(stop):
        found = detector.detectMarkers(cv2.cvtColor(video.read()[1], cv2.COLOR_BGR2GRAY))[1]
        out.append(0 if found is None else len(ids & set(found.ravel().tolist())))
    return out


def main():
    process = importlib.import_module("10_process")
    process.OUT = PROC / "descent"
    process.OUT.mkdir(exist_ok=True)
    out = {}
    for video in sorted((ROOT / "data/raw").glob("D9_take*.mjpg")):
        path = process.OUT / f"{video.stem}.parquet"
        if not path.exists():
            process.process(video)
        d = pd.read_parquet(path)
        if "small" not in d:
            d["height"], d["small"] = heights(d), small_markers(video, len(d))
            d.to_parquet(path)
        d["deck"] = d.n_seen > 0
        g = d.groupby(pd.cut(d.height, BANDS), observed=True)
        t = pd.DataFrame({"low": [b.left for b in g.groups], "high": [b.right for b in g.groups], "frames": g.size().to_numpy(),
                          "deck": g.deck.mean().to_numpy(), "centre": g.m4_seen.mean().to_numpy(), "markers": g.n_seen.mean().to_numpy(),
                          "small": g.small.apply(lambda x: (x > 0).mean()).to_numpy(), "reference": g.ref_ok.mean().to_numpy()})
        run = (d.deck != d.deck.shift()).cumsum()
        gaps = [float(x.time_s.iloc[-1] - x.time_s.iloc[0]) for _, x in d[~d.deck].groupby(run)]
        near = d[d.height.between(200, 300)]
        out[video.stem] = {"frames": len(d), "seconds": float(d.time_s.iloc[-1] - d.time_s.iloc[0]), "bands": t.to_dict("records"),
                           "gaps_s": [x for x in gaps if x > GAP_S], "near": {"frames": len(near), "deck": near.deck.mean(), "small": (near.small > 0).mean()}}
        print(video.stem, t.round(3).to_string(index=False), out[video.stem]["gaps_s"], out[video.stem]["near"], sep="\n")
    (RESULTS / "descent.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
