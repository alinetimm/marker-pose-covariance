"""Task 1.3: marker detections that the analysis drops because the board was not found.

Speed and tilt of the dropped frames come from the marker alone.
Writes results/rev1/selection.csv and selection.json
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.geometry import exp_so3  # noqa: E402
from src.pose import tilt_deg  # noqa: E402
from src.rev1.core import *  # noqa: E402,F403

SPEED = [0, 0.3, 0.6, 1, 2, 3, 5, 10, 20, 1e6]     # Fig. 5
TILT = [0, 10, 20, 30, 40, 50, 60, 70, 90]         # Fig. 4


def main():
    rows, totals = [], {}
    for n in VIDEOS:
        d = raw_frames(n)
        d = d[d.marker_ok].copy()
        d["speed"] = marker_speed(d)
        d["tilt"] = [tilt_deg(exp_so3(r)) for r in d[["m_rx", "m_ry", "m_rz"]].to_numpy()]
        for kind, edges in (("speed", SPEED), ("tilt", TILT)):
            cut = pd.cut(d[kind], edges, right=False)
            for interval, part in d.groupby(cut, observed=False):
                rows.append({"recording": NAMES[n], "bin": kind, "low": interval.left, "high": interval.right,
                             "marker": len(part), "used": int(part.board_ok.sum()), "dropped": int((~part.board_ok).sum())})
        kept, lost = d[d.board_ok], d[~d.board_ok]
        fast = d.speed >= 10
        totals[NAMES[n]] = {"marker": len(d), "dropped": len(lost), "dropped_share": len(lost) / len(d),
                            "median_speed_used": kept.speed.median(), "median_speed_dropped": lost.speed.median(),
                            "median_tilt_used": kept.tilt.median(), "median_tilt_dropped": lost.tilt.median(),
                            "fast_marker": int(fast.sum()), "fast_dropped": int((fast & ~d.board_ok).sum())}
        print(NAMES[n], {k: round(float(v), 3) for k, v in totals[NAMES[n]].items()})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "selection.csv", index=False)
    write_json(OUT / "selection.json", totals)
    for kind in ("speed", "tilt"):
        x = t[t.bin == kind].assign(cell=lambda q: q.dropped.astype(str) + "/" + q.marker.astype(str))
        print(x.pivot(index="recording", columns="low", values="cell").to_string())


if __name__ == "__main__":
    main()
