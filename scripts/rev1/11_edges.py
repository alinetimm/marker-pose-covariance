"""Marker corners under other refinements, from the raw videos.

For each frame with a detected marker, keeps the corners of:
  edges      lines fitted in distorted pixels (the published pipeline, for control);
  undist     the same edge points undistorted first, then lines, then distorted back;
  subpix     cornerSubPix of the ArUco detector, with no edge fit;
  contour    contour refinement of the ArUco detector;
and the spread of the edge points around their lines (px).

Run: python scripts/rev1/11_edges.py    Writes data/proc/rev1/{video}_edges.npz
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from alvo.referencia import carregar_geometria  # noqa: E402
from src.rev1.core import *  # noqa: E402,F403

FILES = {"E1": "E1_take05.mjpg", "E1_far": "E1_take04.mjpg", "E2": "E2.webm", "E3": "E3.webm", "E5": "E5.webm"}
CHUNK = 1000


def edge_points(gray, a, b, normal, half):
    """Dark to light transitions along the edge a-b; the sampling of alvo.referencia._reta_da_borda."""
    u = np.arange(-half, half + 1e-6, 0.25)
    base = a + np.outer(np.linspace(0.12, 0.88, 40), b - a)
    grid = base[:, None, :] + u[None, :, None] * normal
    profile = cv2.remap(gray, grid[..., 0].astype(np.float32), grid[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    dark, light = profile[:, :4].mean(1), profile[:, -4:].mean(1)
    middle, out = (dark + light) / 2, []
    for j in range(len(base)):
        if light[j] - dark[j] < 25:
            continue
        up = np.where((profile[j, :-1] < middle[j]) & (profile[j, 1:] >= middle[j]))[0]
        if len(up) == 0:
            continue
        i = up[np.argmin(np.abs(u[up]))]
        out.append(base[j] + (u[i] + (middle[j] - profile[j, i]) / (profile[j, i + 1] - profile[j, i]) * 0.25) * normal)
    return np.array(out) if len(out) >= 8 else None


def fit_line(points):
    """Trimmed total least squares; returns normal, centre and spread."""
    for _ in range(3):
        centre = points.mean(0)
        off = (points - centre) @ np.linalg.svd(points - centre)[2][1]
        keep = np.abs(off) < max(0.3, 2.5 * off.std())
        if keep.sum() < 6:
            break
        points = points[keep]
    centre = points.mean(0)
    normal = np.linalg.svd(points - centre)[2][1]
    return normal, centre, float(((points - centre) @ normal).std(ddof=2))


def intersect(lines):
    return np.array([np.linalg.solve(np.array([lines[k - 1][0], lines[k][0]]),
                                     [lines[k - 1][0] @ lines[k - 1][1], lines[k][0] @ lines[k][1]]) for k in range(4)])


def refine(gray, corners_, camera):
    """(edges, undist, spread) or None where the published code falls back to sub-pixel corners."""
    q = corners_.reshape(4, 2).astype(float)
    side = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1).mean()
    half, points = max(2.5, min(6.0, 0.4 * side / 6)), []
    for k in range(4):
        a, b = q[k], q[(k + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        if n @ ((a + b) / 2 - q.mean(0)) < 0:
            n = -n
        p = edge_points(gray, a, b, n, half)
        if p is None:
            return None
        points.append(p)
    lines = [fit_line(p) for p in points]
    edges = intersect(lines)
    if np.abs(edges - q).max() > 3:
        return None
    straight = [fit_line(cv2.undistortPoints(p.reshape(-1, 1, 2), camera.K, camera.dist, P=camera.K).reshape(-1, 2))
                for p in points]
    ideal = intersect(straight)
    rays = np.column_stack([(ideal[:, 0] - camera.K[0, 2]) / camera.K[0, 0],
                            (ideal[:, 1] - camera.K[1, 2]) / camera.K[1, 1], np.ones(4)])
    back = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), camera.K, camera.dist)[0].reshape(-1, 2)
    return edges, back, np.mean([line[2] for line in lines])


def detector(geo, method):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = method
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, geo["marcador"]["dicionario"])), params)


def find(det, gray, wanted):
    found, ids, _ = det.detectMarkers(gray)
    if ids is not None:
        for c, i in zip(found, ids.ravel()):
            if i == wanted:
                return c.reshape(4, 2).astype(np.float32)
    return np.full((4, 2), np.nan, np.float32)


def run(job):
    path, start, stop = job
    cv2.setNumThreads(1)
    geo, camera = carregar_geometria(), load_camera(ROOT / "calib/camera.yaml")
    sub, con = detector(geo, cv2.aruco.CORNER_REFINE_SUBPIX), detector(geo, cv2.aruco.CORNER_REFINE_CONTOUR)
    cap, rows, i = cv2.VideoCapture(str(path)), [], -1
    while i + 1 < stop and cap.grab():
        i += 1
        if i < start:
            continue
        gray = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY)
        s = find(sub, gray, geo["marcador"]["id"])
        if np.isnan(s).any():
            continue
        r = refine(gray.astype(np.float32), s, camera)
        rows.append((i, s if r is None else r[0], s if r is None else r[1], s, find(con, gray, geo["marcador"]["id"]),
                     np.nan if r is None else r[2]))
    return rows


def main():
    with ProcessPoolExecutor(WORKERS) as pool:
        for name, file in FILES.items():
            total = len(raw_frames(name))
            jobs = [(ROOT / "data/raw" / file, s, min(s + CHUNK, total)) for s in range(0, total, CHUNK)]
            rows = [r for part in pool.map(run, jobs) for r in part]
            keys = ("frame", "edges", "undist", "subpix", "contour", "spread")
            data = {k: np.array([r[i] for r in rows]) for i, k in enumerate(keys)}
            np.savez(PROC / "rev1" / f"{name}_edges.npz", **data)
            df = raw_frames(name).set_index("frame")
            ref = corners(df.loc[data["frame"]], "mc", 4)
            d = np.abs(ref - data["edges"]).max((1, 2))
            print(name, len(rows), "max difference to published corners", np.nanmax(d), "share >1e-3", (d > 1e-3).mean(),
                  "fallback", np.isnan(data["spread"]).mean(), "spread", np.nanmedian(data["spread"]),
                  "undist shift px", np.median(np.linalg.norm(data["undist"] - data["edges"], axis=2)), flush=True)


if __name__ == "__main__":
    main()
