"""The 156 calibration photos and refits of the camera on subsets of them."""
import re

import cv2
import numpy as np

from alvo.referencia import cantos_marcador, cantos_tabuleiro, carregar_geometria
from calib.calibrate import BOOTSTRAP_SEED, FOLDS, calibrate_refined, measure_marker, solve_board_poses
from src.rev1.core import ROOT, WORKERS, ProcessPoolExecutor
from src.pose import Camera

FOLDER = ROOT / "data/raw/E0_stills"


def _detect(name):
    cv2.setNumThreads(1)
    geo = carregar_geometria()
    gray = cv2.imread(str(FOLDER / name), cv2.IMREAD_GRAYSCALE)
    return {"name": name, "corners": cantos_tabuleiro(gray, geo), "marker": cantos_marcador(gray, geo)}


def load_photos():
    """Detections in the photos that calib/relatorio.md lists as used, in the same order."""
    names = sorted(set(re.findall(r"still_\d+\.png", (ROOT / "calib/relatorio.md").read_text(encoding="utf-8"))))
    with ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(_detect, names))


def fit_camera(photos, keep=None):
    """Camera, board shape and triangulated marker corners from some photos.

    keep selects the board corners that enter the fit (all 40 by default). The fit fixes
    the first corner, the last corner of the first row and the z of the last corner.
    """
    geo = carregar_geometria()
    keep = np.arange(40) if keep is None else keep
    size = (1280, 960)
    frames = [{**p, "corners": p["corners"][keep]} for p in photos]
    first_row_end = int(np.flatnonzero(keep == geo["padrao"][0] - 1)[0])
    cv2.setNumThreads(1)
    rms, K, dist, *_, shape = calibrate_refined(geo["objp_tabuleiro"][keep], frames, size, first_row_end)
    solve_board_poses(frames, shape, K, dist)
    return {"rms": rms, "camera": Camera(K, dist.ravel()), "shape": np.asarray(shape, float),
            "marker": measure_marker(frames, K, dist), "frames": frames}


def folds(photos):
    """Training sets of the published cross-validation."""
    order = np.random.default_rng(BOOTSTRAP_SEED).permutation(len(photos))
    for k in range(FOLDS):
        test = set(order[k::FOLDS].tolist())
        yield [p for i, p in enumerate(photos) if i not in test], [photos[i] for i in sorted(test)]


def triangulate(frames, observed, camera):
    """Least-squares intersection of the rays to each observed point (frames, n, 2)."""
    n = observed.shape[1]
    A, b = np.zeros((n, 3, 3)), np.zeros((n, 3))
    for f, uv in zip(frames, observed):
        R = cv2.Rodrigues(f["rvec"])[0]
        origin = -R.T @ f["tvec"].ravel()
        rays = cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(float), camera.K, camera.dist).reshape(-1, 2)
        for i, (x, y) in enumerate(rays):
            d = R.T @ np.array([x, y, 1.0])
            d /= np.linalg.norm(d)
            P = np.eye(3) - np.outer(d, d)
            A[i] += P
            b[i] += P @ origin
    return np.linalg.solve(A, b[..., None])[..., 0]
