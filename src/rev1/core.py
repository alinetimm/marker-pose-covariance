"""Base of the revision: least-squares marker poses and unit covariances per frame.

The marker pose is the IPPE solution of lowest reprojection error, refined by
Levenberg-Marquardt on the 4 corners, as the paper describes. For each frame the module
keeps the 6x6 covariances of the marker and of the expected pose for 1 px of noise, so
any noise model is sm^2 * Um + sb^2 * Ur and needs no new Jacobian.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from alvo.referencia import carregar_geometria_medida
from src.covariance import (CHI2_6_HIGH, CHI2_6_LOW, CHI2_6_MEDIAN, jacobian, pose_covariance, sigma_at_speed,
                            transfer_to_marker)
from src.frames import corners, marker_speed
from src.geometry import pose_error
from src.pose import board_pose, load_camera, marker_model, marker_poses, reprojection_rms

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/proc"
OUT = ROOT / "results/rev1"
VIDEOS = {"E1": "mjpg", "E1_far": "mjpg", "E2": "vp8", "E3": "vp8", "E5": "vp8"}
TEST = ["E1_far", "E2", "E3", "E5"]
NAMES = {"E1": "E1", "E1_far": "Far", "E2": "E2", "E3": "E3", "E5": "E5"}
SPEED_BINS = [0, 0.3, 1, 3, 10, 1e6]
LM = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-12)
WORKERS = max(1, (os.cpu_count() or 2) - 2)


def refine_lm(points, image_points, R, t, camera):
    """Least-squares pose on the given corners, started from (R, t)."""
    rvec, tvec = cv2.solvePnPRefineLM(np.asarray(points, float), np.asarray(image_points, float), camera.K, camera.dist,
                                      cv2.Rodrigues(R)[0], np.reshape(t, (3, 1)).astype(float).copy(), LM)
    return cv2.Rodrigues(rvec)[0], tvec.ravel()


def measured_setup():
    """Board points, marker model and camera of the published calibration."""
    geo = carregar_geometria_medida()
    return np.asarray(geo["objp_tabuleiro"], float), marker_model(geo["objp_marcador"]), load_camera(ROOT / "calib/camera.yaml")


def _solve(job):
    marker, board, board_points, model, camera = job
    cv2.setNumThreads(1)
    keys = ("R", "t", "Rb", "tb", "R2", "t2", "e", "e2", "Um", "Ur", "rms", "rms2", "rms_ippe", "ref_rms")
    out = {k: [] for k in keys}
    for mc, bc in zip(marker, board):
        ref = board_pose(bc.reshape(-1, 1, 2), board_points, camera)
        first, *others = marker_poses(mc.reshape(-1, 1, 2), model, camera)
        R, t = refine_lm(model.points, mc, first.R, first.t, camera)
        R_exp, t_exp = ref.R @ model.R_target, ref.R @ model.t_target + ref.t
        second = others[0] if others else None
        nan33, nan3 = np.full((3, 3), np.nan), np.full(3, np.nan)
        values = (R, t, ref.R, ref.t, second.R if second else nan33, second.t if second else nan3,
                  pose_error(R, t, R_exp, t_exp),
                  pose_error(second.R, second.t, R_exp, t_exp) if second else np.full(6, np.nan),
                  pose_covariance(jacobian(model.points, R, t, camera), 1.0),
                  transfer_to_marker(pose_covariance(jacobian(board_points, ref.R, ref.t, camera), 1.0),
                                     ref.R, model.t_target),
                  reprojection_rms(model.points, mc, R, t, camera), second.rms_px if second else np.nan,
                  first.rms_px, ref.rms_px)
        for k, v in zip(keys, values):
            out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def solve_frames(marker, board, setup, pool=None, chunk=200):
    """Poses, errors and unit covariances for corner arrays (n, 4, 2) and (n, 40, 2)."""
    jobs = [(marker[i:i + chunk], board[i:i + chunk], *setup) for i in range(0, len(marker), chunk)]
    if pool is None:
        with ProcessPoolExecutor(WORKERS) as own:
            parts = list(own.map(_solve, jobs))
    else:
        parts = list(pool.map(_solve, jobs))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def raw_frames(name):
    return pd.read_parquet(PROC / "frames" / f"{name}.parquet")


def load_base(name):
    """Arrays of scripts/rev1/10_base.py: frames with marker and board detected."""
    with np.load(PROC / "rev1" / f"{name}.npz") as f:
        return {k: f[k] for k in f.files}


def published_sigmas():
    return json.loads((ROOT / "results/sigma.json").read_text(encoding="utf-8"))["groups"]


def nees_batch(e, cov):
    """e^T cov^-1 e per frame, on a scaled system."""
    scale = 1.0 / np.sqrt(np.einsum("nii->ni", cov))
    z = e * scale
    return np.einsum("ni,ni->n", z, np.linalg.solve(cov * scale[:, :, None] * scale[:, None, :], z[..., None])[..., 0])


def model_cov(b, sigma_marker, sigma_board):
    sm, sb = np.broadcast_to(sigma_marker, len(b["e"])), np.broadcast_to(sigma_board, len(b["e"]))
    return sm[:, None, None] ** 2 * b["Um"] + sb[:, None, None] ** 2 * b["Ur"]


def summary(values):
    values = values[np.isfinite(values)]
    return {"frames": int(len(values)), "median": float(np.median(values)), "anees": float(values.mean()),
            "inside_95": float(((values >= CHI2_6_LOW) & (values <= CHI2_6_HIGH)).mean())}


def rot_deg(e):
    return np.degrees(np.linalg.norm(e[:, :3], axis=1))


def trans_mm(e):
    return np.linalg.norm(e[:, 3:], axis=1)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


__all__ = [k for k in dir() if not k.startswith("_")]
