"""Helpers for the checks of the motion error: rolling shutter, NEES tails, IPPE ambiguity.

Rolling shutter model: image row y is read at time y * tau after the first row. Two
groups of points whose mean rows differ by d_row are seen d_row * tau apart, so a target
moving at image velocity v (px/s) appears displaced by v * d_row * tau between them.
"""
import cv2
import numpy as np
from scipy.optimize import minimize_scalar

from src.covariance import CHI2_6_HIGH, CHI2_6_LOW

BOARD_COLUMNS = 8
TOP_ROWS, BOTTOM_ROWS = (0, 1), (3, 4)   # board rows in the target frame (y points down)


def row_indices(rows, columns=BOARD_COLUMNS):
    """Indices of the board corners of some rows; corners are stored row by row."""
    return np.array([r * columns + c for r in rows for c in range(columns)])


def centroid_velocity(points, time_s, frame):
    """Centroid velocity in px/s by central differences, shape (frames, 2).

    NaN when either neighbour is missing, not consecutive, or has no detection.
    """
    centre = points.mean(axis=1) if points.ndim == 3 else np.asarray(points, float)
    velocity = np.full((len(centre), 2), np.nan)
    time_s, frame = np.asarray(time_s, float), np.asarray(frame)
    consecutive = (frame[2:] - frame[:-2]) == 2
    elapsed = time_s[2:] - time_s[:-2]
    ok = consecutive & (elapsed > 0)
    velocity[1:-1][ok] = (centre[2:][ok] - centre[:-2][ok]) / elapsed[ok, None]
    return velocity


def partial_poses(corners, board_points, R, t, camera):
    """Free poses (6 dof) from the top rows and from the bottom rows of the board.

    corners: (40, 2) detected; board_points: (40, 3) measured; (R, t), the pose from all
    corners, is the starting point. Returns the image shift (px) of the board centre
    between the bottom-rows and the top-rows pose, the image row difference of the two
    groups, and the rotation (deg) and translation (mm) between the two poses.

    Two rows are close to collinear: a free partial pose turns a rolling-shutter shear
    into a spurious rotation, so this shift recovers only part of the line time
    (tests/test_checks.py). The line time comes from rolling_shutter_sse instead.
    """
    rvec0 = cv2.Rodrigues(R)[0]
    corners = np.asarray(corners, float)
    centre = board_points.mean(axis=0, keepdims=True)
    poses, projected = [], []
    for rows in (TOP_ROWS, BOTTOM_ROWS):
        idx = row_indices(rows)
        ok, rvec, tvec = cv2.solvePnP(board_points[idx], corners[idx], camera.K, camera.dist,
                                      rvec0.copy(), np.reshape(t, (3, 1)).astype(float), useExtrinsicGuess=True,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        poses.append((cv2.Rodrigues(rvec)[0], tvec.ravel()))
        projected.append(cv2.projectPoints(centre, rvec, tvec, camera.K, camera.dist)[0].ravel())
    (R_top, t_top), (R_bottom, t_bottom) = poses
    d_row = corners[row_indices(BOTTOM_ROWS), 1].mean() - corners[row_indices(TOP_ROWS), 1].mean()
    rotation = np.degrees(np.linalg.norm(cv2.Rodrigues(R_bottom @ R_top.T)[0]))
    return {"shift": projected[1] - projected[0], "d_row": float(d_row), "rot_deg": float(rotation),
            "trans_mm": float(np.linalg.norm(t_bottom - t_top))}


def undo_rolling_shutter(corners, velocity, tau_s):
    """Corners moved back to the time of their mean row: c - v (y - mean y) tau."""
    corners = np.asarray(corners, float)
    lag = (corners[:, 1] - corners[:, 1].mean()) * tau_s
    return corners - lag[:, None] * np.asarray(velocity, float)[None, :]


def rolling_shutter_sse(corners_list, velocities, guesses, board_points, camera, tau_s):
    """Sum over frames of the squared reprojection residual of a rigid pose fitted to the
    corners after undoing a rolling shutter of line time tau_s. A rigid pose cannot absorb
    the whole shear, so the sum is smallest at the true line time."""
    total = 0.0
    for corners, velocity, (R, t) in zip(corners_list, velocities, guesses):
        fixed = undo_rolling_shutter(corners, velocity, tau_s)
        ok, rvec, tvec = cv2.solvePnP(board_points, fixed, camera.K, camera.dist, cv2.Rodrigues(R)[0],
                                      np.reshape(t, (3, 1)).astype(float), useExtrinsicGuess=True,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        projected = cv2.projectPoints(board_points, rvec, tvec, camera.K, camera.dist)[0].reshape(-1, 2)
        total += float(((projected - fixed) ** 2).sum())
    return total


def estimate_line_time(corners_list, velocities, guesses, board_points, camera, bound_s=80e-6):
    """Line time that minimises rolling_shutter_sse in [-bound, bound]. A negative value
    would mean the rows are read from the bottom up."""
    def cost(tau_us):
        return rolling_shutter_sse(corners_list, velocities, guesses, board_points, camera, tau_us * 1e-6)
    best = minimize_scalar(cost, bounds=(-bound_s * 1e6, bound_s * 1e6), method="bounded",
                           options={"xatol": 0.05})
    return {"tau_us": float(best.x), "sse": float(best.fun), "sse_at_zero": float(cost(0.0)),
            "frames": int(len(corners_list))}


def fit_line(x, y):
    """Least squares y = a + b x. Returns slope, intercept, R^2, slope standard error, n."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3 or np.ptp(x) == 0:
        return {"n": int(n)}
    X = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    residual = y - X @ coef
    total = ((y - y.mean()) ** 2).sum()
    se = np.sqrt(residual @ residual / (n - 2) / ((x - x.mean()) ** 2).sum())
    return {"slope": float(coef[1]), "intercept": float(coef[0]),
            "r2": float(1 - residual @ residual / total) if total > 0 else 0.0, "slope_se": float(se), "n": int(n)}


def fit_velocity_terms(errors, velocity):
    """Least squares errors (n, k) = a + B v, with v (n, 2). Returns B (k, 2), a (k,), R^2 per column."""
    errors, velocity = np.asarray(errors, float), np.asarray(velocity, float)
    ok = np.isfinite(errors).all(axis=1) & np.isfinite(velocity).all(axis=1)
    X = np.column_stack([np.ones(ok.sum()), velocity[ok]])
    coef, *_ = np.linalg.lstsq(X, errors[ok], rcond=None)
    residual = errors[ok] - X @ coef
    total = ((errors[ok] - errors[ok].mean(axis=0)) ** 2).sum(axis=0)
    return coef[1:].T, coef[0], 1 - (residual ** 2).sum(axis=0) / total, int(ok.sum())


def tail(values, top_fraction=0.05):
    """Share of NEES values outside the 95% interval and the share of the sum in the top frames."""
    values = np.sort(np.asarray(values, float)[np.isfinite(values)])
    top = max(1, int(np.ceil(top_fraction * len(values))))
    return {"frames": int(len(values)), "above_high": float((values > CHI2_6_HIGH).mean()),
            "below_low": float((values < CHI2_6_LOW).mean()), "top_frames": top,
            "top_share": float(values[-top:].sum() / values.sum())}


def frames_to_nearest_loss(frames, lost_frames):
    """For each frame number, the distance in frames to the nearest frame without detection."""
    frames, lost_frames = np.asarray(frames), np.sort(np.asarray(lost_frames))
    if not len(lost_frames):
        return np.full(len(frames), np.inf)
    pos = np.searchsorted(lost_frames, frames)
    before = np.abs(frames - lost_frames[np.clip(pos - 1, 0, len(lost_frames) - 1)])
    after = np.abs(lost_frames[np.clip(pos, 0, len(lost_frames) - 1)] - frames)
    return np.minimum(before, after)
