"""Rolling shutter of the bench: row time, delay between marker and board, corrections.

Row y is read tau * y after the first row. A corner that moves at v (px/s) is brought to
the time of row y0 by c - v * tau * (y - y0).
"""
import cv2
import numpy as np

from src.rev1.core import *  # noqa: F403

MOVING_PX_S = 90.0      # 3 px per frame: frames used for the row time
MAX_FRAMES = 4000
TAUS = np.arange(0, 81, 10) * 1e-6


def corner_velocity(points, time_s, frame):
    """Velocity of every corner in px/s by central differences; NaN without both neighbours."""
    v = np.full(points.shape, np.nan)
    ok = (frame[2:] - frame[:-2]) == 2
    v[1:-1][ok] = ((points[2:] - points[:-2]) / (time_s[2:] - time_s[:-2])[:, None, None])[ok]
    return v


def to_row(corners_, velocity, tau_s, row0):
    """Corners moved to the time of image row row0 (n,); frames without velocity are unchanged."""
    lag = (corners_[:, :, 1] - np.reshape(row0, (-1, 1))) * tau_s
    return corners_ - np.nan_to_num(velocity) * lag[:, :, None]


def _board_sse(job):
    board, velocity, R, t, taus, points, camera = job
    cv2.setNumThreads(1)
    out = np.empty((len(taus), len(board)))
    for i, tau in enumerate(taus):
        fixed = to_row(board, velocity, tau, board[:, :, 1].mean(1))
        for j in range(len(board)):
            _, r, tt = cv2.solvePnP(points, fixed[j], camera.K, camera.dist, cv2.Rodrigues(R[j])[0],
                                    t[j].reshape(3, 1).copy(), useExtrinsicGuess=True)
            proj = cv2.projectPoints(points, r, tt, camera.K, camera.dist)[0].reshape(-1, 2)
            out[i, j] = ((proj - fixed[j]) ** 2).sum()
    return out


def board_sse(board, velocity, R, t, setup, pool, taus=TAUS):
    """Squared board residual per row time and frame, shape (taus, frames)."""
    parts = np.array_split(np.arange(len(board)), max(1, len(board) // 100))
    return np.concatenate(list(pool.map(_board_sse, [(board[i], velocity[i], R[i], t[i], taus, setup[0], setup[2])
                                                     for i in parts])), axis=1)


def row_time_us(sse, taus=TAUS):
    """Vertex of the parabola through the summed residual; the residual is quadratic in tau."""
    a, b, _ = np.polyfit(taus * 1e6, sse, 2)
    return -b / (2 * a)
