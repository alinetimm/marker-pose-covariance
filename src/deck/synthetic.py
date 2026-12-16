"""Render the deck target at a known pose, with the defects of a real one.

alvo/deck5/conferir_deteccao.py renders a flat page through a homography. This module
adds what a homography cannot: lens distortion, a bent sheet, a seam that is off by a
fraction of a mm, hands over the markers and glare. With none of them the two agree
(tests/test_deck_synthetic.py).
"""
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "alvo/deck5"))
import conferir_deteccao as checker  # noqa: E402
import gerar_deck as drawing  # noqa: E402

from src.deck.target import LAYOUT  # noqa: E402

PX_PER_MM = checker.PX_POR_MM
BACKGROUND = 128
STICKER_HALF_MM = 35.0


@lru_cache(maxsize=2)
def page(with_centre=True, layout=LAYOUT):
    """Target page at PX_PER_MM and its nominal geometry."""
    saved = drawing.DPI, drawing.MM
    drawing.DPI, drawing.MM = PX_PER_MM * 25.4, PX_PER_MM
    try:
        image, geo = drawing.desenhar(layout, with_centre)
    finally:
        drawing.DPI, drawing.MM = saved
    return np.asarray(image), geo


@lru_cache(maxsize=48)
def _page_at(step):
    """Page blurred by 0.45 camera px and reduced, for a page that is 1.1**step times the camera scale."""
    factor = 1.1 ** step
    blurred = cv2.GaussianBlur(page()[0], (0, 0), 0.45 * factor)
    reduction = max(1, int(factor / 1.5))
    return blurred[reduction // 2::reduction, reduction // 2::reduction], reduction


def motion_kernel(length_px, angle_deg=0.0):
    """Line of `length_px` pixels, drawn with sub-pixel weights."""
    n = int(np.ceil(length_px)) // 2 * 2 + 3
    k = np.zeros((n, n), np.float32)
    c = n // 2
    for s in np.linspace(-0.5, 0.5, 101):
        x, y = c + s * length_px * np.cos(np.radians(angle_deg)), c + s * length_px * np.sin(np.radians(angle_deg))
        i, j = int(np.floor(x)), int(np.floor(y))
        for dj, wy in ((0, 1 - (y - j)), (1, y - j)):
            for di, wx in ((0, 1 - (x - i)), (1, x - i)):
                if wx * wy > 0:
                    k[j + dj, i + di] += wx * wy
    return k / k.sum()


class DeckRenderer:
    """Camera image of the target. `bend_mm` is the sag of the sheet at x = 0; `seam_shift_mm`
    moves the whole right sheet (x > 0) along x and y, with the centre sticker left in place."""

    def __init__(self, K, dist=None, size=(1280, 960), bend_mm=0.0, seam_shift_mm=(0.0, 0.0)):
        self.K = np.asarray(K, float)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, float).ravel()
        self.size, self.bend, self.seam = size, bend_mm, np.asarray(seam_shift_mm, float)
        self.geo = page()[1]
        xs, ys = np.meshgrid(np.arange(size[0], dtype=float), np.arange(size[1], dtype=float))
        pts = np.stack([xs, ys], -1).reshape(-1, 1, 2)
        self.rays = cv2.undistortPoints(pts, self.K, self.dist).reshape(size[1], size[0], 2).astype(np.float32)

    def height(self, x):
        return self.bend * (1.0 - (x / 210.0) ** 2)

    def true_points(self, points, sticker=False):
        """Where drawn points (mm) really are: moved by the seam and lifted by the bend."""
        p = np.array(points, float).reshape(-1, 3)
        if not sticker:
            p[p[:, 0] > 0, :2] += self.seam
        p[:, 2] = self.height(p[:, 0])
        return p

    def project(self, points, R, t):
        return cv2.projectPoints(np.asarray(points, float), cv2.Rodrigues(R)[0], np.asarray(t, float), self.K,
                                 self.dist)[0].reshape(-1, 2)

    def render(self, R, t, blur_px=0.0, blur_angle_deg=0.0, noise=2.0, rng=None, covers=(), glares=()):
        """covers: (x0, y0, x1, y1, gray) rectangles in mm. glares: (x, y, radius_mm, strength 0 to 1)."""
        R, t = np.asarray(R, float), np.asarray(t, float).ravel()
        origin = (-R.T @ t).astype(np.float32)
        M = R.T.astype(np.float32)
        x, y = self.rays[..., 0], self.rays[..., 1]
        d = [M[i, 0] * x + M[i, 1] * y + M[i, 2] for i in range(3)]
        X = Y = None
        z = 0.0
        for _ in range(4 if self.bend else 1):
            s = (z - origin[2]) / d[2]
            X, Y = origin[0] + s * d[0], origin[1] + s * d[1]
            z = self.height(np.clip(X, -230, 230))
        px, py = X, Y
        if self.seam.any():
            sticker = (np.abs(X) < STICKER_HALF_MM) & (np.abs(Y) < STICKER_HALF_MM)
            right = (X > self.seam[0] / 2) & ~sticker
            px, py = np.where(right, X - self.seam[0], X), np.where(right, Y - self.seam[1], Y)
        factor = PX_PER_MM / (self.K[0, 0] / t[2])
        source, reduction = _page_at(int(np.clip(round(np.log(max(factor, 0.5)) / np.log(1.1)), -7, 40)))
        x0, y0 = self.geo["origem_do_alvo_no_referencial_do_deque_mm"][:2]
        # An edge drawn at column n of the page lies between pixels n - 1 and n, at index n - 0.5.
        mx = ((px - x0) * PX_PER_MM - 0.5 - reduction // 2) / reduction
        my = ((py - y0) * PX_PER_MM - 0.5 - reduction // 2) / reduction
        behind = s <= 0
        mx[behind], my[behind] = -10, -10
        image = cv2.remap(source, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                          borderValue=BACKGROUND).astype(np.float32)
        for a, b, c, e, value in covers:
            image[(X >= a) & (X <= c) & (Y >= b) & (Y <= e) & ~behind] = value
        image = image * 0.8 + 25
        for gx, gy, radius, strength in glares:
            image += 400.0 * strength * np.exp(-0.5 * ((X - gx) ** 2 + (Y - gy) ** 2) / radius ** 2) * ~behind
        if blur_px > 0:
            image = cv2.filter2D(image, -1, motion_kernel(blur_px, blur_angle_deg))
        if noise > 0:
            rng = np.random.default_rng(0) if rng is None else rng
            image = image + rng.normal(0, noise, image.shape).astype(np.float32)
        return np.clip(image, 0, 255).astype(np.uint8)


def view(distance_mm, tilt_deg, azimuth_deg=30.0, offset_mm=(0.0, 0.0)):
    """Pose with the deck near the image centre, tilted about an axis of its own plane."""
    R, t = checker.pose_de_vista(distance_mm, tilt_deg, azimuth_deg)
    return R, t + np.array([*offset_mm, 0.0])



def rocking(K, distance, azimuth, frames, speed_px, amplitude_deg=15.0):
    """Poses of a rocking target whose corners move by about speed_px per frame at the fastest point."""
    amplitude = np.radians(amplitude_deg)
    omega = speed_px / (K[0, 0] / distance * 200 * amplitude)     # the corners are about 200 mm from the axis
    R0, t0 = view(distance, 25, azimuth)
    axis = np.array([np.sin(np.radians(azimuth)), np.cos(np.radians(azimuth)), 0.2])
    axis /= np.linalg.norm(axis)
    for k in range(frames):
        yield cv2.Rodrigues(axis * amplitude * np.sin(omega * k))[0] @ R0, t0 + [20 * np.sin(omega * k), 0, 0]


def marker_rect(target, marker_id, margin_mm=6.0, share=1.0):
    """Rectangle over a marker; share < 1 covers only that fraction of its width, from the left."""
    c = target.markers[marker_id]
    x0, y0 = c[:, :2].min(0) - margin_mm
    x1, y1 = c[:, :2].max(0) + margin_mm
    return x0, y0, x0 + share * (x1 - x0), y1
