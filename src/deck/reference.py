"""Reference pose of the deck, from the valid ChArUco corners of the same image.

The ChArUco markers are smaller than the deck markers and stop decoding first when the
image blurs. If those frames had no reference, the fast frames would leave the evaluation.
So, when too few corners decode, the corners are predicted from the reference poses of the
past frames and refined in the image with cornerSubPix. The prediction only says where to
look; the position comes from the image, and the pose is accepted only if the corners fit it.

The deck markers and the estimator never enter here.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from src.deck.detect import marker_gap_share, refine_x_corners, square_sides
from src.deck.estimator import refine
from src.geometry import exp_so3, log_so3
from src.pose import solve_in_front

DECODED, SEEDED = "decoded", "seeded"
SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
MIN_POLARITY = 20.0            # gray levels between the two diagonals of a real X corner


@dataclass
class ReferenceConfig:
    """Limits of a valid reference. Provisional until the real recordings."""
    min_corners: int = 12          # of the valid ones
    max_rms_px: float = 0.6
    max_corner_px: float = 2.0     # a corner further than this from the pose is dropped
    max_seed_age: int = 5          # frames since the last reference
    search_rounds: int = 3


@dataclass
class Reference:
    R: np.ndarray
    t: np.ndarray
    unit_cov: np.ndarray           # for 1 px of noise
    rms_px: float
    ids: np.ndarray                # valid corner ids used
    corners: np.ndarray
    source: str                    # DECODED or SEEDED

    @property
    def cov(self):
        """Covariance with the noise of the reference's own residual."""
        n = len(self.ids)
        return self.rms_px ** 2 * n / (2 * n - 6) * self.unit_cov


class ReferenceEstimator:
    def __init__(self, target, camera, config=None, seeded=True):
        self.target, self.camera, self.config, self.seeded = target, camera, config or ReferenceConfig(), seeded
        self.detector = cv2.aruco.CharucoDetector(target.board)
        self.index = {int(i): k for k, i in enumerate(target.ref_ids)}
        self.points = np.ascontiguousarray(target.ref_points, float)
        # The four squares around a corner, half a square away: two diagonals of opposite colour.
        s = target.geo["referencia"]["casa_mm"]
        self.square, self.history, self.frame = s, [], -1
        self.gap_share = marker_gap_share(target.geo)
        # Seeding looks for X corners, and the paint around them tells one from the next.
        self.near = np.array([[-1, -1, 0], [1, 1, 0], [1, -1, 0], [-1, 1, 0]], float) * 0.08 * s
        columns = target.geo["referencia"]["casas"][0] - 1
        self.parity = np.array([((i // columns) + (i % columns)) % 2 for i in target.ref_ids])

        self.paint_at, self.paint = self.board_paint()
        steps = [(i, j) for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2) if (i + j) % 2 == 0 and (i, j) != (0, 0)]
        self.neighbours = np.array([(i * s, j * s, 0.0) for i, j in steps])     # shifts that keep the colours

    def board_paint(self, cells=15):
        """4000 points in the squares around the valid corners, and the gray the board has there."""
        ref = self.target.geo["referencia"]
        (nx, ny), s = ref["casas"], ref["casa_mm"]
        drawn = self.target.board.generateImage((nx * cells, ny * cells), marginSize=0, borderBits=1)
        ids = self.target.ref_ids
        col, row = ids % (nx - 1), ids // (nx - 1)          # squares col, col + 1 and row, row + 1 meet there
        squares = {(c + i, r + j) for c, r in zip(col, row) for i in (0, 1) for j in (0, 1)}
        origin = np.median(self.points[:, :2] - np.column_stack([col + 1, row + 1]) * s, axis=0)
        y, x = np.mgrid[0:ny * cells, 0:nx * cells]
        keep = np.isin(y // cells * nx + x // cells, [r * nx + c for c, r in squares])
        at = np.column_stack([origin[0] + (x[keep] + 0.5) * s / cells, origin[1] + (y[keep] + 0.5) * s / cells,
                              np.zeros(keep.sum())])
        pick = np.random.default_rng(0).permutation(len(at))[:4000]
        return at[pick], drawn[keep][pick].astype(float)

    def right_squares(self, gray, R, t):
        """False if the drawing inside the squares fits better one or two squares away.

        The X corners repeat at every square, so after a jump the seed can fit the neighbours
        with a small residual. The ChArUco markers do not repeat.
        """
        h, w = gray.shape

        def fit(shift):
            x, y = np.rint(self.project(self.paint_at + shift, R, t)).astype(int).T
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            if ok.sum() < 0.3 * len(ok):
                return -1.0
            return np.corrcoef(self.paint[ok], gray[y[ok], x[ok]])[0, 1]

        own = fit(np.zeros(3))
        return all(fit(shift) < own for shift in self.neighbours)

    def reset(self):
        self.history, self.frame = [], -1

    def decode(self, gray):
        cc, ci, _, _ = self.detector.detectBoard(gray)
        if ci is None:
            return np.empty(0, int), np.empty((0, 2))
        pairs = [(self.index[int(i)], c) for c, i in zip(cc.reshape(-1, 2), ci.ravel()) if int(i) in self.index]
        k, uv = np.array([k for k, _ in pairs], int), np.array([c for _, c in pairs], float).reshape(-1, 2)
        sides = square_sides(self.points[k], uv, self.square) if len(k) >= 6 else None
        return k, uv if sides is None else refine_x_corners(gray, uv, sides, self.gap_share)

    def fit(self, k, uv, start=None):
        """Pose on corners k, dropping those that do not fit. None if too few remain."""
        c = self.config
        if len(k) < c.min_corners:
            return None
        if start is None:
            ok, rvec, tvec = solve_in_front(self.points[k], uv, self.camera.K, self.camera.dist)
            if not ok:
                return None
            start = cv2.Rodrigues(rvec)[0], tvec.ravel()
        R, t = start
        for _ in range(4):
            R, t, rss, unit = refine(self.points[k], uv, R, t, self.camera)
            e = np.linalg.norm(self.project(self.points[k], R, t) - uv, axis=1)
            keep = e <= min(c.max_corner_px, max(4 * np.median(e), 0.5))
            if keep.all():
                break
            k, uv = k[keep], uv[keep]
            if len(k) < c.min_corners:
                return None
        rms = float(np.sqrt(rss / len(k)))
        if rms > c.max_rms_px or t[2] <= 0:
            return None
        return Reference(R, t, unit, rms, self.target.ref_ids[k], uv, DECODED)

    def project(self, points, R, t):
        return cv2.projectPoints(points, cv2.Rodrigues(R)[0], t, self.camera.K, self.camera.dist)[0].reshape(-1, 2)

    def guesses(self):
        """Last reference pose, and the one it reaches at constant velocity."""
        frame, R, t = self.history[-1]
        out = [(R, t)]
        if len(self.history) > 1:
            before, R0, t0 = self.history[-2]
            s = (self.frame - frame) / (frame - before)
            if frame - before <= self.config.max_seed_age:
                out.insert(0, (exp_so3(s * log_so3(R @ R0.T)) @ R, t + s * (t - t0)))
        return out

    def polarity_ok(self, gray, R, t, k):
        """True for corners whose four squares have the colours the board has there."""
        h, w = gray.shape
        around = self.project((self.points[k][:, None] + self.near[None]).reshape(-1, 3), R, t)
        x, y = np.clip(np.rint(around[:, 0]), 0, w - 1).astype(int), np.clip(np.rint(around[:, 1]), 0, h - 1).astype(int)
        v = gray[y, x].astype(float).reshape(-1, 4)
        contrast = v[:, :2].mean(1) - v[:, 2:].mean(1)
        return contrast * self.sign[k] > MIN_POLARITY

    @property
    def sign(self):
        """+1 where the main diagonal of a corner is white. Top-left square of the board is black."""
        return np.where(self.parity == 0, -1.0, 1.0)

    def seed(self, gray, k, uv):
        """Corners found by looking where the past poses put them."""
        c, h, w = self.config, *gray.shape
        starts = self.guesses()
        if len(k) >= 6:                               # a partial decoding is the best prediction there is
            ok, rvec, tvec = solve_in_front(self.points[k], uv, self.camera.K, self.camera.dist)
            if ok:
                starts.insert(0, (cv2.Rodrigues(rvec)[0], tvec.ravel()))
        best = None
        for R, t in starts:
            found = None
            for step in range(c.search_rounds):
                at = self.project(self.points, R, t)
                side = np.linalg.norm(self.project(self.points + [self.square, 0, 0], R, t) - at, axis=1)
                side = np.minimum(side, np.linalg.norm(self.project(self.points + [0, self.square, 0], R, t) - at, axis=1))
                # Wide at first, to reach the corner. The last round stays clear of the ChArUco markers.
                share = (0.3, 0.2)[step] if step < c.search_rounds - 1 else self.gap_share
                win = int(np.clip(share * np.median(side), 2, 12))
                margin = win + 2
                inside = np.flatnonzero((at > margin).all(1) & (at[:, 0] < w - margin) & (at[:, 1] < h - margin))
                if len(inside) < c.min_corners:
                    found = None
                    break
                got = cv2.cornerSubPix(gray, at[inside].astype(np.float32).reshape(-1, 1, 2), (win, win), (-1, -1),
                                       SUBPIX).reshape(-1, 2).astype(float)
                moved = np.linalg.norm(got - at[inside], axis=1)
                ok = moved < win                     # cornerSubPix gives the start back when it fails
                better = self.fit_seeded(inside[ok], got[ok], (R, t))
                last = step == c.search_rounds - 1
                if better is None or last and (better.rms_px > c.max_rms_px or len(better.ids) < 0.8 * len(found.ids)):
                    found = found if last else None         # strong blur: the wide window is the one that holds
                    break
                found = better
                R, t = found.R, found.t
            if found is None:
                continue
            used = np.array([self.index[int(i)] for i in found.ids])
            good = self.polarity_ok(gray, found.R, found.t, used)
            if good.sum() < c.min_corners or good.mean() < 0.8:
                continue
            found = self.fit(used[good], found.corners[good], (found.R, found.t))
            if found is not None and (best is None or len(found.ids) > len(best.ids)) \
                    and self.right_squares(gray, found.R, found.t):
                best = found
                if len(best.ids) >= 0.9 * len(self.points):
                    break
        if best is not None:
            best.source = SEEDED
        return best

    def fit_seeded(self, k, uv, start):
        """First fits may be loose: corners are still being found."""
        c = self.config
        strict, c.max_rms_px, limit, c.max_corner_px = c.max_rms_px, 1.5, c.max_corner_px, 4.0
        try:
            return self.fit(k, uv, start)
        finally:
            c.max_rms_px, c.max_corner_px = strict, limit

    def step(self, gray, frame=None):
        """Reference of the next frame of a sequence, or None. `frame` tells how many were skipped."""
        self.frame = self.frame + 1 if frame is None else frame
        k, uv = self.decode(gray)
        found = self.fit(k, uv)
        if found is None and self.seeded and self.history:
            if self.frame - self.history[-1][0] <= self.config.max_seed_age:
                found = self.seed(gray, k, uv)
        if found is not None:
            self.history = [*self.history[-1:], (self.frame, found.R, found.t)]
        return found
