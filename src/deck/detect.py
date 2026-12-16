"""Corners of the deck markers and of the ChArUco reference in one image.

`refine_edges` is the batched form of alvo.referencia._refinar_pelas_bordas: the same
line fit on the four borders, fast enough for five markers at 30 frames per second.
"""
import cv2
import numpy as np

STEP = 0.25
EDGE_SAMPLES = np.linspace(0.12, 0.88, 40)
MIN_CONTRAST = 25.0
MAX_CORRECTION_PX = 3.0
SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)


def _fit_lines(points, keep):
    """Weighted total-least-squares line of each row: centre, normal, distances."""
    w = keep[..., None].astype(float)
    n = np.maximum(w.sum(1), 1.0)
    centre = (points * w).sum(1) / n
    d = points - centre[:, None]
    c = np.einsum("eki,ekj->eij", d * w, d)
    angle = 0.5 * np.arctan2(2 * c[:, 0, 1], c[:, 0, 0] - c[:, 1, 1])
    normal = np.stack([-np.sin(angle), np.cos(angle)], 1)
    return centre, normal, np.einsum("eki,ei->ek", d, normal)


def refine_edges(gray, corners):
    """Corners (4, 2) as the intersection of the lines on the four borders, or None."""
    q = np.asarray(corners, float).reshape(4, 2)
    nxt = np.roll(q, -1, axis=0)
    side = nxt - q
    length = np.linalg.norm(side, axis=1)
    if length.min() < 8:
        return None
    normal = np.stack([-side[:, 1], side[:, 0]], 1) / length[:, None]
    outward = np.einsum("ei,ei->e", normal, (q + nxt) / 2 - q.mean(0))
    normal *= np.where(outward < 0, -1.0, 1.0)[:, None]
    half = max(2.5, min(6.0, 0.4 * length.mean() / 6))      # stays inside the 1-bit black border
    u = np.arange(-half, half + 1e-6, STEP)
    base = q[:, None] + EDGE_SAMPLES[None, :, None] * side[:, None]
    grid = (base[:, :, None] + u[None, None, :, None] * normal[:, None, None]).astype(np.float32)
    x0, y0 = np.maximum(np.floor(grid.min((0, 1, 2))).astype(int) - 2, 0)
    x1, y1 = np.ceil(grid.max((0, 1, 2))).astype(int) + 3
    patch = gray[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    flat = grid.reshape(-1, len(u), 2) - np.array([x0, y0], np.float32)
    profile = cv2.remap(patch.astype(np.float32), flat[..., 0], flat[..., 1], cv2.INTER_LINEAR).reshape(grid.shape[:3])
    dark, light = profile[..., :4].mean(-1), profile[..., -4:].mean(-1)
    middle = ((dark + light) / 2)[..., None]
    rises = (profile[..., :-1] < middle) & (profile[..., 1:] >= middle)
    distance = np.where(rises, np.abs(u[:-1]), np.inf)
    i = distance.argmin(-1)[..., None]
    keep = rises.any(-1) & (light - dark >= MIN_CONTRAST)
    a, b = np.take_along_axis(profile, i, -1), np.take_along_axis(profile, i + 1, -1)
    offset = (u[i] + (middle - a) / np.where(b > a, b - a, 1.0) * STEP)
    edge = base + offset * normal[:, None]
    if keep.sum(1).min() < 8:
        return None
    for _ in range(3):
        _, _, off = _fit_lines(edge, keep)
        sd = np.sqrt((off ** 2 * keep).sum(1) / keep.sum(1))
        tighter = keep & (np.abs(off) < np.maximum(0.3, 2.5 * sd)[:, None])
        enough = tighter.sum(1) >= 6
        keep = np.where(enough[:, None], tighter, keep)
    centre, n, _ = _fit_lines(edge, keep)
    out = np.empty((4, 2))
    for k in range(4):
        A = np.stack([n[k - 1], n[k]])
        if abs(np.linalg.det(A)) < 1e-6:
            return None
        out[k] = np.linalg.solve(A, [n[k - 1] @ centre[k - 1], n[k] @ centre[k]])
    return out if np.abs(out - q).max() <= MAX_CORRECTION_PX else None


class MarkerDetector:
    """Deck markers only: the ids of the reference never reach the estimator."""

    def __init__(self, target):
        self.ids = set(target.markers)
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, target.deck_dictionary)), cv2.aruco.DetectorParameters())

    def __call__(self, gray):
        """{id: ((4, 2) corners, True if the edge lines were measured)}."""
        corners, ids, _ = self.detector.detectMarkers(gray)
        best = {}
        for c, i in zip(corners, [] if ids is None else ids.ravel()):
            c = c.reshape(4, 2)
            area = abs(cv2.contourArea(c))
            if int(i) in self.ids and area > best.get(int(i), (0.0, None))[0]:
                best[int(i)] = (area, c)
        out = {}
        for i in sorted(best):
            c = best[i][1].astype(np.float32).reshape(-1, 1, 2)
            side = np.sqrt(best[i][0])
            win = int(np.clip(0.3 * side / 6, 2, 5))
            c = cv2.cornerSubPix(gray, c.copy(), (win, win), (-1, -1), SUBPIX).reshape(4, 2)
            refined = refine_edges(gray, c)
            out[i] = (c.astype(float), False) if refined is None else (refined, True)
        return out


X_CORNER = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)


def square_sides(plane_points, uv, square_mm):
    """Shorter side, in px, of the board square at each detected corner, from a homography."""
    xy = np.asarray(plane_points, float)[:, :2]
    H = cv2.findHomography(xy, np.asarray(uv, float), cv2.RANSAC, 3.0)[0]
    if H is None:
        return None
    move = lambda p: cv2.perspectiveTransform(p.reshape(-1, 1, 2), H).reshape(-1, 2)
    at = move(xy)
    return np.minimum(*(np.linalg.norm(move(xy + step) - at, axis=1) for step in ([square_mm, 0.0], [0.0, square_mm])))


MIN_X_WINDOW = 5           # half size, px


def refine_x_corners(gray, uv, sides, gap_share):
    """X corners refined in a window that ends before the ChArUco marker inside the square.

    gap_share is the white gap between marker and square, over the side of the square. With
    the default window of CharucoDetector the border of that marker enters the fit: in
    synthetic images at 2.3 m it moves the corners by 0.3 px and the pose by 0.5 degrees.
    A window under MIN_X_WINDOW px is too noisy with the real camera: in 61 photos, 2 px gave
    0.40 px of residual beyond 1.2 m, against 0.22 px with 3 to 5 px.
    """
    out = np.array(uv, float)
    windows = np.clip(np.asarray(sides) * gap_share, MIN_X_WINDOW, 8).astype(int)
    for w in np.unique(windows):
        pick = windows == w
        at = out[pick].astype(np.float32).reshape(-1, 1, 2)
        new = cv2.cornerSubPix(gray, at.copy(), (int(w), int(w)), (-1, -1), X_CORNER).reshape(-1, 2)
        ok = np.abs(new - at.reshape(-1, 2)).max(1) < 2.0
        out[pick] = np.where(ok[:, None], new, out[pick])
    return out


def marker_gap_share(geo):
    ref = geo["referencia"]
    return (ref["casa_mm"] - ref["marcador_mm"]) / 2 / ref["casa_mm"]
