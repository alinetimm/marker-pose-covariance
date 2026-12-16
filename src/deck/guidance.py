"""Live guidance with the deck target, for the capture scripts written for the chessboard.

Those scripts follow a fixed grid of board corners. Here the grid is virtual: it is the
projection of 4 x 3 points of the target through the pose of all corners detected in the
frame, so it exists even when part of the ChArUco does not decode. Guidance only.
"""
from types import SimpleNamespace

import cv2
import numpy as np

from src.deck.detect import MarkerDetector
from src.deck.target import CENTRE_ID, HAS_SEAM, LAYOUT, MAX_ASSEMBLY_MM, assembly_error_mm, default_target
from src.pose import solve_in_front

GRID = (4, 3)
MIN_REFERENCE = 12         # valid corners, to call the reference visible
PHOTO_MIN_MARKERS = 5
MAX_CENTRE_MM = 15.0        # the sticker is glued by hand; turned by 90 degrees it is 50 mm off
GLARE_LEVEL = 250
PHOTO_TARGETS = 150, 45     # photos, and photos with the target turned 90 degrees


class DeckGuide:
    def __init__(self, K, target=None):
        self.target = target or default_target()
        self.K = np.asarray(K, float)
        self.markers = MarkerDetector(self.target)
        self.dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.target.deck_dictionary))
        self.charuco = cv2.aruco.CharucoDetector(self.target.board)
        self.index = {int(i): k for k, i in enumerate(self.target.ref_ids)}
        xs, ys = np.meshgrid(np.linspace(-150, 150, GRID[0]), np.linspace(-105, 105, GRID[1]))
        self.grid = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], 1).astype(np.float32)

    def look(self, gray):
        """Detections of one frame and the virtual grid, or corners=None without a pose."""
        markers = self.markers(gray)
        cc, ci, _, _ = self.charuco.detectBoard(gray)
        ref = {} if ci is None else {int(i): c.ravel() for c, i in zip(cc.reshape(-1, 2), ci.ravel())
                                     if int(i) in self.index}
        points = [self.target.markers[i] for i in markers] + [self.target.ref_points[self.index[i]][None] for i in ref]
        image = [c for c, _ in markers.values()] + [c[None] for c in ref.values()]
        out = SimpleNamespace(markers=markers, reference=len(ref), corners=None, outlines={}, assembled=True,
                              gap_mm=0.0)
        if len(ref) >= MIN_REFERENCE:
            sheets = [i for i in markers if i != CENTRE_ID]
            out.gap_mm = assembly_error_mm(
                np.vstack([self.target.markers[i] for i in sheets] + [self.target.ref_points[self.index[i]] for i in ref]),
                np.vstack([markers[i][0] for i in sheets] + list(ref.values())))
            out.assembled = out.gap_mm <= MAX_ASSEMBLY_MM
        if sum(map(len, points)) >= 4:
            ok, rvec, tvec = solve_in_front(np.vstack(points), np.vstack(image), self.K, None)
            if ok:
                out.corners = cv2.projectPoints(self.grid, rvec, tvec, self.K, None)[0].astype(np.float32)
                out.outlines = {i: cv2.projectPoints(c, rvec, tvec, self.K, None)[0].reshape(4, 2)
                                for i, c in self.target.markers.items()}
        return out

    def photo_corners(self, gray, geo=None):
        """Grid of a frame good enough for calibration: the 5 markers and most of the reference."""
        seen = self.look(gray)
        self.problem = ""
        if len(seen.markers) < PHOTO_MIN_MARKERS or seen.reference < MIN_REFERENCE:
            self.problem = (cut_advice(seen.outlines, gray.shape)
                            or f"vejo {len(seen.markers)}/5 marcadores e {seen.reference}/{len(self.index)} cantos")
            return None
        if not seen.assembled:
            self.problem = (f"ALVO MONTADO ERRADO: folhas {seen.gap_mm:.0f} mm fora do lugar" if HAS_SEAM else
                            f"ALVO DIFERENTE do desenho {LAYOUT}")
            return None
        if centre_error_mm(self.target, seen.markers) > MAX_CENTRE_MM:
            self.problem = "MARCADOR DO CENTRO colado girado ou fora do lugar"
            return None
        return seen.corners

    def geo(self):
        """What capture_stills.py and record_video.py need to know about the target."""
        return {"padrao": GRID, "objp_tabuleiro": self.grid, "detector": self.photo_corners,
                "photo_targets": PHOTO_TARGETS, "problem": lambda: self.problem}


def centre_error_mm(target, markers):
    """Largest distance, on the sheet, from a corner of the centre sticker to its drawn place."""
    others = [i for i in markers if i != CENTRE_ID]
    if CENTRE_ID not in markers or len(others) < 2:
        return 0.0
    H = cv2.findHomography(np.vstack([markers[i][0] for i in others]).astype(float),
                           np.vstack([target.markers[i][:, :2] for i in others]), 0)[0]
    on_sheet = cv2.perspectiveTransform(np.asarray(markers[CENTRE_ID][0], float).reshape(-1, 1, 2), H).reshape(-1, 2)
    return float(np.linalg.norm(on_sheet - target.markers[CENTRE_ID][:, :2], axis=1).max())


def cut_advice(outlines, shape):
    """What to do when part of the target is outside the image, or "" when all of it fits."""
    if not outlines:
        return ""
    pts, (h, w) = np.vstack(list(outlines.values())), shape[:2]
    left, top = pts.min(0) < 0
    right, bottom = pts.max(0) > (w - 1, h - 1)
    width, height = np.ptp(pts, axis=0)
    if (left and right) or (top and bottom) or width > 0.95 * w or height > 0.95 * h:
        return "ALVO CORTADO: perto demais, afaste um pouco"
    moves = [word for cut, word in ((bottom, "SUBA o alvo"), (top, "DESCA o alvo"),
                                    (left, "leve para a DIREITA da tela"), (right, "leve para a ESQUERDA da tela")) if cut]
    return "ALVO CORTADO: " + " e ".join(moves) if moves else ""


def glare_by_marker(gray, outlines):
    """{id: saturated share of the marker}. The outline comes from the pose, because strong
    glare also keeps the marker from being detected."""
    out = {}
    for i, corners in outlines.items():
        x0, y0 = np.maximum(np.floor(corners.min(0)).astype(int), 0)
        x1, y1 = np.maximum(np.ceil(corners.max(0)).astype(int) + 1, 0)
        crop = gray[y0:y1, x0:x1]
        if crop.size:
            mask = cv2.fillConvexPoly(np.zeros(crop.shape, np.uint8), (corners - [x0, y0]).astype(np.int32), 1) > 0
            out[i] = float((crop[mask] >= GLARE_LEVEL).mean()) if mask.any() else 0.0
    return out


WASHED = 0.35             # a black cell this far from black to white, or more, is washed by glare


def washed_by_marker(gray, outlines, dictionary):
    """{id: share of the black cells of the marker that look light}.

    Saturation alone misses glare in a dim room, where white paper is at half of the scale.
    Black and white levels are the medians over the cells of all the markers in the image.
    """
    centres, h, w = (np.arange(6) + 0.5) / 6, *gray.shape
    smooth, cells = cv2.blur(gray, (3, 3)), {}
    for i, corners in outlines.items():
        unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
        H = cv2.getPerspectiveTransform(unit, np.asarray(corners, np.float32))
        at = np.stack(np.meshgrid(centres, centres), -1).reshape(-1, 1, 2)
        x, y = np.rint(cv2.perspectiveTransform(at, H).reshape(-1, 2)).astype(int).T
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        white = cv2.aruco.generateImageMarker(dictionary, int(i), 6).ravel() > 127
        cells[i] = smooth[y[inside], x[inside]].astype(float), white[inside]
    values = [v for v, _ in cells.values()]
    if not values or not len(np.concatenate(values)):
        return {}
    every, white = np.concatenate(values), np.concatenate([m for _, m in cells.values()])
    if white.all() or not white.any():
        return {}
    black_level, white_level = np.median(every[~white]), np.median(every[white])
    if white_level - black_level < 20:
        return {}
    limit = black_level + WASHED * (white_level - black_level)
    return {i: float((v[~m] > limit).mean()) for i, (v, m) in cells.items() if (~m).any()}
