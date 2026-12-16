"""Geometry of the deck target: 5 markers and the ChArUco reference, in the deck frame (mm)."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.pose import MarkerModel, marker_model

ROOT = Path(__file__).resolve().parents[2]
# Drawing in use: "2xA4" (two sheets with a seam at x = 0) or "A3" (one sheet, from a print shop).
LAYOUT = os.environ.get("DECK5_LAYOUT", "2xA4")
NOMINAL = ROOT / f"alvo/deck5/geometria_deck5_{LAYOUT}.json"
HAS_SEAM = LAYOUT == "2xA4"
MEASURED = ROOT / "calib/deck5/alvo_medido.json"
CAMERA = ROOT / "calib/deck5/camera.yaml"
CENTRE_ID = 4


@dataclass
class DeckTarget:
    markers: dict           # id -> (4, 3) corners TL, TR, BR, BL
    models: dict            # id -> MarkerModel, the marker's own frame
    ref_ids: np.ndarray     # ids of the valid ChArUco corners
    ref_points: np.ndarray  # (n, 3), same order as ref_ids
    board: cv2.aruco.CharucoBoard
    deck_dictionary: str
    geo: dict
    measured: bool

    def corners(self, ids):
        return np.vstack([self.markers[i] for i in ids])


def load_target(measured=None, nominal=NOMINAL):
    """Deck geometry. `measured` is the JSON written by the calibration; None keeps the drawing."""
    geo = json.loads(Path(nominal).read_text(encoding="utf-8"))
    ref = geo["referencia"]
    markers = {m["id"]: np.array(m["cantos_mm"], float) for m in geo["deque"]["marcadores"].values()}
    ref_ids = np.array(ref["cantos_referencia_validos"])
    ref_points = np.array(ref["cantos_mm"], float)[ref_ids]
    if measured is not None:
        data = json.loads(Path(measured).read_text(encoding="utf-8"))
        markers = {int(i): np.array(c, float) for i, c in data["cantos_deque_mm"].items()}
        ref_ids = np.array([int(i) for i in data["cantos_referencia_mm"]])
        ref_points = np.array(list(data["cantos_referencia_mm"].values()), float)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ref["dicionario"]))
    board = cv2.aruco.CharucoBoard(tuple(ref["casas"]), ref["casa_mm"], ref["marcador_mm"], dictionary,
                                   np.array(ref["ids"], np.int32))
    return DeckTarget(markers, {i: marker_model(c) for i, c in markers.items()}, ref_ids, ref_points, board,
                      geo["deque"]["dicionario"], geo, measured is not None)


def default_target():
    """The measured target if it was calibrated, the drawing otherwise."""
    return load_target(MEASURED if MEASURED.exists() else None)


def single_marker_model(points):
    """Marker model in the deck frame itself: no change of frame."""
    return MarkerModel(np.asarray(points, float), np.eye(3), np.zeros(3))


MAX_ASSEMBLY_MM = 6.0           # the lens alone gives up to 4 mm in the image corners; a 10 mm gap gives 9.8 or more


def seam_offset_mm(points, uv):
    """(dx, dy) of the right sheet from where the drawing has it, left sheet fixed, or None.

    One homography cannot show a gap: it stretches to absorb most of it. Here the right half
    has its own shift. With uv ~ G (p + s [x > 0]), G and d = G (sx, sy, 0) are linear unknowns.
    Points on the seam (the centre marker) belong to neither sheet and must not be given.
    """
    xy, uv = np.asarray(points, float)[:, :2], np.asarray(uv, float)
    right = xy[:, 0] > 0
    if min(right.sum(), (~right).sum()) < 4:
        return None
    centre, scale = uv.mean(0), uv.std()
    u, v = ((uv - centre) / scale).T
    size = 100.0
    p = np.column_stack([xy / size, np.ones(len(xy)), right])
    zero = np.zeros_like(p)
    A = np.vstack([np.hstack([p, zero, -u[:, None] * p]), np.hstack([zero, p, -v[:, None] * p])])
    _, sv, Vt = np.linalg.svd(A, full_matrices=False)
    if sv[-2] < 1e-9 * sv[0]:
        return None
    M = Vt[-1].reshape(3, 4)
    return np.linalg.lstsq(M[:, :2], M[:, 3], rcond=None)[0] * size


def assembly_error_mm(points, uv):
    """How far apart the two sheets are from the drawing, in mm. 0 when it cannot be told."""
    offset = seam_offset_mm(points, uv)
    return 0.0 if offset is None else float(np.linalg.norm(offset))
