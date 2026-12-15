"""Geometry of the deck target: 5 markers and the ChArUco reference, in the deck frame (mm)."""
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.pose import MarkerModel, marker_model

ROOT = Path(__file__).resolve().parents[2]
NOMINAL = ROOT / "alvo/deck5/geometria_deck5_2xA4.json"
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


MAX_ASSEMBLY_MM = 4.0


def assembly_error_mm(points, uv):
    """Median distance, on the sheet, between where corners are and where the drawing has them.

    A flat sheet assembled as drawn maps to the image by one homography, up to lens distortion
    and a bend of a few mm. Sheets glued with a gap do not, whatever the camera.
    """
    xy = np.asarray(points, float)[:, :2]
    H = cv2.findHomography(np.asarray(uv, float), xy, 0)[0]
    if H is None:
        return float("inf")
    on_sheet = cv2.perspectiveTransform(np.asarray(uv, float).reshape(-1, 1, 2), H).reshape(-1, 2)
    return float(np.median(np.linalg.norm(on_sheet - xy, axis=1)))
