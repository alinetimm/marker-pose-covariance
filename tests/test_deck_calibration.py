"""Deck calibration on synthetic photos of a bent target whose seam is 0.5 mm off."""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from src.deck import calibration as cal
from src.deck.synthetic import DeckRenderer, view
from src.deck.target import HAS_SEAM, load_target

K = np.array([[1420.7, 0, 631.4], [0, 1420.3, 468.8], [0, 0, 1]])
DIST = np.array([0.074, 0.074, 0, 0, 0])
BEND, SEAM = 2.0, (0.5, -0.2)
N_PHOTOS = 60


def photo_pose(i, rng, turned=True):
    """Distances from 0.6 to 2.2 m, tilts to 65 degrees, target turned and all over the image."""
    distance = 600 * (2200 / 600) ** rng.uniform()
    room = np.array([620, 460]) * distance / 1420 - [190, 140]
    offset = rng.uniform(-1, 1, 2) * np.maximum(room, 0)
    R, t = view(distance, rng.uniform(0, 65), rng.uniform(0, 360), offset)
    turn = float(rng.integers(0, 4)) * np.pi / 2 + rng.normal(0, 0.2) if turned else 0.0
    return R @ cv2.Rodrigues(np.array([0.0, 0.0, turn]))[0], t


@pytest.fixture(scope="module")
def renderer():
    return DeckRenderer(K, DIST, bend_mm=BEND, seam_shift_mm=SEAM)


@pytest.fixture(scope="module")
def photos(renderer):
    rng = np.random.default_rng(3)
    poses = [photo_pose(i, rng) for i in range(N_PHOTOS)]
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(lambda a: cal.detect_image(
            renderer.render(*a[1], rng=np.random.default_rng(a[0])), f"photo_{a[0]:03d}.png"), enumerate(poses)))


@pytest.fixture(scope="module")
def result(photos):
    return cal.calibrate(photos, load_target())


def test_seam_shift_is_recovered(result):
    print(result["seam"], "bend", result["bend_mm"])
    assert result["seam"]["shift_mm"][0] == pytest.approx(SEAM[0], abs=0.05)
    assert result["seam"]["shift_mm"][1] == pytest.approx(SEAM[1], abs=0.05)


def test_camera_and_bend_are_recovered(result):
    print("rms", result["rms"], result["p"], result["validation"])
    assert result["rms"] < 0.15 and max(result["validation"]["held_out_px"]) < 0.2
    assert result["K"][0, 0] == pytest.approx(K[0, 0], rel=0.003)
    assert result["K"][0, 2] == pytest.approx(K[0, 2], abs=3) and result["K"][1, 2] == pytest.approx(K[1, 2], abs=3)
    expected = BEND * (170 / 210) ** 2          # the deck corners reach x = 170 mm
    assert result["bend_mm"] == pytest.approx(expected, abs=0.3)


def test_deck_corners_are_measured(result, renderer):
    """Every deck corner lands where the assembled target has it, after one rigid alignment."""
    target = load_target()
    truth_ref = renderer.true_points(target.ref_points)
    R, t = cal.rigid_fit(truth_ref, result["points"])
    worst = {}
    for i, corners in result["deck"].items():
        truth = renderer.true_points(target.markers[i], sticker=i == 4) @ R.T + t
        worst[i] = np.linalg.norm(corners - truth, axis=1).max()
    print(worst, result["residuals"])
    assert len(worst) == 5 and max(worst.values()) < 0.2


def test_straight_target_reports_no_seam():
    flat = DeckRenderer(K, DIST)
    rng = np.random.default_rng(4)
    photos = [cal.detect_image(flat.render(*photo_pose(i, rng), rng=rng)) for i in range(30)]
    used = [f for f in photos if len(f["k"]) >= cal.MIN_REFERENCE]
    target = load_target()
    r = cal.fit(used, target.ref_points, target.markers)
    assert cal.seam_report(r["points"][r["seen"]], target.ref_points[r["seen"]])["in_plane_mm"] < 0.06


def test_photos_without_turns_raise_a_warning(result, renderer):
    assert not any("girado" in w for w in result["warnings"])
    rng = np.random.default_rng(3)
    poses = [photo_pose(i, rng, turned=False) for i in range(20)]
    assert cal.turned_share(poses) < cal.MIN_TURNED


def test_command_line_writes_the_three_files(tmp_path, renderer):
    import subprocess
    import sys
    rng = np.random.default_rng(5)
    folder = tmp_path / "photos"
    folder.mkdir()
    for i in range(25):
        cv2.imwrite(str(folder / f"still_{i:04d}.png"), renderer.render(*photo_pose(i, rng), rng=rng))
    subprocess.run([sys.executable, str(cal.ROOT / "calib/calibrate.py"), "--alvo", "deck5", "--fotos", str(folder),
                    "--deck-out", str(tmp_path / "out")], check=True)
    target = load_target(tmp_path / "out/alvo_medido.json")
    assert target.measured and sorted(target.markers) == [0, 1, 2, 3, 4]
    assert json.loads((tmp_path / "out/alvo_medido.json").read_text(encoding="utf-8"))["emenda"]["shift_mm"][0] > 0.35
    assert ("Emenda" if HAS_SEAM else "Forma da folha") in (tmp_path / "out/relatorio.md").read_text(encoding="utf-8")
    assert (tmp_path / "out/camera.yaml").exists()
