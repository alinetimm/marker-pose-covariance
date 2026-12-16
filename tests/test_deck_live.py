"""The live deck demo: what it shows, and the files written by the R key."""
import csv
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from src.deck.live import Checker, LivePipeline, csv_row, marker_label, state_words  # noqa: E402
from src.deck.synthetic import DeckRenderer, marker_rect, view  # noqa: E402
from src.deck.target import load_target  # noqa: E402
from src.geometry import pose_error  # noqa: E402
from src.pose import load_camera  # noqa: E402

spec = importlib.util.spec_from_file_location("live_deck", ROOT / "scripts/deck/live_deck.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)
CAMERA, TARGET = load_camera(ROOT / "calib/camera.yaml"), load_target()


@pytest.fixture(scope="module")
def renderer():
    return DeckRenderer(CAMERA.K, CAMERA.dist)


def rocking_frame(renderer, k, **kw):
    R, t = view(1100, 25 + 5 * np.sin(k / 15))
    return R, t, renderer.render(R, t, rng=np.random.default_rng(k), **kw)


def test_pipeline_and_check_against_the_true_pose(renderer):
    pipeline, checker = LivePipeline(TARGET, CAMERA), Checker(TARGET, CAMERA)
    for k in range(6):
        R, t, gray = rocking_frame(renderer, k)
        f, deck, centre = pipeline.step(gray, k / 30)
        check = checker(k, gray, deck, centre)
    assert state_words(f) == "DETECTADO" and check.frame == 5
    assert np.degrees(np.linalg.norm(pose_error(deck.R, deck.t, R, t)[:3])) < 0.2
    assert check.deck[0] < 0.3 and check.centre[0] > check.deck[0]
    row = csv_row(0, 5, 5, 0.1, f, deck, centre, TARGET, check, 10.0, 30.0)
    assert row["marker_2"] == "aceito" and row["accepted"] == 5 and float(row["deck_error_rot_deg"]) < 0.3


def test_labels_and_drawing_in_every_state(renderer):
    pipeline = LivePipeline(TARGET, CAMERA)
    everything = (-230, -170, 230, 170, 90)
    words = []
    for k in range(60):
        covers = [(*marker_rect(TARGET, 1), 60)] if 4 <= k < 8 else [everything] if 8 <= k else []
        _, _, gray = rocking_frame(renderer, k, covers=covers)
        f, deck, centre = pipeline.step(gray, k / 30)
        words.append(state_words(f))
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        shown = demo.compose(image, f, deck, centre, TARGET, CAMERA, None, 3.0, 9.0, 30.0, True, True)
        assert shown.shape == (720, 1920, 3) and image.shape == (960, 1280, 3)
        if k == 6:
            assert marker_label(f, 1) == "nao visto" and marker_label(f, 0) == "aceito"
    assert words[3] == "DETECTADO" and words[7] == "PARCIAL (4 de 5)"
    assert words[10].startswith("RASTREADO") and words[-1] == "PERDIDO"


def test_shifted_marker_is_shown_with_its_reason(renderer):
    """A sticker that moved 4 mm on the deck: rejected and named on the screen."""
    moved = load_target()
    moved.markers[2] = moved.markers[2] + [4.0, 0, 0]
    from src.pose import marker_model
    moved.models[2] = marker_model(moved.markers[2])
    f, _, _ = LivePipeline(moved, CAMERA).step(rocking_frame(renderer, 0)[2], 0.0)
    assert marker_label(f, 2) == "consenso" and state_words(f) == "PARCIAL (4 de 5)"


def write_video(path, renderer, n):
    jpegs = [cv2.imencode(".jpg", rocking_frame(renderer, k)[2])[1].tobytes() for k in range(n)]
    path.write_bytes(b"".join(jpegs))
    return jpegs


def test_mjpeg_file_is_split_back_into_the_same_frames(tmp_path, renderer):
    jpegs = write_video(tmp_path / "a.mjpg", renderer, 5)
    assert [bytes(x) for x in demo.read_mjpeg(tmp_path / "a.mjpg")] == jpegs


def test_r_key_writes_matching_raw_screen_and_table(tmp_path, renderer, monkeypatch):
    jpegs = write_video(tmp_path / "a.mjpg", renderer, 45)
    presses = {2: ord("r")}            # the end of the file closes the take: a slow machine loses frames
    calls = iter(range(10 ** 6))
    for name, stub in (("namedWindow", lambda *a: None), ("resizeWindow", lambda *a: None), ("imshow", lambda *a: None),
                       ("destroyAllWindows", lambda: None), ("getWindowProperty", lambda *a: 1),
                       ("waitKey", lambda ms: presses.get(next(calls), -1))):
        monkeypatch.setattr(demo.cv2, name, stub)
    demo.main(["--source", str(tmp_path / "a.mjpg"), "--camera-yaml", str(ROOT / "calib/camera.yaml"), "--out", str(tmp_path / "out")])
    out = tmp_path / "out"
    raw = [bytes(x) for x in demo.read_mjpeg(out / "deck_take01_raw.mjpg")]
    first = jpegs.index(raw[0])
    assert raw == jpegs[first:first + len(raw)]                       # every camera frame, untouched
    with open(out / "deck_take01.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)]
    assert 3 <= len(rows) <= len(raw) and {"deck_state", "marker_4", "process_ms", "deck_nees", "centre_nees"} <= set(rows[0])
    pipeline = LivePipeline(TARGET, CAMERA)                           # a number of the table, from its raw frame
    row = rows[0]
    gray = cv2.imdecode(np.frombuffer(raw[int(row["raw_frame"])], np.uint8), cv2.IMREAD_GRAYSCALE)
    assert float(row["centre_distance_m"]) == pytest.approx(np.linalg.norm(pipeline.step(gray, 0.0)[2].t) / 1000, abs=2e-3)
    video = cv2.VideoCapture(str(out / "deck_take01.mp4"))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) > int(rows[-1]["mp4_frame"])
    assert (out / "deck_take01.json").exists() and (out / "deck_take01_raw.csv").exists()


def test_offline_run_processes_every_frame(tmp_path, renderer):
    write_video(tmp_path / "a.mjpg", renderer, 12)
    demo.main(["--source", str(tmp_path / "a.mjpg"), "--camera-yaml", str(ROOT / "calib/camera.yaml"), "--offline", "--out", str(tmp_path)])
    with open(tmp_path / "deck_take01.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["raw_frame"]) for r in rows] == list(range(12))
    assert all(r["reference"] == "decoded" for r in rows)
