"""Automatic photos of the deck target, and the check of how it was assembled."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import capture_stills as cs  # noqa: E402
from deck.photo_session import DeckSession  # noqa: E402
from src.deck import calibration as cal  # noqa: E402
from src.deck.guidance import DeckGuide  # noqa: E402
from src.deck.synthetic import DeckRenderer, view  # noqa: E402

K = cs.nominal_camera(1420)
DIST = np.array([0.074, 0.074, 0, 0, 0])


@pytest.fixture(scope="module")
def renderer():
    return DeckRenderer(K, DIST, bend_mm=3.0, seam_shift_mm=(1.5, 0.5))


@pytest.mark.parametrize("gap_mm", [10.0, 29.0, 40.0])          # 29: the uncut margins of the sheets
@pytest.mark.parametrize("distance, tilt", [(800, 30), (1400, 0)])
def test_small_defects_pass_and_a_gap_between_the_sheets_does_not(renderer, gap_mm, distance, tilt):
    R, t = view(distance, tilt)
    geo = DeckGuide(K).geo()
    assert cs.evaluate(renderer.render(R, t), geo, K, cs.Limits()).corners is not None
    gap = DeckRenderer(K, DIST, seam_shift_mm=(gap_mm, 0.0)).render(R, t)
    check = cs.evaluate(gap, geo, K, cs.Limits())
    assert check.corners is None and "MONTADO ERRADO" in check.problems[0]
    assert cal.detect_image(gap)["misassembled"] and not cal.detect_image(renderer.render(R, t))["misassembled"]


class Camera:
    """Holds each view for some frames, with a blurred passage between them."""

    def __init__(self, renderer, views, hold=6):
        self.frames = []
        for k, (distance, tilt, azimuth) in enumerate(views):
            gray = renderer.render(*view(distance, tilt, azimuth), rng=np.random.default_rng(k))
            self.frames += [cv2.GaussianBlur(gray, (0, 0), 12)] + [gray] * hold

    def play(self, monkeypatch, session, geo, auto, keys=None):
        n = iter(range(len(self.frames)))

        class Grabber:
            running = True
            def __init__(self, cap): pass
            def start(self): pass
            def join(self, timeout=None): pass
            def next_frame(inner, last):
                k = next(n, None)
                return None if k is None else (cv2.cvtColor(self.frames[k], cv2.COLOR_GRAY2BGR), k / 30, k + 1)

        sounds = []
        monkeypatch.setattr(cs, "FrameGrabber", Grabber)
        monkeypatch.setattr(cs, "play", sounds.append)
        for name, stub in (("namedWindow", lambda *a: None), ("resizeWindow", lambda *a: None),
                           ("imshow", lambda *a: None), ("destroyAllWindows", lambda: None),
                           ("getWindowProperty", lambda *a: 1), ("waitKey", lambda ms: -1)):
            monkeypatch.setattr(cs.cv2, name, stub)
        cs.run(None, session, geo, K, cs.Limits(), auto)
        return sounds


VIEWS = [(700, 10, 0), (700, 10, 0), (700, 35, 0), (1200, 35, 90), (1200, 60, 200)]


def test_photos_are_taken_without_a_key_and_never_twice(tmp_path, monkeypatch, renderer):
    geo = DeckGuide(K).geo()
    session = DeckSession(tmp_path, geo, K)
    sounds = Camera(renderer, VIEWS).play(monkeypatch, session, geo, auto=True)
    assert len(list(tmp_path.glob("still_*.png"))) == 4 == sounds.count("camera-shutter")     # the second view is a repeat
    assert session.table.tolist() == [[1, 1, 0], [0, 1, 1], [0, 0, 0]]
    assert DeckSession(tmp_path, geo, K).table.tolist() == session.table.tolist()             # restored from the folder


def test_nothing_is_taken_with_the_trigger_off(tmp_path, monkeypatch, renderer):
    geo = DeckGuide(K).geo()
    Camera(renderer, VIEWS[:2]).play(monkeypatch, DeckSession(tmp_path, geo, K), geo, auto=False)
    assert not list(tmp_path.glob("*.png"))


def test_full_cells_are_refused_and_the_turned_share_is_kept(tmp_path, renderer):
    geo = DeckGuide(K).geo()
    session = DeckSession(tmp_path, geo, K)
    R, t = view(700, 10)
    gray = renderer.render(R, t)
    check = cs.evaluate(gray, geo, K, cs.Limits())
    assert session.wants(check)
    session.table[0, 0] = session.quota
    assert not session.wants(check) and "inclinado" in session.next_step()[0]
    other = DeckSession(tmp_path, {**geo, "photo_targets": (4, 4)}, K)
    assert not other.wants(check)                                          # only turned photos are missing
    turned = renderer.render(R @ cv2.Rodrigues(np.array([0, 0, np.pi / 2]))[0], t)
    assert other.wants(cs.evaluate(turned, geo, K, cs.Limits()))
