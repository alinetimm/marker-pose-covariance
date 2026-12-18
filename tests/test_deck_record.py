"""Recording the deck scenes: the .json beside the video and the guides D0 to D8, without a camera."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import capture_stills as cs  # noqa: E402
import record_video as rv  # noqa: E402
from deck import guides  # noqa: E402
from src.deck.synthetic import DeckRenderer, checker, marker_rect, view  # noqa: E402
from src.deck.target import load_target  # noqa: E402
from test_record_video import JpegCamera  # noqa: E402

DT = 0.1
K = rv.nominal_camera(1420)
CONTROLS = """
User Controls

                     brightness 0x00980900 (int)    : min=0 max=255 step=1 default=128 value=128
        white_balance_automatic 0x0098090c (bool)   : default=1 value=0
                           gain 0x00980913 (int)    : min=0 max=255 step=1 default=64 value=8
      white_balance_temperature 0x0098091a (int)    : min=0 max=10000 step=10 default=4000 value=4000

Camera Controls

                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=1 (Manual Mode)
         exposure_time_absolute 0x009a0902 (int)    : min=1 max=10000 step=1 default=166 value=40 flags=volatile
"""


def sample(**kw):
    return rv.Sample(**{"dt": DT, "board": True, "marker": True, "visible": 5, **kw})


def tell(guide):
    return " | ".join(t for t, _ in guide.lines() + guide.common_lines())


def test_controls_are_parsed_from_the_camera_listing(monkeypatch):
    monkeypatch.setattr(cs, "v4l2", lambda *a: CONTROLS)
    read = cs.read_controls("/dev/video0")
    assert read["exposure_time_absolute"] == 40 and read["gain"] == 8
    assert read["white_balance_temperature"] == 4000 and read["auto_exposure"] == 1


def test_take_writes_the_controls_and_the_version_beside_the_video(tmp_path, monkeypatch):
    image = cv2.cvtColor(DeckRenderer(K).render(*view(900, 20)), cv2.COLOR_GRAY2BGR)
    keys = iter([-1, ord(" "), -1, -1, ord(" "), ord("q")])
    for name, stub in (("namedWindow", lambda *a: None), ("destroyAllWindows", lambda: None),
                       ("getWindowProperty", lambda *a: 1), ("imshow", lambda *a: None),
                       ("waitKey", lambda ms: next(keys))):
        monkeypatch.setattr(rv.cv2, name, stub)
    monkeypatch.setattr(rv, "read_controls", lambda device: {"exposure_time_absolute": 40, "gain": 8})
    guide_class, geo, K_nominal = rv.scene_setup("D1", 1420)
    rv.run(JpegCamera(image), guide_class, tmp_path, geo, K_nominal, rv.TakeRecord("/dev/fake", {"exposure": 40}))
    data = json.loads((tmp_path / "D1_take01.json").read_text(encoding="utf-8"))
    assert (tmp_path / "D1_take01.mjpg").exists() and (tmp_path / "D1_take01.csv").exists()
    assert data["exposure_ms"] == 4.0 and data["controls_end"] == data["controls_start"]
    assert data["scene"] == "D1" and data["frames"] > 0
    assert len(data["version"]["sha256"]) == 64 and data["version"]["script"] == "record_video.py"


def test_observation_of_a_rendered_deck():
    target, geo = load_target(), guides.deck_geometry(K)
    R, t = view(1400, 25)
    gray = DeckRenderer(K).render(R, t, covers=[(*marker_rect(target, 2), 60)])
    s, check = geo["observe"](gray, geo, K, None, None)
    assert s.visible == 4 and s.board
    assert s.tilt == pytest.approx(25, abs=1.5) and s.distance_m == pytest.approx(1.4, abs=0.03)
    assert check.corners.shape == (12, 1, 2)


def test_glare_is_counted_per_marker():
    geo = guides.deck_geometry(K)
    gray = DeckRenderer(K).render(*view(900, 20), glares=[(-135, 90, 18, 0.6)])
    assert geo["observe"](gray, geo, K, None, None)[0].glared == 1
    dim = (gray * 0.5).astype(np.uint8)                  # a dim room: nothing saturates
    assert dim.max() < 200 and geo["observe"](dim, geo, K, None, None)[0].glared == 1
    clean = (DeckRenderer(K).render(*view(900, 20)) * 0.5).astype(np.uint8)
    assert geo["observe"](clean, geo, K, None, None)[0].glared == 0


def rock(guide, amplitude, period, seconds):
    for t in np.arange(0, seconds, 1 / 15):
        a = np.radians(amplitude * np.sin(2 * np.pi * t / period))
        guide.update(rv.Sample(1 / 15, True, True, abs(np.degrees(a)), 1.0, visible=5,
                               normal=np.array([np.sin(a), 0, np.cos(a)])))


@pytest.mark.parametrize("scene,amplitude,period,expected", [
    ("D1", 10, 5, "Bom ritmo"), ("D1", 10, 2, "Rapido demais"), ("D1", 4, 5, "Incline mais"),
    ("D2", 20, 1.5, "Bom ritmo"), ("D3", 20, 4, "Lento demais")])
def test_rocking_guides_measure_amplitude_and_period(scene, amplitude, period, expected):
    guide = guides.DECK_SCENES[scene]()
    rock(guide, amplitude, period, 14)
    measured = guide.swing()
    assert measured[0] == pytest.approx(amplitude, rel=0.1) and measured[1] == pytest.approx(period, rel=0.1)
    assert expected in tell(guide)
    assert expected in guide.headline()[0] and guide.headline()[0].startswith("14/60 s")


def test_d0_adds_slow_time_in_any_order_and_never_resets():
    guide = guides.DECK_SCENES["D0"]()
    views = [((a + b) / 2, (c + d) / 2) for a, b, _ in guide.distances for c, d, _ in guide.tilts][::-1]
    for _ in range(2):                                   # two visits of half the time, with a fast moment after each
        for distance, tilt in views:
            assert not guide.done
            for _ in range(int(np.ceil(guide.hold_s / 2 / DT)) + 1):
                guide.update(sample(distance_m=distance, tilt=tilt, speed=1.3))
            before = guide.time.copy()
            guide.update(sample(distance_m=distance, tilt=tilt, speed=8.0))
            guide.update(sample(distance_m=distance, tilt=tilt, speed=1.0, board=False))
            assert np.array_equal(before, guide.time)
    assert guide.done and "12/12" in guide.summary() and "ESPACO" in guide.headline()[0]
    after = guides.DECK_SCENES["D0"]()
    after.carry(guide)
    assert after.done


def test_d0_says_what_to_change_and_remembers_between_runs(tmp_path):
    guide = guides.DECK_SCENES["D0"]()

    def say(distance, tilt, **kw):
        guide.update(sample(distance_m=distance, tilt=tilt, speed=1.0, **kw))
        return guide.headline()[0]

    assert "CONTANDO" in say(0.7, 17)
    guide.time[0] = [0, 5, 0, 5]
    assert "INCLINE MAIS: 17 -> 40" in say(0.7, 17)               # near already: never "go near"
    guide.time[0, 2] = 5
    assert "INCLINE MENOS: 17 -> 0" in say(0.7, 17)
    guide.time[0] = 5
    assert "AFASTE: va para MEIO" in say(0.7, 17)
    assert "PERTO DEMAIS" in say(0.40, 17) and "LONGE DEMAIS" in say(2.3, 17)
    assert "NAO VEJO" in say(0.7, 17, board=False)
    guide.save(tmp_path)
    again = guides.DECK_SCENES["D0"]()
    again.load(tmp_path)
    assert np.allclose(again.time, guide.time, atol=0.01)


def test_d4_counts_by_number_of_covered_markers():
    guide = guides.DECK_SCENES["D4"]()
    for covered in (1, 1, 3):
        for visible, n in ((5, 5), (5 - covered, 8)):
            for _ in range(n):
                guide.update(sample(visible=visible))
    for _ in range(3):
        guide.update(sample())
    assert guide.counts == {1: 2, 2: 0, 3: 1, 4: 0} and not guide.done


def test_d5_only_counts_total_occlusions_of_the_protocol():
    guide = guides.DECK_SCENES["D5"]()
    for seconds in (0.2, 1.0, 4.0, 2.0):
        guide.update(sample())
        for _ in range(round(seconds / DT)):
            guide.update(sample(visible=0, board=False, marker=False))
    guide.update(sample())
    assert np.allclose(guide.durations, [1.0, 2.0])


def test_d6_d7_d8_progress():
    glare, sweep, front = (guides.DECK_SCENES[s]() for s in ("D6", "D7", "D8"))
    for k in range(600):
        glare.update(sample(glared=1 + (k >= 300)))
        sweep.update(sample(distance_m=3.0 - 2.6 * k / 599, tilt=5))
        front.update(sample(distance_m=1.5 if k < 300 else 2.5, tilt=6))
    assert glare.done and sweep.done and front.done
    other = guides.DECK_SCENES["D8"]()
    other.update(sample(distance_m=1.5, tilt=20))
    assert "mais de frente" in tell(other)


def test_descents_are_counted_also_when_the_target_leaves_the_image():
    guide = guides.DECK_SCENES["D9"]()
    for k in range(5):
        for d in np.linspace(1.8, 0.1 if k % 2 else 0.4, 100):
            guide.update(sample(distance_m=d, tilt=5))
        for _ in range(30):
            guide.update(sample(distance_m=None, tilt=None, visible=0, board=False))
        assert guide.count == k + 1
        for d in np.linspace(0.4, 1.5, 50):                       # not high enough: the next one does not count yet
            guide.update(sample(distance_m=d, tilt=5))
        assert not guide.down and ("SUBA" in tell(guide) or guide.done)
    assert guide.done


def test_photo_guidance_needs_the_whole_target():
    target, geo = load_target(), guides.deck_geometry(K)
    renderer, (R, t) = DeckRenderer(K), view(1000, 25)
    still = renderer.render(R, t)
    first = cs.evaluate(still, geo, K, cs.Limits())
    assert cs.evaluate(still, geo, K, cs.Limits(), first.corners, 1 / 30).ok
    assert cs.evaluate(renderer.render(R, t, covers=[(*marker_rect(target, 0), 60)]), geo, K, cs.Limits()).corners is None


@pytest.mark.parametrize("scene", sorted(guides.DECK_SCENES))
def test_every_scene_has_a_large_order(scene):
    guide = guides.DECK_SCENES[scene]()
    for kw in ({}, {"distance_m": 1.5, "tilt": 5.0, "speed": 1.0}, {"visible": 0, "board": False, "marker": False}):
        guide.update(sample(**kw))
        text, colour = guide.headline()
        assert text and len(colour) == 3
