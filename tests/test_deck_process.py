"""One row per frame: corners, both solutions, gates, joint pose, reference and speed."""
import importlib.util

import cv2
import numpy as np
import pandas as pd
import pytest

from src.deck.detect import MarkerDetector
from src.deck.estimator import DeckEstimator
from src.deck.reference import ReferenceEstimator
from src.deck.synthetic import DeckRenderer, view
from src.deck.target import ROOT, load_target
from src.pose import Camera

spec = importlib.util.spec_from_file_location("process", ROOT / "scripts/deck/10_process.py")
process = importlib.util.module_from_spec(spec)
spec.loader.exec_module(process)


def test_a_row_holds_the_frame_and_the_speed(tmp_path):
    camera, target = Camera(np.array([[1425, 0, 632], [0, 1425, 470], [0, 0, 1.0]]), np.zeros(5)), load_target()
    tools = target, MarkerDetector(target), ReferenceEstimator(target, camera), DeckEstimator(target, camera)
    renderer, (R, t) = DeckRenderer(camera.K), view(1000, 20)
    first, corners, speed = process.frame_row(renderer.render(R, t), *tools, {}, 0.0, None)
    moved = t + [2.0, 0, 0]                                        # 2 mm at about 1 m: close to 2.85 px
    second, _, speed = process.frame_row(renderer.render(R, moved), *tools, corners, speed, 1 / 30)
    assert not first["speed_measured"] and second["speed_measured"]
    assert speed == pytest.approx(2.85, abs=0.2)
    half, _, _ = process.frame_row(renderer.render(R, moved), *tools, corners, 0.0, 2 / 30)
    assert half["speed"] == pytest.approx(speed / 2, rel=0.01)     # a lost frame does not double the speed
    assert second["ref_ok"] and second["verified"] and second["n_accepted"] == 5
    assert np.allclose(second["deck_t"], moved, atol=1.5) and np.allclose(second["ref_t"], moved, atol=1.5)
    assert all(second[f"m{i}_s0_rss"] >= 0 and len(second[f"m{i}_corners"]) == 8 for i in range(5))
    blank, _, kept = process.frame_row(np.full((960, 1280), 120, np.uint8), *tools, corners, 4.0, 1 / 30)
    assert not blank["deck_ok"] and not blank["ref_ok"] and kept == 4.0
    pd.DataFrame([first, second, blank]).to_parquet(tmp_path / "t.parquet")
    back = pd.read_parquet(tmp_path / "t.parquet")
    assert np.allclose(cv2.Rodrigues(back.deck_rvec[1])[0], cv2.Rodrigues(second["deck_rvec"])[0])
