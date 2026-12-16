"""The synthetic images show the target as drawn, so the tests do not read the calibration of the real one."""
import pytest


@pytest.fixture(autouse=True)
def drawn_target(monkeypatch, tmp_path):
    import src.deck.target as target
    monkeypatch.setattr(target, "MEASURED", tmp_path / "not_calibrated.json")
