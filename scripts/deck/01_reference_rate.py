"""Reference rate of the ChArUco by motion blur, with and without the seed, on synthetic images.

Output: results/deck5/synthetic_reference_rate.json. Run: python scripts/deck/01_reference_rate.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.deck.reference_rate import reference_rate  # noqa: E402
from src.pose import load_camera  # noqa: E402

out = ROOT / "results/deck5/synthetic_reference_rate.json"
out.parent.mkdir(parents=True, exist_ok=True)
table = reference_rate(load_camera(ROOT / "calib/camera.yaml"))
out.write_text(json.dumps({"scope": "synthetic images, nominal target, camera of calib/camera.yaml",
                           "distances_mm": [800, 1200, 1700, 2200], "by_blur_px": table}, indent=1), encoding="utf-8")
for blur, c in table.items():
    print(f"blur {blur} px: decoded {c['decoded_only'] / c['frames']:.0%}, with seed {c['with_seed'] / c['frames']:.0%}")
