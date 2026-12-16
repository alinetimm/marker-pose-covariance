"""Least-squares poses (IPPE + LM), the published noise models and Table I.

Reads data/proc/frames/ (scripts/01_process_frames.py) and results/sigma.json. Writes the
per-frame arrays to data/proc/rev1/ and the fitted models to results/rev1/base.json.

Run: python scripts/rev1/10_base.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.covariance import fit_speed_sigma, sigma_at_speed  # noqa: E402
from src.rev1.core import *  # noqa: E402,F403


def main():
    setup = measured_setup()
    sigmas = published_sigmas()
    (PROC / "rev1").mkdir(parents=True, exist_ok=True)
    base = {}
    for name in VIDEOS:
        df = raw_frames(name)
        marked = df[df.marker_ok]
        df.loc[marked.index, "speed"] = marker_speed(marked)
        both = df[df.board_ok & df.marker_ok]
        mc, bc = corners(both, "mc", 4), corners(both, "bc", 40)
        b = solve_frames(mc, bc, setup)
        b.update(frame=both.frame.to_numpy(), time_s=both.time_s.to_numpy(), speed=both.speed.to_numpy(),
                 tilt=both.tilt_deg.to_numpy(), distance=both.distance_mm.to_numpy(), mc=mc, bc=bc)
        np.savez(PROC / "rev1" / f"{name}.npz", **b)
        base[name] = b

    fit = sigmas["mjpg"]
    sm, sb = fit["sigma_marker_px"], fit["sigma_board_px"]
    ratio = sb / sm
    fixed = nees_batch(base["E1"]["e"], model_cov(base["E1"], sm, sb))
    factor = float(np.sqrt(np.median(fixed) / CHI2_6_MEDIAN))
    s0, gain = fit_speed_sigma(fixed, base["E1"]["speed"], sm, SPEED_BINS)
    models = {"sigma": {g: {k: sigmas[g][k] for k in ("sigma_marker_px", "sigma_board_px")} for g in ("mjpg", "vp8")},
              "factor": factor, "effective": {"marker_px": factor * sm, "board_px": factor * sb},
              "speed": {"base_px": s0, "gain": gain}, "board_ratio": ratio}
    result = {"models": models, "videos": {}}
    for name, b in base.items():
        g = sigmas[VIDEOS[name]]
        ms, bs = g["sigma_marker_px"], g["sigma_board_px"]
        residual = np.maximum(np.sqrt(4 * b["rms"] ** 2 / 2), 1e-6)
        speed = sigma_at_speed(b["speed"], s0, gain)
        values = {"fixed": nees_batch(b["e"], model_cov(b, ms, bs)),
                  "residual": nees_batch(b["e"], model_cov(b, residual, bs)),
                  "effective": nees_batch(b["e"], model_cov(b, factor * sm, factor * sb)),
                  "speed": nees_batch(b["e"], model_cov(b, speed, ratio * speed))}
        np.savez(PROC / "rev1" / f"{name}_nees.npz", **values)
        result["videos"][name] = {"rot_deg": np.median(rot_deg(b["e"])), "trans_mm": np.median(trans_mm(b["e"])),
                                  **{k: summary(v) for k, v in values.items()}}
        print(name, {k: round(summary(v)["median"], 2) for k, v in values.items()},
              round(summary(values["speed"])["anees"], 1), round(summary(values["speed"])["inside_95"], 3))
    print(models)
    write_json(OUT / "base.json", result)


if __name__ == "__main__":
    main()
