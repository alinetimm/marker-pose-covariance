"""Task 1.1: error and NEES of every recording under the five cross-validation calibrations.

Each fold gives its own camera, board shape and marker placement. The noise models keep
the published parameters ("published") or are fitted again on E1 ("refit").
Writes results/rev1/calibration.json
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.covariance import fit_speed_sigma  # noqa: E402
from src.rev1.core import *  # noqa: E402,F403
from src.rev1.photos import fit_camera, folds, load_photos  # noqa: E402
from calib.calibrate import reprojection_rms as photo_rms, solve_board_poses  # noqa: E402


def evaluate(base, setup, sig, published, pool):
    solved = {n: {**b, **solve_frames(b["mc"], b["bc"], setup, pool)} for n, b in base.items()}
    e1, g = solved["E1"], sig["mjpg"]
    fixed = nees_batch(e1["e"], model_cov(e1, g["sigma_marker_px"], g["sigma_board_px"]))
    factor = float(np.sqrt(np.median(fixed) / CHI2_6_MEDIAN))
    s0, c = fit_speed_sigma(fixed, e1["speed"], g["sigma_marker_px"], SPEED_BINS)
    models = {"published": published, "refit": (factor, s0, c)}
    out = {"models": {"factor": factor, "base_px": s0, "gain": c}, "videos": {}}
    for n, b in solved.items():
        q = sig[VIDEOS[n]]
        row = {"rot_deg": np.median(rot_deg(b["e"])), "trans_mm": np.median(trans_mm(b["e"])),
               "fixed": summary(nees_batch(b["e"], model_cov(b, q["sigma_marker_px"], q["sigma_board_px"])))}
        for tag, (f, s, k) in models.items():
            v = sigma_at_speed(b["speed"], s, k)
            row[f"effective_{tag}"] = summary(nees_batch(b["e"], model_cov(b, f * g["sigma_marker_px"], f * g["sigma_board_px"])))
            row[f"speed_{tag}"] = summary(nees_batch(b["e"], model_cov(b, v, v * g["sigma_board_px"] / g["sigma_marker_px"])))
        out["videos"][n] = row
    return out, solved


def main():
    photos, base, sig = load_photos(), {n: load_base(n) for n in VIDEOS}, published_sigmas()
    M = json.loads((OUT / "base.json").read_text())["models"]
    published = (M["factor"], M["speed"]["base_px"], M["speed"]["gain"])
    result, errors, poses = {"folds": []}, {n: [] for n in VIDEOS}, {n: [] for n in VIDEOS}
    with ProcessPoolExecutor(WORKERS) as pool:
        for train, test in folds(photos):
            fit = fit_camera(train)
            cam = fit["camera"]
            test = [dict(p) for p in test]
            solve_board_poses(test, fit["shape"], cam.K, cam.dist)
            entry, solved = evaluate(base, (fit["shape"], marker_model(fit["marker"]), cam), sig, published, pool)
            entry.update(held_out_rms_px=photo_rms(test, fit["shape"], cam.K, cam.dist), K=cam.K.tolist(), dist=cam.dist.tolist(),
                         shape=fit["shape"].tolist(), marker=fit["marker"].tolist())
            result["folds"].append(entry)
            for n, b in solved.items():
                errors[n].append(b["e"])
                poses[n].append(np.concatenate([b["t"], b["tb"] + np.einsum("nij,j->ni", b["Rb"], marker_model(fit["marker"]).t_target)], axis=1))
    result["range"] = {}
    for n in VIDEOS:
        rows = [f["videos"][n] for f in result["folds"]]
        r = {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in ("rot_deg", "trans_mm")}
        for k in ("fixed", "effective_published", "speed_published", "effective_refit", "speed_refit"):
            r[k] = [min(x[k]["median"] for x in rows), max(x[k]["median"] for x in rows)]
            r[k + "_inside"] = [min(x[k]["inside_95"] for x in rows), max(x[k]["inside_95"] for x in rows)]
        # how much of the calibration change is common to marker and board
        p, e = np.array(poses[n]), np.array(errors[n])
        r["marker_position_sd_mm"] = np.median(np.linalg.norm(p[:, :, :3].std(0), axis=1))
        r["relative_position_sd_mm"] = np.median(np.linalg.norm(e[:, :, 3:].std(0), axis=1))
        result["range"][n] = r
        print(NAMES[n], {k: np.round(v, 3 if "sd" in k else 2).tolist() for k, v in r.items()})
    print("held-out", [round(f["held_out_rms_px"], 3) for f in result["folds"]], "factor", [round(f["models"]["factor"], 2) for f in result["folds"]])
    write_json(OUT / "calibration.json", result)


if __name__ == "__main__":
    main()
