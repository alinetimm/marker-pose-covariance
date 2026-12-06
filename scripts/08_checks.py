"""Checks of the motion error, the NEES tails and the IPPE ambiguity. Writes results/checks.json.

Reads data/proc/frames/, data/proc/nees/ and results/nees.json; changes no other result.

A. Rolling shutter. The board is on the upper half of the sheet and the marker on the
   lower half, so a moving target is read at two different times.
   - Line time tau: the value that minimises the board reprojection residual after
     undoing the shutter (src.checks.estimate_line_time). Free poses from the two top
     and the two bottom board rows are also reported, but they absorb most of the shear
     as rotation and give only part of tau (tests/test_checks.py).
   - Marker: mean 2D residual of its corners against the board prediction, and the six
     error components, regressed on the image velocity (vx, vy). A term fitted on E1 is
     then subtracted in every video and the NEES of the speed model recomputed: the term
     linear in v, and the term linear in v times the row gap between marker and board.
   - Board reprojection RMS against speed (blur), before and after undoing the shutter.
B. NEES tails of the speed model, and in E5 the top frames near a detection loss.
C. Far: marker speed and, among frames above the 95% bound, the share where the other
   IPPE solution was closer to the reference.

Run: .venv/bin/python scripts/08_checks.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alvo.referencia import carregar_geometria_medida  # noqa: E402
from src.checks import (centroid_velocity, estimate_line_time, fit_line, fit_velocity_terms,  # noqa: E402
                        frames_to_nearest_loss, partial_poses, tail, undo_rolling_shutter)
from src.covariance import CHI2_6_HIGH, CHI2_6_LOW, jacobian, nees, pose_covariance, transfer_to_marker  # noqa: E402
from src.frames import corners, load, pose  # noqa: E402
from src.pose import expected_marker_pose, load_camera, marker_model, reprojection_rms  # noqa: E402

VIDEOS = ["E1", "E1_far", "E2", "E3", "E5"]
FIT_VIDEO = "E1"
TAIL_VIDEOS = ["E2", "E3", "E5", "E1_far"]
DISCOUNT_VIDEOS = ["E1", "E2", "E3", "E5", "E1_far"]
SPEED_BINS = [0, 0.3, 1, 3, 10, 1e6]       # px per 1/30 s, as in 03_nees.py
MOVING_PX_S = 30.0                         # frames used for the line time: board moving above 1 px/frame
LINE_TIME_FRAMES = 4000                    # at most, drawn with a fixed seed
NEAR_LOSS_FRAMES = 3
COMPONENTS = ["e_rot_x_deg", "e_rot_y_deg", "e_rot_z_deg", "e_t_x_mm", "e_t_y_mm", "e_t_z_mm"]
SEED = 0


def velocity_columns(df, prefix, n):
    v = centroid_velocity(corners(df, prefix, n), df.time_s.to_numpy(), df.frame.to_numpy())
    return pd.DataFrame({"frame": df.frame.to_numpy(), "vx": v[:, 0], "vy": v[:, 1]})


def rolling_shutter(df, board_points, camera, rng):
    """Line time, free partial poses and board RMS against speed for one video."""
    board = df[df.board_ok].copy()
    v = velocity_columns(df, "bc", 40).set_index("frame").loc[board.frame]
    board["vx"], board["vy"] = v.vx.to_numpy(), v.vy.to_numpy()
    board = board[np.isfinite(board.vx) & np.isfinite(board.vy)]
    points = corners(board, "bc", 40)
    guesses = [pose(r, "ref") for r in board.to_dict("records")]
    velocity = board[["vx", "vy"]].to_numpy()
    speed = np.linalg.norm(velocity, axis=1)

    moving = np.flatnonzero(speed > MOVING_PX_S)
    if len(moving) > LINE_TIME_FRAMES:
        moving = np.sort(rng.choice(moving, LINE_TIME_FRAMES, replace=False))
    line = estimate_line_time([points[i] for i in moving], velocity[moving], [guesses[i] for i in moving],
                              board_points, camera)
    line["sse_reduction"] = 1 - line["sse"] / line["sse_at_zero"]

    shifts = [partial_poses(c, board_points, R, t, camera) for c, (R, t) in zip(points, guesses)]
    valid = np.array([s is not None for s in shifts])
    shift = np.array([s["shift"] if s else [np.nan, np.nan] for s in shifts])
    d_row = np.array([s["d_row"] if s else np.nan for s in shifts])
    rot = np.array([s["rot_deg"] if s else np.nan for s in shifts])
    trans = np.array([s["trans_mm"] if s else np.nan for s in shifts])
    partial = {
        "frames": int(valid.sum()),
        # slope of shift on v * d_row is a line time in s/row; reported in us/row
        "x": _scaled(fit_line(velocity[:, 0] * d_row, shift[:, 0]), 1e6),
        "y": _scaled(fit_line(velocity[:, 1] * d_row, shift[:, 1]), 1e6),
        "shift_x_on_vx": fit_line(velocity[:, 0], shift[:, 0]), "shift_y_on_vy": fit_line(velocity[:, 1], shift[:, 1]),
        "shift_x_on_vy": fit_line(velocity[:, 1], shift[:, 0]), "shift_y_on_vx": fit_line(velocity[:, 0], shift[:, 1]),
        "rot_deg_on_abs_vy": fit_line(np.abs(velocity[:, 1]), rot),
        "rot_deg_on_abs_vx": fit_line(np.abs(velocity[:, 0]), rot),
        "trans_mm_on_abs_vy": fit_line(np.abs(velocity[:, 1]), trans),
        "median_rot_deg": float(np.nanmedian(rot)), "median_trans_mm": float(np.nanmedian(trans)),
    }

    tau = line["tau_us"] * 1e-6
    fixed_rms = []
    for c, vel, (R, t) in zip(points, velocity, guesses):
        undone = undo_rolling_shutter(c, vel, tau)
        ok, rvec, tvec = cv2.solvePnP(board_points, undone, camera.K, camera.dist, cv2.Rodrigues(R)[0],
                                      t.reshape(3, 1), useExtrinsicGuess=True)
        fixed_rms.append(reprojection_rms(board_points, undone, cv2.Rodrigues(rvec)[0], tvec.ravel(), camera))
    board["fixed_rms_px"] = fixed_rms
    board["speed_px_frame"] = speed / 30.0
    blur = {"spearman_rms_speed": float(spearmanr(board.speed_px_frame, board.ref_rms_px).statistic),
            "by_speed": {}}
    for interval, part in board.groupby(pd.cut(board.speed_px_frame, SPEED_BINS, right=False), observed=True):
        blur["by_speed"][f"{interval.left:g}-{interval.right:g}"] = {
            "frames": int(len(part)), "median_rms_px": float(part.ref_rms_px.median()),
            "median_rms_undone_px": float(part.fixed_rms_px.median())}
    return line, partial, blur


def _scaled(fit, factor):
    if "slope" not in fit:
        return fit
    return {**fit, "slope": fit["slope"] * factor, "slope_se": fit["slope_se"] * factor,
            "intercept": fit["intercept"]}


def marker_table(df, nees_table, model, camera):
    """Per-frame marker residual against the board prediction, marker velocity and errors."""
    both = df[df.board_ok & df.marker_ok].copy()
    v = velocity_columns(df, "mc", 4).set_index("frame").loc[both.frame]
    both["vx"], both["vy"] = v.vx.to_numpy(), v.vy.to_numpy()
    detected = corners(both, "mc", 4)
    board_rows = corners(both, "bc", 40)[:, :, 1].mean(axis=1)
    residual = []
    for row, seen in zip(both.to_dict("records"), detected):
        R_ref, t_ref = pose(row, "ref")
        R_exp, t_exp = expected_marker_pose(type("P", (), {"R": R_ref, "t": t_ref}), model)
        predicted = cv2.projectPoints(model.points, cv2.Rodrigues(R_exp)[0], t_exp, camera.K, camera.dist)[0]
        residual.append((seen - predicted.reshape(-1, 2)).mean(axis=0))
    residual = np.array(residual)
    both["res_x"], both["res_y"] = residual[:, 0], residual[:, 1]
    both["d_row"] = detected[:, :, 1].mean(axis=1) - board_rows
    keep = ["frame", "vx", "vy", "res_x", "res_y", "d_row", "ref_rx", "ref_ry", "ref_rz", "ref_tx", "ref_ty",
            "ref_tz", "m_rx", "m_ry", "m_rz", "m_tx", "m_ty", "m_tz"]
    return nees_table.merge(both[keep], on="frame", how="left", validate="one_to_one")


def marker_regressions(table):
    v_frame = table[["vx", "vy"]].to_numpy() / 30.0   # px per 1/30 s
    B, a, r2, n = fit_velocity_terms(table[COMPONENTS].to_numpy(), v_frame)
    return {
        # slope of residual (px) on velocity (px/s) is a time lag in s; reported in ms
        "residual_x_on_vx": _scaled(fit_line(table.vx, table.res_x), 1e3),
        "residual_y_on_vy": _scaled(fit_line(table.vy, table.res_y), 1e3),
        "residual_x_on_vy": _scaled(fit_line(table.vy, table.res_x), 1e3),
        "residual_y_on_vx": _scaled(fit_line(table.vx, table.res_y), 1e3),
        # slope on v * d_row is a line time in s/row; reported in us/row
        "tau_x": _scaled(fit_line(table.vx * table.d_row, table.res_x), 1e6),
        "tau_y": _scaled(fit_line(table.vy * table.d_row, table.res_y), 1e6),
        "median_d_row": float(table.d_row.median()),
        "errors": {"frames": n, "per_px_frame": {c: {"vx": float(B[i, 0]), "vy": float(B[i, 1]),
                                                     "intercept": float(a[i]), "r2": float(r2[i])}
                                                 for i, c in enumerate(COMPONENTS)}},
    }


def errors_rad_mm(table):
    e = table[COMPONENTS].to_numpy(float).copy()
    e[:, :3] = np.radians(e[:, :3])
    return e


def speed_nees(table, error, model, camera, board_points, board_ratio):
    """NEES of the speed model for given errors, with the covariance of 03_nees.py."""
    out = []
    for row, e in zip(table.to_dict("records"), error):
        R_ref, t_ref = pose(row, "ref")
        R_m, t_m = pose(row, "m")
        unit_marker = pose_covariance(jacobian(model.points, R_m, t_m, camera), 1.0)
        unit_reference = transfer_to_marker(pose_covariance(jacobian(board_points, R_ref, t_ref, camera), 1.0),
                                            R_ref, model.t_target)
        cov = row["sigma_speed_px"] ** 2 * (unit_marker + board_ratio ** 2 * unit_reference)
        out.append(nees(e, cov))
    return np.array(out)


def summary(values):
    values = values[np.isfinite(values)]
    return {"frames": int(len(values)), "median": float(np.median(values)), "anees": float(values.mean()),
            "inside_95": float(((values >= CHI2_6_LOW) & (values <= CHI2_6_HIGH)).mean())}


def main():
    geo = carregar_geometria_medida()
    model = marker_model(geo["objp_marcador"])
    camera = load_camera(ROOT / "calib/camera.yaml")
    board_points = np.asarray(geo["objp_tabuleiro"], float)
    speed_model = json.loads((ROOT / "results/nees.json").read_text(encoding="utf-8"))["speed_model"]
    rng = np.random.default_rng(SEED)

    frames = {name: load(name) for name in VIDEOS}
    nees_tables = {name: pd.read_parquet(ROOT / f"data/proc/nees/{name}.parquet") for name in VIDEOS}
    periods = np.concatenate([np.diff(df.time_s.to_numpy())[np.diff(df.frame.to_numpy()) == 1]
                              for df in frames.values()])
    frame_period = float(np.median(periods))
    result = {"frame_period_s": frame_period,
              "line_time_bound_us": 1e6 * frame_period / 960,  # whole frame period spent reading 960 rows
              "rolling_shutter": {}, "marker": {}, "discount": {}, "tails": {}}

    tables = {}
    for name in VIDEOS:
        line, partial, blur = rolling_shutter(frames[name], board_points, camera, rng)
        tables[name] = marker_table(frames[name], nees_tables[name], model, camera)
        result["rolling_shutter"][name] = {"line_time": line, "partial_poses": partial, "blur": blur}
        result["marker"][name] = marker_regressions(tables[name])
        print(name, f"tau {line['tau_us']:.1f} us/row (SSE -{100 * line['sse_reduction']:.1f}%),",
              f"partial x {partial['x'].get('slope', np.nan):.1f} y {partial['y'].get('slope', np.nan):.1f} us/row,",
              f"marker lag x {result['marker'][name]['residual_x_on_vx']['slope']:.2f} ms", flush=True)

    # Two discounts fitted on E1: the term linear in v (as asked), and the term linear in
    # v * d_row, the form a rolling shutter predicts. E1 was filmed with the marker above
    # the board in the image (d_row < 0) and E2, E3 and E5 with it below, so the first
    # term changes sign between them and the second does not.
    fit = tables[FIT_VIDEO]
    features = {"velocity": lambda t: t[["vx", "vy"]].to_numpy(),
                "velocity_times_rows": lambda t: t[["vx", "vy"]].to_numpy() * t[["d_row"]].to_numpy()}
    terms = {key: fit_velocity_terms(errors_rad_mm(fit), feature(fit))[0] for key, feature in features.items()}
    result["discount"]["fit_video"] = FIT_VIDEO
    for name in DISCOUNT_VIDEOS:
        table = tables[name]
        error = errors_rad_mm(table)
        before = speed_nees(table, error, model, camera, board_points, speed_model["board_ratio"])
        if not np.allclose(before, table.nees_speed.to_numpy(), rtol=1e-6):
            raise RuntimeError(f"{name}: recomputed NEES differs from data/proc/nees")
        entry = {"before": summary(before)}
        for key, feature in features.items():
            x = feature(table)
            known = np.isfinite(x).all(axis=1)
            discounted = error.copy()
            discounted[known] -= x[known] @ terms[key].T
            after = speed_nees(table, discounted, model, camera, board_points, speed_model["board_ratio"])
            entry[key] = {**summary(after), "frames_without_velocity": int((~known).sum())}
        # In-sample ceiling, not an independent check: the v * d_row term fitted on the video itself.
        x = features["velocity_times_rows"](table)
        known = np.isfinite(x).all(axis=1)
        own = fit_velocity_terms(error, x)[0]
        discounted = error.copy()
        discounted[known] -= x[known] @ own.T
        entry["own_video_ceiling"] = summary(speed_nees(table, discounted, model, camera, board_points,
                                                        speed_model["board_ratio"]))
        result["discount"][name] = entry

    for name in TAIL_VIDEOS:
        result["tails"][name] = tail(nees_tables[name].nees_speed.to_numpy())
    e5, e5_frames = nees_tables["E5"], frames["E5"]
    distance = frames_to_nearest_loss(e5.frame.to_numpy(), e5_frames.frame[~e5_frames.marker_ok].to_numpy())
    top = result["tails"]["E5"]["top_frames"]
    top_index = np.argsort(e5.nees_speed.to_numpy())[-top:]
    result["tails"]["E5"]["near_loss"] = {"within_frames": NEAR_LOSS_FRAMES,
                                          "top_near_loss": int((distance[top_index] <= NEAR_LOSS_FRAMES).sum()),
                                          "all_near_loss": float((distance <= NEAR_LOSS_FRAMES).mean())}

    far = nees_tables["E1_far"]
    high = far[far.nees_speed > CHI2_6_HIGH]
    result["far"] = {"median_speed_px_frame": float(far.speed.median()),
                     "still_share": float((far.speed < SPEED_BINS[1]).mean()),
                     "high_frames": int(len(high)), "high_second_closer": float(high.second_closer.mean()),
                     "all_second_closer": float(far.second_closer.mean())}

    (ROOT / "results/checks.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("results/checks.json written")


if __name__ == "__main__":
    main()
