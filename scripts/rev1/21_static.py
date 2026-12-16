"""Task 1.2: where the static error of the marker comes from.

A. Fair pseudo-marker: 4 board corners left out of the calibration and placed by
   triangulation, like the marker corners, then tested against the other 36.
B. Marker edges fitted after undistortion, in the videos and in the calibration photos.
C. Mean error of each still pose of E1 in the marker frame, against distance and position.
D. Covariance of the marker placement, from a bootstrap over the photos, added to Sigma_e.

Writes results/rev1/static.json and results/rev1/static_poses.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.rev1.core import *  # noqa: E402,F403
from src.rev1.photos import FOLDER, fit_camera, load_photos, triangulate  # noqa: E402
from src.geometry import log_so3  # noqa: E402

SQUARES = {"left (as in the paper)": [0, 4, 36, 32], "second column": [1, 5, 37, 33], "third column": [2, 6, 38, 34]}
BOOT = 500


def script(name):
    spec = importlib.util.spec_from_file_location(name[:2], ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


edges11 = script("rev1/11_edges.py")


def inflation(nees):
    return float(np.sqrt(np.median(nees) / CHI2_6_MEDIAN))


def undistorted_photo(job):
    name, corners_, camera = job
    if corners_ is None:
        return None
    gray = cv2.imread(str(FOLDER / name), cv2.IMREAD_GRAYSCALE)
    sub = edges11.find(edges11.detector(edges11.carregar_geometria(), cv2.aruco.CORNER_REFINE_SUBPIX), gray,
                       edges11.carregar_geometria()["marcador"]["id"])
    r = edges11.refine(gray.astype(np.float32), sub, camera)
    return None if r is None else r[:2]


def placement_jitter(points, reference):
    """Pose change (dtheta, dt) of the marker frame when its triangulated corners move."""
    m = marker_model(points)
    return np.concatenate([log_so3(m.R_target @ reference.R_target.T), m.t_target - reference.t_target])


def main():
    photos, sig, setup = load_photos(), published_sigmas(), measured_setup()
    board_points, model, camera = setup
    base = {n: load_base(n) for n in VIDEOS}
    result = {}

    with ProcessPoolExecutor(WORKERS) as pool:
        # A. pseudo-marker
        result["pseudo_marker"] = {}
        for label, ids in SQUARES.items():
            ids = np.array(ids)
            rest = np.setdiff1d(np.arange(40), ids)
            fit = fit_camera(photos, rest)
            observed = np.array([p["corners"][ids].reshape(-1, 2) for p in photos])
            corners3d = triangulate(fit["frames"], observed, fit["camera"])
            seen = [cv2.projectPoints(corners3d, f["rvec"], f["tvec"], fit["camera"].K, fit["camera"].dist)[0].reshape(-1, 2)
                    for f in fit["frames"]]
            entry = {"photo_rms_px": float(np.sqrt(((np.array(seen) - observed) ** 2).sum(2).mean()))}
            for n in ("E1", "E2", "E3"):
                s = sig[VIDEOS[n]]["sigma_board_px"]
                mc, bc = base[n]["bc"][:, ids], base[n]["bc"][:, rest]
                shared = solve_frames(mc, bc, (board_points[rest], marker_model(board_points[ids]), camera), pool)
                fair = solve_frames(mc, bc, (fit["shape"], marker_model(corners3d), fit["camera"]), pool)
                entry[n] = {}
                for tag, b in (("shared_shape", shared), ("fair", fair)):
                    v = nees_batch(b["e"], model_cov(b, s, s))
                    entry[n][tag] = {"median_nees": np.median(v), "inflation": inflation(v),
                                     "rot_deg": np.median(rot_deg(b["e"])), "trans_mm": np.median(trans_mm(b["e"]))}
            result["pseudo_marker"][label] = entry
            print(label, "photo rms", round(entry["photo_rms_px"], 3),
                  {n: {t: (round(x["median_nees"], 1), round(x["inflation"], 2)) for t, x in entry[n].items()} for n in ("E1", "E2", "E3")})
        marker = {}
        for n, b in base.items():
            g = sig[VIDEOS[n]]
            marker[n] = inflation(nees_batch(b["e"], model_cov(b, g["sigma_marker_px"], g["sigma_board_px"])))
        result["marker_inflation"] = marker
        seen = [f for f in fit_camera(photos)["frames"] if f["marker"] is not None]
        print("marker inflation", {NAMES[n]: round(v, 2) for n, v in marker.items()}, "marker photos", len(seen))

        # B. lines fitted after undistortion
        pairs = list(pool.map(undistorted_photo, [(f["name"], f["marker"], camera) for f in seen]))
        kept = [(f, p) for f, p in zip(seen, pairs) if p is not None]
        control = triangulate([f for f, _ in kept], np.array([p[0] for _, p in kept]), camera)
        straight = triangulate([f for f, _ in kept], np.array([p[1] for _, p in kept]), camera)
        result["undistort_then_fit"] = {"photos": len(kept), "placement_shift_mm": np.linalg.norm(straight - control, axis=1).tolist(),
                                        "control_vs_published_mm": np.abs(control - (model.points @ model.R_target.T + model.t_target)).max()}
        for n, b in base.items():
            g = sig[VIDEOS[n]]
            with np.load(PROC / "rev1" / f"{n}_edges.npz") as x:
                at = np.searchsorted(x["frame"], b["frame"])
                variants = {"distorted": (x["edges"][at], control), "undistorted": (x["undist"][at], straight)}
            entry = {}
            for tag, (mc, points) in variants.items():
                m = marker_model(points)
                r = solve_frames(mc, b["bc"], (board_points, m, camera), pool)
                expected = np.array([cv2.projectPoints(m.points, cv2.Rodrigues(R @ m.R_target)[0], R @ m.t_target + t, camera.K,
                                                       camera.dist)[0].reshape(-1, 2) for R, t in zip(b["Rb"], b["tb"])])
                step = np.diff(mc - expected, axis=0)[np.diff(b["frame"]) == 1]
                v = nees_batch(r["e"], model_cov(r, g["sigma_marker_px"], g["sigma_board_px"]))
                entry[tag] = {"noise_px": 1.4826 * np.median(np.abs(step)) / np.sqrt(2), "median_nees": np.median(v),
                              "rot_deg": np.median(rot_deg(r["e"])), "trans_mm": np.median(trans_mm(r["e"])),
                              "four_corner_rms_px": np.median(r["rms"])}
            result["undistort_then_fit"][n] = entry
            print(NAMES[n], {t: {k: round(float(x), 3) for k, x in e.items()} for t, e in entry.items()})

    # C. error per still pose
    b, df = base["E1"], raw_frames("E1")
    g, at = sig["mjpg"], {f: i for i, f in enumerate(b["frame"])}
    rows = []
    for a, z in script("02_measure_sigma.py").still_stretches(df):
        i = np.array([at[f] for f in df.frame.iloc[a:z + 1]])
        local = np.concatenate([np.einsum("nji,nj->ni", b["R"][i], b["e"][i, :3]) * 180 / np.pi,
                                np.einsum("nji,nj->ni", b["R"][i], b["e"][i, 3:])], axis=1)
        centre = b["mc"][i].mean((0, 1))
        rows.append([len(i), b["distance"][i].mean(), b["tilt"][i].mean(), *centre,
                     np.linalg.norm(centre - [camera.K[0, 2], camera.K[1, 2]]), *local.mean(0),
                     np.median(np.linalg.norm(np.diff(
                                                      np.concatenate([b["mc"][i], b["mc"][i][:, :1]], axis=1), axis=1), axis=2))])
    head = ["frames", "distance_mm", "tilt_deg", "u_px", "v_px", "radius_px", "rx_deg", "ry_deg", "rz_deg", "tx_mm", "ty_mm", "tz_mm", "side_px"]
    table = pd.DataFrame(rows, columns=head)
    table.to_csv(OUT / "static_poses.csv", index=False, float_format="%.3f")
    parts = head[6:12]
    mean, sd = table[parts].mean(), table[parts].std()
    result["still_poses"] = {
        "n": len(table), "mean": mean.to_dict(), "sd": sd.to_dict(),
        "constant_share_rot": float((mean[:3] ** 2).sum() / (table[parts[:3]] ** 2).mean().sum()),
        "constant_share_trans": float((mean[3:] ** 2).sum() / (table[parts[3:]] ** 2).mean().sum()),
        "spearman": {k: {c: list(map(float, spearmanr(table[c], np.linalg.norm(table[p], axis=1)))) for c in
                         ("distance_mm", "radius_px", "tilt_deg")} for k, p in (("rot", parts[:3]), ("trans", parts[3:]))}}
    print("still poses mean", mean.round(2).to_dict(), "sd", sd.round(2).to_dict(), "constant share rot/trans",
          round(result["still_poses"]["constant_share_rot"], 2), round(result["still_poses"]["constant_share_trans"], 2))
    print({k: {c: np.round(v, 3).tolist() for c, v in d.items()} for k, d in result["still_poses"]["spearman"].items()})

    # D. placement covariance
    rng, observed = np.random.default_rng(0), np.array([f["marker"].reshape(-1, 2) for f in seen])
    full = triangulate(seen, observed, camera)
    ref = marker_model(full)
    jitter = np.array([placement_jitter(triangulate([seen[i] for i in pick], observed[pick], camera), ref)
                       for pick in rng.integers(0, len(seen), (BOOT, len(seen)))])
    P = np.cov(jitter.T)
    result["placement"] = {"photos": len(seen), "sd_rot_deg": np.degrees(np.sqrt(np.diag(P)[:3])).tolist(),
                           "sd_trans_mm": np.sqrt(np.diag(P)[3:]).tolist(), "covariance": P.tolist()}
    print("placement sd deg", np.degrees(np.sqrt(np.diag(P)[:3])).round(3), "mm", np.sqrt(np.diag(P)[3:]).round(3))
    for n, b in base.items():
        g, T = sig[VIDEOS[n]], np.zeros((len(b["e"]), 6, 6))
        T[:, :3, :3] = T[:, 3:, 3:] = b["Rb"]
        cov = model_cov(b, g["sigma_marker_px"], g["sigma_board_px"])
        before, after = summary(nees_batch(b["e"], cov)), summary(nees_batch(b["e"], cov + T @ P @ np.swapaxes(T, 1, 2)))
        result["placement"][n] = {"fixed": before, "fixed_with_placement": after}
        print(NAMES[n], "fixed", round(before["median"], 1), "with placement", round(after["median"], 1), "inside", round(after["inside_95"], 2))
    write_json(OUT / "static.json", result)


if __name__ == "__main__":
    main()
