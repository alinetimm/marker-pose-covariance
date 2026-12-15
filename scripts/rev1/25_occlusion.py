"""Task 1.8: pose during occlusion, usable time, growth of the covariance, partial cover.

Same windows and trackers as scripts/04_occlusion.py, with the two steps the paper
describes and that script lacks: a 13 px margin between the ring points and the painted
cover, and Levenberg-Marquardt after IPPE. "Usable" means the pose is tracked and its
error stays below both limits; the limit of decision D2 is 15 deg and 20 mm.

Writes results/rev1/occlusion.json, survival.csv and data/proc/rev1/occlusion.parquet
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import occlusion as occ  # noqa: E402
from src.geometry import geodesic_rad, log_so3  # noqa: E402
from src.pose import Pose  # noqa: E402
from src.rev1.core import *  # noqa: E402,F403

MARGIN_PX = 13
LIMITS = {"15 deg, 20 mm (D2)": (15.0, 20.0), "1 deg, 5 mm (provisional)": (1.0, 5.0), "2 deg, 10 mm (provisional)": (2.0, 10.0)}
K_BINS = [0, 5, 15, 30, 60, 1000]
MODEL = "speed, likelihood"      # D1


def ring_mask(shape, R, t, model, board_points, camera):
    mask = occ.ring_mask(shape, R, t, model, board_points, camera)
    half, cover = np.abs(model.points[:, :2]).max() * occ.COVER_SCALE, np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(cover, occ._project_rect(-half, half, -half, half, R, t, camera), 255)
    mask[cv2.dilate(cover, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MARGIN_PX + 1,) * 2)) > 0] = 0
    return mask


def pose_near(tracked, model, camera, R_last):
    p = occ.pose_near(tracked, model, camera, R_last)
    if p is None:
        return None
    R, t = refine_lm(model.points, np.asarray(tracked).reshape(4, 2), p.R, p.t, camera)
    return Pose(R, t, p.rms_px)


def load_refined(name):
    """Frames with the marker pose of the paper (IPPE + LM), also where the board is missing."""
    _, model, camera = measured_setup()
    d = raw_frames(name)
    mc = corners(d, "mc", 4)
    for i in np.flatnonzero(d.marker_ok):
        first, *others = marker_poses(mc[i].reshape(-1, 1, 2), model, camera)
        R, t = refine_lm(model.points, mc[i], first.R, first.t, camera)
        rms, r = reprojection_rms(model.points, mc[i], R, t, camera), log_so3(R)
        for j, axis in enumerate("xyz"):
            d.loc[i, f"m_r{axis}"], d.loc[i, f"m_t{axis}"] = r[j], t[j]
        d.loc[i, ["m_rms_px", "ippe_ratio"]] = rms, others[0].rms_px / max(rms, 1e-9) if others else np.nan
    return d


def script04():
    spec = importlib.util.spec_from_file_location("occ04", ROOT / "scripts/04_occlusion.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.ring_mask, m.pose_near = ring_mask, pose_near
    return m


def windows(s04, name, table, n_frames):
    if name != "E5":
        for length in s04.WINDOWS:
            start = s04.FIRST_FRAME
            while start + length < n_frames:
                if table.loc[start - 1, "marker_ok"]:
                    yield start, length, True
                start += length + s04.GAP_FRAMES
        return
    missing, start = (~table.marker_ok).to_numpy(), 1
    while start < len(missing):
        stop = start
        if missing[start] and not missing[start - 1]:
            while stop + 1 < len(missing) and missing[stop + 1]:
                stop += 1
            if stop - start + 1 >= s04.MIN_REAL_FRAMES:
                yield start, min(stop - start + 1, s04.MAX_REAL_FRAMES), False
        start = stop + 1


def growth(k, e, var, power):
    """Diagonal Q of var(e_k) = base + k^power Q, by the estimator of src.occlusion.fit_growth."""
    x, y = [], []
    for a, z in zip(K_BINS[:-1], K_BINS[1:]):
        m = (k > a) & (k <= z)
        if m.sum() >= 10:
            x.append(np.median(k[m]) ** power)
            y.append(np.median(e[m] ** 2, axis=0) / 0.4549 - np.median(var[m], axis=0))
    x, y = np.array(x)[:, None], np.array(y)
    return np.maximum((x * y).sum(0) / (x ** 2).sum(), 0)


def survival(ok_by_window, horizon=60):
    """Kaplan-Meier share of windows whose pose has been usable in every frame so far."""
    share, curve = 1.0, []
    ends = [(next((i + 1 for i, ok in enumerate(w) if not ok), None), len(w)) for w in ok_by_window]
    for k in range(1, horizon + 1):
        at_risk = sum((e or n) >= k for e, n in ends)
        failed = sum(e == k for e, _ in ends)
        if at_risk == 0:
            break
        share *= 1 - failed / at_risk
        curve.append(share)
    return curve


def partial_window(frames, table, start, length, covered, context):
    """Cover some corners only: does the detector fail, and can the visible corners carry the pose?"""
    from alvo.referencia import carregar_geometria, cantos_marcador
    board_points, model, camera = context
    geo = carregar_geometria()
    anchor = occ.trusted_anchor(table.iloc[max(0, start - 12):start].to_dict("index"), start)
    row = table.loc[anchor]
    points = np.array([[row[f"mc{i}_x"], row[f"mc{i}_y"]] for i in range(4)], np.float32).reshape(-1, 1, 2)
    R, t = cv2.Rodrigues(row[["m_rx", "m_ry", "m_rz"]].to_numpy(float))[0], row[["m_tx", "m_ty", "m_tz"]].to_numpy(float)
    previous, good, out = frames[anchor], np.ones(4, bool), []
    for frame in range(anchor + 1, min(start + length, len(frames))):
        image, r, k = frames[frame], table.loc[frame], frame - start + 1
        detected = False
        if k >= 1:
            if not r.board_ok:
                previous = image
                continue
            Rb, tb = cv2.Rodrigues(r[["ref_rx", "ref_ry", "ref_rz"]].to_numpy(float))[0], r[["ref_tx", "ref_ty", "ref_tz"]].to_numpy(float)
            Re, te = Rb @ model.R_target, Rb @ model.t_target + tb
            h, image = 0.3 * np.abs(model.points[:, 0]).max() * 2, image.copy()
            for c in covered:
                x, y = model.points[c, :2]
                cv2.fillConvexPoly(image, occ._project_rect(x - h, x + h, y - h, y + h, Re, te, camera), 128)
            detected = cantos_marcador(image, geo) is not None
        moved, ok = occ._forward_backward(previous, image, points)
        step = np.linalg.norm(moved - points, axis=2).ravel()
        ok &= np.abs(step - np.median(step[good])) < 3 if good.any() else False
        points, good, previous = moved, good & ok, image
        n, usable = int(good.sum()), False
        if n >= 3:
            ids = np.flatnonzero(good)[:4]
            if n == 4:
                p = pose_near(points, model, camera, R)
                R, t = p.R, p.t
                usable = True
            else:
                count, rs, ts = cv2.solveP3P(model.points[ids], points[ids].astype(float), camera.K, camera.dist, cv2.SOLVEPNP_AP3P)
                if count:
                    options = [(cv2.Rodrigues(a)[0], b.ravel()) for a, b in zip(rs, ts)]
                    R, t = min(options, key=lambda q: geodesic_rad(q[0], R))
                    usable = True
        if k >= 1:
            e = pose_error(R, t, Re, te)
            out.append({"k": k, "detected": detected, "tracked": usable, "corners": n, "start": start, "length": length,
                        "covered": len(covered), "rot_deg": np.degrees(np.linalg.norm(e[:3])) if usable else np.nan,
                        "trans_mm": np.linalg.norm(e[3:]) if usable else np.nan})
    return out


def follow(job):
    """All windows of one recording."""
    name, speed_model = job
    cv2.setNumThreads(1)
    s04, setup = script04(), measured_setup()
    table = load_refined(name).set_index("frame", drop=False)
    frames = s04.read_gray(ROOT / f"data/raw/{name}.webm")
    records, partial, anchors = [], [], []
    for i, (start, length, painted) in enumerate(windows(s04, name, table, len(frames))):
        row = table.loc[occ.trusted_anchor(table.iloc[max(0, start - 12):start].to_dict("index"), start)]
        anchors.append(bool(row.marker_ok and row.ippe_ratio >= 5 and row.m_rms_px <= 0.5))
        for r in s04.run_window(frames, table, start, length, painted, (*setup, speed_model)):
            records.append({**r, "video": name, "window": i, "length": length})
        if painted and length == 30:
            for covered in ((0,), (0, 1)):
                partial += [{**r, "video": name} for r in partial_window(frames, table, start, length, covered, setup)]
    return records, partial, anchors


def main():
    parameters = json.loads((OUT / "models.json").read_text())["parameters"][MODEL]
    ratio = json.loads((OUT / "base.json").read_text())["models"]["board_ratio"]
    speed_model = {"base_px": parameters["s0"], "gain": parameters["c"], "board_ratio": ratio}
    with ProcessPoolExecutor(3) as pool:
        parts = list(pool.map(follow, [(n, speed_model) for n in ("E2", "E3", "E5")]))
    df = pd.DataFrame([r for p in parts for r in p[0]])
    df["set"] = np.where((df.video == "E2") & (df.window % 2 == 0), "fit", np.where(df.video == "E2", "E2_test", df.video))
    found = ~df.lost
    e, cov = np.full((len(df), 6), np.nan), np.full((len(df), 6, 6), np.nan)
    e[found], cov[found] = np.array(df.e[found].tolist()), np.array(df["cov"][found].tolist())
    df["rot_deg"], df["trans_mm"], k = rot_deg(e), trans_mm(e), df.k.to_numpy()
    result = {"noise_model": MODEL, "anchors": {n: [int(sum(p[2])), len(p[2])] for n, p in zip(("E2", "E3", "E5"), parts)}, "methods": {}}
    for method in ("hold", "corners", "ring"):
        here = (df.method == method).to_numpy() & found.to_numpy()
        fit, entry = here & (df.set == "fit").to_numpy(), {}
        for power in (1, 2):
            Q = growth(k[fit], e[fit], np.einsum("nii->ni", cov[fit]), power)
            v = np.full(len(df), np.nan)
            v[here] = nees_batch(e[here], cov[here] + (k[here] ** power)[:, None, None] * np.diag(Q))
            df.loc[here, f"nees_k{power}"] = v[here]
        for name in ("E2_test", "E3", "E5"):
            part = df[(df.method == method) & (df.set == name)]
            rows = {"all": part, **{f"{a + 1}-{z}": part[(part.k > a) & (part.k <= z)] for a, z in zip(K_BINS[:-1], K_BINS[1:])}}
            entry[name] = {key: {"frames": len(q), "lost": q.lost.mean(), "rot_deg": q.rot_deg.median(), "trans_mm": q.trans_mm.median(),
                                 "rot95_deg": q.rot_deg.quantile(0.95), "trans95_mm": q.trans_mm.quantile(0.95),
                                 "k": summary(q.nees_k1.to_numpy()) if q.nees_k1.notna().any() else None,
                                 "k2": summary(q.nees_k2.to_numpy()) if q.nees_k2.notna().any() else None}
                           for key, q in rows.items() if len(q) >= 10}
        result["methods"][method] = entry
    curves, result["usable_frames"] = [], {}
    for label, (deg, mm) in LIMITS.items():
        ok = ~df.lost & (df.rot_deg <= deg) & (df.trans_mm <= mm)
        for method in ("hold", "ring"):
            for group, sets in (("E2 and E3", ("E2_test", "E3")), ("E5", ("E5",))):
                m = (df.method == method) & df.set.isin(sets)
                curve = survival([ok[i].tolist() for i in df[m].groupby(["video", "window"]).groups.values()], 60 if group != "E5" else 150)
                half = next((i for i, s in enumerate(curve) if s < 0.5), None)
                result["usable_frames"][f"{label} | {method} | {group}"] = {"median_frames": half, "at_5": curve[4], "at_15": curve[14] if len(curve) > 14 else None,
                                                                           "at_30": curve[29] if len(curve) > 29 else None}
                curves += [{"limits": label, "method": method, "group": group, "k": i + 1, "survival": s} for i, s in enumerate(curve)]
    pd.DataFrame(curves).to_csv(OUT / "survival.csv", index=False, float_format="%.4f")
    p = pd.DataFrame([r for q in parts for r in q[1]])
    result["partial"] = {f"{v} covered {c}": {"frames": len(q), "detected": q.detected.mean(), "tracked": q.tracked.mean(), "rot_deg": q.rot_deg.median(),
                         "trans_mm": q.trans_mm.median(), "corners": q.corners.mean(), "tracked_first_5": q.tracked[q.k <= 5].mean(),
                         "rot_first_5": q.rot_deg[q.k <= 5].median()} for (v, c), q in p.groupby(["video", "covered"])}
    write_json(OUT / "occlusion.json", result)
    df.drop(columns=["e", "cov"]).to_parquet(PROC / "rev1/occlusion.parquet", index=False)
    print("verified anchors", result["anchors"])
    for m, d in result["methods"].items():
        for s, q in d.items():
            print(m, s, {key: (f"{x['lost']:.2f}", f"{x['rot_deg']:.2f}", f"{x['trans_mm']:.1f}",
                               *(f"{x[g]['median']:.1f}/{x[g]['inside_95']:.2f}" for g in ("k", "k2") if x[g])) for key, x in q.items()})
    print(*result["usable_frames"].items(), sep="\n")
    print(*[(a, {x: round(float(y), 2) for x, y in b.items()}) for a, b in result["partial"].items()], sep="\n")


if __name__ == "__main__":
    main()
