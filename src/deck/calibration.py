"""Calibration of the camera and of the real shape of the deck target, from photos.

The old target was measured with cv2.calibrateCameraRO, which needs every corner in every
photo. A ChArUco gives whatever corners it decoded, so this module runs its own bundle
adjustment over camera (fx, fy, cx, cy, k1, k2), photo poses and 3D reference corners.
The 20 deck corners do not enter the fit: they are the intersection of their rays, as the
marker corners of the old target were.

Photos leave position, orientation and scale of the target free. Scale comes from the
distances inside each sheet, never across the seam, so an open seam is not mistaken for
a larger target. Position and orientation come from a rigid fit to the drawing.

The photos must include the target turned by about 90 degrees in the image. If its long
side always follows the image rows, a wrong fx looks like a target stretched along x, and
the seam is stretched with it: in synthetic photos the seam error falls from as much as
0.36 mm to at most 0.03 mm when the target is also turned.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.deck.detect import MarkerDetector, marker_gap_share, refine_x_corners, square_sides
from src.deck.target import HAS_SEAM, MAX_ASSEMBLY_MM, NOMINAL, ROOT, assembly_error_mm, load_target
from src.geometry import log_so3
from src.pose import solve_in_front

MIN_REFERENCE = 12            # reference corners for a photo to be used
MIN_PHOTOS = 15
MIN_VIEWS = 8                 # photos for a reference corner or a deck marker to be measured
PRIOR_MM = 50.0               # weak pull to the drawing: only fixes the free position and scale
OUTLIER_PX = 2.0              # a deck marker this far from its own measured corners is dropped (hand, glare)
CORNER_OUTLIER = 5.0          # a reference corner beyond this many robust sigmas is dropped, once
MIN_TURNED = 0.2              # share of photos with the long side closer to the image columns
FOLDS, SEED = 5, 0
RMS_STOP_PX, SEAM_STOP_MM = 0.3, 1.0
SUFFIXES = {".png", ".jpg", ".jpeg"}


def detect_photo(path):
    cv2.setNumThreads(1)
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"Could not read {path}")
    return detect_image(gray, Path(path).name)


def detect_image(gray, name="", target=None):
    target = target or load_target()
    cc, ci, _, _ = cv2.aruco.CharucoDetector(target.board).detectBoard(gray)
    index = {int(i): k for k, i in enumerate(target.ref_ids)}
    found = [] if ci is None else [(index[int(i)], c) for c, i in zip(cc.reshape(-1, 2), ci.ravel()) if int(i) in index]
    k, uv = np.array([k for k, _ in found], int), np.array([c for _, c in found], float).reshape(-1, 2)
    sides = square_sides(target.ref_points[k], uv, target.geo["referencia"]["casa_mm"]) if len(k) >= 6 else None
    if sides is not None:
        uv = refine_x_corners(gray, uv, sides, marker_gap_share(target.geo))
    wrong = len(k) >= MIN_REFERENCE and assembly_error_mm(target.ref_points[k], uv) > MAX_ASSEMBLY_MM
    return {"name": name, "size": gray.shape[::-1], "k": k, "uv": uv, "misassembled": bool(wrong),
            "markers": {i: c for i, (c, refined) in MarkerDetector(target)(gray).items() if refined}}


N_CAMERA = 7                        # fx, fy, cx, cy, k1, k2, k3
CAMERA_COLUMNS = [6, 7, 8, 9, 10, 11, 14]       # of the Jacobian of cv2.projectPoints


def _camera(p):
    """k3 matters in the image corners of this lens: without it, held-out corners beyond 650 px
    from the centre were 2 to 10 px off, and 0.5 px with it. Tangential terms gave no gain."""
    return np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]]), np.array([p[4], p[5], 0, 0, p[6]])


def _residuals(photos, p, poses, points):
    K, dist = _camera(p)
    return [cv2.projectPoints(points[f["k"]], poses[i, :3], poses[i, 3:], K, dist)[0].reshape(-1, 2) - f["uv"]
            for i, f in enumerate(photos)]


def bundle_adjust(photos, nominal, iterations=60):
    """Least squares over camera, poses and points. Returns (p, poses, points, rms)."""
    size = photos[0]["size"]
    obj = [nominal[f["k"]].astype(np.float32) for f in photos]
    img = [f["uv"].astype(np.float32).reshape(-1, 1, 2) for f in photos]
    cv2.setNumThreads(1)          # threads change the order of the sums, and so the last digits
    _, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None,
                                                   flags=cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST)
    p = np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2], *dist.ravel()[:2], 0.0])
    poses = np.hstack([np.array(rvecs).reshape(-1, 3), np.array(tvecs).reshape(-1, 3)])
    points = nominal.copy()
    c = N_CAMERA
    n_shared = c + points.size

    def cost(p, poses, points):
        return sum((r ** 2).sum() for r in _residuals(photos, p, poses, points)) + \
            (((points - nominal) / PRIOR_MM) ** 2).sum()

    current, damping = cost(p, poses, points), 1e-4
    for _ in range(iterations):
        K, dist = _camera(p)
        H, g = np.zeros((n_shared, n_shared)), np.zeros(n_shared)
        H[c:, c:] += np.eye(points.size) / PRIOR_MM ** 2
        g[c:] += (points - nominal).ravel() / PRIOR_MM ** 2
        blocks = []
        for i, f in enumerate(photos):
            proj, jac = cv2.projectPoints(points[f["k"]], poses[i, :3], poses[i, 3:], K, dist)
            r = (proj.reshape(-1, 2) - f["uv"]).ravel()
            A = jac[:, :6]
            B = np.zeros((len(r), n_shared))
            B[:, :c] = jac[:, CAMERA_COLUMNS]
            dP = jac[:, 3:6] @ cv2.Rodrigues(poses[i, :3])[0]
            for row, k in enumerate(f["k"]):
                B[2 * row:2 * row + 2, c + 3 * k:c + 3 + 3 * k] = dP[2 * row:2 * row + 2]
            H += B.T @ B
            g += B.T @ r
            blocks.append((A.T @ A, A.T @ B, A.T @ r))
        while True:
            S = H + damping * np.diag(np.diag(H))
            rhs = g.copy()
            solved = []
            for AA, AB, Ar in blocks:
                inverse = np.linalg.inv(AA + damping * np.diag(np.diag(AA)))
                S -= AB.T @ inverse @ AB
                rhs -= AB.T @ inverse @ Ar
                solved.append((inverse, AB, Ar))
            step = -np.linalg.solve(S, rhs)
            pose_step = np.array([-inv @ (Ar + AB @ step) for inv, AB, Ar in solved])
            trial = p + step[:c], poses + pose_step, points + step[c:].reshape(-1, 3)
            value = cost(*trial)
            if value <= current or damping > 1e8:
                break
            damping *= 10
        gain = (current - value) / current
        if value <= current:
            (p, poses, points), current = trial, value
        damping = max(damping / 10, 1e-10)
        if gain < 1e-9:
            break
    r = np.vstack(_residuals(photos, p, poses, points))
    return p, poses, points, float(np.sqrt((r ** 2).sum(1).mean()))


def rigid_fit(source, goal):
    """R, t of least squares with goal = R source + t."""
    a, b = source.mean(0), goal.mean(0)
    U, _, Vt = np.linalg.svd((goal - b).T @ (source - a))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, b - R @ a


def sheet_scale(points, nominal):
    """Scale of the measured points, from distances within each sheet only."""
    num = den = 0.0
    for side in (nominal[:, 0] < 0, nominal[:, 0] > 0):
        if side.sum() >= 3:
            a, b = points[side] - points[side].mean(0), nominal[side] - nominal[side].mean(0)
            num, den = num + (a ** 2).sum(), den + (b ** 2).sum()
    return float(np.sqrt(num / den))


def seam_report(points, nominal):
    """How the right sheet sits relative to the left one, at the middle of the seam (0, 0, 0)."""
    left, right = nominal[:, 0] < 0, nominal[:, 0] > 0
    Rl, tl = rigid_fit(nominal[left], points[left])
    Rr, tr = rigid_fit(nominal[right], points[right])
    turn = np.degrees(log_so3(Rl.T @ Rr))
    shift = Rl.T @ (tr - tl)
    return {"shift_mm": shift.tolist(), "in_plane_mm": float(np.hypot(*shift[:2])), "turn_deg": float(turn[2]),
            "fold_deg": float(np.hypot(*turn[:2]))}


def bend_mm(points):
    """Range of heights around the best plane."""
    c = points - points.mean(0)
    return float(np.ptp(c @ np.linalg.svd(c)[2][2]))


def board_poses(photos, points, K, dist):
    out = []
    for f in photos:
        _, rvec, tvec = solve_in_front(points[f["k"]], f["uv"], K, dist)
        out.append((cv2.Rodrigues(rvec)[0], tvec.ravel()))
    return out


def intersect_markers(photos, poses, K, dist, ids):
    """Deck corners as the least-squares crossing of their rays, weighted by distance."""
    out = {}
    for m in ids:
        views = [(f["markers"][m], R, t) for f, (R, t) in zip(photos, poses) if m in f["markers"]]
        for _ in range(3):
            if len(views) < MIN_VIEWS:
                break
            A, b = np.zeros((4, 3, 3)), np.zeros((4, 3))
            for uv, R, t in views:
                rays = cv2.undistortPoints(uv.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
                d = np.column_stack([rays, np.ones(4)]) @ R
                d /= np.linalg.norm(d, axis=1, keepdims=True)
                P = (np.eye(3) - d[:, :, None] * d[:, None, :]) / (t @ t)
                A += P
                b += P @ (-R.T @ t)
            corners = np.linalg.solve(A, b[..., None])[..., 0]
            good = [v for v in views if _marker_rms(corners, *v, K, dist) < OUTLIER_PX]
            out[m] = corners
            if len(good) == len(views):
                break
            views = good
    return out


def _marker_rms(corners, uv, R, t, K, dist):
    p = cv2.projectPoints(corners, cv2.Rodrigues(R)[0], t, K, dist)[0].reshape(-1, 2)
    return float(np.sqrt(((p - uv) ** 2).sum(1).mean()))


def drop_corner_outliers(photos, residuals):
    """Photos without the corners far off the fit, and how many corners went."""
    size = [np.linalg.norm(r, axis=1) for r in residuals]
    limit = CORNER_OUTLIER * np.median(np.concatenate(size)) / 1.1774     # median of a Rayleigh, in sigmas
    kept = [{**f, "k": f["k"][e <= limit], "uv": f["uv"][e <= limit]} for f, e in zip(photos, size)]
    return kept, int(sum((e > limit).sum() for e in size)), limit


def turned_share(poses):
    """Share of photos where the long side of the target is closer to vertical in the image."""
    return float(np.mean([abs(R[1, 0]) > abs(R[0, 0]) for R, _ in poses]))


def fit(photos, nominal, marker_ids):
    """Camera, measured reference corners and measured deck corners, in the deck frame."""
    p, poses, points, _ = bundle_adjust(photos, nominal)
    photos, dropped, limit = drop_corner_outliers(photos, _residuals(photos, p, poses, points))
    photos = [f for f in photos if len(f["k"]) >= MIN_REFERENCE]
    p, poses, points, rms = bundle_adjust(photos, nominal)
    seen = np.bincount(np.concatenate([f["k"] for f in photos]), minlength=len(nominal)) >= MIN_VIEWS
    points = points / sheet_scale(points[seen], nominal[seen])
    R, t = rigid_fit(points[seen], nominal[seen])
    points = points @ R.T + t
    K, dist = _camera(p)
    board = board_poses(photos, points, K, dist)
    return {"K": K, "dist": dist, "rms": rms, "points": points, "seen": seen, "poses": board, "p": p, "used": photos,
            "dropped": dropped, "limit_px": limit, "corners": sum(len(f["k"]) for f in photos) + dropped,
            "deck": intersect_markers(photos, board, K, dist, marker_ids)}


def cross_validate(photos, nominal, target):
    """Refit on 4/5 of the photos and score the rest."""
    order = np.random.default_rng(SEED).permutation(len(photos))
    out = {"held_out_px": [], "params": [], "seam_mm": [], "deck_nominal_px": [], "deck_measured_px": [],
           "held_out_dropped": 0, "held_out_corners": 0}
    for k in range(FOLDS):
        test = set(order[k::FOLDS].tolist())
        train = [f for i, f in enumerate(photos) if i not in test]
        held = [photos[i] for i in sorted(test)]
        c = fit(train, nominal, target.markers)
        error = lambda f, pose: np.linalg.norm(cv2.projectPoints(
            c["points"][f["k"]], cv2.Rodrigues(pose[0])[0], pose[1], c["K"], c["dist"])[0].reshape(-1, 2) - f["uv"], axis=1)
        poses = board_poses(held, c["points"], c["K"], c["dist"])
        total, kept = sum(len(f["k"]) for f in held), []
        for f, pose in zip(held, poses):             # the outlier limit of the training photos
            good = error(f, pose) <= c["limit_px"]
            if good.sum() >= MIN_REFERENCE:
                kept.append({**f, "k": f["k"][good], "uv": f["uv"][good]})
        held = kept
        poses = board_poses(held, c["points"], c["K"], c["dist"])
        e = np.concatenate([error(f, pose) for f, pose in zip(held, poses)])
        out["held_out_px"].append(float(np.sqrt((e ** 2).mean())))
        out["held_out_dropped"] += int(total - len(e))
        out["held_out_corners"] += int(total)
        out["params"].append(c["p"])
        out["seam_mm"].append(seam_report(c["points"][c["seen"]], nominal[c["seen"]])["shift_mm"])
        for key, corners in (("deck_nominal_px", target.markers), ("deck_measured_px", c["deck"])):
            e = [_marker_rms(corners[m], f["markers"][m], R, t, c["K"], c["dist"])
                 for f, (R, t) in zip(held, poses) for m in f["markers"] if m in c["deck"]]
            out[key].append(float(np.median(e)))
    return out


def deck_residuals(photos, result):
    """Median and 95th percentile, per marker, of the corner error of the measured deck."""
    out = {}
    for m, corners in result["deck"].items():
        e = [_marker_rms(corners, f["markers"][m], R, t, result["K"], result["dist"])
             for f, (R, t) in zip(photos, result["poses"]) if m in f["markers"]]
        out[m] = {"photos": len(e), "median_px": float(np.median(e)), "p95_px": float(np.percentile(e, 95))}
    return out


def calibrate(photos, target, ruler_mm=None):
    """Everything the report needs. ruler_mm: the printed 100 mm ruler, measured with a real one."""
    wrong = [f["name"] for f in photos if f.get("misassembled")]
    if wrong:
        print(f"AVISO: {len(wrong)} fotos mostram o alvo montado diferente do desenho e ficaram fora: {wrong[0]} a {wrong[-1]}")
    used = [f for f in photos if len(f["k"]) >= MIN_REFERENCE and not f.get("misassembled")]
    if len(used) < MIN_PHOTOS:
        raise SystemExit(f"Only {len(used)} of {len(photos)} photos have {MIN_REFERENCE} reference corners or more.")
    measured_ruler, ruler_mm = ruler_mm is not None, 100.0 if ruler_mm is None else ruler_mm
    nominal = target.ref_points * ruler_mm / 100.0
    result = fit(used, nominal, target.markers)
    seen = result["seen"]
    validation = cross_validate(used, nominal, target)
    tilt = [float(np.degrees(np.arccos(min(abs(R[2, 2]), 1.0)))) for R, _ in result["poses"]]
    distance = [float(np.linalg.norm(t)) for _, t in result["poses"]]
    used = result["used"]
    result.update(turned=turned_share(result["poses"]), validation=validation, seam=seam_report(result["points"][seen], nominal[seen]),
                  bend_mm=bend_mm(np.vstack([result["points"][seen], *result["deck"].values()])),
                  residuals=deck_residuals(used, result), tilt=tilt, distance=distance, ruler_mm=ruler_mm, ruler_measured=measured_ruler,
                  total=len(photos), misassembled=len(wrong))
    result["warnings"] = warnings_of(result, target)
    return result


def warnings_of(r, target):
    out = []
    if r["rms"] > RMS_STOP_PX:
        out.append(f"RMS de {r['rms']:.3f} px, acima de {RMS_STOP_PX} px: pare e refaça as fotos.")
    if HAS_SEAM and r["seam"]["in_plane_mm"] > SEAM_STOP_MM:
        out.append(f"emenda com desvio de {r['seam']['in_plane_mm']:.2f} mm, acima de {SEAM_STOP_MM:.0f} mm: refaça a montagem.")
    if not r["seen"].all():
        out.append(f"{(~r['seen']).sum()} cantos de referência em menos de {MIN_VIEWS} fotos: ficaram fora.")
    missing = sorted(set(target.markers) - set(r["deck"]))
    if missing:
        out.append(f"marcadores sem medida (menos de {MIN_VIEWS} fotos): {missing}. Tire mais fotos.")
    if max(r["tilt"]) < 50:
        out.append(f"inclinação máxima de {max(r['tilt']):.0f}°: faltam fotos mais inclinadas (até 70°).")
    if r["turned"] < MIN_TURNED:
        out.append(f"só {r['turned']:.0%} das fotos têm o alvo girado cerca de 90° na imagem (mínimo {MIN_TURNED:.0%}): "
                   "a escala do alvo em x fica sem garantia. Tire mais fotos com o alvo girado.")
    if not r["ruler_measured"]:
        out.append("régua impressa suposta em 100 mm. Se ela medir outro valor, rode de novo com --regua-mm.")
    return out


def write_outputs(r, target, folder, source):
    import yaml
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sd = np.std(r["validation"]["params"], axis=0)
    seen_ids = target.ref_ids[r["seen"]]
    (folder / "camera.yaml").write_text(yaml.safe_dump({
        "source": source, "image_width": int(r["used"][0]["size"][0]), "image_height": int(r["used"][0]["size"][1]),
        "model": "radial k1,k2,k3 (p1=p2=0)", "rms_px": r["rms"], "n_frames": len(r["used"]),
        "max_tilt_deg": max(r["tilt"]), "K": r["K"].tolist(), "dist_k1_k2_p1_p2_k3": r["dist"].tolist(),
        "quality_warnings": r["warnings"], "stability_sd_fx_fy_cx_cy_px": sd[:4].tolist(),
        "validation": {k: v for k, v in r["validation"].items() if k.endswith("_px")},
    }, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (folder / "alvo_medido.json").write_text(json.dumps({
        "fonte": source, "unidade": "mm",
        "referencial": f"o mesmo de {NOMINAL.relative_to(ROOT).as_posix()}; z positivo para dentro da folha",
        "regua_mm": r["ruler_mm"], "emenda": r["seam"], "curvatura_mm": r["bend_mm"],
        "cantos_deque_mm": {str(i): np.round(c, 4).tolist() for i, c in sorted(r["deck"].items())},
        "cantos_referencia_mm": {str(i): np.round(c, 4).tolist() for i, c in zip(seen_ids, r["points"][r["seen"]])},
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    v, s = r["validation"], r["seam"]
    seam_sd = np.std(v["seam_mm"], axis=0)
    K, d = r["K"], r["dist"]
    L = ["# Relatório de calibração do deque de 5 marcadores", "", "## Avisos", ""]
    L += [f"- **AVISO:** {w}" for w in r["warnings"]] or ["Nenhum aviso."]
    L += ["", "## Resumo", "", f"- Fotos: `{source}`, {r['total']} na pasta, {len(r['used'])} usadas "
          f"(pelo menos {MIN_REFERENCE} cantos de referência)",
          f"- Fotos fora por mostrarem o alvo montado diferente do desenho: {r['misassembled']}",
          f"- RMS de reprojeção: {r['rms']:.4f} px (pare se passar de {RMS_STOP_PX} px)",
          f"- Cantos de referência descartados por erro acima de {CORNER_OUTLIER:.0f}σ: {r['dropped']} de {r['corners']}",
          f"- Fotos com o alvo girado cerca de 90°: {r['turned']:.0%} (mínimo {MIN_TURNED:.0%})",
          f"- Erro em fotos fora do ajuste: {min(v['held_out_px']):.3f} a {max(v['held_out_px']):.3f} px nos {FOLDS} grupos "
          f"({v['held_out_dropped']} de {v['held_out_corners']} cantos descartados pelo mesmo limite)",
          f"- Distância: {min(r['distance']):.0f} a {max(r['distance']):.0f} mm; inclinação até {max(r['tilt']):.0f}°",
          f"- Curvatura da placa (faixa de alturas em torno do melhor plano): {r['bend_mm']:.2f} mm",
          "", "## Câmera", "", "| Parâmetro | Valor | Desvio entre os 5 ajustes |", "|---|---|---|"]
    L += [f"| {n} | {x:.4f} | {e:.4f} |" for n, x, e in zip(("fx (px)", "fy (px)", "cx (px)", "cy (px)", "k1", "k2", "k3"),
                                                          [K[0, 0], K[1, 1], K[0, 2], K[1, 2], d[0], d[1], d[4]], sd)]
    L += ["", "## Emenda" if HAS_SEAM else "## Forma da folha", "",
          "Posição da metade direita em relação à esquerda, no meio do alvo, contra o desenho.", "",
          "| | x (mm) | y (mm) | z (mm) |", "|---|---|---|---|",
          "| Desvio | " + " | ".join(f"{x:+.3f}" for x in s["shift_mm"]) + " |",
          "| Desvio entre os 5 ajustes | " + " | ".join(f"{x:.3f}" for x in seam_sd) + " |", "",
          f"Giro no plano: {s['turn_deg']:+.3f}°. Dobra entre as metades: {s['fold_deg']:.3f}°.",
          "", "## Cantos do deque", "", "Erro de cada marcador previsto pela pose da referência (RMS dos 4 cantos).", "",
          "| Marcador | Fotos | Mediana (px) | Percentil 95 (px) | Maior desvio do desenho (mm) |", "|---|---|---|---|---|"]
    for m, e in sorted(r["residuals"].items()):
        moved = np.linalg.norm(r["deck"][m] - target.markers[m], axis=1).max()
        L.append(f"| {m} | {e['photos']} | {e['median_px']:.3f} | {e['p95_px']:.3f} | {moved:.2f} |")
    L += ["", f"Em fotos fora do ajuste, mediana de {np.mean(v['deck_nominal_px']):.3f} px com o desenho e "
          f"{np.mean(v['deck_measured_px']):.3f} px com a posição medida."]
    (folder / "relatorio.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(photo_folder, out_folder=ROOT / "calib/deck5", ruler_mm=None):
    paths = sorted(p for p in Path(photo_folder).iterdir() if p.suffix.lower() in SUFFIXES)
    if not paths:
        raise SystemExit(f"No photos found in {photo_folder}")
    print(f"Lendo {len(paths)} fotos ...", flush=True)
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        photos = list(pool.map(detect_photo, map(str, paths)))
    if len({f["size"] for f in photos}) > 1:
        raise SystemExit("As fotos têm resoluções diferentes: uma calibração precisa de um modo só da câmera.")
    target = load_target()
    print("Ajustando e validando ...", flush=True)
    r = calibrate(photos, target, ruler_mm)
    source = Path(os.path.relpath(Path(photo_folder).resolve(), ROOT)).as_posix()
    write_outputs(r, target, out_folder, source)
    s = r["seam"]
    print(f"RMS {r['rms']:.4f} px; fora do ajuste {min(r['validation']['held_out_px']):.3f} a "
          f"{max(r['validation']['held_out_px']):.3f} px; {'emenda' if HAS_SEAM else 'metades'} x {s['shift_mm'][0]:+.2f}, y {s['shift_mm'][1]:+.2f} mm; "
          f"curvatura {r['bend_mm']:.2f} mm")
    for w in r["warnings"]:
        print(f"AVISO: {w}")
    return r
