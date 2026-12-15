"""Rewrites the analyses behind the numbers of the paper and compares them with the originals.

The scripts that produced the paper are not in the repository. Each analysis here follows
the text of revision/original/main.tex; the published value is the macro of the same name
in revision/original/numbers.tex or numbers_checks.tex.

Run after 10_base.py and 11_edges.py. Writes results/rev1/reproduction.csv
"""
import csv
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import f as fisher

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.checks import fit_line, fit_velocity_terms  # noqa: E402
from src.geometry import exp_so3, geodesic_rad, log_so3  # noqa: E402
from src.pose import MarkerModel  # noqa: E402
from src.rev1.correlated import correlated_unit, marker_jacobians  # noqa: E402
from src.rev1.shutter import *  # noqa: E402,F403

TAG = {"E1": "Eone", "E1_far": "Efar", "E2": "Etwo", "E3": "Ethree", "E5": "Efive"}
BOOT = 1000
PSEUDO = np.array([0, 4, 36, 32])     # 4 board corners 80 mm apart


def published():
    text = "".join((ROOT / "revision/original" / f).read_text() for f in ("numbers.tex", "numbers_checks.tex"))
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", text))


def still_stretches(df):
    spec = importlib.util.spec_from_file_location("sigma02", ROOT / "scripts/02_measure_sigma.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.still_stretches(df)


def block_interval(values, time_s, seed=0):
    rng = np.random.default_rng(seed)
    block = np.floor(time_s - time_s[0]).astype(int)
    groups = [values[block == k] for k in np.unique(block)]
    medians = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
               for _ in range(BOOT)]
    return np.percentile(medians, [2.5, 97.5])


def projected_marker(R, t, setup):
    model, camera = setup[1], setup[2]
    return np.array([cv2.projectPoints(model.points, cv2.Rodrigues(a @ model.R_target)[0], a @ model.t_target + b,
                                       camera.K, camera.dist)[0].reshape(-1, 2) for a, b in zip(R, t)])


def main():
    base = {n: load_base(n) for n in VIDEOS}
    nees_of = {}
    for n in VIDEOS:
        with np.load(PROC / "rev1" / f"{n}_nees.npz") as f:
            nees_of[n] = {k: f[k] for k in f.files}
    sig, M, setup = published_sigmas(), json.loads((OUT / "base.json").read_text())["models"], measured_setup()
    board_points, model, camera = setup
    sm, sb = sig["mjpg"]["sigma_marker_px"], sig["mjpg"]["sigma_board_px"]
    vm, vb = sig["vp8"]["sigma_marker_px"], sig["vp8"]["sigma_board_px"]
    ratio, factor, s0, gain = M["board_ratio"], M["factor"], M["speed"]["base_px"], M["speed"]["gain"]
    med, new = np.median, {}

    for n, b in base.items():          # Table I and motion bins
        T, v = TAG[n], nees_of[n]
        new |= {f"{T}Rot": med(rot_deg(b["e"])), f"{T}Trans": med(trans_mm(b["e"])),
                f"{T}AneesSpeed": v["speed"].mean(), f"{T}InsideSpeed": 100 * summary(v["speed"])["inside_95"]}
        for k in ("fixed", "residual", "effective", "speed"):
            new[f"{T}Median{k.capitalize()}"] = med(v[k])
            new[f"{T}SpeedA{k.capitalize()}"] = med(v[k][b["speed"] < 0.3])
            new[f"{T}SpeedE{k.capitalize()}"] = med(v[k][b["speed"] >= 10])
        for k in ("effective", "speed"):
            low, high = block_interval(v[k], b["time_s"])
            new |= {f"bt{k.capitalize()}{T}Low": low, f"bt{k.capitalize()}{T}High": high}
    new |= {"sigmaFactor": factor, "speedBase": s0, "speedGain": gain, "sigmaEffective": M["effective"]["marker_px"]}

    b, df = base["E1"], raw_frames("E1")     # still poses: scatter and bias
    index = {f: i for i, f in enumerate(b["frame"])}
    cov, scatter, bias, total = model_cov(b, sm, sb), [], [], []
    stretches = still_stretches(df)
    for a, z in stretches:
        i = np.array([index[f] for f in df.frame.iloc[a:z + 1]])
        mean = b["e"][i].mean(0)
        scatter += list(nees_batch(b["e"][i] - mean, cov[i]))
        bias.append(med(nees_batch(np.tile(mean, (len(i), 1)), cov[i])))
        total += list(nees_of["E1"]["fixed"][i])
    new |= {"ppPoses": len(stretches), "ppScatter": med(scatter), "ppBias": med(bias), "ppTotal": med(total)}

    slow = b["speed"] < 0.3                  # marker placement estimated again
    turn = np.array([log_so3(R.T @ Rm @ model.R_target.T) for R, Rm in zip(b["Rb"][slow], b["R"][slow])])
    R_new = exp_so3(med(turn, axis=0)) @ model.R_target
    t_new = med(np.einsum("nji,nj->ni", b["Rb"], b["t"] - b["tb"])[slow], axis=0)
    new |= {"plShiftMm": np.linalg.norm(t_new - model.t_target), "plShiftDeg": np.degrees(geodesic_rad(R_new, model.R_target))}
    for n in ("E1", "E2", "E3"):
        q, g = base[n], sig[VIDEOS[n]]
        e = np.array([pose_error(R, t, Rb @ R_new, Rb @ t_new + tb) for R, t, Rb, tb in zip(q["R"], q["t"], q["Rb"], q["tb"])])
        new[f"plFixed{TAG[n]}"] = med(nees_batch(e, model_cov(q, g["sigma_marker_px"], g["sigma_board_px"])))

    rest = np.setdiff1d(np.arange(40), PSEUDO)       # pseudo-marker
    for n in ("E1", "E2", "E3"):
        s = sig[VIDEOS[n]]["sigma_board_px"]
        p = solve_frames(base[n]["bc"][:, PSEUDO], base[n]["bc"][:, rest],
                         (board_points[rest], marker_model(board_points[PSEUDO]), camera))
        new[f"bsMed{TAG[n]}"] = med(nees_batch(p["e"], model_cov(p, s, s)))
    f2, f3 = base["E2"], base["E3"]
    new |= {"bcMarkerOnlyEtwo": med(nees_batch(f2["e"], model_cov(f2, factor * vm, vb))),
            "bcBothEtwo": med(nees_batch(f2["e"], model_cov(f2, factor * vm, factor * vb))),
            "bcBothEthree": med(nees_batch(f3["e"], model_cov(f3, factor * vm, factor * vb)))}

    raw = {}                                 # correlated corners
    for n, q in base.items():
        with np.load(PROC / "rev1" / f"{n}_edges.npz") as x:
            spread = np.nanmedian(x["spread"])
        unit = correlated_unit(q, marker_jacobians(q, model, camera))
        raw[n] = nees_batch(q["e"], spread ** 2 * unit + sig[VIDEOS[n]]["sigma_board_px"] ** 2 * q["Ur"])
    scale = med(raw["E1"]) / CHI2_6_MEDIAN
    new |= {"ecRawMin": min(med(raw[n]) for n in ("E1", "E1_far", "E2", "E3")), "ecScale": scale,
            "ecEtwo": med(raw["E2"]) / scale, "ecEthree": med(raw["E3"]) / scale, "ecFar": med(raw["E1_far"]) / scale}

    low, mid, high = 6 * fisher.ppf([0.025, 0.5, 0.975], 6, 2)
    new |= {"rfLow": low, "rfMedian": mid, "rfHigh": high,
            "rfInsideEtwo": 100 * np.mean((nees_of["E2"]["residual"] >= low) & (nees_of["E2"]["residual"] <= high))}

    unit = nees_batch(b["e"], model_cov(b, 1.0, ratio))       # maximum likelihood
    def cost(p):
        s2 = np.exp(2 * p[0]) + np.exp(2 * p[1]) * b["speed"] ** 2
        return np.sum(unit / s2 + 6 * np.log(s2))
    ml = np.exp(minimize(cost, np.log([s0, gain]), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6}).x)
    out = {n: summary(nees_batch(base[n]["e"], model_cov(base[n], *(k * sigma_at_speed(base[n]["speed"], *ml) for k in (1, ratio)))))
           for n in TEST}
    new |= {"mlBase": ml[0], "mlGain": ml[1], "mlLow": min(o["median"] for o in out.values()),
            "mlHigh": max(o["median"] for o in out.values()), "mlInsideLow": 100 * min(o["inside_95"] for o in out.values()),
            "mlInsideHigh": 100 * max(o["inside_95"] for o in out.values())}

    d, v = raw_frames("E5"), nees_of["E5"]["speed"]            # losses in E5
    lost, frame = d.frame[~d.marker_ok].to_numpy(), base["E5"]["frame"]
    gap = frame[:, None] - lost[None]
    since, until = np.where(gap > 0, gap, 10**6).min(1), np.where(gap < 0, -gap, 10**6).min(1)
    new |= {"efNearAnees": v[np.minimum(since, until) > 3].mean(), "efAfterAnees": v[since > 3].mean()}

    for n, key in (("E1", "amWrongEone"), ("E1_far", "amWrongFar")):     # planar ambiguity
        q = base[n]
        closer = rot_deg(q["e2"]) < rot_deg(q["e"])
        apart = np.degrees([geodesic_rad(x, y) for x, y in zip(q["R"], q["R2"])])
        new[key] = 100 * (closer & (apart > 5))[q["tilt"] < 10].mean()
        if n == "E1":
            new["amGapMin"] = apart[closer].min()
    v = nees_of["E1_far"]["speed"]
    over = v > CHI2_6_HIGH
    new |= {"amFarHigh": over.sum(), "amFarHighWrong": 100 * closer[over].mean(), "amFarAll": 100 * closer.mean(),
            "amFarClean": med(v[~closer])}

    noise = {"edges": [], "subpix": [], "contour": []}         # corner refinement
    for n in ("E1", "E2", "E3"):
        q = base[n]
        with np.load(PROC / "rev1" / f"{n}_edges.npz") as x:
            at = np.searchsorted(x["frame"], q["frame"])
            expected = projected_marker(q["Rb"], q["tb"], setup)
            for k in noise:
                step = np.diff(x[k][at] - expected, axis=0)[np.diff(q["frame"]) == 1]
                noise[k].append(1.4826 * np.nanmedian(np.abs(step)) / np.sqrt(2))
    others = noise["subpix"] + noise["contour"]
    new |= {"crEdgesLow": min(noise["edges"]), "crEdgesHigh": max(noise["edges"]), "crOtherLow": min(others), "crOtherHigh": max(others)}

    with ProcessPoolExecutor(WORKERS) as pool:                 # rolling shutter
        rest_rms, fast_rms, undone_rms = [], [], []
        for n in VIDEOS:
            d = raw_frames(n)
            d = d[d.board_ok]
            p, t = corners(d, "bc", 40), d.time_s.to_numpy()
            v = corner_velocity(p, t, d.frame.to_numpy())
            R = np.array([exp_so3(x) for x in d[["ref_rx", "ref_ry", "ref_rz"]].to_numpy()])
            T = d[["ref_tx", "ref_ty", "ref_tz"]].to_numpy()
            speed = np.linalg.norm(v, axis=2).mean(1)
            m = np.flatnonzero(speed > MOVING_PX_S)
            if len(m) > MAX_FRAMES:
                m = np.sort(np.random.default_rng(0).choice(m, MAX_FRAMES, replace=False))
            sse = board_sse(p[m], v[m], R[m], T[m], setup, pool)
            block = np.floor(t[m] - t[0]).astype(int)
            per_block = np.array([sse[:, block == k].sum(1) for k in np.unique(block)])
            rng = np.random.default_rng(0)
            boot = [row_time_us(per_block[rng.integers(0, len(per_block), len(per_block))].sum(0)) for _ in range(BOOT)]
            tau = row_time_us(sse.sum(1))
            new |= {f"rsTau{TAG[n]}": tau, f"rsTau{TAG[n]}Low": np.percentile(boot, 2.5), f"rsTau{TAG[n]}High": np.percentile(boot, 97.5)}
            rms = np.sqrt(board_sse(p, v, R, T, setup, pool, np.array([0, tau * 1e-6])) / 40)
            rest_rms.append(med(rms[0][speed < 9]))
            fast_rms.append(med(rms[0][speed >= 300]))
            undone_rms.append(med(rms[1][speed >= 300]))
        new |= {"rsRestHigh": max(rest_rms), "rsFastLow": min(fast_rms), "rsFastHigh": max(fast_rms),
                "rsUndoneLow": min(undone_rms), "rsUndoneHigh": max(undone_rms)}
        tau1, lag = new["rsTauEone"] * 1e-6, None
        for n in ("E1", "E2", "E3"):
            q, d = base[n], raw_frames(n)
            d = d[d.marker_ok]
            v = corner_velocity(corners(d, "mc", 4), d.time_s.to_numpy(), d.frame.to_numpy())
            v = v[np.searchsorted(d.frame.to_numpy(), q["frame"])]
            mean_v, row_b = v.mean(1), q["bc"][:, :, 1].mean(1)
            residual = (q["mc"] - projected_marker(q["Rb"], q["tb"], setup)).mean(1)
            slope = [fit_line(mean_v[:, i], residual[:, i])["slope"] for i in (0, 1)]
            if n == "E1":
                lag = slope
                continue
            T, rows = TAG[n], med(q["mc"][:, :, 1].mean(1) - row_b)
            new |= {f"rsRowGap{T}": rows, f"rsPred{T}": new[f"rsTau{T}"] * rows / 1e3, f"rsOlsX{T}": 1e3 * slope[0], f"rsOlsY{T}": 1e3 * slope[1]}
            s = sigma_at_speed(q["speed"], s0, gain)
            for key, fixed in (("Vel", q["mc"] - (np.nan_to_num(mean_v) * lag)[:, None]), ("Rows", to_row(q["mc"], v, tau1, row_b))):
                r = solve_frames(fixed, q["bc"], setup, pool)
                new[f"rs{key}{T}"] = med(nees_batch(r["e"], model_cov(r, s, ratio * s)))
            fast = q["speed"] >= 10
            new |= {f"rsFast{T}": fast.sum(), f"rsRsqFast{T}": fit_velocity_terms(q["e"][fast], mean_v[fast])[2].max()}

    old, rows = published(), []
    for key, value in new.items():
        if key not in old:
            continue
        o = old[key].replace("{,}", "").replace(",", "")
        digits = len(o.split(".")[1]) if "." in o else 0
        unit = 10.0 ** -digits
        gap = abs(value - float(o))
        status = "equal" if gap <= unit * 0.51 else "last digit" if gap <= 1.51 * unit else \
            "within 5%" if gap <= 0.05 * abs(float(o)) else "differs"
        rows.append((key, o, f"{value:.{digits + 1}f}", status))
    with open(OUT / "reproduction.csv", "w", newline="") as f:
        csv.writer(f).writerows([("key", "published", "rewritten", "status"), *rows])
    for s in ("equal", "last digit", "within 5%", "differs"):
        print(s, sum(r[3] == s for r in rows))
    print(*[r for r in rows if r[3] in ("within 5%", "differs")], sep="\n")


if __name__ == "__main__":
    main()
