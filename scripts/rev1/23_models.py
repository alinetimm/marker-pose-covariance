"""Tasks 1.4, 1.5 and 1.6: bench delay, ablation of noise models, correlated frames.

Rule for the main model, fixed before this table was computed. It is not a blind rule: the
paper already gave the share of frames inside for the two speed models.
  1. candidates are compared on the same errors, so the variants with the shutter of the
     bench corrected are ranked apart (they change the error, not only the covariance);
  2. the winner has the largest share of frames inside [1.24, 14.45], averaged over the
     four test recordings with equal weight;
  3. models within 1 percentage point of the best are tied, and the tie goes to the
     smallest mean |median - 5.35| over the same recordings.

Writes results/rev1/models.json and ablation.csv
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.rev1.models import *  # noqa: E402,F403
from src.rev1.stats import clusters, correlation_time, interval, residual_reference  # noqa: E402

TIE = 0.01
VARIANTS = {"rows": "all rows", "delay": "delay only", "delay+ref": "delay only, board corrected"}


def main():
    base, sig, setup = {n: load_base(n) for n in VIDEOS}, published_sigmas(), measured_setup()
    M = json.loads((OUT / "base.json").read_text())["models"]
    tau = float(pd.read_csv(OUT / "reproduction.csv").set_index("key").rewritten["rsTauEone"]) * 1e-6
    sm, sb, ratio, f = sig["mjpg"]["sigma_marker_px"], sig["mjpg"]["sigma_board_px"], M["board_ratio"], M["factor"]
    p0, e1 = (M["speed"]["base_px"], M["speed"]["gain"]), base["E1"]
    g = {n: (sig[VIDEOS[n]]["sigma_marker_px"], sig[VIDEOS[n]]["sigma_board_px"]) for n in VIDEOS}
    nees_of, params, usable = {}, {}, {}

    def add(key, values, parameters=None, causal=True):
        nees_of[key], params[key], usable[key] = values, parameters or {}, causal
        print(key, {NAMES[n]: round(float(np.median(v)), 1) for n, v in values.items()}, parameters or "", flush=True)

    add("fixed", {n: nees_batch(b["e"], model_cov(b, *g[n])) for n, b in base.items()})
    add("residual", {n: nees_batch(b["e"], model_cov(b, np.maximum(np.sqrt(2) * b["rms"], 1e-6), g[n][1])) for n, b in base.items()})
    add("effective", {n: nees_batch(b["e"], model_cov(b, f * sm, f * sb)) for n, b in base.items()}, {"factor": f})
    add("marker only", {n: nees_batch(b["e"], model_cov(b, f * g[n][0], g[n][1])) for n, b in base.items()}, {"factor": f})
    add("codec scaled", {n: nees_batch(b["e"], model_cov(b, f * g[n][0], f * g[n][1])) for n, b in base.items()}, {"factor": f})
    raw, J = {}, {}
    for n, b in base.items():
        with np.load(PROC / "rev1" / f"{n}_edges.npz") as x:
            spread = np.nanmedian(x["spread"])
        J[n] = marker_jacobians(b, setup[1], setup[2])
        raw[n] = nees_batch(b["e"], spread ** 2 * correlated_unit(b, J[n]) + g[n][1] ** 2 * b["Ur"])
    k = float(np.median(raw["E1"]) / CHI2_6_MEDIAN)
    add("correlated", raw)
    add("correlated scaled", {n: v / k for n, v in raw.items()}, {"variance_scale": k})
    add("speed, bins", {n: nees_batch(b["e"], speed_cov(b, p0, ratio)) for n, b in base.items()}, {"s0": p0[0], "c": p0[1]})
    ml = fit_likelihood(e1, ratio, p0)
    add("speed, likelihood", {n: nees_batch(b["e"], speed_cov(b, ml, ratio)) for n, b in base.items()}, {"s0": ml[0], "c": ml[1]})

    result = {"tau_e1_us": tau * 1e6, "bench": {}}
    with ProcessPoolExecutor(WORKERS) as pool:
        for variant, label in VARIANTS.items():
            fixed = {n: without_bench_delay(n, b, tau, setup, pool, variant) for n, b in base.items()}
            q = fixed["E1"]
            unit = nees_batch(q["e"], model_cov(q, sm, sb))
            p = fit_speed_sigma(unit, q["speed"], sm, SPEED_BINS)
            pl = fit_likelihood(q, ratio, p)
            for tag, best in (("bins", p), ("likelihood", pl)):
                add(f"speed, {tag}, shutter: {label}", {n: nees_batch(b["e"], speed_cov(b, best, ratio)) for n, b in fixed.items()},
                    {"s0": best[0], "c": best[1]})
            result["bench"][variant] = {NAMES[n]: {"rot_deg": np.median(rot_deg(b["e"])), "trans_mm": np.median(trans_mm(b["e"])),
                "fast_frames": int((b["speed"] >= 10).sum()), "fast_rot_deg": np.median(rot_deg(b["e"])[b["speed"] >= 10]),
                "fast_trans_mm": np.median(trans_mm(b["e"])[b["speed"] >= 10])} for n, b in fixed.items()}
        result["bench"]["none"] = {NAMES[n]: {"rot_deg": np.median(rot_deg(b["e"])), "trans_mm": np.median(trans_mm(b["e"])),
            "fast_frames": int((b["speed"] >= 10).sum()), "fast_rot_deg": np.median(rot_deg(b["e"])[b["speed"] >= 10]),
            "fast_trans_mm": np.median(trans_mm(b["e"])[b["speed"] >= 10])} for n, b in base.items()}

    along, causal = {}, {}
    for n, b in base.items():
        v = velocities(n, b)[2]
        causal[n] = np.linalg.norm(v, axis=1)
        along[n] = directional_unit(b, J[n], v / np.maximum(causal[n][:, None], 1e-9))

    def aniso(n, p):
        b = base[n]
        s = sigma_at_speed(b["speed"], *p)
        return nees_batch(b["e"], p[0] ** 2 * b["Um"] + ((p[1] * causal[n]) ** 2)[:, None, None] * along[n]
                          + ((ratio * s) ** 2)[:, None, None] * b["Ur"])
    pa = fit_median_bins(lambda p: aniso("E1", p), e1["speed"], p0)
    add("speed, along motion", {n: aniso(n, pa) for n in base}, {"s0": pa[0], "c": pa[1]})

    for kind, label in (("adamek", "baseline A: area and angle"), ("distance", "baseline B: distance")):
        p = fit_analytic(e1, setup, kind)
        values = {n: analytic_nees(b, setup, p) for n, b in base.items()}
        add(label, values, {"parameters": p})
        s = float(np.median(values["E1"]) / CHI2_6_MEDIAN)
        add(f"{label}, median set on E1", {n: v / s for n, v in values.items()}, {"variance_scale": s})

    label = {n: clusters(n, b) for n, b in base.items()}
    rows = []
    for key, values in nees_of.items():
        for n, v in values.items():
            low, high = interval(v, label[n])
            fast = base[n]["speed"] >= 10
            rows.append({"model": key, "recording": NAMES[n], **summary(v), "median_low": low, "median_high": high,
                         "fast_frames": int(fast.sum()), "fast_median": float(np.median(v[fast]))})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "ablation.csv", index=False, float_format="%.4g")

    tests = table[table.recording != "E1"].groupby("model", sort=False)
    score = pd.DataFrame({"inside": tests.inside_95.mean(), "distance": tests["median"].apply(lambda m: (m - CHI2_6_MEDIAN).abs().mean()),
                          "worst_inside": tests.inside_95.min()})
    score["candidate"] = [("shutter" not in m) for m in score.index]
    pool_ = score[score.candidate]
    tied = pool_[pool_.inside >= pool_.inside.max() - TIE]
    print(score.sort_values("inside", ascending=False).round(3).to_string(), "\nwinner of the rule:", tied.distance.idxmin(), "among", list(tied.index))
    result["rule"] = {"winner": tied.distance.idxmin(), "tied": list(tied.index), "score": score.reset_index().to_dict("records")}

    result["samples"] = {}
    for n, b in base.items():
        e = b["e"]
        times = [correlation_time(e[:, i], b["frame"]) for i in range(6)]
        x = correlation_time(np.log(nees_of["speed, bins"][n]), b["frame"])
        result["samples"][NAMES[n]] = {"frames": len(e), "clusters": len(np.unique(label[n])),
            "error_time_s": [t[0] / 30 for t in times], "error_1_over_e_s": [None if t[1] is None else t[1] / 30 for t in times],
            "log_nees_time_s": x[0] / 30, "effective_samples_log_nees": len(e) / x[0], "effective_samples_error_min": len(e) / max(t[0] for t in times)}
        print(NAMES[n], {k: (np.round([z or 0 for z in v], 2).tolist() if isinstance(v, list) else round(float(v), 1)) for k, v in result["samples"][NAMES[n]].items()})
    result["block_length"] = {}
    for n in ("E2", "E3", "E5"):
        t = base[n]["time_s"] - base[n]["time_s"][0]
        result["block_length"][n] = {m: {str(w): interval(nees_of[m][n], np.floor(t / w).astype(int)) for w in (1, 2, 5)}
                                     for m in ("effective", "speed, bins", "speed, likelihood")}
        print(n, "blocks of 1, 2, 5 s", {m: [np.round(x, 1).tolist() for x in d.values()] for m, d in result["block_length"][n].items()})
    result["residual_reference"] = {}
    for n, b in base.items():
        r = residual_reference(b, *g[n], draws=20 if len(b["e"]) > 3000 else 200)
        low, mid, high = np.percentile(r, [2.5, 50, 97.5])
        v = nees_of["residual"][n]
        result["residual_reference"][NAMES[n]] = {"median": mid, "low": low, "high": high, "inside": float(((v >= low) & (v <= high)).mean())}
    print("residual reference", {n: {k: round(float(x), 2) for k, x in r.items()} for n, r in result["residual_reference"].items()})
    result["parameters"] = params
    write_json(OUT / "models.json", result)
    np.savez(PROC / "rev1" / "ablation_nees.npz", **{f"{k}|{n}": v for k, d in nees_of.items() for n, v in d.items()})


if __name__ == "__main__":
    main()
