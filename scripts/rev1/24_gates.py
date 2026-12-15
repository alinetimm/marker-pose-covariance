"""Tasks 1.7 and 1.9: causal gates and the marker side in pixels.

Residual gate: with 8 observations and 6 parameters, RSS / sigma^2 ~ chi-square with 2
degrees of freedom; sigma is either the noise between frames or that of the speed model.
Ambiguity gate: ratio of the reprojection errors of the two IPPE solutions.
Writes results/rev1/gates.csv, side.csv and side.json
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.rev1.core import *  # noqa: E402,F403

LEVELS, RATIOS, NEAR = (0.95, 0.99), (2.0, 3.0, 5.0), 3
NEES_MODELS = ("speed, bins", "speed, likelihood")
SIDE = [0, 50, 60, 70, 80, 100, 120, 140, 170, 200, 250, 1e4]


def main():
    base, sig = {n: load_base(n) for n in VIDEOS}, published_sigmas()
    params = json.loads((OUT / "models.json").read_text())["parameters"]
    with np.load(PROC / "rev1/ablation_nees.npz") as f:
        nees_of = {m: {n: f[f"{m}|{n}"] for n in VIDEOS} for m in (*NEES_MODELS, "fixed", "effective")}
    d = raw_frames("E5")
    lost = d.frame[~d.marker_ok].to_numpy()
    gap = np.abs(base["E5"]["frame"][:, None] - lost[None]).min(1)
    near = gap <= NEAR
    far = base["E1_far"]
    wrong = rot_deg(far["e2"]) < rot_deg(far["e"])

    rss = {n: 4 * b["rms"] ** 2 for n, b in base.items()}
    ratio = {n: b["rms2"] / np.maximum(b["rms_ippe"], 1e-9) for n, b in base.items()}
    keep = {"no gate": {n: np.ones(len(b["e"]), bool) for n, b in base.items()}}
    for q in LEVELS:
        keep[f"residual {q:.0%}, noise between frames"] = {n: rss[n] <= chi2.ppf(q, 2) * sig[VIDEOS[n]]["sigma_marker_px"] ** 2 for n in base}
        for m in NEES_MODELS:
            p = params[m]
            keep[f"residual {q:.0%}, {m}"] = {n: rss[n] <= chi2.ppf(q, 2) * sigma_at_speed(b["speed"], p["s0"], p["c"]) ** 2 for n, b in base.items()}
    for r in RATIOS:
        keep[f"ambiguity {r:g}"] = {n: ratio[n] >= r for n in base}
    for m in NEES_MODELS:
        for r in (2.0, 3.0):
            keep[f"residual 99%, {m} + ambiguity {r:g}"] = {n: keep[f"residual 99%, {m}"][n] & keep[f"ambiguity {r:g}"][n] for n in base}

    rows = []
    for gate, k in keep.items():
        for n in base:
            row = {"gate": gate, "recording": NAMES[n], "removed": float(1 - k[n].mean()), "kept_frames": int(k[n].sum())}
            if n == "E5":
                row |= {"target_removed": float((~k[n])[near].mean()), "other_removed": float((~k[n])[~near].mean())}
            if n == "E1_far":
                row |= {"target_removed": float((~k[n])[wrong].mean()), "other_removed": float((~k[n])[~wrong].mean())}
            for m in NEES_MODELS:
                s = summary(nees_of[m][n][k[n]]) if k[n].sum() > 5 else {}
                row |= {f"{a} ({m})": s.get(a) for a in ("median", "anees", "inside_95")}
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "gates.csv", index=False, float_format="%.4g")
    print("E5 frames near a loss", int(near.sum()), "Far wrong", int(wrong.sum()))
    show = t.assign(cell=[f"{100 * r.removed:.0f}%" + (f" (t {100 * r.target_removed:.0f}/o {100 * r.other_removed:.0f})" if r.target_removed == r.target_removed else "")
                          + f" {r['median (speed, likelihood)'] or 0:.1f} {r['anees (speed, likelihood)'] or 0:.1f} {100 * (r['inside_95 (speed, likelihood)'] or 0):.0f}%" for _, r in t.iterrows()])
    print(show.pivot(index="gate", columns="recording", values="cell").loc[list(keep)].to_string())
    # which near-loss frames carry the ANEES of E5
    v = nees_of["speed, likelihood"]["E5"]
    i = np.argsort(v)[::-1][:6]
    print("E5 worst", [(int(base["E5"]["frame"][j]), round(float(v[j])), int(gap[j]), round(float(rss["E5"][j]), 2), round(float(ratio["E5"][j]), 1)) for j in i])

    # marker side in pixels
    rows, per_rec = [], {}
    for n, b in base.items():
        side = np.linalg.norm(b["mc"] - np.roll(b["mc"], -1, axis=1), axis=2).mean(1)
        s0 = sig[VIDEOS[n]]["sigma_marker_px"]
        slow = b["speed"] < 1
        right = ~(rot_deg(b["e2"]) < rot_deg(b["e"]))
        per_rec[NAMES[n]] = {"median_side_px": np.median(side), "p05": np.percentile(side, 5), "p95": np.percentile(side, 95)}
        for a, z in zip(SIDE[:-1], SIDE[1:]):
            m = (side >= a) & (side < z)
            for tag, w in (("all", m), ("slow", m & slow), ("slow, right solution", m & slow & right)):
                if w.sum() < 30:
                    continue
                inflation = np.sqrt(np.median(nees_of["fixed"][n][w]) / CHI2_6_MEDIAN)
                rows.append({"recording": NAMES[n], "subset": tag, "side_low": a, "side_high": z, "side_median": np.median(side[w]),
                             "frames": int(w.sum()), "inflation": inflation, "sigma0_px": inflation * s0,
                             "sigma0_relative": inflation * s0 / np.median(side[w]),
                             **{f"nees_{m2}": np.median(nees_of[m2][n][w]) for m2 in nees_of}, "rot_deg": np.median(rot_deg(b["e"])[w]),
                             "trans_permille_of_distance": 1e3 * np.median(trans_mm(b["e"])[w] / b["distance"][w]), "tilt": np.median(b["tilt"][w])})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "side.csv", index=False, float_format="%.4g")
    write_json(OUT / "side.json", per_rec)
    print({k: {a: round(float(x), 1) for a, x in v.items()} for k, v in per_rec.items()})
    print(s[s.subset == "slow, right solution"].drop(columns=["subset", "side_high", "nees_speed, bins"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
